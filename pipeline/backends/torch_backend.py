"""
PyTorch / CUDA / MPS / CPU Backend for LSA-Cartridge v2 & v2.1 (`pipeline/backends/torch_backend.py`).

[BUG FIX & PARITY NOTE - Layer Output Hooking, Multimodal Qwen3.5 & v2.1 Sensitized Threshold-Band Parity]
1. Problem fixed: Legacy `assembler_pt.py` indexed `outputs.hidden_states[layer_idx]`, which in
   HuggingFace Transformers is off-by-one relative to `layers[layer_idx]` because `hidden_states[0]`
   is the input token embedding! In addition, legacy `play_pt.py` lacked Logic Soft Prompt prefix
   injection and multimodal `Qwen3.5` backbone resolution.
2. Method / logic used: `TorchBackend` hooks `layers[layer_idx]` directly via `register_forward_hook`
   for both activation extraction and runtime steering (achieving < 1e-5 numerical parity with
   `MLXBackend`), hooks `embed_tokens` symmetrically for first-pass Logic Soft Prompt injection and
   special-token / attention-sink mask construction, supports adaptive precision (`auto|bf16|fp16|8bit|4bit`) +
   `gradient_checkpointing`, enforces the v2.1 4-bit prohibition, and executes v2.1 zero-softplus
   bidirectional multi-layer threshold-band clamping with False Free Will v2 negative-`q85_neutral`
   dynamic threshold sensitization (`theta_t`).
3. Caveats: Always invoke `remove_hooks()` in `finally` blocks so forward hook handles never leak.
"""

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from pipeline.backends.base import (
    LEGAL_V2_1_CLAMP_MODES,
    CartridgeBackend,
    CartridgeRuntimeConfig,
    LayerActivationItem,
    LayerSaeSlice,
    get_embed_tokens,
    get_special_token_ids,
    get_transformer_layers,
    match_lexical_concept_vector,
    resolve_model_path,
    validate_clamp_mode,
    validate_v2_1_precision,
)

logger = logging.getLogger("cartridge.backends.torch")


@dataclass
class _TorchSliceSpec:
    role: str
    clamp_mode: str
    eff_alpha_pos: float
    eff_alpha_neg: float
    sl_max_delta_ratio: Optional[float] = None
    is_sensitized: bool = False
    W_enc_pos_np: Optional[np.ndarray] = None
    W_dec_pos_T_np: Optional[np.ndarray] = None
    b_enc_pos_np: Optional[np.ndarray] = None
    theta_eff_pos_np: Optional[np.ndarray] = None
    band_width_pos_np: Optional[np.ndarray] = None
    target_levels_pos_np: Optional[np.ndarray] = None
    W_enc_neg_np: Optional[np.ndarray] = None
    W_dec_neg_T_np: Optional[np.ndarray] = None
    b_enc_neg_np: Optional[np.ndarray] = None
    theta_neg_np: Optional[np.ndarray] = None
    band_width_neg_np: Optional[np.ndarray] = None


@dataclass
class _TorchHookState:
    style_type: str
    style_coeff: float
    style_vec_np: Optional[np.ndarray] = None

    # v2.0 legacy SAE Soft Clamping numpy backing + lazy per-device float32 tensor cache
    slice_np: Dict[str, np.ndarray] = field(default_factory=dict)
    beta: float = 4.0
    max_delta_ratio: float = 0.25
    clamp_prefill_mode: str = "non_special"

    # v2.1 flags & per-layer compiled specs
    is_v2_1: bool = False
    skip_prefix_positions: int = 2
    v21_specs_by_layer: Dict[int, List[_TorchSliceSpec]] = field(default_factory=dict)
    v21_max_ratio_by_layer: Dict[int, float] = field(default_factory=dict)
    v21_device_cache: Dict[Tuple[int, str], List[Dict[str, Any]]] = field(default_factory=dict)

    # Concept steering
    concept_mode: str = "lexical_match_only"
    concept_coeff: float = 0.0
    active_concept_np: Optional[np.ndarray] = None
    keyword_patches: Optional[Dict[str, np.ndarray]] = None
    prompt_text_provided: bool = False
    prompt_text_checked: bool = False
    tokenizer: Optional[Any] = None

    # Logic soft prompt
    logic_prompt_scaled_np: Optional[np.ndarray] = None
    is_first_pass: bool = True

    # Special token masking
    special_ids_sorted: List[int] = field(default_factory=list)
    current_clamp_mask: Optional[Any] = None  # torch.Tensor [B, L, 1] or [L, 1] float32

    # Per-device cached tensors (handles multi-GPU device_map="auto" transparently)
    device_cache: Dict[str, Dict[str, Any]] = field(default_factory=dict)


def _inspect_torch_model_4bit(model: Any) -> Optional[str]:
    """Return descriptive reason if `model` appears to be 4-bit quantized, else None."""
    if getattr(model, "is_loaded_in_4bit", False):
        return "Model reports is_loaded_in_4bit=True."

    for attr in ("name_or_path", "model_path"):
        val = getattr(model, attr, None)
        if val:
            try:
                validate_v2_1_precision(str(val))
            except ValueError as err:
                return str(err)

    cfg = getattr(model, "config", None)
    if cfg is not None:
        if getattr(cfg, "is_loaded_in_4bit", False):
            return "Model config reports is_loaded_in_4bit=True."
        q_cfg = getattr(cfg, "quantization_config", None)
        if q_cfg is not None:
            if isinstance(q_cfg, dict):
                if q_cfg.get("load_in_4bit") or q_cfg.get("bits") == 4:
                    return "Model quantization_config specifies 4-bit."
            else:
                if getattr(q_cfg, "load_in_4bit", False) or getattr(q_cfg, "bits", None) == 4:
                    return "Model quantization_config specifies 4-bit."

    if hasattr(model, "modules") and callable(model.modules):
        try:
            for mod in model.modules():
                cls_name = type(mod).__name__.lower()
                if "4bit" in cls_name or getattr(mod, "bits", None) == 4:
                    return f"4-bit quantized module detected ({type(mod).__name__})."
        except Exception:
            pass
    return None


class TorchBackend(CartridgeBackend):
    """PyTorch / CUDA runtime backend implementing v1 RepE, v2.0 Soft Clamping, and v2.1 Sensitized Threshold-Band Clamping."""

    name: str = "torch"

    def __init__(self, precision: str = "auto", device_map: str = "auto", **kwargs: Any):
        super().__init__(precision=precision, **kwargs)
        self.device_map = device_map
        self._hook_handles: List[Any] = []
        self._loaded_precision: str = precision
        self._loaded_model_path: str = ""

    def _resolve_torch_dtype_and_quant(self, precision: str) -> Tuple[Any, Optional[Any]]:
        import torch

        prec = (precision or "auto").strip().lower()
        if prec == "4bit":
            from transformers import BitsAndBytesConfig

            compute_dtype = (
                torch.bfloat16
                if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                else torch.float16
            )
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            return compute_dtype, qcfg
        if prec == "8bit":
            from transformers import BitsAndBytesConfig

            qcfg = BitsAndBytesConfig(load_in_8bit=True)
            return torch.float16, qcfg
        if prec in ("bf16", "bfloat16"):
            return torch.bfloat16, None
        if prec in ("fp16", "float16", "half"):
            return torch.float16, None
        if prec in ("fp32", "float32", "float"):
            return torch.float32, None

        # Auto detection
        if torch.cuda.is_available():
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16, None
            return torch.float16, None
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.float16, None
        return torch.float32, None

    def load_model_and_tokenizer(
        self,
        model_path: str,
        auto_download: bool = False,
        precision: Optional[str] = None,
        device_map: Optional[str] = None,
        gradient_checkpointing: bool = False,
        v2_1: bool = False,
        trust_remote_code: bool = True,
        **kwargs: Any,
    ) -> Tuple[Any, Any]:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        eff_prec = (precision or self.precision or "auto").strip().lower()
        if v2_1:
            validate_v2_1_precision(eff_prec)
            validate_v2_1_precision(model_path)

        resolved_path = resolve_model_path(model_path, auto_download=auto_download)
        if v2_1:
            validate_v2_1_precision(resolved_path)
            cfg_file = os.path.join(resolved_path, "config.json")
            if os.path.isfile(cfg_file):
                try:
                    with open(cfg_file, "r", encoding="utf-8") as f:
                        mcfg = json.load(f)
                    q_info = mcfg.get("quantization_config") or mcfg.get("quantization")
                    if isinstance(q_info, dict) and (
                        q_info.get("load_in_4bit") or q_info.get("bits") == 4
                    ):
                        raise ValueError(
                            f"4-bit checkpoint '{resolved_path}' is strictly forbidden for Cartridge v2.1!"
                        )
                except ValueError:
                    raise
                except Exception:
                    pass

        tokenizer = AutoTokenizer.from_pretrained(
            resolved_path,
            trust_remote_code=trust_remote_code,
            local_files_only=not auto_download,
        )
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        eff_dev_map = device_map if device_map is not None else self.device_map
        torch_dtype, quant_cfg = self._resolve_torch_dtype_and_quant(eff_prec)

        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "device_map": eff_dev_map,
            "local_files_only": not auto_download,
        }
        if quant_cfg is not None:
            load_kwargs["quantization_config"] = quant_cfg
        else:
            load_kwargs["dtype"] = torch_dtype

        try:
            model = AutoModelForCausalLM.from_pretrained(resolved_path, **load_kwargs)
        except TypeError:
            # Older transformers versions expecting `torch_dtype` instead of `dtype`
            load_kwargs.pop("dtype", None)
            if quant_cfg is None:
                load_kwargs["torch_dtype"] = torch_dtype
            model = AutoModelForCausalLM.from_pretrained(resolved_path, **load_kwargs)
        except ValueError:
            # Multimodal conditional generation fallback if not mapped in AutoModelForCausalLM
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(resolved_path, **load_kwargs)

        if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        else:
            model.eval()

        self._loaded_precision = eff_prec
        self._loaded_model_path = resolved_path

        return model, tokenizer

    @staticmethod
    def _get_device_tensors(state: _TorchHookState, device: Any) -> Dict[str, Any]:
        import torch

        dev_key = str(device)
        if dev_key in state.device_cache:
            return state.device_cache[dev_key]

        entry: Dict[str, Any] = {}
        if state.style_vec_np is not None:
            entry["style_vec"] = torch.from_numpy(state.style_vec_np).to(
                device=device, dtype=torch.float32
            )
        if state.slice_np:
            entry["W_enc_slice"] = torch.from_numpy(state.slice_np["W_enc_slice"]).to(
                device=device, dtype=torch.float32
            )
            entry["W_dec_slice_T"] = torch.from_numpy(
                np.ascontiguousarray(state.slice_np["W_dec_slice"].T)
            ).to(device=device, dtype=torch.float32)
            entry["b_enc_slice"] = torch.from_numpy(state.slice_np["b_enc_slice"]).to(
                device=device, dtype=torch.float32
            )
            entry["theta_slice"] = torch.from_numpy(state.slice_np["theta_slice"]).to(
                device=device, dtype=torch.float32
            )
            entry["target_levels"] = torch.from_numpy(state.slice_np["target_levels"]).to(
                device=device, dtype=torch.float32
            )
        if state.active_concept_np is not None:
            entry["concept_vec"] = torch.from_numpy(state.active_concept_np).to(
                device=device, dtype=torch.float32
            )
        if state.logic_prompt_scaled_np is not None:
            entry["logic_prompt"] = torch.from_numpy(state.logic_prompt_scaled_np).to(
                device=device, dtype=torch.float32
            )
        if state.special_ids_sorted:
            entry["special_ids"] = torch.tensor(
                state.special_ids_sorted, device=device, dtype=torch.long
            )

        state.device_cache[dev_key] = entry
        return entry

    @staticmethod
    def _get_v21_layer_device_slices(
        state: _TorchHookState, layer_idx: int, device: Any
    ) -> List[Dict[str, Any]]:
        import torch

        cache_key = (layer_idx, str(device))
        if cache_key in state.v21_device_cache:
            return state.v21_device_cache[cache_key]

        specs = state.v21_specs_by_layer.get(layer_idx, [])
        compiled: List[Dict[str, Any]] = []
        for sp in specs:
            item: Dict[str, Any] = {
                "role": sp.role,
                "clamp_mode": sp.clamp_mode,
                "eff_alpha_pos": sp.eff_alpha_pos,
                "eff_alpha_neg": sp.eff_alpha_neg,
                "sl_max_delta_ratio": sp.sl_max_delta_ratio,
                "is_sensitized": sp.is_sensitized,
            }
            if sp.W_enc_pos_np is not None:
                item["W_enc_pos"] = torch.from_numpy(sp.W_enc_pos_np).to(
                    device=device, dtype=torch.float32
                )
                item["W_dec_pos_T"] = torch.from_numpy(sp.W_dec_pos_T_np).to(
                    device=device, dtype=torch.float32
                )
                item["b_enc_pos"] = torch.from_numpy(sp.b_enc_pos_np).to(
                    device=device, dtype=torch.float32
                )
                item["theta_eff_pos"] = torch.from_numpy(sp.theta_eff_pos_np).to(
                    device=device, dtype=torch.float32
                )
                item["band_width_pos"] = torch.from_numpy(sp.band_width_pos_np).to(
                    device=device, dtype=torch.float32
                )
                item["target_levels_pos"] = torch.from_numpy(sp.target_levels_pos_np).to(
                    device=device, dtype=torch.float32
                )
            if sp.W_enc_neg_np is not None:
                item["W_enc_neg"] = torch.from_numpy(sp.W_enc_neg_np).to(
                    device=device, dtype=torch.float32
                )
                item["W_dec_neg_T"] = torch.from_numpy(sp.W_dec_neg_T_np).to(
                    device=device, dtype=torch.float32
                )
                item["b_enc_neg"] = torch.from_numpy(sp.b_enc_neg_np).to(
                    device=device, dtype=torch.float32
                )
                item["theta_neg"] = torch.from_numpy(sp.theta_neg_np).to(
                    device=device, dtype=torch.float32
                )
                item["band_width_neg"] = torch.from_numpy(sp.band_width_neg_np).to(
                    device=device, dtype=torch.float32
                )
            compiled.append(item)

        state.v21_device_cache[cache_key] = compiled
        return compiled

    def attach_cartridge(
        self,
        model: Any,
        config: CartridgeRuntimeConfig,
        tokenizer: Optional[Any] = None,
        prompt_text: Optional[str] = None,
        style_coeff: Optional[float] = None,
        concept_coeff: Optional[float] = None,
        logic_coeff: Optional[float] = None,
        special_token_ids: Optional[Iterable[int]] = None,
    ) -> None:
        import torch
        import torch.nn.functional as F

        self.remove_hooks(model)

        # Validate clamp_mode and 4-bit prohibition for v2.1 cartridges
        validate_clamp_mode(config.clamp_mode, allow_legacy_v2_0=True)
        is_v2_1 = (
            bool(config.layer_slices)
            or (config.clamp_mode in LEGAL_V2_1_CLAMP_MODES)
        )
        if is_v2_1:
            validate_v2_1_precision(self.precision)
            validate_v2_1_precision(self._loaded_precision)
            validate_v2_1_precision(self._loaded_model_path)
            err_4bit = _inspect_torch_model_4bit(model)
            if err_4bit is not None:
                raise ValueError(
                    f"4-bit quantized model is strictly forbidden for Cartridge v2.1: {err_4bit}"
                )

        layers = get_transformer_layers(model)
        embed = get_embed_tokens(model)

        s_coeff = config.style_coeff if style_coeff is None else float(style_coeff)
        c_coeff = config.concept_coeff if concept_coeff is None else float(concept_coeff)
        l_coeff = config.logic_coeff if logic_coeff is None else float(logic_coeff)

        # Build effective v2.1 per-layer slices (including single-slice v2.1 fallback)
        effective_layer_slices: Dict[int, List[LayerSaeSlice]] = dict(config.layer_slices)
        if not effective_layer_slices and config.clamp_mode in LEGAL_V2_1_CLAMP_MODES:
            if config.style_type == "sae_soft_clamp" and config.W_enc_slice is not None:
                base_tensors: Dict[str, np.ndarray] = {
                    "W_enc_slice": config.W_enc_slice,
                    "W_dec_slice": config.W_dec_slice,
                    "b_enc_slice": config.b_enc_slice,
                    "theta_slice": config.theta_slice,
                    "target_levels": config.target_levels,
                    "feature_indices": (
                        config.feature_indices
                        if config.feature_indices is not None
                        else np.arange(config.W_enc_slice.shape[0], dtype=np.int32)
                    ),
                }
                for l_idx in config.style_layers:
                    effective_layer_slices[l_idx] = [
                        LayerSaeSlice.from_slice_tensors(
                            tensors=base_tensors,
                            layer=l_idx,
                            role="style",
                            clamp_mode=config.clamp_mode,
                            alpha_pos=config.alpha_pos_by_layer.get(l_idx, 1.0),
                            alpha_neg=config.alpha_neg_by_layer.get(l_idx, 1.0),
                            max_delta_ratio=config.max_delta_ratio_by_layer.get(
                                l_idx, config.max_delta_ratio
                            ),
                            skip_prefix_positions=config.skip_prefix_positions,
                        )
                    ]

        merged_special: Set[int] = set(config.special_token_ids)
        merged_special.update(get_special_token_ids(tokenizer, extra_special_ids=special_token_ids))

        active_concept_np = None
        if config.concept_mode == "global_vector" and config.global_concept_vector is not None:
            active_concept_np = np.ascontiguousarray(config.global_concept_vector, dtype=np.float32)
        elif config.concept_mode == "lexical_match_only" and config.keyword_patches:
            if prompt_text is not None:
                active_concept_np = match_lexical_concept_vector(prompt_text, config.keyword_patches)

        slice_np: Dict[str, np.ndarray] = {}
        if not is_v2_1 and config.style_type == "sae_soft_clamp" and config.W_enc_slice is not None:
            slice_np = {
                "W_enc_slice": np.ascontiguousarray(config.W_enc_slice, dtype=np.float32),
                "W_dec_slice": np.ascontiguousarray(config.W_dec_slice, dtype=np.float32),
                "b_enc_slice": np.ascontiguousarray(config.b_enc_slice, dtype=np.float32),
                "theta_slice": np.ascontiguousarray(config.theta_slice, dtype=np.float32),
                "target_levels": np.ascontiguousarray(config.target_levels, dtype=np.float32),
            }

        logic_np = None
        if config.logic_prompt is not None and l_coeff > 0.0:
            logic_np = np.ascontiguousarray(config.logic_prompt * float(l_coeff), dtype=np.float32)

        # Build v2.1 slice specs per layer
        warmth_s = float(config.warmth_state_s)
        v21_specs_by_layer: Dict[int, List[_TorchSliceSpec]] = {}
        v21_max_ratio_by_layer: Dict[int, float] = {}
        for l_idx, slices_l in effective_layer_slices.items():
            spec_list: List[_TorchSliceSpec] = []
            layer_has_sens = any(s_item.sensitivity_G_pos is not None for s_item in slices_l)
            for sl in slices_l:
                valid_sl_mode = validate_clamp_mode(sl.clamp_mode, allow_legacy_v2_0=False)
                if sl.role in ("style", "thought"):
                    if s_coeff <= 0.0:
                        continue
                    eff_alpha_pos = float(s_coeff) * float(
                        config.alpha_pos_by_layer.get(l_idx, sl.alpha_pos)
                    )
                    eff_alpha_neg = float(config.alpha_neg_by_layer.get(l_idx, sl.alpha_neg))
                elif sl.role == "concept":
                    if c_coeff <= 0.0:
                        continue
                    eff_alpha_pos = float(c_coeff) * float(
                        config.alpha_pos_by_layer.get(l_idx, sl.alpha_pos)
                    )
                    eff_alpha_neg = float(config.alpha_neg_by_layer.get(l_idx, sl.alpha_neg))
                elif sl.role == "logic":
                    if l_coeff <= 0.0:
                        continue
                    eff_alpha_pos = float(l_coeff) * float(
                        config.alpha_pos_by_layer.get(l_idx, sl.alpha_pos)
                    )
                    eff_alpha_neg = float(l_coeff) * float(
                        config.alpha_neg_by_layer.get(l_idx, sl.alpha_neg)
                    )
                else:
                    eff_alpha_pos = float(config.alpha_pos_by_layer.get(l_idx, sl.alpha_pos))
                    eff_alpha_neg = float(config.alpha_neg_by_layer.get(l_idx, sl.alpha_neg))

                has_pos = sl.W_enc_pos.shape[0] > 0 and eff_alpha_pos > 0.0
                has_neg = sl.W_enc_neg.shape[0] > 0 and eff_alpha_neg > 0.0
                if not has_pos and not has_neg:
                    continue

                is_sensitized = bool(sl.sensitivity_G_pos is not None and warmth_s > 0.0)
                if is_sensitized:
                    theta_eff_np = np.ascontiguousarray(
                        sl.theta_pos - warmth_s * sl.sensitivity_G_pos,
                        dtype=np.float32,
                    )
                else:
                    theta_eff_np = np.ascontiguousarray(sl.theta_pos, dtype=np.float32)

                eff_target_levels_pos = sl.target_levels_pos
                if l_idx in config.dynamic_c_t_override_by_layer:
                    cand_c_t = np.asarray(
                        config.dynamic_c_t_override_by_layer[l_idx], dtype=np.float32
                    )
                    if cand_c_t.shape == sl.target_levels_pos.shape:
                        if (not layer_has_sens) or (sl.sensitivity_G_pos is not None):
                            eff_target_levels_pos = np.ascontiguousarray(cand_c_t, dtype=np.float32)

                sl_max_ratio: Optional[float] = (
                    None
                    if (l_idx in config.max_delta_ratio_by_layer or sl.max_delta_ratio is None)
                    else float(sl.max_delta_ratio)
                )
                sp = _TorchSliceSpec(
                    role=sl.role,
                    clamp_mode=valid_sl_mode,
                    eff_alpha_pos=eff_alpha_pos,
                    eff_alpha_neg=eff_alpha_neg,
                    sl_max_delta_ratio=sl_max_ratio,
                    is_sensitized=is_sensitized,
                )
                if has_pos:
                    sp.W_enc_pos_np = np.ascontiguousarray(sl.W_enc_pos, dtype=np.float32)
                    sp.W_dec_pos_T_np = np.ascontiguousarray(sl.W_dec_pos.T, dtype=np.float32)
                    sp.b_enc_pos_np = np.ascontiguousarray(sl.b_enc_pos, dtype=np.float32)
                    sp.theta_eff_pos_np = theta_eff_np
                    sp.band_width_pos_np = np.ascontiguousarray(sl.band_width_pos, dtype=np.float32)
                    sp.target_levels_pos_np = np.ascontiguousarray(
                        eff_target_levels_pos, dtype=np.float32
                    )
                if has_neg:
                    sp.W_enc_neg_np = np.ascontiguousarray(sl.W_enc_neg, dtype=np.float32)
                    sp.W_dec_neg_T_np = np.ascontiguousarray(sl.W_dec_neg.T, dtype=np.float32)
                    sp.b_enc_neg_np = np.ascontiguousarray(sl.b_enc_neg, dtype=np.float32)
                    sp.theta_neg_np = np.ascontiguousarray(sl.theta_neg, dtype=np.float32)
                    sp.band_width_neg_np = np.ascontiguousarray(sl.band_width_neg, dtype=np.float32)
                spec_list.append(sp)

            if spec_list:
                v21_specs_by_layer[l_idx] = spec_list
                if l_idx in config.max_delta_ratio_by_layer:
                    v21_max_ratio_by_layer[l_idx] = float(config.max_delta_ratio_by_layer[l_idx])
                elif len(spec_list) == 1 and spec_list[0].sl_max_delta_ratio is not None:
                    v21_max_ratio_by_layer[l_idx] = float(spec_list[0].sl_max_delta_ratio)
                elif any(s.max_delta_ratio is not None for s in slices_l):
                    v21_max_ratio_by_layer[l_idx] = min(
                        0.30,
                        max(
                            float(config.max_delta_ratio),
                            sum(
                                float(s.max_delta_ratio)
                                for s in slices_l
                                if s.max_delta_ratio is not None
                            ),
                        ),
                    )
                else:
                    v21_max_ratio_by_layer[l_idx] = float(config.max_delta_ratio)

        state = _TorchHookState(
            style_type=config.style_type,
            style_coeff=s_coeff,
            style_vec_np=(
                np.ascontiguousarray(config.style_vector, dtype=np.float32)
                if config.style_vector is not None
                else None
            ),
            slice_np=slice_np,
            beta=float(config.beta),
            max_delta_ratio=float(config.max_delta_ratio),
            clamp_prefill_mode=config.clamp_prefill_mode,
            is_v2_1=is_v2_1,
            skip_prefix_positions=int(config.skip_prefix_positions),
            v21_specs_by_layer=v21_specs_by_layer,
            v21_max_ratio_by_layer=v21_max_ratio_by_layer,
            concept_mode=config.concept_mode,
            concept_coeff=c_coeff,
            active_concept_np=active_concept_np,
            keyword_patches=config.keyword_patches,
            prompt_text_provided=(prompt_text is not None),
            tokenizer=tokenizer,
            logic_prompt_scaled_np=logic_np,
            is_first_pass=True,
            special_ids_sorted=sorted(merged_special),
        )

        # 1. Register embedding forward hook (Logic prefix replacement + special-token / sink clamp mask)
        def embed_hook(module: Any, args: Tuple[Any, ...], output: Any) -> Any:
            if not args or not isinstance(args[0], torch.Tensor):
                return output
            x = args[0]
            emb = output
            dev_tensors = self._get_device_tensors(state, emb.device)

            is_1d = x.ndim == 1
            x_2d = x.unsqueeze(0) if is_1d else x
            bsz, seq_len = x_2d.shape
            num_soft_replaced = 0

            if "logic_prompt" in dev_tensors and state.is_first_pass:
                lp = dev_tensors["logic_prompt"].to(dtype=emb.dtype)
                num_soft = lp.shape[0]
                if seq_len >= num_soft:
                    if is_1d:
                        emb = torch.cat([lp, emb[num_soft:, :]], dim=0)
                    else:
                        soft_emb = lp.unsqueeze(0).expand(bsz, num_soft, lp.shape[1])
                        emb = torch.cat([soft_emb, emb[:, num_soft:, :]], dim=1)
                    state.is_first_pass = False
                    num_soft_replaced = num_soft

            # Automatic lexical match fallback if prompt_text was not explicitly passed
            if (
                state.concept_mode == "lexical_match_only"
                and not state.prompt_text_provided
                and not state.prompt_text_checked
                and state.tokenizer is not None
                and state.keyword_patches
            ):
                state.prompt_text_checked = True
                try:
                    raw_ids = x_2d[0, num_soft_replaced:].detach().cpu().tolist()
                    decoded = state.tokenizer.decode(raw_ids, skip_special_tokens=True)
                    matched_np = match_lexical_concept_vector(decoded, state.keyword_patches)
                    if matched_np is not None:
                        state.active_concept_np = matched_np
                        state.device_cache.clear()
                        dev_tensors = self._get_device_tensors(state, emb.device)
                except Exception:
                    pass

            # Build special control token & prefill mode mask: (B, L, 1) or (L, 1)
            if state.clamp_prefill_mode == "all":
                mask = torch.ones((bsz, seq_len, 1), device=emb.device, dtype=torch.float32)
            elif "special_ids" in dev_tensors:
                spec_ids = dev_tensors["special_ids"].to(device=x_2d.device)
                is_spec = (x_2d.unsqueeze(-1) == spec_ids).any(dim=-1)
                mask = (~is_spec).to(device=emb.device, dtype=torch.float32).unsqueeze(-1)
            else:
                mask = torch.ones((bsz, seq_len, 1), device=emb.device, dtype=torch.float32)

            if num_soft_replaced > 0:
                mask = mask.clone()
                mask[:, :num_soft_replaced, :] = 0.0

            # v2.1 Attention Sink protection: mask positions < skip_prefix_positions when seq_len > 2
            if state.is_v2_1 and state.skip_prefix_positions > 0 and seq_len > 2:
                n_skip = min(state.skip_prefix_positions, seq_len)
                mask = mask.clone()
                mask[:, :n_skip, :] = 0.0

            if state.clamp_prefill_mode == "decode_or_last" and seq_len > 1:
                mask = mask.clone()
                mask[:, :-1, :] = 0.0

            state.current_clamp_mask = mask[0] if is_1d else mask
            return emb

        self._hook_handles.append(embed.register_forward_hook(embed_hook))

        # 2. Register unified layer forward hooks on target layers
        style_set = set(config.style_layers)
        concept_set = set(config.concept_layers)
        slice_set = set(v21_specs_by_layer.keys())
        target_indices = sorted(
            idx for idx in (style_set | concept_set | slice_set) if 0 <= idx < len(layers)
        )

        for idx in target_indices:
            is_style = idx in style_set
            is_concept = idx in concept_set
            has_v21 = idx in slice_set

            def _make_layer_hook(layer_idx: int, do_style: bool, do_concept: bool, do_v21: bool) -> Any:
                def layer_hook(module: Any, args: Tuple[Any, ...], output: Any) -> Any:
                    is_tuple = isinstance(output, tuple)
                    h = output[0] if is_tuple else output
                    orig_dtype = h.dtype
                    dev_tensors = self._get_device_tensors(state, h.device)

                    mask = state.current_clamp_mask
                    if mask is None or mask.shape[-2] != h.shape[-2]:
                        mask_eff: Any = 1.0
                    else:
                        mask_eff = mask.to(device=h.device, dtype=torch.float32)

                    if do_v21:
                        v21_slices = self._get_v21_layer_device_slices(state, layer_idx, h.device)
                        if v21_slices:
                            x_f32 = h.to(torch.float32)
                            delta_x_raw: Optional[Any] = None
                            norm_x: Optional[Any] = None

                            for sl in v21_slices:
                                d_slice: Optional[Any] = None
                                if "W_enc_pos" in sl and sl["eff_alpha_pos"] > 0.0:
                                    pre_pos = F.linear(x_f32, sl["W_enc_pos"], sl["b_enc_pos"])
                                    theta_eff = sl["theta_eff_pos"]
                                    if sl["is_sensitized"]:
                                        active_pos = pre_pos > theta_eff
                                    else:
                                        active_pos = (pre_pos > theta_eff) & (pre_pos > 0.0)
                                    boost = sl["eff_alpha_pos"] * sl["target_levels_pos"]

                                    if sl["clamp_mode"] == "group_a_active_only":
                                        delta_f_pos = torch.where(
                                            active_pos, boost, torch.zeros_like(pre_pos)
                                        )
                                    else:
                                        bw = torch.clamp(sl["band_width_pos"], min=1e-6)
                                        in_band = (
                                            (~active_pos)
                                            & (pre_pos >= (theta_eff - bw))
                                            & (pre_pos <= theta_eff)
                                        )
                                        band_pos = torch.clamp(
                                            (pre_pos - (theta_eff - bw)) / bw, 0.0, 1.0
                                        )
                                        soft_floor = boost * (0.25 + 0.75 * band_pos)
                                        delta_f_pos = torch.where(
                                            active_pos,
                                            boost,
                                            torch.where(
                                                in_band, soft_floor, torch.zeros_like(pre_pos)
                                            ),
                                        )

                                    d_pos = (delta_f_pos * mask_eff) @ sl["W_dec_pos_T"]
                                    d_slice = d_pos

                                if "W_enc_neg" in sl and sl["eff_alpha_neg"] > 0.0:
                                    pre_neg = F.linear(x_f32, sl["W_enc_neg"], sl["b_enc_neg"])
                                    theta_neg = sl["theta_neg"]
                                    f_neg = F.relu(pre_neg) * (pre_neg > theta_neg).to(torch.float32)
                                    active_neg = f_neg > 0.0
                                    eff_a_neg = sl["eff_alpha_neg"]

                                    if eff_a_neg <= 1.0:
                                        delta_f_neg = torch.where(
                                            active_neg,
                                            -eff_a_neg * f_neg,
                                            torch.zeros_like(pre_neg),
                                        )
                                    else:
                                        bw_neg = torch.clamp(sl["band_width_neg"], min=1e-6)
                                        in_band_neg = (
                                            (~active_neg)
                                            & (pre_neg >= (theta_neg - bw_neg))
                                            & (pre_neg <= theta_neg)
                                        )
                                        band_coef = min(eff_a_neg - 1.0, 1.0)
                                        band_atten = -band_coef * F.relu(pre_neg)
                                        delta_f_neg = torch.where(
                                            active_neg,
                                            -1.0 * f_neg,
                                            torch.where(
                                                in_band_neg,
                                                band_atten,
                                                torch.zeros_like(pre_neg),
                                            ),
                                        )

                                    d_neg = (delta_f_neg * mask_eff) @ sl["W_dec_neg_T"]
                                    d_slice = d_neg if d_slice is None else (d_slice + d_neg)

                                if d_slice is not None:
                                    sl_cap = sl["sl_max_delta_ratio"]
                                    if sl_cap is not None:
                                        if norm_x is None:
                                            norm_x = torch.linalg.vector_norm(
                                                x_f32, ord=2, dim=-1, keepdim=True
                                            )
                                        norm_ds = torch.linalg.vector_norm(
                                            d_slice, ord=2, dim=-1, keepdim=True
                                        )
                                        s_scale = torch.where(
                                            norm_ds > sl_cap * norm_x,
                                            (sl_cap * norm_x) / torch.clamp(norm_ds, min=1e-12),
                                            torch.ones_like(norm_ds),
                                        )
                                        d_slice = d_slice * s_scale
                                    delta_x_raw = (
                                        d_slice if delta_x_raw is None else (delta_x_raw + d_slice)
                                    )

                            if delta_x_raw is not None:
                                layer_max_ratio = state.v21_max_ratio_by_layer.get(
                                    layer_idx, state.max_delta_ratio
                                )
                                if norm_x is None:
                                    norm_x = torch.linalg.vector_norm(
                                        x_f32, ord=2, dim=-1, keepdim=True
                                    )
                                norm_dx = torch.linalg.vector_norm(
                                    delta_x_raw, ord=2, dim=-1, keepdim=True
                                )
                                scale = torch.where(
                                    norm_dx > layer_max_ratio * norm_x,
                                    (layer_max_ratio * norm_x) / torch.clamp(norm_dx, min=1e-12),
                                    torch.ones_like(norm_dx),
                                )
                                h = h + (delta_x_raw * scale).to(orig_dtype)
                    elif not state.is_v2_1 and do_style and state.style_coeff > 0.0:
                        if state.style_type == "repe_vector" and "style_vec" in dev_tensors:
                            h = h + (state.style_coeff * dev_tensors["style_vec"]).to(orig_dtype)
                        elif state.style_type == "sae_soft_clamp" and "W_enc_slice" in dev_tensors:
                            x_f32 = h.to(torch.float32)
                            z = F.linear(
                                x_f32, dev_tensors["W_enc_slice"], dev_tensors["b_enc_slice"]
                            )
                            f = F.relu(z) * (z > dev_tensors["theta_slice"]).to(torch.float32)
                            soft_gap = F.softplus(
                                dev_tensors["target_levels"] - f, beta=state.beta
                            )
                            delta_f = (state.style_coeff * soft_gap) * mask_eff
                            delta_x = delta_f @ dev_tensors["W_dec_slice_T"]

                            norm_x = torch.linalg.vector_norm(x_f32, ord=2, dim=-1, keepdim=True)
                            norm_dx = torch.linalg.vector_norm(delta_x, ord=2, dim=-1, keepdim=True)
                            scale = torch.clamp(
                                (state.max_delta_ratio * norm_x) / (norm_dx + 1e-6), max=1.0
                            )
                            h = h + (delta_x * scale).to(orig_dtype)

                    if do_concept and state.concept_coeff > 0.0 and "concept_vec" in dev_tensors:
                        if state.concept_mode == "lexical_match_only":
                            delta_c = (state.concept_coeff * dev_tensors["concept_vec"]) * mask_eff
                            h = h + delta_c.to(orig_dtype)
                        else:
                            h = h + (state.concept_coeff * dev_tensors["concept_vec"]).to(
                                orig_dtype
                            )

                    if is_tuple:
                        return (h,) + output[1:]
                    return h

                return layer_hook

            handle = layers[idx].register_forward_hook(
                _make_layer_hook(idx, is_style, is_concept, has_v21)
            )
            self._hook_handles.append(handle)

    def remove_hooks(self, model: Optional[Any] = None) -> None:
        for handle in self._hook_handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._hook_handles.clear()

    @staticmethod
    def _infer_model_device(model: Any) -> Any:
        import torch

        if hasattr(model, "device"):
            return model.device
        try:
            return next(model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def extract_layer_activations(
        self,
        model: Any,
        tokenizer: Any,
        texts: Sequence[str],
        target_layer: int,
        exclude_special_tokens: bool = True,
        pooling: str = "none",
    ) -> Union[List[LayerActivationItem], np.ndarray]:
        import torch

        layers = get_transformer_layers(model)
        num_layers = len(layers)
        layer_idx = target_layer if target_layer >= 0 else num_layers + target_layer
        if not (0 <= layer_idx < num_layers):
            raise IndexError(f"target_layer {target_layer} out of bounds for {num_layers} layers.")

        special_ids = get_special_token_ids(tokenizer) if exclude_special_tokens else set()
        dev = self._infer_model_device(model)
        captured: List[torch.Tensor] = []

        def capture_hook(module: Any, args: Tuple[Any, ...], output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output
            captured.append(h.detach().to(device="cpu", dtype=torch.float32))

        handle = layers[layer_idx].register_forward_hook(capture_hook)
        items: List[LayerActivationItem] = []
        try:
            with torch.no_grad():
                for text in texts:
                    tokens = list(tokenizer.encode(text))
                    if not tokens:
                        continue
                    captured.clear()
                    input_ids = torch.tensor([tokens], dtype=torch.long, device=dev)
                    _ = model(input_ids)
                    if not captured:
                        raise RuntimeError(f"Layer {layer_idx} was not executed during forward pass.")
                    h_np = captured[0][0].numpy()

                    if exclude_special_tokens:
                        valid_pos = [i for i, tid in enumerate(tokens) if tid not in special_ids]
                        if not valid_pos:
                            valid_pos = [len(tokens) - 1]
                    else:
                        valid_pos = list(range(len(tokens)))

                    seq_states = np.ascontiguousarray(h_np[valid_pos], dtype=np.float32)
                    valid_tids = [int(tokens[i]) for i in valid_pos]
                    items.append(LayerActivationItem(hidden_states=seq_states, token_ids=valid_tids))
        finally:
            handle.remove()

        pool_mode = (pooling or "none").strip().lower()
        if pool_mode == "last":
            return np.stack([it.hidden_states[-1] for it in items], axis=0).astype(np.float32)
        if pool_mode == "mean":
            return np.stack([it.hidden_states.mean(axis=0) for it in items], axis=0).astype(
                np.float32
            )
        return items

    def generate(
        self,
        model: Any,
        tokenizer: Any,
        prompt: str,
        cartridge: Optional[CartridgeRuntimeConfig] = None,
        max_tokens: int = 200,
        temperature: float = 0.7,
        add_special_tokens: bool = True,
        style_coeff: Optional[float] = None,
        concept_coeff: Optional[float] = None,
        logic_coeff: Optional[float] = None,
    ) -> str:
        import torch

        dev = self._infer_model_device(model)
        try:
            raw_ids = list(tokenizer.encode(prompt, add_special_tokens=add_special_tokens))
            if cartridge is not None:
                self.attach_cartridge(
                    model=model,
                    config=cartridge,
                    tokenizer=tokenizer,
                    prompt_text=prompt,
                    style_coeff=style_coeff,
                    concept_coeff=concept_coeff,
                    logic_coeff=logic_coeff,
                )
                l_eff = cartridge.logic_coeff if logic_coeff is None else float(logic_coeff)
                full_ids = self.prepare_token_ids_with_logic(
                    raw_ids, cartridge, tokenizer=tokenizer, logic_coeff=l_eff
                )
            else:
                full_ids = raw_ids

            input_ids = torch.tensor([full_ids], dtype=torch.long, device=dev)
            attention_mask = torch.ones_like(input_ids)
            pad_id = getattr(tokenizer, "pad_token_id", None)
            if pad_id is None:
                pad_id = getattr(tokenizer, "eos_token_id", 0)

            gen_kwargs: Dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": max_tokens,
                "pad_token_id": pad_id,
            }
            if temperature and temperature > 0.0:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
            else:
                gen_kwargs["do_sample"] = False

            with torch.no_grad():
                outputs = model.generate(**gen_kwargs)

            new_tokens = outputs[0][input_ids.shape[1] :]
            return tokenizer.decode(new_tokens, skip_special_tokens=True)
        finally:
            self.remove_hooks(model)
