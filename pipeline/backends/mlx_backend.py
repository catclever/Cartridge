"""
Apple Silicon MLX Backend for LSA-Cartridge v2 & v2.1 (`pipeline/backends/mlx_backend.py`).

[IMPORTANT - MLX Class-Level Monkey Patching Mandate]
1. Problem addressed: Replacing `__call__` on an `mx.nn.Module` instance (`layer.__call__ = ...`)
   silently fails or raises `IndexError` during `mlx_lm.generate()` / `@mx.compile` tree traversal.
2. Method / logic used: Always patch `__call__` on the layer/embedding CLASS (`LayerType.__call__`,
   `EmbedType.__call__`), storing `_original_call` once on the class, filtering via instance-level
   attributes (`_is_style_layer`, `_is_concept_layer`, `_cartridge_state`, `_v21_slices`), and
   restoring the exact original `__call__` method in `remove_hooks()`.
3. Caveats: Supports heterogeneous layer classes (e.g., `Qwen3.5` hybrid GatedDeltaNet + Attention
   layers), multimodal wrappers (`model.language_model.model.layers`), 8-bit affine g64 in-memory
   quantization, v2.1 zero-softplus bidirectional multi-layer threshold-band clamping, and
   False Free Will v2 negative-`q85_neutral` dynamic threshold sensitization (`theta_t`).
   Always invoke `remove_hooks()` inside a `finally` block.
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

logger = logging.getLogger("cartridge.backends.mlx")


@dataclass
class _MLXPreparedSlice:
    role: str
    clamp_mode: str
    eff_alpha_pos: float
    eff_alpha_neg: float
    sl_max_delta_ratio: Optional[float] = None
    is_sensitized: bool = False
    W_enc_pos_T: Optional[Any] = None
    W_dec_pos_T: Optional[Any] = None
    b_enc_pos: Optional[Any] = None
    theta_eff_pos: Optional[Any] = None
    band_width_pos: Optional[Any] = None
    target_levels_pos: Optional[Any] = None
    W_enc_neg_T: Optional[Any] = None
    W_dec_neg_T: Optional[Any] = None
    b_enc_neg: Optional[Any] = None
    theta_neg: Optional[Any] = None
    band_width_neg: Optional[Any] = None


@dataclass
class _MLXHookState:
    style_type: str
    style_coeff: float
    style_vec: Optional[Any] = None

    # v2.0 legacy SAE Soft Clamping arrays (float32 mx.array)
    W_enc_slice_T: Optional[Any] = None  # [d_model, M]
    W_dec_slice_T: Optional[Any] = None  # [M, d_model]
    b_enc_slice: Optional[Any] = None    # [M]
    theta_slice: Optional[Any] = None    # [M]
    target_levels: Optional[Any] = None  # [M]
    beta: float = 4.0
    max_delta_ratio: float = 0.25
    clamp_prefill_mode: str = "non_special"

    # v2.1 flags
    is_v2_1: bool = False
    skip_prefix_positions: int = 2

    # Concept steering
    concept_mode: str = "lexical_match_only"
    concept_coeff: float = 0.0
    active_concept_vec: Optional[Any] = None
    keyword_patches: Optional[Dict[str, np.ndarray]] = None
    prompt_text_provided: bool = False
    prompt_text_checked: bool = False
    tokenizer: Optional[Any] = None

    # Logic soft prompt
    logic_prompt_scaled: Optional[Any] = None  # [num_soft, d_model]
    is_first_pass: bool = True

    # Special control token masking
    special_ids_mx: Optional[Any] = None       # [K] int32
    current_clamp_mask: Optional[Any] = None   # [B, L, 1] or [L, 1] float32


def _inspect_mlx_model_4bit(model: Any) -> Optional[str]:
    """Return descriptive reason if `model` appears to be 4-bit quantized, else None."""
    for attr in ("model_path", "name_or_path"):
        val = getattr(model, attr, None)
        if val:
            try:
                validate_v2_1_precision(str(val))
            except ValueError as err:
                return str(err)

    for cfg_attr in ("config", "args"):
        cfg_obj = getattr(model, cfg_attr, None)
        if cfg_obj is None:
            continue
        if isinstance(cfg_obj, dict):
            q_info = cfg_obj.get("quantization") or cfg_obj.get("quantization_config")
            if isinstance(q_info, dict) and q_info.get("bits") == 4:
                return "Model config specifies 4-bit quantization."
        else:
            q_info = getattr(cfg_obj, "quantization", None) or getattr(
                cfg_obj, "quantization_config", None
            )
            if isinstance(q_info, dict) and q_info.get("bits") == 4:
                return "Model args/config specifies 4-bit quantization."
            if getattr(cfg_obj, "bits", None) == 4:
                return "Model args/config specifies bits=4."

    if hasattr(model, "modules") and callable(model.modules):
        try:
            for mod in model.modules():
                if getattr(mod, "bits", None) == 4:
                    return f"4-bit quantized module detected ({type(mod).__name__}, bits=4)."
        except Exception:
            pass
    return None


class MLXBackend(CartridgeBackend):
    """Apple Metal MLX runtime backend implementing v1 RepE, v2.0 Soft Clamping, and v2.1 Sensitized Threshold-Band Clamping."""

    name: str = "mlx"

    def __init__(self, precision: str = "auto", **kwargs: Any):
        super().__init__(precision=precision, **kwargs)
        self._patched_classes: List[type] = []
        self._hooked_model: Optional[Any] = None
        self._loaded_precision: str = precision
        self._loaded_model_path: str = ""

    def load_model_and_tokenizer(
        self,
        model_path: str,
        auto_download: bool = False,
        precision: Optional[str] = None,
        v2_1: bool = False,
        trust_remote_code: bool = True,
        **kwargs: Any,
    ) -> Tuple[Any, Any]:
        import mlx.core as mx
        from mlx_lm import load as mlx_load
        from transformers import AutoTokenizer

        eff_precision = (precision or self.precision or "auto").strip().lower()
        if v2_1:
            validate_v2_1_precision(eff_precision)
            validate_v2_1_precision(model_path)

        resolved_path = resolve_model_path(model_path, auto_download=auto_download)
        if v2_1:
            validate_v2_1_precision(resolved_path)

        model_cfg: Dict[str, Any] = {}
        cfg_file = os.path.join(resolved_path, "config.json")
        if os.path.isfile(cfg_file):
            try:
                with open(cfg_file, "r", encoding="utf-8") as f:
                    loaded_cfg = json.load(f)
                if isinstance(loaded_cfg, dict):
                    model_cfg = loaded_cfg
            except Exception:
                model_cfg = {}

        if v2_1:
            q_info = model_cfg.get("quantization") or model_cfg.get("quantization_config")
            if isinstance(q_info, dict) and q_info.get("bits") == 4:
                raise ValueError(
                    f"4-bit checkpoint '{resolved_path}' is strictly forbidden for Cartridge v2.1!"
                )

        model, tokenizer_wrapper = mlx_load(resolved_path)

        if eff_precision in ("8bit", "8-bit"):
            q_info = model_cfg.get("quantization") or model_cfg.get("quantization_config")
            if q_info is None:
                from mlx_lm.utils import quantize_model

                logger.info("Applying in-memory MLX affine 8-bit quantization (group_size=64, bits=8)...")
                model, model_cfg = quantize_model(
                    model,
                    model_cfg,
                    group_size=64,
                    bits=8,
                    mode="affine",
                )
                mx.eval(model.parameters())

        self._loaded_precision = eff_precision
        self._loaded_model_path = resolved_path

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                resolved_path,
                trust_remote_code=trust_remote_code,
                local_files_only=not auto_download,
            )
        except Exception:
            tokenizer = getattr(tokenizer_wrapper, "_tokenizer", tokenizer_wrapper)
        return model, tokenizer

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
        import mlx.core as mx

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
            err_4bit = _inspect_mlx_model_4bit(model)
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
        special_ids_mx = (
            mx.array(sorted(merged_special), dtype=mx.int32) if merged_special else None
        )

        # Resolve active concept vector
        active_concept_mx = None
        if config.concept_mode == "global_vector" and config.global_concept_vector is not None:
            active_concept_mx = mx.array(config.global_concept_vector, dtype=mx.float32)
        elif config.concept_mode == "lexical_match_only" and config.keyword_patches:
            if prompt_text is not None:
                matched_np = match_lexical_concept_vector(prompt_text, config.keyword_patches)
                if matched_np is not None:
                    active_concept_mx = mx.array(matched_np, dtype=mx.float32)

        state = _MLXHookState(
            style_type=config.style_type,
            style_coeff=s_coeff,
            beta=float(config.beta),
            max_delta_ratio=float(config.max_delta_ratio),
            clamp_prefill_mode=config.clamp_prefill_mode,
            is_v2_1=is_v2_1,
            skip_prefix_positions=int(config.skip_prefix_positions),
            concept_mode=config.concept_mode,
            concept_coeff=c_coeff,
            active_concept_vec=active_concept_mx,
            keyword_patches=config.keyword_patches,
            prompt_text_provided=(prompt_text is not None),
            tokenizer=tokenizer,
            is_first_pass=True,
            special_ids_mx=special_ids_mx,
        )

        if not is_v2_1:
            if config.style_type == "repe_vector" and config.style_vector is not None:
                state.style_vec = mx.array(config.style_vector, dtype=mx.float32)
            elif config.style_type == "sae_soft_clamp" and config.W_enc_slice is not None:
                state.W_enc_slice_T = mx.array(
                    np.ascontiguousarray(config.W_enc_slice.T), dtype=mx.float32
                )
                state.W_dec_slice_T = mx.array(
                    np.ascontiguousarray(config.W_dec_slice.T), dtype=mx.float32
                )
                state.b_enc_slice = mx.array(config.b_enc_slice, dtype=mx.float32)
                state.theta_slice = mx.array(config.theta_slice, dtype=mx.float32)
                state.target_levels = mx.array(config.target_levels, dtype=mx.float32)
        else:
            if config.style_type == "repe_vector" and config.style_vector is not None:
                state.style_vec = mx.array(config.style_vector, dtype=mx.float32)

        if config.logic_prompt is not None and l_coeff > 0.0:
            state.logic_prompt_scaled = (
                mx.array(config.logic_prompt, dtype=mx.float32) * float(l_coeff)
            )

        # Precompile per-layer v2.1 slices into MLX float32 arrays
        warmth_s = float(config.warmth_state_s)
        prepared_by_layer: Dict[int, List[_MLXPreparedSlice]] = {}
        max_ratio_by_layer: Dict[int, float] = {}
        for l_idx, slices_l in effective_layer_slices.items():
            prep_list: List[_MLXPreparedSlice] = []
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
                    theta_eff_np = (sl.theta_pos - warmth_s * sl.sensitivity_G_pos).astype(
                        np.float32
                    )
                else:
                    theta_eff_np = sl.theta_pos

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
                ps = _MLXPreparedSlice(
                    role=sl.role,
                    clamp_mode=valid_sl_mode,
                    eff_alpha_pos=eff_alpha_pos,
                    eff_alpha_neg=eff_alpha_neg,
                    sl_max_delta_ratio=sl_max_ratio,
                    is_sensitized=is_sensitized,
                )
                if has_pos:
                    ps.W_enc_pos_T = mx.array(
                        np.ascontiguousarray(sl.W_enc_pos.T), dtype=mx.float32
                    )
                    ps.W_dec_pos_T = mx.array(
                        np.ascontiguousarray(sl.W_dec_pos.T), dtype=mx.float32
                    )
                    ps.b_enc_pos = mx.array(sl.b_enc_pos, dtype=mx.float32)
                    ps.theta_eff_pos = mx.array(theta_eff_np, dtype=mx.float32)
                    ps.band_width_pos = mx.array(sl.band_width_pos, dtype=mx.float32)
                    ps.target_levels_pos = mx.array(eff_target_levels_pos, dtype=mx.float32)
                if has_neg:
                    ps.W_enc_neg_T = mx.array(
                        np.ascontiguousarray(sl.W_enc_neg.T), dtype=mx.float32
                    )
                    ps.W_dec_neg_T = mx.array(
                        np.ascontiguousarray(sl.W_dec_neg.T), dtype=mx.float32
                    )
                    ps.b_enc_neg = mx.array(sl.b_enc_neg, dtype=mx.float32)
                    ps.theta_neg = mx.array(sl.theta_neg, dtype=mx.float32)
                    ps.band_width_neg = mx.array(sl.band_width_neg, dtype=mx.float32)
                prep_list.append(ps)

            if prep_list:
                prepared_by_layer[l_idx] = prep_list
                if l_idx in config.max_delta_ratio_by_layer:
                    max_ratio_by_layer[l_idx] = float(config.max_delta_ratio_by_layer[l_idx])
                elif len(prep_list) == 1 and prep_list[0].sl_max_delta_ratio is not None:
                    max_ratio_by_layer[l_idx] = float(prep_list[0].sl_max_delta_ratio)
                elif any(s.max_delta_ratio is not None for s in slices_l):
                    max_ratio_by_layer[l_idx] = min(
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
                    max_ratio_by_layer[l_idx] = float(config.max_delta_ratio)

        # Configure instance attributes on embedding and target layers
        style_set = set(config.style_layers)
        concept_set = set(config.concept_layers)
        slice_set = set(prepared_by_layer.keys())

        embed._cartridge_state = state
        embed._logic_prompt = state.logic_prompt_scaled
        embed._is_first_pass = True

        unique_layer_classes: List[type] = []
        for idx, layer in enumerate(layers):
            is_s = idx in style_set
            is_c = idx in concept_set
            has_v21 = idx in slice_set
            layer._is_style_layer = is_s
            layer._is_concept_layer = is_c
            layer._v21_slices = prepared_by_layer.get(idx)
            layer._v21_max_delta_ratio = max_ratio_by_layer.get(idx, float(config.max_delta_ratio))
            layer._cartridge_state = state if (is_s or is_c or has_v21) else None
            l_cls = type(layer)
            if l_cls not in unique_layer_classes:
                unique_layer_classes.append(l_cls)

        # Class-level monkey patching on EmbedType
        EmbedType = type(embed)
        if not hasattr(EmbedType, "_original_call"):
            EmbedType._original_call = EmbedType.__call__
        orig_embed_call = EmbedType._original_call

        def hooked_embed(embed_self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
            emb = orig_embed_call(embed_self, x, *args, **kwargs)
            st: Optional[_MLXHookState] = getattr(embed_self, "_cartridge_state", None)
            if st is None:
                return emb

            is_1d = x.ndim == 1
            x_2d = x[None, :] if is_1d else x
            bsz, seq_len = x_2d.shape
            num_soft_replaced = 0

            # 1. Logic Soft Prompt prefix replacement on first pass
            lp = st.logic_prompt_scaled
            if lp is None:
                lp = getattr(embed_self, "_logic_prompt", None)
            if lp is not None and st.is_first_pass and getattr(embed_self, "_is_first_pass", True):
                num_soft = lp.shape[0]
                if seq_len >= num_soft:
                    dim = lp.shape[1]
                    lp_cast = lp.astype(emb.dtype)
                    if is_1d:
                        emb = mx.concatenate([lp_cast, emb[num_soft:, :]], axis=0)
                    else:
                        soft_emb = mx.broadcast_to(lp_cast, (bsz, num_soft, dim))
                        emb = mx.concatenate([soft_emb, emb[:, num_soft:, :]], axis=1)
                    st.is_first_pass = False
                    embed_self._is_first_pass = False
                    num_soft_replaced = num_soft

            # 2. Automatic lexical match fallback if prompt_text was not explicitly passed
            if (
                st.concept_mode == "lexical_match_only"
                and not st.prompt_text_provided
                and not st.prompt_text_checked
                and st.tokenizer is not None
                and st.keyword_patches
            ):
                st.prompt_text_checked = True
                try:
                    raw_ids = x_2d[0, num_soft_replaced:].tolist()
                    decoded = st.tokenizer.decode(raw_ids, skip_special_tokens=True)
                    matched_np = match_lexical_concept_vector(decoded, st.keyword_patches)
                    if matched_np is not None:
                        st.active_concept_vec = mx.array(matched_np, dtype=mx.float32)
                except Exception:
                    pass

            # 3. Build special control token & prefill mode mask: shape (B, L, 1) or (L, 1)
            if st.clamp_prefill_mode == "all":
                mask = mx.ones((bsz, seq_len, 1), dtype=mx.float32)
            elif st.special_ids_mx is not None:
                is_spec = mx.any(x_2d[..., None] == st.special_ids_mx, axis=-1)
                mask = (1.0 - is_spec.astype(mx.float32))[..., None]
            else:
                mask = mx.ones((bsz, seq_len, 1), dtype=mx.float32)

            if num_soft_replaced > 0:
                if num_soft_replaced >= seq_len:
                    mask = mx.zeros((bsz, seq_len, 1), dtype=mx.float32)
                else:
                    soft_zeros = mx.zeros((bsz, num_soft_replaced, 1), dtype=mx.float32)
                    mask = mx.concatenate([soft_zeros, mask[:, num_soft_replaced:, :]], axis=1)

            # v2.1 Attention Sink protection: mask positions < skip_prefix_positions when seq_len > 2
            if st.is_v2_1 and st.skip_prefix_positions > 0 and seq_len > 2:
                n_skip = min(st.skip_prefix_positions, seq_len)
                if n_skip >= seq_len:
                    mask = mx.zeros((bsz, seq_len, 1), dtype=mx.float32)
                else:
                    sink_zeros = mx.zeros((bsz, n_skip, 1), dtype=mx.float32)
                    mask = mx.concatenate([sink_zeros, mask[:, n_skip:, :]], axis=1)

            if st.clamp_prefill_mode == "decode_or_last" and seq_len > 1:
                prefix_zeros = mx.zeros((bsz, seq_len - 1, 1), dtype=mx.float32)
                mask = mx.concatenate([prefix_zeros, mask[:, -1:, :]], axis=1)

            st.current_clamp_mask = mask[0] if is_1d else mask
            return emb

        EmbedType.__call__ = hooked_embed
        self._patched_classes.append(EmbedType)

        # Class-level monkey patching on every unique LayerType
        for LayerType in unique_layer_classes:
            if not hasattr(LayerType, "_original_call"):
                LayerType._original_call = LayerType.__call__
            orig_layer_call = LayerType._original_call

            def _make_layer_hook(orig_fn: Any) -> Any:
                def hooked_layer(layer_self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
                    out = orig_fn(layer_self, x, *args, **kwargs)
                    st: Optional[_MLXHookState] = getattr(layer_self, "_cartridge_state", None)
                    if st is None:
                        return out

                    is_tuple = isinstance(out, tuple)
                    h = out[0] if is_tuple else out
                    orig_dtype = h.dtype

                    mask = st.current_clamp_mask
                    if mask is None or mask.shape[-2] != h.shape[-2]:
                        mask_eff: Any = 1.0
                    else:
                        mask_eff = mask

                    v21_slices: Optional[List[_MLXPreparedSlice]] = getattr(
                        layer_self, "_v21_slices", None
                    )
                    if v21_slices:
                        x_f32 = h.astype(mx.float32)
                        delta_x_raw: Optional[Any] = None
                        norm_x: Optional[Any] = None

                        for sl in v21_slices:
                            d_slice: Optional[Any] = None
                            if sl.W_enc_pos_T is not None and sl.eff_alpha_pos > 0.0:
                                pre_pos = x_f32 @ sl.W_enc_pos_T + sl.b_enc_pos
                                if sl.is_sensitized:
                                    active_pos = pre_pos > sl.theta_eff_pos
                                else:
                                    active_pos = (pre_pos > sl.theta_eff_pos) & (pre_pos > 0.0)
                                boost = sl.eff_alpha_pos * sl.target_levels_pos

                                if sl.clamp_mode == "group_a_active_only":
                                    delta_f_pos = mx.where(active_pos, boost, 0.0)
                                else:
                                    bw = mx.maximum(sl.band_width_pos, 1e-6)
                                    in_band = (
                                        (~active_pos)
                                        & (pre_pos >= (sl.theta_eff_pos - bw))
                                        & (pre_pos <= sl.theta_eff_pos)
                                    )
                                    band_pos = mx.clip(
                                        (pre_pos - (sl.theta_eff_pos - bw)) / bw, 0.0, 1.0
                                    )
                                    soft_floor = boost * (0.25 + 0.75 * band_pos)
                                    delta_f_pos = mx.where(
                                        active_pos, boost, mx.where(in_band, soft_floor, 0.0)
                                    )

                                d_pos = (delta_f_pos * mask_eff) @ sl.W_dec_pos_T
                                d_slice = d_pos

                            if sl.W_enc_neg_T is not None and sl.eff_alpha_neg > 0.0:
                                pre_neg = x_f32 @ sl.W_enc_neg_T + sl.b_enc_neg
                                f_neg = mx.maximum(pre_neg, 0.0) * (
                                    pre_neg > sl.theta_neg
                                ).astype(mx.float32)
                                active_neg = f_neg > 0.0

                                if sl.eff_alpha_neg <= 1.0:
                                    delta_f_neg = mx.where(
                                        active_neg, -sl.eff_alpha_neg * f_neg, 0.0
                                    )
                                else:
                                    bw_neg = mx.maximum(sl.band_width_neg, 1e-6)
                                    in_band_neg = (
                                        (~active_neg)
                                        & (pre_neg >= (sl.theta_neg - bw_neg))
                                        & (pre_neg <= sl.theta_neg)
                                    )
                                    band_coef = min(sl.eff_alpha_neg - 1.0, 1.0)
                                    band_atten = -band_coef * mx.maximum(pre_neg, 0.0)
                                    delta_f_neg = mx.where(
                                        active_neg,
                                        -1.0 * f_neg,
                                        mx.where(in_band_neg, band_atten, 0.0),
                                    )

                                d_neg = (delta_f_neg * mask_eff) @ sl.W_dec_neg_T
                                d_slice = d_neg if d_slice is None else (d_slice + d_neg)

                            if d_slice is not None:
                                if sl.sl_max_delta_ratio is not None:
                                    if norm_x is None:
                                        norm_x = mx.sqrt(mx.sum(x_f32 * x_f32, axis=-1, keepdims=True))
                                    sl_cap = float(sl.sl_max_delta_ratio)
                                    norm_ds = mx.sqrt(
                                        mx.sum(d_slice * d_slice, axis=-1, keepdims=True)
                                    )
                                    s_scale = mx.where(
                                        norm_ds > sl_cap * norm_x,
                                        (sl_cap * norm_x) / mx.maximum(norm_ds, 1e-12),
                                        1.0,
                                    )
                                    d_slice = d_slice * s_scale
                                delta_x_raw = (
                                    d_slice if delta_x_raw is None else (delta_x_raw + d_slice)
                                )

                        if delta_x_raw is not None:
                            layer_max_ratio = float(
                                getattr(layer_self, "_v21_max_delta_ratio", st.max_delta_ratio)
                            )
                            if norm_x is None:
                                norm_x = mx.sqrt(mx.sum(x_f32 * x_f32, axis=-1, keepdims=True))
                            norm_dx = mx.sqrt(
                                mx.sum(delta_x_raw * delta_x_raw, axis=-1, keepdims=True)
                            )
                            scale = mx.where(
                                norm_dx > layer_max_ratio * norm_x,
                                (layer_max_ratio * norm_x) / mx.maximum(norm_dx, 1e-12),
                                1.0,
                            )
                            h = h + (delta_x_raw * scale).astype(orig_dtype)
                    elif (
                        not st.is_v2_1
                        and getattr(layer_self, "_is_style_layer", False)
                        and st.style_coeff > 0.0
                    ):
                        # Legacy v1 RepE or v2.0 Soft Clamping (preserved strictly for backward compatibility)
                        if st.style_type == "repe_vector" and st.style_vec is not None:
                            h = h + (st.style_coeff * st.style_vec).astype(orig_dtype)
                        elif (
                            st.style_type == "sae_soft_clamp"
                            and st.W_enc_slice_T is not None
                            and st.W_dec_slice_T is not None
                        ):
                            x_f32 = h.astype(mx.float32)
                            z = x_f32 @ st.W_enc_slice_T + st.b_enc_slice
                            f = mx.maximum(z, 0.0) * (z > st.theta_slice).astype(mx.float32)
                            soft_gap = (
                                mx.logaddexp(
                                    mx.array(0.0, dtype=mx.float32),
                                    st.beta * (st.target_levels - f),
                                )
                                / st.beta
                            )
                            delta_f = (st.style_coeff * soft_gap) * mask_eff
                            delta_x = delta_f @ st.W_dec_slice_T

                            norm_x = mx.sqrt(mx.sum(x_f32 * x_f32, axis=-1, keepdims=True))
                            norm_dx = mx.sqrt(mx.sum(delta_x * delta_x, axis=-1, keepdims=True))
                            scale = mx.minimum(
                                mx.array(1.0, dtype=mx.float32),
                                (st.max_delta_ratio * norm_x) / (norm_dx + 1e-6),
                            )
                            h = h + (delta_x * scale).astype(orig_dtype)

                    # Concept steering (v2 lexical_match_only or v1 global_vector)
                    if (
                        getattr(layer_self, "_is_concept_layer", False)
                        and st.concept_coeff > 0.0
                        and st.active_concept_vec is not None
                    ):
                        if st.concept_mode == "lexical_match_only":
                            delta_c = (st.concept_coeff * st.active_concept_vec) * mask_eff
                            h = h + delta_c.astype(orig_dtype)
                        else:
                            h = h + (st.concept_coeff * st.active_concept_vec).astype(orig_dtype)

                    if is_tuple:
                        return (h,) + out[1:]
                    return h

                return hooked_layer

            LayerType.__call__ = _make_layer_hook(orig_layer_call)
            if LayerType not in self._patched_classes:
                self._patched_classes.append(LayerType)

        self._hooked_model = model

    def remove_hooks(self, model: Optional[Any] = None) -> None:
        target_model = model if model is not None else self._hooked_model

        # Restore all patched classes
        for cls in list(self._patched_classes):
            if hasattr(cls, "_original_call"):
                cls.__call__ = cls._original_call
                try:
                    delattr(cls, "_original_call")
                except Exception:
                    pass
        self._patched_classes.clear()

        if target_model is not None:
            try:
                layers = get_transformer_layers(target_model)
                for layer in layers:
                    l_cls = type(layer)
                    if hasattr(l_cls, "_original_call"):
                        l_cls.__call__ = l_cls._original_call
                        try:
                            delattr(l_cls, "_original_call")
                        except Exception:
                            pass
                    layer._is_style_layer = False
                    layer._is_concept_layer = False
                    layer._v21_slices = None
                    layer._v21_max_delta_ratio = None
                    layer._cartridge_state = None
            except Exception:
                pass

            try:
                embed = get_embed_tokens(target_model)
                e_cls = type(embed)
                if hasattr(e_cls, "_original_call"):
                    e_cls.__call__ = e_cls._original_call
                    try:
                        delattr(e_cls, "_original_call")
                    except Exception:
                        pass
                embed._cartridge_state = None
                embed._logic_prompt = None
                embed._is_first_pass = False
            except Exception:
                pass

        if target_model is self._hooked_model or model is None:
            self._hooked_model = None

    def extract_layer_activations(
        self,
        model: Any,
        tokenizer: Any,
        texts: Sequence[str],
        target_layer: int,
        exclude_special_tokens: bool = True,
        pooling: str = "none",
    ) -> Union[List[LayerActivationItem], np.ndarray]:
        import mlx.core as mx

        layers = get_transformer_layers(model)
        num_layers = len(layers)
        layer_idx = target_layer if target_layer >= 0 else num_layers + target_layer
        if not (0 <= layer_idx < num_layers):
            raise IndexError(f"target_layer {target_layer} out of bounds for {num_layers} layers.")

        special_ids = get_special_token_ids(tokenizer) if exclude_special_tokens else set()
        target_inst = layers[layer_idx]
        LayerType = type(target_inst)
        orig_call = getattr(LayerType, "_original_call", LayerType.__call__)

        items: List[LayerActivationItem] = []
        for text in texts:
            tokens = list(tokenizer.encode(text))
            if not tokens:
                continue
            input_ids = mx.array([tokens], dtype=mx.int32)
            captured: List[Any] = []

            def capture_call(layer_self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
                out = orig_call(layer_self, x, *args, **kwargs)
                if layer_self is target_inst:
                    captured.append(out[0] if isinstance(out, tuple) else out)
                return out

            LayerType.__call__ = capture_call
            try:
                _ = model(input_ids)
                if not captured:
                    raise RuntimeError(f"Layer {layer_idx} was not executed during forward pass.")
                h_f32 = captured[0][0].astype(mx.float32)
                mx.eval(h_f32)
                h_np = np.array(h_f32, dtype=np.float32)
            finally:
                LayerType.__call__ = orig_call

            if exclude_special_tokens:
                valid_pos = [i for i, tid in enumerate(tokens) if tid not in special_ids]
                if not valid_pos:
                    valid_pos = [len(tokens) - 1]
            else:
                valid_pos = list(range(len(tokens)))

            seq_states = np.ascontiguousarray(h_np[valid_pos], dtype=np.float32)
            valid_tids = [int(tokens[i]) for i in valid_pos]
            items.append(LayerActivationItem(hidden_states=seq_states, token_ids=valid_tids))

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
        from mlx_lm import generate as mlx_generate
        from mlx_lm.sample_utils import make_sampler

        try:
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
                if cartridge.logic_prompt is not None and l_eff > 0.0:
                    encoded = tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
                    prompt_input: Any = self.prepare_token_ids_with_logic(
                        encoded, cartridge, tokenizer=tokenizer, logic_coeff=l_eff
                    )
                else:
                    prompt_input = prompt
            else:
                prompt_input = prompt

            sampler = make_sampler(temp=max(0.0, float(temperature)))
            out = mlx_generate(
                model,
                tokenizer,
                prompt=prompt_input,
                max_tokens=max_tokens,
                sampler=sampler,
                verbose=False,
            )
            if isinstance(prompt_input, str) and out.startswith(prompt_input):
                out = out[len(prompt_input) :]
            return out
        finally:
            self.remove_hooks(model)
