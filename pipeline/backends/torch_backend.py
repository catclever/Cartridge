"""
PyTorch / CUDA / MPS / CPU Backend for LSA-Cartridge v2 (`pipeline/backends/torch_backend.py`).

[BUG FIX & PARITY NOTE - Layer Output Hooking & Multimodal Qwen3.5 Support]
1. Problem fixed: Legacy `assembler_pt.py` indexed `outputs.hidden_states[layer_idx]`, which in
   HuggingFace Transformers is off-by-one relative to `layers[layer_idx]` because `hidden_states[0]`
   is the input token embedding! In addition, legacy `play_pt.py` lacked Logic Soft Prompt prefix
   injection and multimodal `Qwen3.5` backbone resolution.
2. Method / logic used: `TorchBackend` hooks `layers[layer_idx]` directly via `register_forward_hook`
   for both activation extraction and runtime Soft Clamping (achieving 100% layer-index parity with
   `MLXBackend`), hooks `embed_tokens` symmetrically for first-pass Logic Soft Prompt injection and
   special-token mask construction, and supports adaptive precision (`auto|bf16|fp16|8bit|4bit`) +
   `gradient_checkpointing`.
3. Caveats: Always invoke `remove_hooks()` in `finally` blocks so forward hook handles never leak.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from pipeline.backends.base import (
    CartridgeBackend,
    CartridgeRuntimeConfig,
    LayerActivationItem,
    get_embed_tokens,
    get_special_token_ids,
    get_transformer_layers,
    match_lexical_concept_vector,
    resolve_model_path,
)

logger = logging.getLogger("cartridge.backends.torch")


@dataclass
class _TorchHookState:
    style_type: str
    style_coeff: float
    style_vec_np: Optional[np.ndarray] = None

    # v2 SAE Soft Clamping numpy backing + lazy per-device float32 tensor cache
    slice_np: Dict[str, np.ndarray] = field(default_factory=dict)
    beta: float = 4.0
    max_delta_ratio: float = 0.25
    clamp_prefill_mode: str = "non_special"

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


class TorchBackend(CartridgeBackend):
    """PyTorch / CUDA runtime backend implementing v1 RepE and v2 Residual-Preserving Soft Clamping."""

    name: str = "torch"

    def __init__(self, precision: str = "auto", device_map: str = "auto", **kwargs: Any):
        super().__init__(precision=precision, **kwargs)
        self.device_map = device_map
        self._hook_handles: List[Any] = []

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
        trust_remote_code: bool = True,
        **kwargs: Any,
    ) -> Tuple[Any, Any]:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        resolved_path = resolve_model_path(model_path, auto_download=auto_download)
        tokenizer = AutoTokenizer.from_pretrained(
            resolved_path,
            trust_remote_code=trust_remote_code,
            local_files_only=not auto_download,
        )
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        eff_prec = precision or self.precision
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

        layers = get_transformer_layers(model)
        embed = get_embed_tokens(model)

        s_coeff = config.style_coeff if style_coeff is None else float(style_coeff)
        c_coeff = config.concept_coeff if concept_coeff is None else float(concept_coeff)
        l_coeff = config.logic_coeff if logic_coeff is None else float(logic_coeff)

        merged_special: Set[int] = set(config.special_token_ids)
        merged_special.update(get_special_token_ids(tokenizer, extra_special_ids=special_token_ids))

        active_concept_np = None
        if config.concept_mode == "global_vector" and config.global_concept_vector is not None:
            active_concept_np = np.ascontiguousarray(config.global_concept_vector, dtype=np.float32)
        elif config.concept_mode == "lexical_match_only" and config.keyword_patches:
            if prompt_text is not None:
                active_concept_np = match_lexical_concept_vector(prompt_text, config.keyword_patches)

        slice_np: Dict[str, np.ndarray] = {}
        if config.style_type == "sae_soft_clamp" and config.W_enc_slice is not None:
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

        # 1. Register embedding forward hook (Logic prefix replacement + special-token clamp mask)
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

            if state.clamp_prefill_mode == "decode_or_last" and seq_len > 1:
                mask = mask.clone()
                mask[:, :-1, :] = 0.0

            state.current_clamp_mask = mask[0] if is_1d else mask
            return emb

        self._hook_handles.append(embed.register_forward_hook(embed_hook))

        # 2. Register unified layer forward hooks on target layers
        style_set = set(config.style_layers)
        concept_set = set(config.concept_layers)
        target_indices = sorted(
            idx for idx in (style_set | concept_set) if 0 <= idx < len(layers)
        )

        for idx in target_indices:
            is_style = idx in style_set
            is_concept = idx in concept_set

            def _make_layer_hook(do_style: bool, do_concept: bool) -> Any:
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

                    if do_style and state.style_coeff > 0.0:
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

            handle = layers[idx].register_forward_hook(_make_layer_hook(is_style, is_concept))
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
