"""
Apple Silicon MLX Backend for LSA-Cartridge v2 (`pipeline/backends/mlx_backend.py`).

[IMPORTANT - MLX Class-Level Monkey Patching Mandate]
1. Problem addressed: Replacing `__call__` on an `mx.nn.Module` instance (`layer.__call__ = ...`)
   silently fails or raises `IndexError` during `mlx_lm.generate()` / `@mx.compile` tree traversal.
2. Method / logic used: Always patch `__call__` on the layer/embedding CLASS (`LayerType.__call__`,
   `EmbedType.__call__`), storing `_original_call` once on the class, filtering via instance-level
   attributes (`_is_style_layer`, `_is_concept_layer`, `_cartridge_state`), and restoring the exact
   original `__call__` method in `remove_hooks()`.
3. Caveats: Supports heterogeneous layer classes (e.g., `Qwen3.5` hybrid GatedDeltaNet + Attention
   layers) and multimodal wrappers (`model.language_model.model.layers`). Always invoke `remove_hooks()`
   inside a `finally` block.
"""

import logging
from dataclasses import dataclass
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

logger = logging.getLogger("cartridge.backends.mlx")


@dataclass
class _MLXHookState:
    style_type: str
    style_coeff: float
    style_vec: Optional[Any] = None

    # v2 SAE Soft Clamping arrays (float32 mx.array)
    W_enc_slice_T: Optional[Any] = None  # [d_model, M]
    W_dec_slice_T: Optional[Any] = None  # [M, d_model]
    b_enc_slice: Optional[Any] = None    # [M]
    theta_slice: Optional[Any] = None    # [M]
    target_levels: Optional[Any] = None  # [M]
    beta: float = 4.0
    max_delta_ratio: float = 0.25
    clamp_prefill_mode: str = "non_special"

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


class MLXBackend(CartridgeBackend):
    """Apple Metal MLX runtime backend implementing v1 RepE and v2 Residual-Preserving Soft Clamping."""

    name: str = "mlx"

    def __init__(self, precision: str = "auto", **kwargs: Any):
        super().__init__(precision=precision, **kwargs)
        self._patched_classes: List[type] = []
        self._hooked_model: Optional[Any] = None

    def load_model_and_tokenizer(
        self,
        model_path: str,
        auto_download: bool = False,
        trust_remote_code: bool = True,
        **kwargs: Any,
    ) -> Tuple[Any, Any]:
        from mlx_lm import load as mlx_load
        from transformers import AutoTokenizer

        resolved_path = resolve_model_path(model_path, auto_download=auto_download)
        model, tokenizer_wrapper = mlx_load(resolved_path)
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

        layers = get_transformer_layers(model)
        embed = get_embed_tokens(model)

        s_coeff = config.style_coeff if style_coeff is None else float(style_coeff)
        c_coeff = config.concept_coeff if concept_coeff is None else float(concept_coeff)
        l_coeff = config.logic_coeff if logic_coeff is None else float(logic_coeff)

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
            concept_mode=config.concept_mode,
            concept_coeff=c_coeff,
            active_concept_vec=active_concept_mx,
            keyword_patches=config.keyword_patches,
            prompt_text_provided=(prompt_text is not None),
            tokenizer=tokenizer,
            is_first_pass=True,
            special_ids_mx=special_ids_mx,
        )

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

        if config.logic_prompt is not None and l_coeff > 0.0:
            state.logic_prompt_scaled = (
                mx.array(config.logic_prompt, dtype=mx.float32) * float(l_coeff)
            )

        # Configure instance attributes on embedding and target layers
        style_set = set(config.style_layers)
        concept_set = set(config.concept_layers)

        embed._cartridge_state = state
        embed._logic_prompt = state.logic_prompt_scaled
        embed._is_first_pass = True

        unique_layer_classes: List[type] = []
        for idx, layer in enumerate(layers):
            is_s = idx in style_set
            is_c = idx in concept_set
            layer._is_style_layer = is_s
            layer._is_concept_layer = is_c
            layer._cartridge_state = state if (is_s or is_c) else None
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

                    # Style steering (v1 RepE or v2 Residual-Preserving SAE Soft Clamping)
                    if getattr(layer_self, "_is_style_layer", False) and st.style_coeff > 0.0:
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
