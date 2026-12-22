"""
Abstract Dual-Backend Interface (`CartridgeBackend`), Backend Resolution/Factory,
and Cross-Architecture Transformer Layer / Embedding Structural Resolvers.
"""

import importlib.util
import sys
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from pipeline.runtime.bundle_io import CartridgeRuntimeConfig
from pipeline.runtime.chat_window import (
    find_assistant_header_index,
    has_chat_turn_marker,
    resolve_chat_role_token_ids,
)
from pipeline.runtime.concept_atlas_v2 import default_concept_atlas_telemetry
from pipeline.runtime.faceted_probe import (
    _make_faceted_concept_route_dict,
    default_faceted_concept_telemetry,
)
from pipeline.runtime.gearbox import (
    TurnProbeIsolationSpec,
    build_turn_probe_isolation_for_routes,
    compute_latest_user_probe_isolation,
    default_gearbox_telemetry,
)
from pipeline.runtime.slices import LayerActivationItem


def resolve_backend_name(backend: str = "auto") -> str:
    """
    Resolve backend identifier (`'auto' | 'mlx' | 'torch'`).
    Priority for `'auto'`: CUDA (`'torch'`) -> Darwin with `mlx.core` (`'mlx'`) -> `'torch'`.
    """
    b = (backend or "auto").strip().lower()
    if b in ("pt", "pytorch", "cuda"):
        return "torch"
    if b in ("mlx", "torch"):
        return b
    if b != "auto":
        raise ValueError(f"Unsupported backend '{backend}'. Expected 'auto', 'mlx', or 'torch'.")

    # 1. Check CUDA availability first
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            if torch.cuda.is_available():
                return "torch"
        except Exception:
            pass

    # 2. Check Apple Silicon MLX on macOS
    if sys.platform == "darwin" and importlib.util.find_spec("mlx.core") is not None:
        try:
            import mlx.core as _mx  # noqa: F401

            return "mlx"
        except Exception:
            pass

    # 3. Default fallback
    return "torch"


def create_backend(
    backend: str = "auto",
    precision: str = "auto",
    **kwargs: Any,
) -> "CartridgeBackend":
    """Factory creating `MLXBackend` or `TorchBackend` with lazy framework imports."""
    resolved = resolve_backend_name(backend)
    if resolved == "mlx":
        from pipeline.backends.mlx_backend import MLXBackend

        return MLXBackend(precision=precision, **kwargs)
    else:
        from pipeline.backends.torch_backend import TorchBackend

        return TorchBackend(precision=precision, **kwargs)


def _resolve_attr_chain(root: Any, chain: str) -> Optional[Any]:
    cur = root
    if not chain:
        return cur
    for part in chain.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


# Candidate attribute paths ordered from most specific (multimodal Qwen3.5) to standard CausalLM
_LAYER_CHAIN_CANDIDATES: Tuple[str, ...] = (
    "language_model.model.layers",        # MLX Qwen3.5 (Model -> TextModel -> Qwen3_5TextModel.layers)
    "model.language_model.model.layers",  # Nested multimodal causal wrapper
    "model.language_model.layers",        # HF Qwen3_5ForConditionalGeneration -> Qwen3_5Model -> Qwen3_5TextModel.layers
    "language_model.layers",              # Direct language_model wrapper
    "model.layers",                       # Standard Llama / Qwen2 / Qwen3 / Qwen3_5ForCausalLM / Gemma
    "layers",                             # Unwrapped text backbone / toy CausalLM
    "transformer.h",                      # GPT-2 / Qwen1 / Falcon
    "model.decoder.layers",               # OPT / BART decoder
)

_EMBED_CHAIN_CANDIDATES: Tuple[Tuple[str, str], ...] = (
    ("language_model.model", "embed_tokens"),
    ("model.language_model.model", "embed_tokens"),
    ("model.language_model", "embed_tokens"),
    ("language_model", "embed_tokens"),
    ("model", "embed_tokens"),
    ("", "embed_tokens"),
    ("transformer", "wte"),
    ("model.decoder", "embed_tokens"),
)


def get_transformer_layers(model: Any) -> Any:
    """
    Locate the sequence/list of transformer decoder layers across standard CausalLMs
    and multimodal wrappers (such as `Qwen3.5` in both MLX and HuggingFace Transformers).
    """
    for chain in _LAYER_CHAIN_CANDIDATES:
        candidate = _resolve_attr_chain(model, chain)
        if candidate is not None and hasattr(candidate, "__len__") and hasattr(candidate, "__getitem__"):
            return candidate
    raise AttributeError(
        f"Cannot locate transformer layers on model of type '{type(model).__name__}'. "
        f"Checked paths: {_LAYER_CHAIN_CANDIDATES}"
    )


def get_embed_tokens(model: Any) -> Any:
    """Locate the token embedding layer (`embed_tokens` / `wte`) on CausalLM or multimodal `Qwen3.5`."""
    for parent_chain, attr_name in _EMBED_CHAIN_CANDIDATES:
        parent = _resolve_attr_chain(model, parent_chain)
        if parent is not None and hasattr(parent, attr_name):
            emb = getattr(parent, attr_name)
            if emb is not None:
                return emb

    if hasattr(model, "get_input_embeddings") and callable(model.get_input_embeddings):
        emb = model.get_input_embeddings()
        if emb is not None:
            return emb

    raise AttributeError(
        f"Cannot locate token embedding module on model of type '{type(model).__name__}'."
    )


def set_embed_tokens(model: Any, new_embed: Any) -> None:
    """Replace the token embedding layer (`embed_tokens` / `wte`) in-place on CausalLM or multimodal `Qwen3.5`."""
    for parent_chain, attr_name in _EMBED_CHAIN_CANDIDATES:
        parent = _resolve_attr_chain(model, parent_chain)
        if parent is not None and hasattr(parent, attr_name) and getattr(parent, attr_name) is not None:
            setattr(parent, attr_name, new_embed)
            return

    if hasattr(model, "set_input_embeddings") and callable(model.set_input_embeddings):
        model.set_input_embeddings(new_embed)
        return

    raise AttributeError(
        f"Cannot replace token embedding module on model of type '{type(model).__name__}'."
    )


class CartridgeBackend(ABC):
    """Abstract symmetric interface implemented by `MLXBackend` and `TorchBackend`."""

    name: str = "base"

    def __init__(self, precision: str = "auto", **kwargs: Any):
        self.precision = precision
        self.extra_kwargs = kwargs

    @abstractmethod
    def load_model_and_tokenizer(
        self,
        model_path: str,
        auto_download: bool = False,
        **kwargs: Any,
    ) -> Tuple[Any, Any]:
        """Load base model and HuggingFace tokenizer for this backend."""

    @abstractmethod
    def attach_cartridge(
        self,
        model: Any,
        config: CartridgeRuntimeConfig,
        tokenizer: Optional[Any] = None,
        prompt_text: Optional[str] = None,
        style_coeff: Optional[float] = None,
        concept_coeff: Optional[float] = None,
        logic_coeff: Optional[float] = None,
        bridge_coeff: Optional[float] = None,
        slot2_coeff: Optional[float] = None,
        slot3_coeff: Optional[float] = None,
        special_token_ids: Optional[Iterable[int]] = None,
        preprobed_gearbox: Optional[Dict[str, Any]] = None,
        preprobed_concepts: Optional[Dict[str, Any]] = None,
        turn_probe_isolation: Optional[TurnProbeIsolationSpec] = None,
    ) -> None:
        """Attach Style, Concept, Slot 2 Cognition, Slot 3 Attitude, Logic, Bridges, Gearbox v2, and Faceted Concept hooks."""

    @abstractmethod
    def remove_hooks(self, model: Optional[Any] = None) -> None:
        """Cleanly remove all active hooks and restore original module/class methods."""

    def reset_turn(
        self,
        *,
        isolation: Optional[TurnProbeIsolationSpec] = None,
        token_ids: Optional[Sequence[int]] = None,
    ) -> None:
        """Synchronously reset per-turn Slot 2, Slot 3, cohabitation, and bridge states before prefill."""
        return None

    def get_last_slot2_telemetry(self) -> Dict[str, Any]:
        """Return a deep copy of Slot 2 multi-topic cognition telemetry from the most recent or active session."""
        return {"enabled": False}

    def get_last_slot3_telemetry(self) -> Dict[str, Any]:
        """Return a deep copy of Slot 3 ValueForest + Token-0 telemetry from the most recent or active session."""
        return {"enabled": False}

    def get_last_cohab_telemetry(self) -> Dict[str, Any]:
        """Return a deep copy of Slot 2 × Slot 3 cohabitation telemetry (slot2, slot3, joint_delta)."""
        return {
            "enabled": False,
            "slot2": self.get_last_slot2_telemetry(),
            "slot3": self.get_last_slot3_telemetry(),
            "joint_delta": {
                "total_calls": 0,
                "total_cap_hits": 0,
                "max_raw_ratio": 0.0,
                "max_effective_ratio": 0.0,
                "per_layer": {},
            },
        }

    def reset_bridge_state(self) -> None:
        """Reset transient per-turn bridge state and telemetry counters."""
        return None

    def get_last_bridge_telemetry(self) -> Dict[str, Dict[str, Any]]:
        """Return a deep copy of bridge telemetry from the most recent or active session."""
        return {}

    def probe_gearbox_gate(
        self,
        model: Any,
        tokenizer: Optional[Any],
        token_ids: Sequence[int],
        config: CartridgeRuntimeConfig,
        *,
        prompt_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run pre-generation read-only Gearbox v2 language + register-dial probe."""
        enabled = bool(config.gearbox is not None and config.gearbox_enabled)
        clutch_obj = config.gearbox.clutch_objective if config.gearbox is not None else ""
        tel = default_gearbox_telemetry(enabled=enabled)
        tel["clutch_objective"] = clutch_obj
        return {
            "enabled": enabled,
            "lang": "",
            "gear_name": "",
            "clutch_objective": clutch_obj,
            "gate_g": 0.0,
            "chat_turn_detected": False,
            "target_split_idx": None,
            "k_soft": 0,
            "clutch_active": False,
            "fade_start_step": None,
            "fade_biases": (-10000.0,),
            "attn_fade_hooks_installed": False,
            "turn_probe_isolation": None,
            "short_circuited": False,
            "short_circuit_reason": "",
            "telemetry": tel,
        }

    def reset_gearbox_state(self) -> None:
        """Reset transient Gearbox v2 turn-local clutch state and telemetry counters."""
        return None

    def get_last_gearbox_telemetry(self) -> Dict[str, Any]:
        """Return a deep copy of Gearbox v2 telemetry from the most recent or active session."""
        return default_gearbox_telemetry(enabled=False)

    def probe_faceted_concepts(
        self,
        model: Any,
        tokenizer: Optional[Any],
        token_ids: Sequence[int],
        config: CartridgeRuntimeConfig,
        *,
        prompt_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run pre-generation read-only Slot 4 Compound Concept Prism probe."""
        enabled = bool(config.faceted_concepts is not None and config.faceted_concepts_enabled)
        return _make_faceted_concept_route_dict(enabled=enabled)

    def reset_faceted_concept_state(self) -> None:
        """Reset transient Slot 4 concept (Atlas v2 + legacy faceted) state and telemetry counters."""
        return None

    def reset_concept_atlas_state(self) -> None:
        """Alias resetting Slot 4 Concepts v2 router focus state and telemetry counters."""
        self.reset_faceted_concept_state()

    def get_last_faceted_concept_telemetry(self) -> Dict[str, Any]:
        """Return a deep copy of Slot 4 concept telemetry from the most recent or active session."""
        return default_faceted_concept_telemetry(enabled=False)

    def get_last_concept_atlas_telemetry(self) -> Dict[str, Any]:
        """Return a deep copy of Slot 4 Concepts v2 telemetry from the most recent or active session."""
        return default_concept_atlas_telemetry(enabled=False)

    @abstractmethod
    def extract_layer_activations(
        self,
        model: Any,
        tokenizer: Any,
        texts: Sequence[str],
        target_layer: int,
        exclude_special_tokens: bool = True,
        pooling: str = "none",
    ) -> Union[List[LayerActivationItem], np.ndarray]:
        """
        Extract residual stream hidden states at `target_layer` (`layers[target_layer]` output).
        - If `pooling == 'none'`: returns `List[LayerActivationItem(hidden_states, token_ids)]`
          where `hidden_states` has shape `[L_valid, d_model]` (float32).
        - If `pooling == 'last'` (or `'mean'`): returns `np.ndarray` of shape `[N, d_model]` (float32).
        """

    def extract_multilayer_activations(
        self,
        model: Any,
        tokenizer: Any,
        texts: Sequence[str],
        target_layers: Optional[Sequence[int]] = None,
        exclude_special_tokens: bool = True,
        pooling: str = "none",
        *,
        layers: Optional[Sequence[int]] = None,
    ) -> Dict[int, Union[List[LayerActivationItem], np.ndarray]]:
        """Extract activations at multiple layers (overridden with single-pass capture on MLX & Torch)."""
        eff_layers = target_layers if target_layers is not None else layers
        if eff_layers is None:
            raise ValueError("extract_multilayer_activations requires target_layers (or layers).")
        out: Dict[int, Union[List[LayerActivationItem], np.ndarray]] = {}
        for l_idx in sorted({int(l) for l in eff_layers}):
            out[l_idx] = self.extract_layer_activations(
                model,
                tokenizer,
                texts,
                target_layer=l_idx,
                exclude_special_tokens=exclude_special_tokens,
                pooling=pooling,
            )
        return out

    @abstractmethod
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
        bridge_coeff: Optional[float] = None,
        slot2_coeff: Optional[float] = None,
        slot3_coeff: Optional[float] = None,
        preprobed_gearbox: Optional[Dict[str, Any]] = None,
        preprobed_concepts: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate text with optional `cartridge` attached and guaranteed cleanup in `finally`."""

    def prepare_token_ids_with_prefixes(
        self,
        token_ids: List[int],
        config: Optional[CartridgeRuntimeConfig],
        tokenizer: Optional[Any] = None,
        logic_coeff: Optional[float] = None,
        gearbox_route: Optional[Dict[str, Any]] = None,
        concept_route: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        """
        Prepend `num_logic` dummy `pad_id` tokens before real `token_ids`,
        and/or splice Gearbox v2 `p_soft` + Faceted Concept `capsule_token_ids` directly before
        the assistant header (`[Gearbox p_soft (k_gb), Capsule Tokens (k_cap)]`).
        """
        if config is None:
            return list(token_ids)

        pad_id = 0
        if tokenizer is not None:
            cand = getattr(tokenizer, "pad_token_id", None)
            if isinstance(cand, int) and cand >= 0:
                pad_id = cand

        gb_active = bool(gearbox_route is not None and gearbox_route.get("clutch_active"))
        k_gb = int(gearbox_route.get("k_soft", 0)) if gb_active else 0
        cap_active = bool(concept_route is not None and concept_route.get("capsule_active"))
        cap_ids = (
            [int(t) for t in (concept_route.get("capsule_token_ids") or ())]
            if cap_active
            else []
        )

        l_coeff = config.logic_coeff if logic_coeff is None else float(logic_coeff)
        num_logic = (
            int(config.logic_prompt.shape[0])
            if (config.logic_prompt is not None and l_coeff > 0.0)
            else 0
        )
        if config.forbid_pre_user_soft_tokens and num_logic > 0:
            raise ValueError(
                "Cartridge v2.6 coexistence guard (`forbid_pre_user_soft_tokens=True`) "
                f"forbids prepending {num_logic} pre-user `logic_prompt` soft tokens."
            )

        out_ids = list(token_ids)
        if k_gb > 0 or len(cap_ids) > 0:
            split_idx = (
                gearbox_route.get("target_split_idx")
                if k_gb > 0 and gearbox_route is not None
                else (concept_route.get("target_split_idx") if concept_route is not None else None)
            )
            if split_idx is not None:
                s_idx = max(0, min(int(split_idx), len(out_ids)))
                ephemeral = ([pad_id] * k_gb) + cap_ids
                out_ids = out_ids[:s_idx] + ephemeral + out_ids[s_idx:]

        if num_logic <= 0:
            return out_ids
        return ([pad_id] * num_logic) + out_ids

    def compute_turn_probe_isolation(
        self,
        token_ids: Sequence[int],
        config: Optional[CartridgeRuntimeConfig],
        tokenizer: Optional[Any] = None,
        *,
        logic_coeff: Optional[float] = None,
        gearbox_route: Optional[Dict[str, Any]] = None,
        concept_route: Optional[Dict[str, Any]] = None,
    ) -> TurnProbeIsolationSpec:
        """Compute canonical `TurnProbeIsolationSpec` matching `prepare_token_ids_with_prefixes`."""
        ids_list = [int(t) for t in token_ids]
        role_ids = resolve_chat_role_token_ids(tokenizer) if tokenizer is not None else None
        if config is None:
            return build_turn_probe_isolation_for_routes(
                ids_list,
                role_ids,
                gearbox_route=gearbox_route,
                concept_route=concept_route,
                num_pre_user_soft_tokens=0,
                skip_prefix_positions=2,
                forbid_pre_user_soft_tokens=False,
            )
        l_coeff = config.logic_coeff if logic_coeff is None else float(logic_coeff)
        num_logic = (
            int(config.logic_prompt.shape[0])
            if (config.logic_prompt is not None and l_coeff > 0.0)
            else 0
        )
        return build_turn_probe_isolation_for_routes(
            ids_list,
            role_ids,
            gearbox_route=gearbox_route,
            concept_route=concept_route,
            num_pre_user_soft_tokens=num_logic,
            skip_prefix_positions=int(config.skip_prefix_positions),
            forbid_pre_user_soft_tokens=bool(config.forbid_pre_user_soft_tokens),
        )

    def resolve_turn_probe_isolation_for_prompt(
        self,
        token_ids: Sequence[int],
        config: Optional[CartridgeRuntimeConfig],
        tokenizer: Optional[Any] = None,
        *,
        logic_coeff: Optional[float] = None,
        gearbox_route: Optional[Dict[str, Any]] = None,
        concept_route: Optional[Dict[str, Any]] = None,
    ) -> Optional[TurnProbeIsolationSpec]:
        """
        Independently resolve `TurnProbeIsolationSpec` for Gearbox, Slot 2, or Slot 3 —
        working BOTH with Gearbox active AND with `--no_gearbox`.

        Returns `None` on raw non-chat prompts (e.g. WMT21 PPL passages without chat role
        markers and without active Gearbox/Capsule splices) so Slot 3 Token-0 stays OFF
        on WMT21 and `O(1)` short-circuiting stays clean.
        """
        ids_list = [int(t) for t in token_ids]
        if not ids_list:
            return None

        gb_active = bool(gearbox_route is not None and gearbox_route.get("clutch_active"))
        cap_active = bool(concept_route is not None and concept_route.get("capsule_active"))
        if gb_active or cap_active:
            return self.compute_turn_probe_isolation(
                ids_list,
                config,
                tokenizer=tokenizer,
                logic_coeff=logic_coeff,
                gearbox_route=gearbox_route,
                concept_route=concept_route,
            )

        role_ids = resolve_chat_role_token_ids(tokenizer) if tokenizer is not None else None
        split_idx = find_assistant_header_index(ids_list, role_ids)
        chat_detected = (split_idx is not None) or has_chat_turn_marker(ids_list, role_ids)
        if not chat_detected:
            return None

        skip_k = int(config.skip_prefix_positions) if config is not None else 2
        forbid_pre = bool(config.forbid_pre_user_soft_tokens) if config is not None else True
        return compute_latest_user_probe_isolation(
            ids_list,
            role_ids,
            split_idx=split_idx,
            gearbox_tokens=0,
            capsule_tokens=0,
            skip_prefix_positions=skip_k,
            forbid_pre_user_soft_tokens=forbid_pre,
        )

    def prepare_token_ids_with_logic(
        self,
        token_ids: List[int],
        config: Optional[CartridgeRuntimeConfig],
        tokenizer: Optional[Any] = None,
        logic_coeff: Optional[float] = None,
    ) -> List[int]:
        """Prepend `num_soft_tokens` dummy token IDs when `config.logic_prompt` is active."""
        return self.prepare_token_ids_with_prefixes(
            token_ids,
            config,
            tokenizer=tokenizer,
            logic_coeff=logic_coeff,
        )


__all__ = [
    "_EMBED_CHAIN_CANDIDATES",
    "_LAYER_CHAIN_CANDIDATES",
    "_resolve_attr_chain",
    "CartridgeBackend",
    "create_backend",
    "get_embed_tokens",
    "get_transformer_layers",
    "resolve_backend_name",
    "set_embed_tokens",
]
