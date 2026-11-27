"""
Symmetric Dual-Backend Core Abstractions, Model Structural Resolvers, and Universal Cartridge Loader.

Supports both:
  - Cartridge v1 (`style_vector.safetensors` / `.pt`, `global_concept1_vector`, `logic_prompt`)
  - Cartridge v2.0 (`style_sae_slice.safetensors` residual-preserving Soft Clamping,
    `lexical_match_only` `keyword_patch.safetensors`, `logic_prompt.safetensors`).
"""

import importlib.util
import json
import logging
import os
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple, Union

import numpy as np
from safetensors.numpy import load_file as load_safetensors_numpy

from pipeline.libs.sae_loader import load_sae_slice_safetensors

logger = logging.getLogger("cartridge.backends")

# Common chat/template control token strings across Qwen2/Qwen3/Qwen3.5, Llama, Gemma
KNOWN_CONTROL_TOKEN_STRINGS: Tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<bos>",
    "<eos>",
    "<pad>",
    "<s>",
    "</s>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<think>",
    "</think>",
)


class LayerActivationItem(NamedTuple):
    """Per-text sequence activation record returned by `extract_layer_activations(..., pooling='none')`."""

    hidden_states: np.ndarray  # shape [L_valid, d_model], float32
    token_ids: List[int]       # length L_valid


@dataclass
class CartridgeRuntimeConfig:
    """Framework-agnostic runtime representation of a v1 or v2.0 Cartridge bundle."""

    name: str = "Unnamed"
    version: str = "2.0"
    base_model: str = ""
    cartridge_dir: str = ""
    manifest: Dict[str, Any] = field(default_factory=dict)

    # Style steering configuration
    style_type: str = "none"  # "none" | "repe_vector" | "sae_soft_clamp"
    style_layers: List[int] = field(default_factory=list)
    style_coeff: float = 1.0  # alpha for v2 sae_soft_clamp (default 1.0); s_coeff for v1 repe_vector (default 0.5)
    style_vector: Optional[np.ndarray] = None  # [d_model] float32 (v1 RepE)

    # v2 SAE Soft Clamping sub-dictionary arrays
    W_enc_slice: Optional[np.ndarray] = None      # [M, d_model] float32
    W_dec_slice: Optional[np.ndarray] = None      # [d_model, M] float32 (unit L2 columns)
    b_enc_slice: Optional[np.ndarray] = None      # [M] float32 (-W_enc_slice @ b_dec folded in)
    theta_slice: Optional[np.ndarray] = None      # [M] float32
    target_levels: Optional[np.ndarray] = None    # [M] float32
    feature_indices: Optional[np.ndarray] = None  # [M] int32
    beta: float = 4.0
    max_delta_ratio: float = 0.25
    clamp_prefill_mode: str = "non_special"       # "non_special" | "decode_or_last" | "all"

    # Concept steering configuration
    concept_mode: str = "lexical_match_only"      # "none" | "global_vector" | "lexical_match_only"
    concept_layers: List[int] = field(default_factory=list)
    concept_coeff: float = 0.5
    global_concept_vector: Optional[np.ndarray] = None  # [d_model] float32
    keyword_patches: Dict[str, np.ndarray] = field(default_factory=dict)  # {term: [d_model]}

    # Logic soft prompt configuration (Prefix-Tuning)
    logic_prompt: Optional[np.ndarray] = None     # [num_soft_tokens, d_model] float32
    logic_coeff: float = 1.0

    # Special control token IDs to mask out (`0.0`) during Soft Clamping & lexical concept steering
    special_token_ids: Set[int] = field(default_factory=set)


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


def resolve_model_path(path_or_repo: str, auto_download: bool = False) -> str:
    """Resolve local HF cache directory (`snapshots/...`) or download/lookup via `huggingface_hub`."""
    if os.path.exists(path_or_repo):
        if os.path.exists(os.path.join(path_or_repo, "config.json")):
            return path_or_repo
        snapshots_dir = os.path.join(path_or_repo, "snapshots")
        if os.path.isdir(snapshots_dir):
            for snap in sorted(os.listdir(snapshots_dir)):
                if snap.startswith("."):
                    continue
                snap_path = os.path.join(snapshots_dir, snap)
                if os.path.exists(os.path.join(snap_path, "config.json")):
                    return snap_path
        return path_or_repo

    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=path_or_repo, local_files_only=not auto_download)


def parse_layers(input_spec: Union[int, str, Sequence[int]], max_layers: int = 32) -> List[int]:
    """Parse layer spec (`42`, `'15'`, `'15,16'`, `'15-20'`, `'20+'`, or `[42]`) into sorted int list."""
    if isinstance(input_spec, int):
        return [input_spec]
    if isinstance(input_spec, (list, tuple, set)):
        return sorted(int(x) for x in input_spec)

    spec_str = str(input_spec).strip()
    if not spec_str or spec_str.lower() == "none":
        return []

    selected: Set[int] = set()
    for part in spec_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part and not part.startswith("-"):
            start_s, end_s = part.split("-", 1)
            selected.update(range(int(start_s), int(end_s) + 1))
        elif part.endswith("+"):
            start = int(part[:-1])
            selected.update(range(start, max_layers))
        else:
            selected.add(int(part))
    return sorted(selected)


def get_special_token_ids(
    tokenizer: Optional[Any] = None,
    extra_special_ids: Optional[Iterable[int]] = None,
) -> Set[int]:
    """
    Collect all special/template control token IDs (`<bos>`, `<eos>`, `<pad>`, `<|im_start|>`,
    `<|im_end|>`, etc.) from `tokenizer` plus optional `extra_special_ids`.
    """
    special_ids: Set[int] = set()
    if extra_special_ids is not None:
        for tid in extra_special_ids:
            if tid is not None and int(tid) >= 0:
                special_ids.add(int(tid))

    if tokenizer is None:
        return special_ids

    all_spec = getattr(tokenizer, "all_special_ids", None)
    if all_spec is not None:
        for tid in all_spec:
            if isinstance(tid, int) and tid >= 0:
                special_ids.add(tid)

    for attr in (
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
        "sep_token_id",
        "cls_token_id",
    ):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int) and val >= 0:
            special_ids.add(val)

    added_dec = getattr(tokenizer, "added_tokens_decoder", None)
    if isinstance(added_dec, dict):
        for tid, tok_obj in added_dec.items():
            if getattr(tok_obj, "special", False) and isinstance(tid, int) and tid >= 0:
                special_ids.add(tid)

    if hasattr(tokenizer, "convert_tokens_to_ids") and callable(tokenizer.convert_tokens_to_ids):
        unk_id = getattr(tokenizer, "unk_token_id", None)
        unk_tok = getattr(tokenizer, "unk_token", None)
        for tok_str in KNOWN_CONTROL_TOKEN_STRINGS:
            try:
                tid = tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0:
                    if unk_id is None or tid != unk_id or tok_str == unk_tok:
                        special_ids.add(tid)
            except Exception:
                continue

    return special_ids


def match_lexical_concept_vector(
    prompt_text: Optional[str],
    keyword_patches: Dict[str, np.ndarray],
) -> Optional[np.ndarray]:
    """
    Inspect `prompt_text` for matching concept terms in `keyword_patches`.
    If one or more terms match, return their averaged float32 delta vector `[d_model]`;
    if zero terms match, return `None` (zero cross-topic leakage).
    """
    if not prompt_text or not keyword_patches:
        return None
    matched = [
        np.asarray(vec, dtype=np.float32)
        for term, vec in keyword_patches.items()
        if term and term in prompt_text
    ]
    if not matched:
        return None
    if len(matched) == 1:
        return matched[0]
    return np.mean(np.stack(matched, axis=0), axis=0).astype(np.float32)


def _load_tensor_dict_flexible(path: str) -> Dict[str, np.ndarray]:
    """Load `.safetensors` or legacy `.pt` tensor dictionary into float32 numpy arrays."""
    if not os.path.isfile(path):
        return {}
    ext = os.path.splitext(path)[1].lower()
    if ext == ".safetensors":
        try:
            raw = load_safetensors_numpy(path)
            return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in raw.items()}
        except Exception:
            pass
        try:
            from safetensors.torch import load_file as load_st_torch

            raw_pt = load_st_torch(path, device="cpu")
            return {
                k: np.ascontiguousarray(v.detach().cpu().float().numpy(), dtype=np.float32)
                for k, v in raw_pt.items()
            }
        except Exception:
            import mlx.core as mx

            raw_mx = mx.load(path)
            return {
                k: np.ascontiguousarray(np.array(v.astype(mx.float32)), dtype=np.float32)
                for k, v in raw_mx.items()
            }
    elif ext in (".pt", ".pth", ".bin"):
        import torch

        try:
            obj = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            return {
                str(k): np.ascontiguousarray(
                    v.detach().cpu().float().numpy() if hasattr(v, "detach") else np.asarray(v),
                    dtype=np.float32,
                )
                for k, v in obj.items()
            }
        arr = obj.detach().cpu().float().numpy() if hasattr(obj, "detach") else np.asarray(obj)
        stem = os.path.splitext(os.path.basename(path))[0]
        return {stem: np.ascontiguousarray(arr, dtype=np.float32)}
    return {}


def _normalize_layer_list(val: Any) -> List[int]:
    if val is None:
        return []
    if isinstance(val, int):
        return [val]
    if isinstance(val, (list, tuple)):
        return [int(x) for x in val]
    return parse_layers(str(val))


def load_cartridge_bundle(cartridge_dir: str) -> CartridgeRuntimeConfig:
    """
    Universal Cartridge loader supporting both:
      - **v1** cartridges (`manifest.json` without `version`, `style_vector.safetensors`/`.pt`,
        `global_concept1_vector.safetensors`/`.pt`, `keyword_patch`, `logic_prompt`)
      - **v2.0** cartridges (`version: "2.0"`, `style.type == "sae_soft_clamp"`,
        `style_sae_slice.safetensors`, `concept.mode == "lexical_match_only"`, `logic_prompt.safetensors`).
    """
    if not os.path.isdir(cartridge_dir):
        raise FileNotFoundError(f"Cartridge directory not found: {cartridge_dir}")

    manifest_path = os.path.join(cartridge_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"manifest.json not found in {cartridge_dir}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest: Dict[str, Any] = json.load(f)

    version = str(manifest.get("version", "1.0")).strip()
    name = str(manifest.get("name", os.path.basename(cartridge_dir)))
    base_model = str(manifest.get("base_model", ""))
    legacy_layers = manifest.get("layers") or {}

    cfg = CartridgeRuntimeConfig(
        name=name,
        version=version,
        base_model=base_model,
        cartridge_dir=cartridge_dir,
        manifest=manifest,
    )

    # --- 1. Style Resolution ---
    style_meta = manifest.get("style") if isinstance(manifest.get("style"), dict) else {}
    if style_meta:
        s_layers = _normalize_layer_list(
            style_meta.get("layers")
            if "layers" in style_meta
            else style_meta.get("layer", legacy_layers.get("style"))
        )
    else:
        s_layers = _normalize_layer_list(legacy_layers.get("style"))
    cfg.style_layers = s_layers

    style_type_raw = str(style_meta.get("type", "")).strip().lower()
    sae_slice_rel = style_meta.get("file", "style_sae_slice.safetensors")
    sae_slice_path = os.path.join(cartridge_dir, sae_slice_rel)

    if style_type_raw == "sae_soft_clamp" or (
        not style_type_raw and version.startswith("2") and os.path.isfile(sae_slice_path)
    ):
        slice_dict = load_sae_slice_safetensors(sae_slice_path)
        cfg.style_type = "sae_soft_clamp"
        cfg.W_enc_slice = slice_dict["W_enc_slice"]
        cfg.W_dec_slice = slice_dict["W_dec_slice"]
        cfg.b_enc_slice = slice_dict["b_enc_slice"]
        cfg.theta_slice = slice_dict["theta_slice"]
        cfg.target_levels = slice_dict["target_levels"]
        cfg.feature_indices = slice_dict["feature_indices"]
        cfg.style_coeff = float(
            style_meta.get("default_alpha", style_meta.get("alpha", style_meta.get("default_coeff", 1.0)))
        )
        cfg.beta = float(style_meta.get("beta", 4.0))
        cfg.max_delta_ratio = float(style_meta.get("max_delta_ratio", 0.25))
        cfg.clamp_prefill_mode = str(style_meta.get("clamp_prefill_mode", "non_special"))
    else:
        # Check v1 / RepE style vector (.safetensors or .pt)
        rep_file = style_meta.get("file")
        rep_candidates = (
            [rep_file] if rep_file else ["style_vector.safetensors", "style_vector.pt"]
        )
        for cand in rep_candidates:
            cand_path = os.path.join(cartridge_dir, cand)
            if os.path.isfile(cand_path):
                td = _load_tensor_dict_flexible(cand_path)
                vec = td.get("style_vector")
                if vec is None and td:
                    vec = next(iter(td.values()))
                if vec is not None:
                    cfg.style_type = "repe_vector"
                    cfg.style_vector = vec.reshape(-1)
                    cfg.style_coeff = float(style_meta.get("default_coeff", 0.5))
                    break

    # --- 2. Concept Resolution ---
    concept_meta = manifest.get("concept") if isinstance(manifest.get("concept"), dict) else {}
    if concept_meta:
        c_layers = _normalize_layer_list(
            concept_meta.get("layers")
            if "layers" in concept_meta
            else concept_meta.get("layer", legacy_layers.get("concept"))
        )
    else:
        c_layers = _normalize_layer_list(legacy_layers.get("concept"))
    cfg.concept_layers = c_layers
    cfg.concept_coeff = float(concept_meta.get("default_coeff", concept_meta.get("coeff", 0.5)))

    kp_rel = concept_meta.get("file", "keyword_patch.safetensors")
    for kp_cand in ([kp_rel] if "file" in concept_meta else ["keyword_patch.safetensors", "keyword_patch.pt"]):
        kp_path = os.path.join(cartridge_dir, kp_cand)
        if os.path.isfile(kp_path):
            cfg.keyword_patches = {
                k: v.reshape(-1) for k, v in _load_tensor_dict_flexible(kp_path).items()
            }
            break

    for gc_cand in ("global_concept1_vector.safetensors", "global_concept1_vector.pt"):
        gc_path = os.path.join(cartridge_dir, gc_cand)
        if os.path.isfile(gc_path):
            td = _load_tensor_dict_flexible(gc_path)
            gvec = td.get("global_concept1_vector")
            if gvec is None and td:
                gvec = next(iter(td.values()))
            if gvec is not None:
                cfg.global_concept_vector = gvec.reshape(-1)
                break

    if "mode" in concept_meta:
        cfg.concept_mode = str(concept_meta["mode"]).strip().lower()
    elif version.startswith("2"):
        cfg.concept_mode = "lexical_match_only"
    elif cfg.global_concept_vector is not None:
        cfg.concept_mode = "global_vector"
    elif cfg.keyword_patches:
        cfg.concept_mode = "lexical_match_only"
    else:
        cfg.concept_mode = "none"

    # --- 3. Logic Soft Prompt Resolution ---
    logic_meta = manifest.get("logic") if isinstance(manifest.get("logic"), dict) else {}
    cfg.logic_coeff = float(logic_meta.get("default_coeff", logic_meta.get("coeff", 1.0)))
    lp_rel = logic_meta.get("file", "logic_prompt.safetensors")
    for lp_cand in ([lp_rel] if "file" in logic_meta else ["logic_prompt.safetensors", "logic_prompt.pt"]):
        lp_path = os.path.join(cartridge_dir, lp_cand)
        if os.path.isfile(lp_path):
            td = _load_tensor_dict_flexible(lp_path)
            lvec = td.get("logic_prompt")
            if lvec is None and td:
                lvec = next(iter(td.values()))
            if lvec is not None:
                cfg.logic_prompt = lvec
                break

    return cfg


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
        special_token_ids: Optional[Iterable[int]] = None,
    ) -> None:
        """Attach Style, Concept, and Logic runtime hooks to `model`."""

    @abstractmethod
    def remove_hooks(self, model: Optional[Any] = None) -> None:
        """Cleanly remove all active hooks and restore original module/class methods."""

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
    ) -> str:
        """Generate text with optional `cartridge` attached and guaranteed cleanup in `finally`."""

    def prepare_token_ids_with_logic(
        self,
        token_ids: List[int],
        config: Optional[CartridgeRuntimeConfig],
        tokenizer: Optional[Any] = None,
        logic_coeff: Optional[float] = None,
    ) -> List[int]:
        """Prepend `num_soft_tokens` dummy token IDs when `config.logic_prompt` is active."""
        if config is None or config.logic_prompt is None:
            return list(token_ids)
        l_coeff = config.logic_coeff if logic_coeff is None else float(logic_coeff)
        if l_coeff <= 0.0:
            return list(token_ids)
        num_soft = int(config.logic_prompt.shape[0])
        pad_id = 0
        if tokenizer is not None:
            cand = getattr(tokenizer, "pad_token_id", None)
            if isinstance(cand, int) and cand >= 0:
                pad_id = cand
        return [pad_id] * num_soft + list(token_ids)
