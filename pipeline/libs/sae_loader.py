"""
Cross-platform Pretrained Sparse Autoencoder (SAE) Loader, Sub-dictionary Slicer & Sensitizer.

Supports off-the-shelf pretrained SAEs with ZERO dependency on `sae_lens`:
  1. Official `Qwen-Scope` `.pt` dictionaries (`layer{L}.sae.pt`, `Qwen/SAE-Res-*`):
     Keys `W_enc [d_sae, d_model]`, `W_dec [d_model, d_sae]`, `b_enc [d_sae]`, `b_dec [d_model]`,
     `sae_type="topk"` with `top_k` auto-inferred from `L0_(\\d+)` / `topk(\\d+)` (default 50).
  2. `Gemma Scope` / `PP-MSAE` / generic `.safetensors` and `.npz` checkpoints:
     Automatically parses companion `_config.json` / `.safetensors` header metadata for
     `apply_b_dec_to_input`, `d_content`, `d_coarse`, `level`, and `theta_solidified`,
     normalizes transposed weights (`W_enc [d_model, d_sae]` -> `[d_sae, d_model]`,
     `W_dec [d_sae, d_model]` -> `[d_model, d_sae]`), and JumpReLU `threshold` / `theta`.
  3. Exact offline single-polarity (`slice_subdictionary`) & bidirectional (`slice_bidirectional_subdictionary`)
     sub-dictionary slicing with unit-norm decoder columns, conditional `-W_enc_slice @ b_dec` centering fold,
     strict `PP-MSAE B_delta` guard for Cognition/Concept/Logic/Worldview/Mood slices, and False Free Will v2
     neutral quantile (`q85_neutral`) + threshold sensitivity (`sensitivity_G`) calibration.
"""

import json
import logging
import os
import re
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file as load_safetensors_numpy
from safetensors.numpy import save_file as save_safetensors_numpy

try:
    from pipeline.libs.hf_resolver import (
        default_hf_cache_roots,
        iter_hf_repo_snapshot_dirs,
    )
except ImportError:
    from .hf_resolver import (  # type: ignore
        default_hf_cache_roots,
        iter_hf_repo_snapshot_dirs,
    )

logger = logging.getLogger("sae_loader")

_TOPK_PATH_PATTERN = re.compile(r"(?:L0_|topk[_-]?|k=)(\d+)", re.IGNORECASE)

REQUIRED_SLICE_KEYS = (
    "W_enc_slice",
    "W_dec_slice",
    "b_enc_slice",
    "theta_slice",
    "target_levels",
    "feature_indices",
)

_INTEGER_SLICE_KEYS = frozenset({"feature_indices", "pos_indices", "neg_indices"})

_B_CONTENT_GUARDED_ROLES = frozenset({"cognition", "concept", "logic", "worldview", "mood"})

_SAE_DIR_CONFIG_KEYS = frozenset(
    {
        "d_sae",
        "apply_b_dec_to_input",
        "k_total",
        "theta_solidified",
        "d_content",
        "d_coarse",
        "top_k",
    }
)


def infer_top_k_from_path(path_or_repo: str) -> Optional[int]:
    """Extract `top_k` / `L0` integer from repo ID or file path (e.g. `L0_50`, `topk64`)."""
    if not path_or_repo:
        return None
    matches = _TOPK_PATH_PATTERN.findall(path_or_repo)
    if matches:
        val = int(matches[-1])
        if val > 0:
            return val
    return None


def _parse_optional_bool(val: Any) -> Optional[bool]:
    """Parse boolean or string `'true'/'false'` values into `Optional[bool]`."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, np.integer)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "on"):
            return True
        if s in ("false", "0", "no", "off"):
            return False
    return None


def _infer_default_apply_b_dec(path_or_repo: str, resolved_file: str) -> Optional[bool]:
    """
    Infer default `apply_b_dec_to_input` when omitted by checkpoint or companion metadata.

    Official `Qwen-Scope` checkpoints (`Qwen/SAE-Res-*` / `models--Qwen--SAE-Res-*`)
    encode raw residual activations directly (`apply_b_dec_to_input=False`), whereas
    generic/Gemma-style checkpoints without metadata keep `apply_b_dec_to_input=True`.
    """
    for candidate in (path_or_repo or "", resolved_file or ""):
        norm = str(candidate).replace("\\", "/").lower()
        if "qwen/sae-res-" in norm or "models--qwen--sae-res-" in norm:
            return False
    return None


def _has_explicit_apply_b_dec(
    raw_dict: Any,
    companion_config: Optional[Dict[str, Any]],
) -> bool:
    """Return True if `raw_dict` (top-level or nested cfg) or `companion_config` specifies `apply_b_dec_to_input`."""
    if isinstance(raw_dict, dict):
        if (
            "apply_b_dec_to_input" in raw_dict
            and _parse_optional_bool(raw_dict["apply_b_dec_to_input"]) is not None
        ):
            return True
        for cfg_key in ("cfg", "config", "hyperparameters"):
            cfg_obj = raw_dict.get(cfg_key)
            if (
                isinstance(cfg_obj, dict)
                and "apply_b_dec_to_input" in cfg_obj
                and _parse_optional_bool(cfg_obj["apply_b_dec_to_input"]) is not None
            ):
                return True
    if (
        isinstance(companion_config, dict)
        and "apply_b_dec_to_input" in companion_config
        and _parse_optional_bool(companion_config["apply_b_dec_to_input"]) is not None
    ):
        return True
    return False


def _parse_optional_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, float):
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if s and (s.isdigit() or (s.startswith("-") and s[1:].isdigit())):
            return int(s)
    return None


def _read_json_dict(path: str) -> Optional[Dict[str, Any]]:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except Exception as e:
        logger.debug(f"Could not parse JSON config '{path}': {e}")
    return None


def _discover_companion_sae_config(resolved_file: str) -> Dict[str, Any]:
    """
    Inspect companion JSON configs and `.safetensors` header metadata for an SAE checkpoint.

    Checks (from lowest to highest priority):
      1. `<dir>/config.json` (only if it contains SAE keys such as `d_sae`, `apply_b_dec_to_input`,
         `k_total`, `theta_solidified`)
      2. `<dir>/sae_config.json` (only if it contains SAE keys)
      3. `.safetensors` header metadata via `safetensors.safe_open`
      4. `<stem>.config.json`
      5. `<stem>_config.json`
    """
    if not resolved_file:
        return {}

    merged: Dict[str, Any] = {}
    parent_dir = os.path.dirname(os.path.abspath(resolved_file))
    stem, ext = os.path.splitext(resolved_file)

    # 1 & 2. Directory-level SAE config files (only if dict contains SAE-specific keys)
    for dir_cfg_name in ("config.json", "sae_config.json"):
        dir_cfg = _read_json_dict(os.path.join(parent_dir, dir_cfg_name))
        if dir_cfg is not None and any(k in dir_cfg for k in _SAE_DIR_CONFIG_KEYS):
            merged.update(dir_cfg)

    # 3. Embedded safetensors header metadata
    if ext.lower() == ".safetensors" and os.path.isfile(resolved_file):
        try:
            with safe_open(resolved_file, framework="np") as st_f:
                st_meta = st_f.metadata()
            if isinstance(st_meta, dict):
                for k, v in st_meta.items():
                    if k not in merged or merged[k] is None:
                        merged[k] = v
                    else:
                        merged[k] = v
        except Exception as e:
            logger.debug(f"Could not read safetensors metadata from '{resolved_file}': {e}")

    # 4 & 5. Stem-specific companion config files
    stem_candidates = [f"{stem}.config.json", f"{stem}_config.json"]
    if stem.endswith(".sae"):
        base_stem = stem[: -len(".sae")]
        stem_candidates = [
            f"{base_stem}.config.json",
            f"{base_stem}_config.json",
        ] + stem_candidates

    for cand_path in stem_candidates:
        comp = _read_json_dict(cand_path)
        if comp is not None:
            merged.update(comp)

    return merged


def _to_float32_numpy(arr: Any) -> np.ndarray:
    """Convert numpy array, torch.Tensor (including bf16), or mlx.core.array to float32 ndarray."""
    if isinstance(arr, np.ndarray):
        return np.ascontiguousarray(arr, dtype=np.float32)

    cls_module = type(arr).__module__
    if cls_module.startswith("torch"):
        return np.ascontiguousarray(arr.detach().cpu().float().numpy(), dtype=np.float32)
    if cls_module.startswith("mlx"):
        import mlx.core as mx

        return np.ascontiguousarray(np.array(arr.astype(mx.float32)), dtype=np.float32)

    return np.ascontiguousarray(np.asarray(arr, dtype=np.float32), dtype=np.float32)


def _lookup_key(mapping: Dict[str, Any], candidates: Sequence[str]) -> Optional[Any]:
    for key in candidates:
        if key in mapping:
            return mapping[key]
    lower_map = {k.lower(): v for k, v in mapping.items()}
    for key in candidates:
        if key.lower() in lower_map:
            return lower_map[key.lower()]
    return None


def _load_safetensors_any_dtype(path: str) -> Dict[str, np.ndarray]:
    """Load `.safetensors` to float32 numpy, falling back to torch/mlx if tensors are bfloat16."""
    try:
        raw = load_safetensors_numpy(path)
        return {k: _to_float32_numpy(v) for k, v in raw.items()}
    except Exception:
        pass

    try:
        from safetensors.torch import load_file as load_safetensors_torch

        raw_pt = load_safetensors_torch(path, device="cpu")
        return {k: _to_float32_numpy(v) for k, v in raw_pt.items()}
    except Exception:
        pass

    import mlx.core as mx

    raw_mx = mx.load(path)
    return {k: _to_float32_numpy(v) for k, v in raw_mx.items()}


_default_hf_cache_roots = default_hf_cache_roots


def _resolve_sae_file(
    path_or_repo: str,
    layer: Optional[int] = None,
    filename: Optional[str] = None,
    local_files_only: bool = False,
    cache_dir: Optional[str] = None,
) -> str:
    """Resolve local file, local directory, or HuggingFace Hub repo to a concrete weight file."""
    if os.path.isfile(path_or_repo):
        return path_or_repo

    candidate_names: List[str] = []
    if filename:
        candidate_names.append(filename)
    if layer is not None:
        candidate_names.extend(
            [
                f"layer{layer}.sae.pt",
                f"layer_{layer}.sae.pt",
                f"layers.{layer}.sae.pt",
                f"layer{layer}.safetensors",
                f"layer_{layer}.safetensors",
                f"layer_{layer}/sae.safetensors",
                f"layer_{layer}/params.npz",
                f"layer{layer}/params.npz",
                f"layers.{layer}/sae.safetensors",
            ]
        )
    candidate_names.extend(
        [
            "sae.safetensors",
            "sae_weights.safetensors",
            "params.npz",
            "sae.pt",
        ]
    )

    if os.path.isdir(path_or_repo):
        for rel in candidate_names:
            full = os.path.join(path_or_repo, rel)
            if os.path.isfile(full):
                return full
        # Fallback: single weight file inside directory
        weight_files = [
            os.path.join(path_or_repo, f)
            for f in sorted(os.listdir(path_or_repo))
            if f.endswith((".pt", ".safetensors", ".npz"))
        ]
        if len(weight_files) == 1:
            return weight_files[0]
        raise FileNotFoundError(
            f"Could not locate SAE weight file in directory '{path_or_repo}' (layer={layer}, filename={filename})."
        )

    # Check local HuggingFace Hub cache directories before hitting huggingface_hub network/cache APIs
    if cache_dir is None:
        for sdir in iter_hf_repo_snapshot_dirs(path_or_repo):
            for rel in candidate_names:
                full = os.path.join(sdir, rel)
                if os.path.isfile(full):
                    return full
            if layer is not None:
                pat = re.compile(rf"(?:^|/|_|layer|\.)0*{layer}(?:\D|$)", re.IGNORECASE)
                for dirpath, _, filenames in os.walk(sdir):
                    for fn in sorted(filenames):
                        if fn.endswith((".pt", ".safetensors", ".npz")):
                            rel_p = os.path.relpath(os.path.join(dirpath, fn), sdir)
                            if pat.search(rel_p):
                                return os.path.join(dirpath, fn)

    # Treat as HuggingFace Hub repo_id
    from huggingface_hub import hf_hub_download, list_repo_files

    tried_errors = []
    # Try direct candidate download first when filename or layer is known
    direct_candidates = [filename] if filename else candidate_names[:6]
    for cand in direct_candidates:
        if not cand:
            continue
        try:
            return hf_hub_download(
                repo_id=path_or_repo,
                filename=cand,
                local_files_only=local_files_only,
                cache_dir=cache_dir,
            )
        except Exception as e:
            tried_errors.append(f"{cand}: {e}")

    # Fallback: inspect repo file listing to match layer pattern
    try:
        repo_files = list_repo_files(repo_id=path_or_repo)
        matched = []
        for rf in repo_files:
            if not rf.endswith((".pt", ".safetensors", ".npz")):
                continue
            if layer is not None:
                pat = re.compile(rf"(?:^|/|_|layer|\.)0*{layer}(?:\D|$)", re.IGNORECASE)
                if pat.search(rf):
                    matched.append(rf)
            else:
                matched.append(rf)
        if matched:
            chosen = sorted(matched, key=len)[0]
            return hf_hub_download(
                repo_id=path_or_repo,
                filename=chosen,
                local_files_only=local_files_only,
                cache_dir=cache_dir,
            )
    except Exception as e:
        tried_errors.append(f"list_repo_files: {e}")

    raise FileNotFoundError(
        f"Failed to resolve SAE weights from '{path_or_repo}' (layer={layer}, filename={filename}). "
        f"Details: {'; '.join(tried_errors[:3])}"
    )


def calibrate_neutral_q85_and_sensitivity_G(
    pre_acts_neutral: np.ndarray,
    feature_indices: Sequence[int],
    theta_base: Sequence[float],
    quantile: float = 0.85,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calibrate neutral pre-activation quantile `q_neutral` (e.g., 85th percentile, which may lawfully
    be negative due to negative SAE `b_enc`) and non-negative threshold sensitivity `G`:
        `G = max(theta_base - q_neutral, 0.0)`
    """
    idx = np.asarray(feature_indices, dtype=np.int64).reshape(-1)
    theta_arr = np.asarray(theta_base, dtype=np.float32).reshape(-1)
    if theta_arr.shape[0] != idx.shape[0]:
        raise ValueError(
            f"theta_base length ({theta_arr.shape[0]}) must match feature_indices ({idx.shape[0]})."
        )
    if idx.size == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    pre_arr = np.asarray(pre_acts_neutral, dtype=np.float32)
    pre_2d = pre_arr.reshape(-1, pre_arr.shape[-1])
    if pre_2d.shape[0] == 0:
        q_neutral = np.zeros(idx.shape[0], dtype=np.float32)
    else:
        q_neutral = np.quantile(pre_2d[:, idx], float(quantile), axis=0).astype(np.float32)

    G = np.maximum(theta_arr - q_neutral, 0.0).astype(np.float32)
    return np.ascontiguousarray(q_neutral, dtype=np.float32), np.ascontiguousarray(G, dtype=np.float32)


class PretrainedSAE:
    """
    Framework-agnostic off-the-shelf Pretrained SAE container supporting canonical encoding
    and exact sub-dictionary slicing for runtime Soft Clamping & v2.1 Threshold-Band Clamping.

    Canonical internal shapes:
        - `W_enc`: `[d_sae, d_model]` (float32)
        - `W_dec`: `[d_model, d_sae]` (float32)
        - `b_enc`: `[d_sae]` (float32)
        - `b_dec`: `[d_model]` (float32)
        - `threshold`: `Optional[[d_sae]]` (float32)
    """

    def __init__(
        self,
        W_enc: np.ndarray,
        W_dec: np.ndarray,
        b_enc: Optional[np.ndarray] = None,
        b_dec: Optional[np.ndarray] = None,
        threshold: Optional[np.ndarray] = None,
        sae_type: Optional[str] = None,
        top_k: int = 0,
        apply_b_dec_to_input: bool = True,
        source_path: str = "",
        d_content: int = 0,
        d_coarse: int = 0,
        level: str = "",
        theta_solidified: bool = False,
    ):
        self.W_enc = _to_float32_numpy(W_enc)
        self.W_dec = _to_float32_numpy(W_dec)
        if self.W_enc.ndim != 2 or self.W_dec.ndim != 2:
            raise ValueError(
                f"Expected 2D W_enc and W_dec, got {self.W_enc.shape} and {self.W_dec.shape}"
            )

        self.d_sae, self.d_model = self.W_enc.shape
        if self.W_dec.shape != (self.d_model, self.d_sae):
            raise ValueError(
                f"Canonical shape mismatch: W_enc is {self.W_enc.shape} ([d_sae, d_model]), "
                f"expected W_dec {(self.d_model, self.d_sae)}, got {self.W_dec.shape}"
            )

        self.b_enc = (
            _to_float32_numpy(b_enc).reshape(self.d_sae)
            if b_enc is not None
            else np.zeros(self.d_sae, dtype=np.float32)
        )
        self.b_dec = (
            _to_float32_numpy(b_dec).reshape(self.d_model)
            if b_dec is not None
            else np.zeros(self.d_model, dtype=np.float32)
        )
        self.threshold = (
            _to_float32_numpy(threshold).reshape(self.d_sae)
            if threshold is not None
            else None
        )

        self.top_k = int(top_k or 0)
        if sae_type is not None:
            sae_type_norm = sae_type.strip().lower()
        elif self.threshold is not None:
            sae_type_norm = "jumprelu"
        elif self.top_k > 0:
            sae_type_norm = "topk"
        else:
            sae_type_norm = "relu"

        if sae_type_norm not in ("jumprelu", "topk", "relu"):
            raise ValueError(f"Unsupported sae_type: {sae_type}")
        if sae_type_norm == "topk" and self.top_k <= 0:
            self.top_k = 50

        self.sae_type = sae_type_norm
        self.apply_b_dec_to_input = bool(apply_b_dec_to_input)
        self.source_path = source_path
        self.d_content = int(d_content or 0)
        self.d_coarse = int(d_coarse or 0)
        self.level = str(level or "")
        self.theta_solidified = bool(theta_solidified)

        # Lazy device caches for fast repeated encoding without re-converting weights
        self._torch_cache: Dict[str, Dict[str, Any]] = {}
        self._mlx_cache: Optional[Dict[str, Any]] = None

    @classmethod
    def from_dict(
        cls,
        raw_dict: Dict[str, Any],
        sae_type: Optional[str] = None,
        top_k: Optional[int] = None,
        d_model: Optional[int] = None,
        default_topk_if_unspecified: bool = False,
        apply_b_dec_to_input: Optional[bool] = None,
        source_path: str = "",
        companion_config: Optional[Dict[str, Any]] = None,
    ) -> "PretrainedSAE":
        """Normalize an arbitrary checkpoint dict (Qwen-Scope, Gemma-Scope, PP-MSAE, etc.) into `PretrainedSAE`."""
        comp = companion_config or {}
        state = raw_dict
        for wrapper_key in ("state_dict", "model_state_dict", "sae", "params", "weights"):
            if wrapper_key in state and isinstance(state[wrapper_key], dict):
                state = state[wrapper_key]
                break

        # Extract embedded top_k metadata if available
        inferred_k = top_k
        if inferred_k is None:
            for meta_key in ("top_k", "k", "l0"):
                if meta_key in raw_dict:
                    parsed_k = _parse_optional_int(raw_dict[meta_key])
                    if parsed_k is not None:
                        inferred_k = parsed_k
                        break
            if inferred_k is None:
                for cfg_key in ("cfg", "config", "hyperparameters"):
                    cfg_obj = raw_dict.get(cfg_key)
                    if isinstance(cfg_obj, dict):
                        for mk in ("top_k", "k", "l0"):
                            if mk in cfg_obj:
                                parsed_k = _parse_optional_int(cfg_obj[mk])
                                if parsed_k is not None:
                                    inferred_k = parsed_k
                                    break
            if inferred_k is None and comp:
                for mk in ("top_k", "k_total", "k", "l0"):
                    if mk in comp:
                        parsed_k = _parse_optional_int(comp[mk])
                        if parsed_k is not None and parsed_k > 0:
                            inferred_k = parsed_k
                            break

        w_enc_raw = _lookup_key(state, ("W_enc", "w_enc", "encoder.weight", "W_e"))
        w_dec_raw = _lookup_key(state, ("W_dec", "w_dec", "decoder.weight", "W_d"))
        if w_enc_raw is None or w_dec_raw is None:
            raise KeyError(
                f"SAE checkpoint missing W_enc / W_dec keys. Found keys: {list(state.keys())[:15]}"
            )

        W_enc = _to_float32_numpy(w_enc_raw)
        W_dec = _to_float32_numpy(w_dec_raw)

        b_enc_raw = _lookup_key(state, ("b_enc", "b_e", "encoder.bias"))
        b_dec_raw = _lookup_key(state, ("b_dec", "b_d", "decoder.bias", "b_pre"))
        b_enc = _to_float32_numpy(b_enc_raw).reshape(-1) if b_enc_raw is not None else None
        b_dec = _to_float32_numpy(b_dec_raw).reshape(-1) if b_dec_raw is not None else None

        thresh_raw = _lookup_key(state, ("threshold", "theta", "jumprelu_threshold"))
        if thresh_raw is not None:
            threshold = _to_float32_numpy(thresh_raw).reshape(-1)
        else:
            log_thresh_raw = _lookup_key(state, ("log_threshold", "log_theta"))
            threshold = (
                np.exp(_to_float32_numpy(log_thresh_raw).reshape(-1))
                if log_thresh_raw is not None
                else None
            )

        # Infer canonical (d_sae, d_model)
        comp_d_model = _parse_optional_int(comp.get("d_model"))
        if d_model is not None:
            target_d_model = int(d_model)
            target_d_sae = (
                W_enc.shape[0] if W_enc.shape[1] == target_d_model else W_enc.shape[1]
            )
        elif comp_d_model is not None and comp_d_model in W_enc.shape:
            target_d_model = int(comp_d_model)
            target_d_sae = (
                W_enc.shape[0] if W_enc.shape[1] == target_d_model else W_enc.shape[1]
            )
        elif b_enc is not None and b_dec is not None and b_enc.shape[0] != b_dec.shape[0]:
            target_d_sae = int(b_enc.shape[0])
            target_d_model = int(b_dec.shape[0])
        elif b_enc is not None and b_enc.shape[0] in W_enc.shape:
            target_d_sae = int(b_enc.shape[0])
            target_d_model = (
                int(W_enc.shape[1]) if W_enc.shape[0] == target_d_sae else int(W_enc.shape[0])
            )
        elif threshold is not None and threshold.shape[0] in W_enc.shape:
            target_d_sae = int(threshold.shape[0])
            target_d_model = (
                int(W_enc.shape[1]) if W_enc.shape[0] == target_d_sae else int(W_enc.shape[0])
            )
        else:
            # Overcomplete SAE convention: d_sae >= d_model
            target_d_sae = int(max(W_enc.shape))
            target_d_model = int(min(W_enc.shape))

        # Normalize transposed W_enc (e.g. Gemma Scope [d_model, d_sae] -> [d_sae, d_model])
        if W_enc.shape == (target_d_model, target_d_sae) and target_d_sae != target_d_model:
            W_enc = np.ascontiguousarray(W_enc.T)
        # Normalize transposed W_dec (e.g. Gemma Scope [d_sae, d_model] -> [d_model, d_sae])
        if W_dec.shape == (target_d_sae, target_d_model) and target_d_sae != target_d_model:
            W_dec = np.ascontiguousarray(W_dec.T)

        # Resolve `apply_b_dec_to_input` priority:
        #   explicit bool arg -> raw_dict["apply_b_dec_to_input"] -> companion JSON / safetensors metadata -> True
        resolved_apply_b_dec: Optional[bool] = None
        if apply_b_dec_to_input is not None:
            resolved_apply_b_dec = bool(apply_b_dec_to_input)
        elif "apply_b_dec_to_input" in raw_dict:
            resolved_apply_b_dec = _parse_optional_bool(raw_dict["apply_b_dec_to_input"])
        if resolved_apply_b_dec is None:
            for cfg_key in ("cfg", "config", "hyperparameters"):
                cfg_obj = raw_dict.get(cfg_key)
                if isinstance(cfg_obj, dict) and "apply_b_dec_to_input" in cfg_obj:
                    resolved_apply_b_dec = _parse_optional_bool(cfg_obj["apply_b_dec_to_input"])
                    if resolved_apply_b_dec is not None:
                        break
        if resolved_apply_b_dec is None and comp and "apply_b_dec_to_input" in comp:
            resolved_apply_b_dec = _parse_optional_bool(comp["apply_b_dec_to_input"])
        if resolved_apply_b_dec is None:
            resolved_apply_b_dec = True

        # Extract PP-MSAE / companion structural metadata
        d_content_val = _parse_optional_int(
            raw_dict.get("d_content") if "d_content" in raw_dict else comp.get("d_content")
        ) or 0
        d_coarse_val = _parse_optional_int(
            raw_dict.get("d_coarse") if "d_coarse" in raw_dict else comp.get("d_coarse")
        ) or 0
        level_val = str(
            raw_dict.get("level") if "level" in raw_dict else (comp.get("level") or "")
        )
        theta_solidified_val = _parse_optional_bool(
            raw_dict.get("theta_solidified")
            if "theta_solidified" in raw_dict
            else comp.get("theta_solidified")
        )
        theta_solidified_flag = bool(theta_solidified_val) if theta_solidified_val is not None else False

        comp_activation = str(comp.get("activation", raw_dict.get("activation", "")) or "").strip().lower()
        eff_sae_type = sae_type
        if eff_sae_type is None:
            if comp_activation == "jumprelu" or (theta_solidified_flag and threshold is not None):
                eff_sae_type = "jumprelu"
            elif comp_activation in ("topk", "relu"):
                eff_sae_type = comp_activation

        if inferred_k is None and threshold is None and default_topk_if_unspecified:
            inferred_k = 50

        return cls(
            W_enc=W_enc,
            W_dec=W_dec,
            b_enc=b_enc,
            b_dec=b_dec,
            threshold=threshold,
            sae_type=eff_sae_type,
            top_k=inferred_k or 0,
            apply_b_dec_to_input=resolved_apply_b_dec,
            source_path=source_path,
            d_content=d_content_val,
            d_coarse=d_coarse_val,
            level=level_val,
            theta_solidified=theta_solidified_flag,
        )

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo: str,
        layer: Optional[int] = None,
        filename: Optional[str] = None,
        sae_type: Optional[str] = None,
        top_k: Optional[int] = None,
        d_model: Optional[int] = None,
        apply_b_dec_to_input: Optional[bool] = None,
        local_files_only: bool = False,
        cache_dir: Optional[str] = None,
    ) -> "PretrainedSAE":
        """Load an off-the-shelf SAE from a local `.pt`/`.safetensors`/`.npz` file, directory, or HF repo."""
        resolved_file = _resolve_sae_file(
            path_or_repo=path_or_repo,
            layer=layer,
            filename=filename,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )

        companion_config = _discover_companion_sae_config(resolved_file)

        inferred_k = top_k
        if inferred_k is None:
            inferred_k = infer_top_k_from_path(path_or_repo) or infer_top_k_from_path(resolved_file)

        ext = os.path.splitext(resolved_file)[1].lower()
        is_pt = ext in (".pt", ".pth", ".bin")

        if is_pt:
            import torch

            try:
                raw_dict = torch.load(resolved_file, map_location="cpu", weights_only=True)
            except Exception:
                raw_dict = torch.load(resolved_file, map_location="cpu", weights_only=False)
        elif ext == ".safetensors":
            raw_dict = _load_safetensors_any_dtype(resolved_file)
        elif ext == ".npz":
            with np.load(resolved_file, allow_pickle=False) as npz_data:
                raw_dict = {k: npz_data[k] for k in npz_data.files}
        else:
            raise ValueError(f"Unsupported SAE file extension '{ext}' for {resolved_file}")

        inferred_apply_b_dec = apply_b_dec_to_input
        if inferred_apply_b_dec is None and not _has_explicit_apply_b_dec(
            raw_dict, companion_config
        ):
            inferred_apply_b_dec = _infer_default_apply_b_dec(path_or_repo, resolved_file)

        return cls.from_dict(
            raw_dict=raw_dict,
            sae_type=sae_type,
            top_k=inferred_k,
            d_model=d_model,
            default_topk_if_unspecified=is_pt,
            apply_b_dec_to_input=inferred_apply_b_dec,
            source_path=resolved_file,
            companion_config=companion_config,
        )

    def _encode_chunk_numpy(self, x_chunk: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x_f32 = np.asarray(x_chunk, dtype=np.float32)
        x_centered = x_f32 - self.b_dec if self.apply_b_dec_to_input else x_f32
        pre_acts = x_centered @ self.W_enc.T + self.b_enc

        if self.sae_type == "jumprelu" and self.threshold is not None:
            f = np.maximum(pre_acts, 0.0) * (pre_acts > self.threshold).astype(np.float32)
        elif self.sae_type == "topk":
            k = min(self.top_k, self.d_sae)
            f = np.zeros_like(pre_acts, dtype=np.float32)
            if k >= self.d_sae:
                f = np.maximum(pre_acts, 0.0)
            elif k > 0 and pre_acts.shape[0] > 0:
                top_idx = np.argpartition(pre_acts, -k, axis=-1)[:, -k:]
                rows = np.arange(pre_acts.shape[0])[:, None]
                f[rows, top_idx] = np.maximum(pre_acts[rows, top_idx], 0.0)
        else:
            f = np.maximum(pre_acts, 0.0)

        return f, pre_acts

    def _encode_chunk_torch(self, x_chunk: Any) -> Tuple[Any, Any]:
        import torch
        import torch.nn.functional as F

        dev_key = str(x_chunk.device)
        if dev_key not in self._torch_cache:
            cache: Dict[str, Any] = {
                "W_enc": torch.from_numpy(self.W_enc).to(device=x_chunk.device, dtype=torch.float32),
                "b_enc": torch.from_numpy(self.b_enc).to(device=x_chunk.device, dtype=torch.float32),
                "b_dec": torch.from_numpy(self.b_dec).to(device=x_chunk.device, dtype=torch.float32),
            }
            if self.threshold is not None:
                cache["threshold"] = torch.from_numpy(self.threshold).to(
                    device=x_chunk.device, dtype=torch.float32
                )
            self._torch_cache[dev_key] = cache
        params = self._torch_cache[dev_key]

        with torch.no_grad():
            x_f32 = x_chunk.to(dtype=torch.float32)
            x_centered = x_f32 - params["b_dec"] if self.apply_b_dec_to_input else x_f32
            pre_acts = F.linear(x_centered, params["W_enc"], params["b_enc"])

            if self.sae_type == "jumprelu" and "threshold" in params:
                f = F.relu(pre_acts) * (pre_acts > params["threshold"]).to(torch.float32)
            elif self.sae_type == "topk":
                k = min(self.top_k, self.d_sae)
                if k >= self.d_sae:
                    f = F.relu(pre_acts)
                else:
                    vals, idx = torch.topk(pre_acts, k=k, dim=-1)
                    f = torch.zeros_like(pre_acts)
                    f.scatter_(-1, idx, F.relu(vals))
            else:
                f = F.relu(pre_acts)

        return f, pre_acts

    def _encode_chunk_mlx(self, x_chunk: Any) -> Tuple[Any, Any]:
        import mlx.core as mx

        if self._mlx_cache is None:
            cache: Dict[str, Any] = {
                "W_enc_T": mx.array(np.ascontiguousarray(self.W_enc.T), dtype=mx.float32),
                "b_enc": mx.array(self.b_enc, dtype=mx.float32),
                "b_dec": mx.array(self.b_dec, dtype=mx.float32),
            }
            if self.threshold is not None:
                cache["threshold"] = mx.array(self.threshold, dtype=mx.float32)
            self._mlx_cache = cache
        params = self._mlx_cache

        x_f32 = x_chunk.astype(mx.float32)
        x_centered = x_f32 - params["b_dec"] if self.apply_b_dec_to_input else x_f32
        pre_acts = x_centered @ params["W_enc_T"] + params["b_enc"]

        if self.sae_type == "jumprelu" and "threshold" in params:
            f = mx.maximum(pre_acts, 0.0) * (pre_acts > params["threshold"]).astype(mx.float32)
        elif self.sae_type == "topk":
            k = min(self.top_k, self.d_sae)
            if k >= self.d_sae:
                f = mx.maximum(pre_acts, 0.0)
            else:
                bsz = pre_acts.shape[0]
                part_idx = mx.argpartition(pre_acts, kth=self.d_sae - k, axis=-1)[:, -k:]
                top_vals = mx.maximum(mx.take_along_axis(pre_acts, part_idx, axis=-1), 0.0)
                row_offsets = mx.arange(bsz, dtype=mx.int32)[:, None] * self.d_sae
                flat_idx = (row_offsets + part_idx.astype(mx.int32)).reshape(-1)
                out_flat = mx.zeros((bsz * self.d_sae,), dtype=mx.float32)
                out_flat[flat_idx] = top_vals.reshape(-1)
                f = out_flat.reshape(bsz, self.d_sae)
        else:
            f = mx.maximum(pre_acts, 0.0)

        mx.eval(f, pre_acts)
        return f, pre_acts

    def encode(
        self,
        x: Any,
        batch_size: int = 512,
        return_pre_acts: bool = False,
        return_numpy: bool = False,
    ) -> Union[Any, Tuple[Any, Any]]:
        """
        Encode hidden states `x` of shape `(..., d_model)` into sparse SAE feature activations
        of shape `(..., d_sae)` in chunks of `batch_size` without OOM.

        Supports `np.ndarray`, `torch.Tensor`, and `mlx.core.array`.
        """
        orig_shape = tuple(x.shape)
        if not orig_shape or orig_shape[-1] != self.d_model:
            raise ValueError(
                f"Expected last dimension of x to match d_model={self.d_model}, got shape {orig_shape}"
            )

        leading_shape = orig_shape[:-1]
        n_tokens = int(np.prod(leading_shape)) if leading_shape else 1
        cls_module = type(x).__module__

        if cls_module.startswith("torch"):
            import torch

            x_2d = x.reshape(n_tokens, self.d_model)
            f_chunks, pre_chunks = [], []
            for start in range(0, n_tokens, batch_size):
                fc, pc = self._encode_chunk_torch(x_2d[start : start + batch_size])
                if return_numpy:
                    f_chunks.append(fc.cpu().numpy())
                    if return_pre_acts:
                        pre_chunks.append(pc.cpu().numpy())
                else:
                    f_chunks.append(fc)
                    if return_pre_acts:
                        pre_chunks.append(pc)
            if return_numpy:
                f_out = np.concatenate(f_chunks, axis=0).reshape(*leading_shape, self.d_sae)
                if return_pre_acts:
                    p_out = np.concatenate(pre_chunks, axis=0).reshape(*leading_shape, self.d_sae)
                    return f_out, p_out
                return f_out
            f_out_pt = torch.cat(f_chunks, dim=0).reshape(*leading_shape, self.d_sae)
            if return_pre_acts:
                p_out_pt = torch.cat(pre_chunks, dim=0).reshape(*leading_shape, self.d_sae)
                return f_out_pt, p_out_pt
            return f_out_pt

        if cls_module.startswith("mlx"):
            import mlx.core as mx

            x_2d = x.reshape(n_tokens, self.d_model)
            f_chunks_mx, pre_chunks_mx = [], []
            for start in range(0, n_tokens, batch_size):
                fc, pc = self._encode_chunk_mlx(x_2d[start : start + batch_size])
                if return_numpy:
                    f_chunks_mx.append(np.array(fc))
                    if return_pre_acts:
                        pre_chunks_mx.append(np.array(pc))
                else:
                    f_chunks_mx.append(fc)
                    if return_pre_acts:
                        pre_chunks_mx.append(pc)
            if return_numpy:
                f_out = np.concatenate(f_chunks_mx, axis=0).reshape(*leading_shape, self.d_sae)
                if return_pre_acts:
                    p_out = np.concatenate(pre_chunks_mx, axis=0).reshape(*leading_shape, self.d_sae)
                    return f_out, p_out
                return f_out
            f_out_m = mx.concatenate(f_chunks_mx, axis=0).reshape(*leading_shape, self.d_sae)
            mx.eval(f_out_m)
            if return_pre_acts:
                p_out_m = mx.concatenate(pre_chunks_mx, axis=0).reshape(*leading_shape, self.d_sae)
                mx.eval(p_out_m)
                return f_out_m, p_out_m
            return f_out_m

        # Default: NumPy float32 path
        x_np = np.asarray(x, dtype=np.float32).reshape(n_tokens, self.d_model)
        f_chunks_np, pre_chunks_np = [], []
        for start in range(0, n_tokens, batch_size):
            fc, pc = self._encode_chunk_numpy(x_np[start : start + batch_size])
            f_chunks_np.append(fc)
            if return_pre_acts:
                pre_chunks_np.append(pc)
        f_out_np = np.concatenate(f_chunks_np, axis=0).reshape(*leading_shape, self.d_sae)
        if return_pre_acts:
            p_out_np = np.concatenate(pre_chunks_np, axis=0).reshape(*leading_shape, self.d_sae)
            return f_out_np, p_out_np
        return f_out_np

    def encode_chunks(
        self,
        x: Any,
        batch_size: int = 512,
    ) -> Iterator[np.ndarray]:
        """Yield float32 numpy sparse activation chunks `[B, d_sae]` with bounded memory."""
        cls_module = type(x).__module__
        n_tokens = x.shape[0]
        for start in range(0, n_tokens, batch_size):
            chunk = x[start : start + batch_size]
            if cls_module.startswith("torch"):
                fc, _ = self._encode_chunk_torch(chunk)
                yield fc.cpu().numpy()
            elif cls_module.startswith("mlx"):
                fc, _ = self._encode_chunk_mlx(chunk)
                yield np.array(fc)
            else:
                fc, _ = self._encode_chunk_numpy(chunk)
                yield fc

    def calibrate_empirical_thresholds(
        self,
        sparse_acts: np.ndarray,
        feature_indices: Sequence[int],
        quantile: float = 0.10,
    ) -> np.ndarray:
        """
        Estimate per-feature gating thresholds `theta_i` for TopK SAEs from positive activations
        `f[:, idx] > 0` (e.g. 10th percentile of active values when the feature enters global Top-K).
        """
        idx = np.asarray(feature_indices, dtype=np.int64)
        if self.threshold is not None:
            return self.threshold[idx].astype(np.float32).copy()

        acts_2d = np.asarray(sparse_acts, dtype=np.float32).reshape(-1, sparse_acts.shape[-1])
        thetas = np.zeros(len(idx), dtype=np.float32)
        for pos, feat_id in enumerate(idx):
            col = acts_2d[:, feat_id]
            active_vals = col[col > 0.0]
            if active_vals.size > 0:
                thetas[pos] = float(np.quantile(active_vals, quantile))
        return thetas

    def calibrate_band_widths(
        self,
        pre_acts: np.ndarray,
        feature_indices: Sequence[int],
        band_sigma: float = 1.0,
        min_bw: float = 0.05,
    ) -> np.ndarray:
        """
        Calibrate per-feature threshold-band widths from pre-activation standard deviations:
            `band_width = max(band_sigma * std(pre_acts[:, idx]), min_bw)`
        """
        idx = np.asarray(feature_indices, dtype=np.int64).reshape(-1)
        if idx.size == 0:
            return np.zeros((0,), dtype=np.float32)
        pre_2d = np.asarray(pre_acts, dtype=np.float32).reshape(-1, pre_acts.shape[-1])
        if pre_2d.shape[0] == 0:
            return np.full(idx.shape[0], float(min_bw), dtype=np.float32)
        stds = np.std(pre_2d[:, idx], axis=0)
        return np.maximum(float(band_sigma) * stds, float(min_bw)).astype(np.float32)

    def calibrate_neutral_q85_and_sensitivity_G(
        self,
        pre_acts_neutral: np.ndarray,
        feature_indices: Sequence[int],
        theta_base: Optional[Sequence[float]] = None,
        quantile: float = 0.85,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convenience method delegating to `calibrate_neutral_q85_and_sensitivity_G`."""
        idx = np.asarray(feature_indices, dtype=np.int64).reshape(-1)
        if theta_base is None:
            if self.threshold is None:
                raise ValueError("theta_base must be provided when SAE has no native threshold.")
            theta_eff: Sequence[float] = self.threshold[idx]
        else:
            theta_eff = theta_base
        return calibrate_neutral_q85_and_sensitivity_G(
            pre_acts_neutral=pre_acts_neutral,
            feature_indices=idx,
            theta_base=theta_eff,
            quantile=quantile,
        )

    def slice_subdictionary(
        self,
        feature_indices: Sequence[int],
        target_levels: Sequence[float],
        empirical_thresholds: Optional[Sequence[float]] = None,
        band_width_slice: Optional[Sequence[float]] = None,
        dtype: str = "float32",
        scale_stats_by_dec_norm: bool = True,
        sensitivity_G: Optional[Sequence[float]] = None,
        q85_neutral: Optional[Sequence[float]] = None,
        sensitivity_G_pos: Optional[Sequence[float]] = None,
        q85_neutral_pos: Optional[Sequence[float]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Slice `M` selected features into a compact runtime sub-dictionary.

        Mathematical invariants guaranteed:
        1. `W_dec_slice` (`[d_model, M]`) has unit-L2-norm columns (`||W_dec_slice[:, j]||_2 == 1`).
        2. Original decoder column norms `col_norms` (`[M]`) are absorbed into `W_enc_slice` and `b_enc_slice`
           (and into `theta_slice`, `target_levels`, `band_width_slice`, `q85_neutral`, and `sensitivity_G`
           when `scale_stats_by_dec_norm=True` so `theta_pos - s_t * sensitivity_G_pos` is in exact
           unit-decoder coordinates).
        3. When `self.apply_b_dec_to_input` is True, `- W_enc_slice @ b_dec` is folded offline into
           `b_enc_slice`. When `self.apply_b_dec_to_input` is False (e.g. `PP-MSAE` / `Qwen-Scope`
           on `Qwen3-8B`), `b_dec` is NEVER subtracted or folded (`pre = x @ W_enc.T + b_enc`).
        """
        idx = np.asarray(feature_indices, dtype=np.int32).reshape(-1)
        m_count = idx.shape[0]
        if m_count == 0:
            raise ValueError("feature_indices must contain at least one feature index.")

        target_arr = np.asarray(target_levels, dtype=np.float64).reshape(-1)
        if target_arr.shape[0] != m_count:
            raise ValueError(
                f"target_levels length ({target_arr.shape[0]}) must match feature_indices ({m_count})."
            )

        # Perform folding in float64 to preserve full float32 precision after subtraction
        W_enc_sub = self.W_enc[idx, :].astype(np.float64)  # [M, d_model]
        W_dec_sub = self.W_dec[:, idx].astype(np.float64)  # [d_model, M]
        b_enc_sub = self.b_enc[idx].astype(np.float64)     # [M]
        b_dec_f64 = (
            self.b_dec.astype(np.float64)
            if self.apply_b_dec_to_input
            else np.zeros(self.d_model, dtype=np.float64)
        )

        col_norms = np.maximum(np.linalg.norm(W_dec_sub, axis=0), 1e-8)  # [M]
        W_dec_slice_f64 = W_dec_sub / col_norms[None, :]                 # [d_model, M]

        # Absorb decoder column norms into encoder side
        W_enc_scaled = W_enc_sub * col_norms[:, None]                    # [M, d_model]
        b_enc_scaled = b_enc_sub * col_norms                             # [M]

        # Fold `- W_enc_scaled @ b_dec` into `b_enc_slice` ONLY when apply_b_dec_to_input is True
        b_enc_slice_f64 = b_enc_scaled - (W_enc_scaled @ b_dec_f64)      # [M]

        # Resolve and scale thresholds & target_levels
        if empirical_thresholds is not None:
            theta_raw = np.asarray(empirical_thresholds, dtype=np.float64).reshape(-1)
            if theta_raw.shape[0] != m_count:
                raise ValueError(
                    f"empirical_thresholds length ({theta_raw.shape[0]}) must match M ({m_count})."
                )
            theta_slice_f64 = theta_raw * col_norms if scale_stats_by_dec_norm else theta_raw
        elif self.threshold is not None:
            # Native JumpReLU threshold is defined in raw SAE feature units -> always scale by col_norms
            theta_slice_f64 = self.threshold[idx].astype(np.float64) * col_norms
        else:
            theta_slice_f64 = np.zeros(m_count, dtype=np.float64)

        target_slice_f64 = target_arr * col_norms if scale_stats_by_dec_norm else target_arr

        out_dtype = np.dtype(dtype)
        out: Dict[str, np.ndarray] = {
            "W_enc_slice": np.ascontiguousarray(W_enc_scaled, dtype=out_dtype),
            "W_dec_slice": np.ascontiguousarray(W_dec_slice_f64, dtype=out_dtype),
            "b_enc_slice": np.ascontiguousarray(b_enc_slice_f64, dtype=out_dtype),
            "theta_slice": np.ascontiguousarray(theta_slice_f64, dtype=out_dtype),
            "target_levels": np.ascontiguousarray(target_slice_f64, dtype=out_dtype),
            "feature_indices": np.ascontiguousarray(idx, dtype=np.int32),
        }

        if band_width_slice is not None:
            bw_raw = np.asarray(band_width_slice, dtype=np.float64).reshape(-1)
            if bw_raw.shape[0] != m_count:
                raise ValueError(
                    f"band_width_slice length ({bw_raw.shape[0]}) must match M ({m_count})."
                )
            bw_slice_f64 = bw_raw * col_norms if scale_stats_by_dec_norm else bw_raw
            out["band_width_slice"] = np.ascontiguousarray(bw_slice_f64, dtype=out_dtype)

        eff_sens = sensitivity_G if sensitivity_G is not None else sensitivity_G_pos
        if eff_sens is not None:
            g_raw = np.asarray(eff_sens, dtype=np.float64).reshape(-1)
            if g_raw.shape[0] != m_count:
                raise ValueError(
                    f"sensitivity_G length ({g_raw.shape[0]}) must match M ({m_count})."
                )
            g_scaled = g_raw * col_norms if scale_stats_by_dec_norm else g_raw
            g_f32 = np.ascontiguousarray(g_scaled, dtype=np.float32)
            out["sensitivity_G"] = g_f32
            out["sensitivity_G_pos"] = g_f32.copy()

        eff_q85 = q85_neutral if q85_neutral is not None else q85_neutral_pos
        if eff_q85 is not None:
            q_raw = np.asarray(eff_q85, dtype=np.float64).reshape(-1)
            if q_raw.shape[0] != m_count:
                raise ValueError(
                    f"q85_neutral length ({q_raw.shape[0]}) must match M ({m_count})."
                )
            q_scaled = q_raw * col_norms if scale_stats_by_dec_norm else q_raw
            q_f32 = np.ascontiguousarray(q_scaled, dtype=np.float32)
            out["q85_neutral"] = q_f32
            out["q85_neutral_pos"] = q_f32.copy()

        return out

    def slice_bidirectional_subdictionary(
        self,
        pos_indices: Sequence[int],
        target_levels_pos: Sequence[float],
        neg_indices: Optional[Sequence[int]] = None,
        empirical_thresholds_pos: Optional[Sequence[float]] = None,
        empirical_thresholds_neg: Optional[Sequence[float]] = None,
        band_width_pos: Optional[Sequence[float]] = None,
        band_width_neg: Optional[Sequence[float]] = None,
        role: str = "cognition",
        dtype: str = "float32",
        scale_stats_by_dec_norm: bool = True,
        sensitivity_G_pos: Optional[Sequence[float]] = None,
        q85_neutral_pos: Optional[Sequence[float]] = None,
        sensitivity_G: Optional[Sequence[float]] = None,
        q85_neutral: Optional[Sequence[float]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Slice positive boost and negative suppression feature sets into canonical bidirectional
        v2.1 sub-dictionary arrays.

        Enforces the PP-MSAE `B_delta` guard: raises `ValueError` if `role in
        ("cognition", "concept", "logic", "worldview", "mood")` attempts to slice indices inside
        `[d_content, d_sae)` when `0 < self.d_content < self.d_sae`.
        """
        pos_list = [int(i) for i in pos_indices]
        neg_list = [int(i) for i in neg_indices] if neg_indices is not None else []

        if not pos_list and not neg_list:
            raise ValueError("At least one of pos_indices or neg_indices must be non-empty.")

        role_norm = (role or "style").strip().lower()
        if role_norm in _B_CONTENT_GUARDED_ROLES and 0 < self.d_content < self.d_sae:
            forbidden = [i for i in (pos_list + neg_list) if self.d_content <= i < self.d_sae]
            if forbidden:
                raise ValueError(
                    f"PP-MSAE B_delta guard: role='{role}' is strictly forbidden from slicing "
                    f"B_delta indices in [{self.d_content}, {self.d_sae}): {forbidden[:5]}"
                )

        eff_sens_pos = sensitivity_G_pos if sensitivity_G_pos is not None else sensitivity_G
        eff_q85_pos = q85_neutral_pos if q85_neutral_pos is not None else q85_neutral

        out_dtype = np.dtype(dtype)
        out: Dict[str, np.ndarray] = {}

        if pos_list:
            pos_sliced = self.slice_subdictionary(
                feature_indices=pos_list,
                target_levels=target_levels_pos,
                empirical_thresholds=empirical_thresholds_pos,
                band_width_slice=band_width_pos,
                dtype=dtype,
                scale_stats_by_dec_norm=scale_stats_by_dec_norm,
                sensitivity_G=eff_sens_pos,
                q85_neutral=eff_q85_pos,
            )
            out["W_enc_pos"] = pos_sliced["W_enc_slice"]
            out["W_dec_pos"] = pos_sliced["W_dec_slice"]
            out["b_enc_pos"] = pos_sliced["b_enc_slice"]
            out["theta_pos"] = pos_sliced["theta_slice"]
            out["band_width_pos"] = pos_sliced.get(
                "band_width_slice",
                np.full(len(pos_list), 0.05, dtype=out_dtype),
            )
            out["target_levels_pos"] = pos_sliced["target_levels"]
            out["pos_indices"] = pos_sliced["feature_indices"]
            if "sensitivity_G_pos" in pos_sliced:
                out["sensitivity_G_pos"] = np.ascontiguousarray(
                    pos_sliced["sensitivity_G_pos"], dtype=np.float32
                )
            if "q85_neutral_pos" in pos_sliced:
                out["q85_neutral_pos"] = np.ascontiguousarray(
                    pos_sliced["q85_neutral_pos"], dtype=np.float32
                )
        else:
            out["W_enc_pos"] = np.zeros((0, self.d_model), dtype=out_dtype)
            out["W_dec_pos"] = np.zeros((self.d_model, 0), dtype=out_dtype)
            out["b_enc_pos"] = np.zeros((0,), dtype=out_dtype)
            out["theta_pos"] = np.zeros((0,), dtype=out_dtype)
            out["band_width_pos"] = np.zeros((0,), dtype=out_dtype)
            out["target_levels_pos"] = np.zeros((0,), dtype=out_dtype)
            out["pos_indices"] = np.zeros((0,), dtype=np.int32)

        if neg_list:
            neg_sliced = self.slice_subdictionary(
                feature_indices=neg_list,
                target_levels=np.zeros(len(neg_list), dtype=np.float64),
                empirical_thresholds=empirical_thresholds_neg,
                band_width_slice=band_width_neg,
                dtype=dtype,
                scale_stats_by_dec_norm=scale_stats_by_dec_norm,
            )
            out["W_enc_neg"] = neg_sliced["W_enc_slice"]
            out["W_dec_neg"] = neg_sliced["W_dec_slice"]
            out["b_enc_neg"] = neg_sliced["b_enc_slice"]
            out["theta_neg"] = neg_sliced["theta_slice"]
            out["band_width_neg"] = neg_sliced.get(
                "band_width_slice",
                np.full(len(neg_list), 0.05, dtype=out_dtype),
            )
            out["neg_indices"] = neg_sliced["feature_indices"]
        else:
            out["W_enc_neg"] = np.zeros((0, self.d_model), dtype=out_dtype)
            out["W_dec_neg"] = np.zeros((self.d_model, 0), dtype=out_dtype)
            out["b_enc_neg"] = np.zeros((0,), dtype=out_dtype)
            out["theta_neg"] = np.zeros((0,), dtype=out_dtype)
            out["band_width_neg"] = np.zeros((0,), dtype=out_dtype)
            out["neg_indices"] = np.zeros((0,), dtype=np.int32)

        return out


def mine_sensitized_cognition_slice(
    sae: PretrainedSAE,
    pos_acts: np.ndarray,
    neutral_acts: np.ndarray,
    *,
    layer: int,
    role: str = "concept",
    num_pos: int = 24,
    num_neg: int = 0,
    band_sigma: float = 1.0,
    neutral_quantile: float = 0.85,
    min_pos_rate: float = 0.10,
    max_neutral_rate: float = 0.15,
    min_selectivity: float = 1.8,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Offline differential feature miner & False Free Will v2 threshold sensitizer (`G_j` + `q85_neutral`).

    Enforces the PP-MSAE `B_content` partition guard (`[0, sae.d_content)`) whenever
    `0 < sae.d_content < sae.d_sae` and `role` is in `("cognition", "concept", "logic", "worldview", "mood")`.
    """
    pos_arr = np.asarray(pos_acts, dtype=np.float32)
    neu_arr = np.asarray(neutral_acts, dtype=np.float32)
    if pos_arr.ndim < 2 or pos_arr.shape[-1] != sae.d_model:
        raise ValueError(f"Expected pos_acts (..., {sae.d_model}), got {pos_arr.shape}")
    if neu_arr.ndim < 2 or neu_arr.shape[-1] != sae.d_model:
        raise ValueError(f"Expected neutral_acts (..., {sae.d_model}), got {neu_arr.shape}")

    pos_2d = pos_arr.reshape(-1, sae.d_model)
    neu_2d = neu_arr.reshape(-1, sae.d_model)
    if pos_2d.shape[0] == 0 or neu_2d.shape[0] == 0:
        raise ValueError("pos_acts and neutral_acts must contain at least one token activation.")

    role_norm = (role or "concept").strip().lower()
    if 0 < sae.d_content < sae.d_sae and role_norm in _B_CONTENT_GUARDED_ROLES:
        end_idx = int(sae.d_content)
        partition_name = "B_content"
    else:
        end_idx = int(sae.d_sae)
        partition_name = "full"

    f_pos, pre_pos = sae.encode(pos_2d, return_pre_acts=True, return_numpy=True)
    f_neu, pre_neu = sae.encode(neu_2d, return_pre_acts=True, return_numpy=True)

    if sae.threshold is not None:
        theta_full = sae.threshold[:end_idx].astype(np.float32).copy()
    else:
        theta_full = sae.calibrate_empirical_thresholds(
            np.concatenate([f_pos, f_neu], axis=0),
            np.arange(end_idx, dtype=np.int64),
            quantile=0.05,
        )

    pre_p_sub = pre_pos[:, :end_idx]
    pre_n_sub = pre_neu[:, :end_idx]
    fp = np.maximum(pre_p_sub, 0.0) * (pre_p_sub > theta_full[None, :]).astype(np.float32)
    fn = np.maximum(pre_n_sub, 0.0) * (pre_n_sub > theta_full[None, :]).astype(np.float32)

    mean_fp = np.mean(fp, axis=0)
    mean_fn = np.mean(fn, axis=0)
    std_fn = np.std(fn, axis=0)
    pos_rate = np.mean(fp > 1e-6, axis=0)
    neu_rate = np.mean(fn > 1e-6, axis=0)
    selectivity = (pos_rate + 1e-4) / (neu_rate + 1e-4)
    diff = mean_fp - mean_fn

    pos_scores = (diff / (std_fn + 1e-6)) * np.log1p(selectivity)

    n_pos_target = max(0, min(int(num_pos), end_idx))
    pos_indices_list: List[int] = []
    num_strict_pos = 0
    if n_pos_target > 0:
        strict_mask = (
            (diff > 0.0)
            & (pos_rate >= float(min_pos_rate))
            & (neu_rate <= float(max_neutral_rate))
            & (selectivity >= float(min_selectivity))
        )
        strict_cands = np.flatnonzero(strict_mask)
        if strict_cands.size > 0:
            strict_order = strict_cands[np.argsort(-pos_scores[strict_cands], kind="stable")]
            chosen_strict = strict_order[:n_pos_target].tolist()
            pos_indices_list.extend(int(i) for i in chosen_strict)
            num_strict_pos = len(pos_indices_list)

        if len(pos_indices_list) < n_pos_target:
            backfill_mask = (diff > 0.0) & (~strict_mask)
            backfill_cands = np.flatnonzero(backfill_mask)
            if backfill_cands.size > 0:
                bf_order = backfill_cands[np.argsort(-pos_scores[backfill_cands], kind="stable")]
                need = n_pos_target - len(pos_indices_list)
                pos_indices_list.extend(int(i) for i in bf_order[:need].tolist())

        if not pos_indices_list:
            # Degenerate fallback: rank by raw pre-activation mean difference within allowed partition
            pre_diff = np.mean(pre_p_sub, axis=0) - np.mean(pre_n_sub, axis=0)
            fallback_order = np.argsort(-pre_diff, kind="stable")[:n_pos_target]
            pos_indices_list.extend(int(i) for i in fallback_order.tolist())

    pos_set = set(pos_indices_list)
    n_neg_target = max(0, min(int(num_neg), end_idx - len(pos_indices_list)))
    neg_indices_list: List[int] = []
    if n_neg_target > 0:
        std_fp = np.std(fp, axis=0)
        neg_diff = mean_fn - mean_fp
        neg_sel = (neu_rate + 1e-4) / (pos_rate + 1e-4)
        neg_scores = (neg_diff / (std_fp + 1e-6)) * np.log1p(neg_sel)
        neg_cands = [int(i) for i in np.flatnonzero(neg_diff > 0.0) if int(i) not in pos_set]
        if neg_cands:
            neg_arr = np.asarray(neg_cands, dtype=np.int64)
            neg_order = neg_arr[np.argsort(-neg_scores[neg_arr], kind="stable")]
            neg_indices_list.extend(int(i) for i in neg_order[:n_neg_target].tolist())

    if not pos_indices_list and not neg_indices_list:
        raise ValueError("mine_sensitized_cognition_slice requires num_pos > 0 or num_neg > 0.")

    pos_idx_arr = np.asarray(pos_indices_list, dtype=np.int64)
    target_levels_pos = np.zeros(len(pos_indices_list), dtype=np.float32)
    for out_i, fid in enumerate(pos_indices_list):
        col = fp[:, fid]
        active_vals = col[col > 1e-6]
        if active_vals.size > 0:
            target_levels_pos[out_i] = max(float(np.quantile(active_vals, 0.75)), 0.25)
        else:
            target_levels_pos[out_i] = 0.25

    if len(pos_indices_list) > 0:
        band_width_pos = sae.calibrate_band_widths(
            pre_neu, pos_idx_arr, band_sigma=float(band_sigma)
        )
        q85_neu, G_pos = calibrate_neutral_q85_and_sensitivity_G(
            pre_neu,
            pos_idx_arr,
            theta_full[pos_idx_arr],
            quantile=float(neutral_quantile),
        )
        emp_theta_pos = theta_full[pos_idx_arr]
    else:
        band_width_pos = None
        q85_neu = None
        G_pos = None
        emp_theta_pos = None

    if len(neg_indices_list) > 0:
        neg_idx_arr = np.asarray(neg_indices_list, dtype=np.int64)
        band_width_neg = sae.calibrate_band_widths(
            pre_neu, neg_idx_arr, band_sigma=float(band_sigma)
        )
        emp_theta_neg = theta_full[neg_idx_arr]
    else:
        band_width_neg = None
        emp_theta_neg = None

    slice_tensors = sae.slice_bidirectional_subdictionary(
        pos_indices=pos_indices_list,
        target_levels_pos=target_levels_pos,
        neg_indices=neg_indices_list if neg_indices_list else None,
        empirical_thresholds_pos=emp_theta_pos,
        empirical_thresholds_neg=emp_theta_neg,
        band_width_pos=band_width_pos,
        band_width_neg=band_width_neg,
        role=role_norm,
        dtype="float32",
        scale_stats_by_dec_norm=True,
        sensitivity_G_pos=G_pos,
        q85_neutral_pos=q85_neu,
    )

    # Single-polarity aliases when num_neg == 0 so both single-polarity and bidirectional consumers work
    if int(num_neg) == 0 and len(neg_indices_list) == 0 and len(pos_indices_list) > 0:
        slice_tensors["W_enc_slice"] = slice_tensors["W_enc_pos"]
        slice_tensors["W_dec_slice"] = slice_tensors["W_dec_pos"]
        slice_tensors["b_enc_slice"] = slice_tensors["b_enc_pos"]
        slice_tensors["theta_slice"] = slice_tensors["theta_pos"]
        slice_tensors["band_width_slice"] = slice_tensors["band_width_pos"]
        slice_tensors["target_levels"] = slice_tensors["target_levels_pos"]
        slice_tensors["feature_indices"] = slice_tensors["pos_indices"]
        if "sensitivity_G_pos" in slice_tensors:
            slice_tensors["sensitivity_G"] = slice_tensors["sensitivity_G_pos"]
        if "q85_neutral_pos" in slice_tensors:
            slice_tensors["q85_neutral"] = slice_tensors["q85_neutral_pos"]

    pos_feature_records: List[Dict[str, Any]] = []
    for out_i, fid in enumerate(pos_indices_list):
        pos_feature_records.append(
            {
                "feature_id": int(fid),
                "rank": out_i + 1,
                "score": float(pos_scores[fid]),
                "pos_rate": float(pos_rate[fid]),
                "neutral_rate": float(neu_rate[fid]),
                "selectivity": float(selectivity[fid]),
                "theta_unit": float(slice_tensors["theta_pos"][out_i]),
                "q85_neutral_unit": float(slice_tensors["q85_neutral_pos"][out_i]),
                "sensitivity_G_unit": float(slice_tensors["sensitivity_G_pos"][out_i]),
                "target_level_unit": float(slice_tensors["target_levels_pos"][out_i]),
                "band_width_unit": float(slice_tensors["band_width_pos"][out_i]),
            }
        )

    report: Dict[str, Any] = {
        "layer": int(layer),
        "role": role_norm,
        "partition": partition_name,
        "candidate_pool_size": int(end_idx),
        "d_sae": int(sae.d_sae),
        "d_content": int(sae.d_content),
        "apply_b_dec_to_input": bool(sae.apply_b_dec_to_input),
        "neutral_quantile": float(neutral_quantile),
        "num_pos_selected": len(pos_indices_list),
        "num_strict_pos": int(num_strict_pos),
        "num_neg_selected": len(neg_indices_list),
        "pos_indices": [int(i) for i in pos_indices_list],
        "neg_indices": [int(i) for i in neg_indices_list],
        "pos_features": pos_feature_records,
    }
    return slice_tensors, report


def load_pretrained_sae(
    path_or_repo: str,
    layer: Optional[int] = None,
    filename: Optional[str] = None,
    sae_type: Optional[str] = None,
    top_k: Optional[int] = None,
    d_model: Optional[int] = None,
    apply_b_dec_to_input: Optional[bool] = None,
    local_files_only: bool = False,
    cache_dir: Optional[str] = None,
) -> PretrainedSAE:
    """Convenience wrapper around `PretrainedSAE.from_pretrained`."""
    return PretrainedSAE.from_pretrained(
        path_or_repo=path_or_repo,
        layer=layer,
        filename=filename,
        sae_type=sae_type,
        top_k=top_k,
        d_model=d_model,
        apply_b_dec_to_input=apply_b_dec_to_input,
        local_files_only=local_files_only,
        cache_dir=cache_dir,
    )


def save_sae_slice_safetensors(
    path: str,
    slice_dict: Dict[str, np.ndarray],
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Save a sliced SAE sub-dictionary (`style_sae_slice.safetensors` or bidirectional v2.1 slice)."""
    is_single = all(k in slice_dict for k in REQUIRED_SLICE_KEYS)
    is_bidir = any(k in slice_dict for k in ("W_enc_pos", "W_enc_neg", "pos_indices", "neg_indices"))
    if not is_single and not is_bidir:
        missing = [k for k in REQUIRED_SLICE_KEYS if k not in slice_dict]
        raise ValueError(f"slice_dict missing required keys: {missing}")

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    clean_tensors: Dict[str, np.ndarray] = {}
    for k, v in slice_dict.items():
        if k in _INTEGER_SLICE_KEYS:
            arr = np.asarray(v)
            target_int = arr.dtype if arr.dtype in (np.int32, np.int64) else np.int32
            clean_tensors[k] = np.ascontiguousarray(arr, dtype=target_int)
        else:
            arr = np.asarray(v)
            if arr.dtype != np.float32:
                arr = arr.astype(np.float32)
            clean_tensors[k] = np.ascontiguousarray(arr, dtype=np.float32)

    save_safetensors_numpy(clean_tensors, path, metadata=metadata)


def load_sae_slice_safetensors(path: str) -> Dict[str, np.ndarray]:
    """Load single-polarity or bidirectional SAE slice `.safetensors` preserving integer index dtypes."""
    raw = _load_safetensors_any_dtype(path)
    try:
        raw_np = load_safetensors_numpy(path)
    except Exception:
        raw_np = {}
    out: Dict[str, np.ndarray] = {}
    for k, v in raw.items():
        if k in _INTEGER_SLICE_KEYS:
            src = raw_np[k] if k in raw_np else v
            target_int = src.dtype if getattr(src, "dtype", None) in (np.int32, np.int64) else np.int32
            out[k] = np.ascontiguousarray(src, dtype=target_int)
        else:
            out[k] = np.ascontiguousarray(v, dtype=np.float32)
    return out
