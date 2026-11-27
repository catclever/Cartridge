"""
Cross-platform Pretrained Sparse Autoencoder (SAE) Loader & Sub-dictionary Slicer.

Supports off-the-shelf pretrained SAEs with ZERO dependency on `sae_lens`:
  1. Official `Qwen-Scope` `.pt` dictionaries (`layer{L}.sae.pt`, `Qwen/SAE-Res-*`):
     Keys `W_enc [d_sae, d_model]`, `W_dec [d_model, d_sae]`, `b_enc [d_sae]`, `b_dec [d_model]`,
     `sae_type="topk"` with `top_k` auto-inferred from `L0_(\\d+)` / `topk(\\d+)` (default 50).
  2. `Gemma Scope` / generic `.safetensors` and `.npz` checkpoints:
     Automatically normalizes transposed weights (`W_enc [d_model, d_sae]` -> `[d_sae, d_model]`,
     `W_dec [d_sae, d_model]` -> `[d_model, d_sae]`) and JumpReLU `threshold` / `theta`.
  3. Exact offline sub-dictionary slicing (`slice_subdictionary`) with unit-norm decoder columns
     and `-W_enc_slice @ b_dec` folded directly into `b_enc_slice` for zero centering overhead at runtime.
"""

import logging
import os
import re
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple, Union

import numpy as np
from safetensors.numpy import load_file as load_safetensors_numpy
from safetensors.numpy import save_file as save_safetensors_numpy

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

    candidate_names = []
    if filename:
        candidate_names.append(filename)
    if layer is not None:
        candidate_names.extend([
            f"layer{layer}.sae.pt",
            f"layer_{layer}.sae.pt",
            f"layers.{layer}.sae.pt",
            f"layer{layer}.safetensors",
            f"layer_{layer}.safetensors",
            f"layer_{layer}/sae.safetensors",
            f"layer_{layer}/params.npz",
            f"layer{layer}/params.npz",
            f"layers.{layer}/sae.safetensors",
        ])
    candidate_names.extend([
        "sae.safetensors",
        "sae_weights.safetensors",
        "params.npz",
        "sae.pt",
    ])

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


class PretrainedSAE:
    """
    Framework-agnostic off-the-shelf Pretrained SAE container supporting canonical encoding
    and exact sub-dictionary slicing for runtime Soft Clamping.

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
        apply_b_dec_to_input: bool = True,
        source_path: str = "",
    ) -> "PretrainedSAE":
        """Normalize an arbitrary checkpoint dict (Qwen-Scope, Gemma-Scope, etc.) into `PretrainedSAE`."""
        state = raw_dict
        for wrapper_key in ("state_dict", "model_state_dict", "sae", "params", "weights"):
            if wrapper_key in state and isinstance(state[wrapper_key], dict):
                state = state[wrapper_key]
                break

        # Extract embedded top_k metadata if available
        inferred_k = top_k
        if inferred_k is None:
            for meta_key in ("top_k", "k", "l0"):
                if meta_key in raw_dict and isinstance(raw_dict[meta_key], (int, float)):
                    inferred_k = int(raw_dict[meta_key])
                    break
            if inferred_k is None:
                for cfg_key in ("cfg", "config", "hyperparameters"):
                    cfg_obj = raw_dict.get(cfg_key)
                    if isinstance(cfg_obj, dict):
                        for mk in ("top_k", "k", "l0"):
                            if mk in cfg_obj and isinstance(cfg_obj[mk], (int, float)):
                                inferred_k = int(cfg_obj[mk])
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
        if d_model is not None:
            target_d_model = int(d_model)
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

        if inferred_k is None and threshold is None and default_topk_if_unspecified:
            inferred_k = 50

        return cls(
            W_enc=W_enc,
            W_dec=W_dec,
            b_enc=b_enc,
            b_dec=b_dec,
            threshold=threshold,
            sae_type=sae_type,
            top_k=inferred_k or 0,
            apply_b_dec_to_input=apply_b_dec_to_input,
            source_path=source_path,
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
        apply_b_dec_to_input: bool = True,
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

        return cls.from_dict(
            raw_dict=raw_dict,
            sae_type=sae_type,
            top_k=inferred_k,
            d_model=d_model,
            default_topk_if_unspecified=is_pt,
            apply_b_dec_to_input=apply_b_dec_to_input,
            source_path=resolved_file,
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

    def slice_subdictionary(
        self,
        feature_indices: Sequence[int],
        target_levels: Sequence[float],
        empirical_thresholds: Optional[Sequence[float]] = None,
        dtype: str = "float32",
        scale_stats_by_dec_norm: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Slice `M` selected style features into a compact runtime Soft Clamping sub-dictionary.

        Mathematical invariants guaranteed:
        1. `W_dec_slice` (`[d_model, M]`) has unit-L2-norm columns (`||W_dec_slice[:, j]||_2 == 1`).
        2. Original decoder column norms `col_norms` (`[M]`) are absorbed into `W_enc_slice` and `b_enc_slice`
           (and into `theta_slice` & `target_levels` when `scale_stats_by_dec_norm=True` because those
           statistics were measured on raw `encode(x)` activations in unnormalized feature units).
           This guarantees exact physical equivalence:
               `f_scaled @ W_dec_slice.T == f_raw @ W_dec_sub.T`.
        3. Decoder centering bias `b_dec` is folded offline into `b_enc_slice`:
               `b_enc_slice = b_enc_scaled - (W_enc_slice @ b_dec)`
           so runtime computes `z = x @ W_enc_slice.T + b_enc_slice` with zero `b_dec` overhead!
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

        # Fold `- W_enc_scaled @ b_dec` into `b_enc_slice`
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
        return {
            "W_enc_slice": np.ascontiguousarray(W_enc_scaled, dtype=out_dtype),
            "W_dec_slice": np.ascontiguousarray(W_dec_slice_f64, dtype=out_dtype),
            "b_enc_slice": np.ascontiguousarray(b_enc_slice_f64, dtype=out_dtype),
            "theta_slice": np.ascontiguousarray(theta_slice_f64, dtype=out_dtype),
            "target_levels": np.ascontiguousarray(target_slice_f64, dtype=out_dtype),
            "feature_indices": np.ascontiguousarray(idx, dtype=np.int32),
        }


def load_pretrained_sae(
    path_or_repo: str,
    layer: Optional[int] = None,
    filename: Optional[str] = None,
    sae_type: Optional[str] = None,
    top_k: Optional[int] = None,
    d_model: Optional[int] = None,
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
        local_files_only=local_files_only,
        cache_dir=cache_dir,
    )


def save_sae_slice_safetensors(
    path: str,
    slice_dict: Dict[str, np.ndarray],
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """Save a sliced SAE sub-dictionary (`style_sae_slice.safetensors`) via `safetensors.numpy`."""
    missing = [k for k in REQUIRED_SLICE_KEYS if k not in slice_dict]
    if missing:
        raise ValueError(f"slice_dict missing required keys: {missing}")

    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)

    clean_tensors: Dict[str, np.ndarray] = {}
    for k, v in slice_dict.items():
        if k == "feature_indices":
            clean_tensors[k] = np.ascontiguousarray(v, dtype=np.int32)
        else:
            arr = np.asarray(v)
            if arr.dtype == np.float64:
                arr = arr.astype(np.float32)
            clean_tensors[k] = np.ascontiguousarray(arr)

    save_safetensors_numpy(clean_tensors, path, metadata=metadata)


def load_sae_slice_safetensors(path: str) -> Dict[str, np.ndarray]:
    """Load `style_sae_slice.safetensors` into canonical numpy arrays."""
    raw = _load_safetensors_any_dtype(path)
    try:
        raw_np = load_safetensors_numpy(path)
    except Exception:
        raw_np = {}
    out: Dict[str, np.ndarray] = {}
    for k, v in raw.items():
        if k == "feature_indices":
            src = raw_np[k] if k in raw_np else v
            out[k] = np.ascontiguousarray(src, dtype=np.int32)
        else:
            out[k] = np.ascontiguousarray(v, dtype=np.float32)
    return out
