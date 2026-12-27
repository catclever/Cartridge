"""
Shared HuggingFace Hub Cache Resolution, Snapshot Lookup, Model Stem Normalization,
and Cartridge v2.1+ Precision Guardrails (`pipeline/libs/hf_resolver.py`).

Consolidates duplicated HF cache lookup, snapshot resolution, model-stem normalization,
and 4-bit prohibition checks previously duplicated across `sae_loader.py`,
`backends/base.py`, `play.py`, and `compare.py`.
"""

import os
import re
from typing import List, Optional, Sequence, Set, Tuple

_FORBIDDEN_4BIT_RE = re.compile(
    r"(?:^|[-_/\s])(?:4-?bit|int4|nf4|fp4)(?:$|[-_/\s])",
    flags=re.IGNORECASE,
)

_QUANT_SUFFIX_RE = re.compile(
    r"[-_](?:4bit|8bit|awq|gptq|1m-4bit|int4|int8|bnb|fp16|bf16|mlx).*$",
    flags=re.IGNORECASE,
)


def validate_v2_1_precision(model_id_or_precision: str) -> None:
    """
    Reject 4-bit quantized runtimes/checkpoints (`4bit`, `4-bit`, `int4`, `nf4`, `fp4`)
    when Cartridge v2.1+ (`group_b_threshold_band` / `group_a_active_only`) is active.
    """
    if not model_id_or_precision:
        return
    raw = str(model_id_or_precision).strip()
    if raw.lower() in ("4bit", "4-bit", "int4", "nf4", "fp4") or _FORBIDDEN_4BIT_RE.search(raw):
        raise ValueError(
            f"4-bit quantization ('{model_id_or_precision}') is strictly forbidden for Cartridge v2.1! "
            f"Use '8bit' MLX (affine g64) or 'bf16' Torch instead."
        )


def normalize_model_stem(model_id: str) -> str:
    """
    Normalize a HuggingFace repo ID, `models--org--name` cache folder, or quantized directory
    name into a lowercase canonical stem (e.g. `'Qwen/Qwen3-8B-8bit'` -> `'qwen3-8b'`).
    """
    if not model_id:
        return ""
    leaf = str(model_id).strip().rstrip("/\\").split("/")[-1]
    if leaf.startswith("models--"):
        parts = leaf.split("--")
        leaf = parts[-1] if parts else leaf
    return _QUANT_SUFFIX_RE.sub("", leaf).lower()


def extract_model_identifier(model_path: str) -> str:
    """
    Extract the model identifier segment(s) from a repo ID, HF cache snapshot path,
    or local model folder without false-matching parent directory names (e.g. 'codebase').
    """
    if not model_path:
        return ""
    cleaned = str(model_path).strip().rstrip("/\\")
    if not os.path.isabs(cleaned):
        return cleaned.lower()

    parts = [p for p in cleaned.replace("\\", "/").split("/") if p]
    tokens: List[str] = []
    for i, part in enumerate(parts):
        if part.startswith("models--"):
            tokens.append(part)
        if part == "snapshots" and i > 0:
            tokens.append(parts[i - 1])
    if parts and parts[-1] != "snapshots" and (len(parts) < 2 or parts[-2] != "snapshots"):
        tokens.append(parts[-1])
    return " ".join(tokens).lower() if tokens else os.path.basename(cleaned).lower()


def default_hf_cache_roots() -> List[str]:
    """
    Return deduplicated absolute HuggingFace Hub cache search roots in priority order:
      1. `CARTRIDGE_HF_CACHE_DIRS` (`os.pathsep`- or comma-delimited custom cache dirs)
      2. `HF_HUB_CACHE` and `HUGGINGFACE_HUB_CACHE`
      3. `$HF_HOME/hub`
      4. Standard XDG / user cache fallbacks (`$XDG_DATA_HOME/ai-models/HF/hub`,
         `$XDG_CACHE_HOME/huggingface/hub`, `~/.cache/huggingface/hub`)
    """
    roots: List[str] = []
    custom_dirs = os.environ.get("CARTRIDGE_HF_CACHE_DIRS", "")
    if custom_dirs.strip():
        for item in re.split(rf"[{re.escape(os.pathsep)},]+", custom_dirs):
            cand = item.strip()
            if cand:
                roots.append(os.path.expanduser(cand))

    for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = os.environ.get(env_key)
        if val and val.strip():
            roots.append(os.path.expanduser(val.strip()))

    hf_home = os.environ.get("HF_HOME")
    if hf_home and hf_home.strip():
        roots.append(os.path.join(os.path.expanduser(hf_home.strip()), "hub"))

    xdg_data_home = os.environ.get("XDG_DATA_HOME")
    if xdg_data_home and xdg_data_home.strip():
        xdg_hf = os.path.join(os.path.expanduser(xdg_data_home.strip()), "ai-models", "HF")
        roots.extend([os.path.join(xdg_hf, "hub"), xdg_hf])

    xdg_cache_home = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache_home and xdg_cache_home.strip():
        roots.append(os.path.join(os.path.expanduser(xdg_cache_home.strip()), "huggingface", "hub"))

    roots.append(os.path.expanduser("~/.cache/huggingface/hub"))

    deduped: List[str] = []
    seen: Set[str] = set()
    for r in roots:
        abs_r = os.path.abspath(r)
        if abs_r not in seen:
            seen.add(abs_r)
            deduped.append(abs_r)
    return deduped


def pick_hf_snapshot_dir(
    repo_cache_dir: str,
    required_file: Optional[str] = "config.json",
) -> Optional[str]:
    """
    Resolve either `repo_cache_dir` directly or its first snapshot directory under
    `<repo_cache_dir>/snapshots/<hash>` containing `required_file` (or any snapshot dir
    when `required_file is None`).
    """
    if required_file is not None and os.path.exists(os.path.join(repo_cache_dir, required_file)):
        return repo_cache_dir
    snapshots_dir = os.path.join(repo_cache_dir, "snapshots")
    if os.path.isdir(snapshots_dir):
        for snap in sorted(os.listdir(snapshots_dir)):
            if snap.startswith("."):
                continue
            snap_path = os.path.join(snapshots_dir, snap)
            if not os.path.isdir(snap_path):
                continue
            if required_file is None or os.path.exists(os.path.join(snap_path, required_file)):
                return snap_path
    if required_file is None and os.path.isdir(repo_cache_dir):
        return repo_cache_dir
    return None


def iter_hf_repo_snapshot_dirs(
    path_or_repo: str,
    search_roots: Optional[Sequence[str]] = None,
) -> List[str]:
    """
    Enumerate candidate local snapshot/repo directories for `path_or_repo` across
    `search_roots` (or `default_hf_cache_roots()`).
    """
    repo_norm = str(path_or_repo or "").strip().rstrip("/\\")
    if not repo_norm:
        return []
    repo_hf_dir = f"models--{repo_norm.replace('/', '--')}" if "/" in repo_norm else None
    repo_leaf = repo_norm.split("/")[-1]
    roots = (
        [os.path.abspath(os.path.expanduser(r)) for r in search_roots if r]
        if search_roots is not None
        else default_hf_cache_roots()
    )

    out: List[str] = []
    seen: Set[str] = set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        if repo_hf_dir:
            hf_repo_path = os.path.join(root, repo_hf_dir)
            snaps_dir = os.path.join(hf_repo_path, "snapshots")
            if os.path.isdir(snaps_dir):
                for snap in sorted(os.listdir(snaps_dir)):
                    if snap.startswith("."):
                        continue
                    snap_path = os.path.join(snaps_dir, snap)
                    if os.path.isdir(snap_path) and snap_path not in seen:
                        seen.add(snap_path)
                        out.append(snap_path)
        leaf_dir = os.path.join(root, repo_leaf)
        if os.path.isdir(leaf_dir) and leaf_dir not in seen:
            seen.add(leaf_dir)
            out.append(leaf_dir)
    return out


def resolve_model_path(
    path_or_repo: str,
    auto_download: bool = False,
    search_roots: Optional[Sequence[str]] = None,
) -> str:
    """Resolve local HF cache directory (`snapshots/...`) or download/lookup via `huggingface_hub`."""
    if os.path.exists(path_or_repo):
        picked = pick_hf_snapshot_dir(path_or_repo)
        return picked if picked is not None else path_or_repo

    cleaned = str(path_or_repo or "").strip().rstrip("/\\")
    hf_dir_name = f"models--{cleaned.replace('/', '--')}" if "/" in cleaned else None
    repo_leaf = cleaned.split("/")[-1]
    roots = (
        [os.path.abspath(os.path.expanduser(r)) for r in search_roots if r]
        if search_roots is not None
        else default_hf_cache_roots()
    )

    for root in roots:
        if not os.path.isdir(root):
            continue
        if hf_dir_name:
            picked = pick_hf_snapshot_dir(os.path.join(root, hf_dir_name))
            if picked is not None:
                return picked
        picked_leaf = pick_hf_snapshot_dir(os.path.join(root, repo_leaf))
        if picked_leaf is not None:
            return picked_leaf

    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=path_or_repo, local_files_only=not auto_download)


def find_cached_model_path(
    model_name_or_path: str,
    search_roots: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """
    Locate a model from a local path or ranked HuggingFace Hub cache directories
    without hitting the network.
    """
    if not model_name_or_path:
        return None

    cand_input = os.path.expanduser(model_name_or_path.strip())
    if os.path.exists(cand_input):
        resolved_local = resolve_model_path(cand_input, auto_download=False)
        if os.path.exists(resolved_local):
            return resolved_local

    roots = (
        [os.path.expanduser(r) for r in search_roots if r]
        if search_roots is not None
        else default_hf_cache_roots()
    )

    raw_lower = model_name_or_path.strip().lower()
    repo_leaf = raw_lower.split("/")[-1]
    exact_hf_dir = f"models--{raw_lower.replace('/', '--')}" if "/" in raw_lower else None

    seen_roots: Set[str] = set()
    for root in roots:
        norm_root = os.path.abspath(root)
        if norm_root in seen_roots or not os.path.isdir(norm_root):
            continue
        seen_roots.add(norm_root)

        ranked_matches: List[Tuple[int, str, str]] = []
        try:
            entries = sorted(os.listdir(norm_root))
        except OSError:
            continue

        for dirname in entries:
            full_dir = os.path.join(norm_root, dirname)
            if not os.path.isdir(full_dir):
                continue
            dl = dirname.lower()
            if exact_hf_dir and dl == exact_hf_dir:
                ranked_matches.append((0, dirname, full_dir))
            elif dl == repo_leaf:
                ranked_matches.append((0, dirname, full_dir))
            elif dl.startswith("models--") and dl.endswith(f"--{repo_leaf}"):
                ranked_matches.append((1, dirname, full_dir))
            elif repo_leaf in dl or raw_lower in dl:
                ranked_matches.append((2, dirname, full_dir))

        ranked_matches.sort(key=lambda item: (item[0], len(item[1]), item[1]))
        for _, _, candidate_dir in ranked_matches:
            resolved = resolve_model_path(candidate_dir, auto_download=False)
            if os.path.isfile(os.path.join(resolved, "config.json")):
                return resolved

    if search_roots is None:
        try:
            resolved = resolve_model_path(model_name_or_path, auto_download=False)
            if resolved and os.path.isdir(resolved):
                return resolved
        except Exception:
            pass

    return None


__all__ = [
    "default_hf_cache_roots",
    "extract_model_identifier",
    "find_cached_model_path",
    "iter_hf_repo_snapshot_dirs",
    "normalize_model_stem",
    "pick_hf_snapshot_dir",
    "resolve_model_path",
    "validate_v2_1_precision",
]
