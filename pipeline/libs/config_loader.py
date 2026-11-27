"""
Lightweight zero-dependency `.env` and pipeline YAML configuration loader.

[SECURITY FIX - Credential Hygiene & Secret Resolution]
1. Problem fixed: Previously `pipeline/config.yaml` stored a hardcoded plaintext API key and miners
   loaded raw YAML directly without environment variable or `.env` fallback.
2. Method / logic used: Implemented a zero-dependency `.env` parser (`load_dotenv_if_present`) so we do
   not depend on `python-dotenv`, paired with `resolve_secret_value` and `load_pipeline_config` to
   resolve `CARTRIDGE_LLM_API_KEY` and `CARTRIDGE_EMBEDDING_API_KEY` (plus `${VAR}` placeholders).
3. Caveats for subsequent development: Shell environment variables take precedence over `.env` unless
   `override=True` is explicitly requested. Never log or serialize resolved `api_key` values to disk.
"""

import os
import re
from typing import Any, Dict, Optional

import yaml

PLACEHOLDER_SECRETS = frozenset({
    "",
    "YOUR_API_KEY_HERE",
    "YOUR_KEY_HERE",
    "CHANGEME",
    "REPLACE_ME",
    "NONE",
    "NULL",
})

_ENV_VAR_PATTERN = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}$")


def _parse_dotenv_value(raw_val: str) -> str:
    val = raw_val.strip()
    if not val:
        return ""
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        quote = val[0]
        inner = val[1:-1]
        if quote == '"':
            inner = (
                inner.replace(r"\"", '"')
                .replace(r"\n", "\n")
                .replace(r"\r", "\r")
                .replace(r"\t", "\t")
            )
        return inner
    # Strip unquoted inline comments preceded by whitespace
    comment_match = re.search(r"\s+#", val)
    if comment_match:
        val = val[: comment_match.start()].rstrip()
    return val


def load_dotenv_if_present(
    dotenv_path: str = ".env",
    override: bool = False,
) -> Dict[str, str]:
    """
    Parse a `.env` file if present and populate `os.environ` without external dependencies.

    Args:
        dotenv_path: Path to `.env` file. If `".env"` is not in CWD, falls back to repo root `.env`.
        override: Whether `.env` entries should overwrite non-empty existing `os.environ` keys.

    Returns:
        Dictionary of key-value pairs parsed from the `.env` file.
    """
    candidate_path = dotenv_path
    if not os.path.isfile(candidate_path) and dotenv_path == ".env":
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        fallback_path = os.path.join(repo_root, ".env")
        if os.path.isfile(fallback_path):
            candidate_path = fallback_path

    parsed: Dict[str, str] = {}
    if not candidate_path or not os.path.isfile(candidate_path):
        return parsed

    with open(candidate_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export ") or line.startswith("export\t"):
                line = line[len("export") :].strip()
            if "=" not in line:
                continue
            key, raw_val = line.split("=", 1)
            key = key.strip()
            if not key:
                continue
            value = _parse_dotenv_value(raw_val)
            parsed[key] = value
            if override or not os.environ.get(key):
                os.environ[key] = value

    return parsed


def is_placeholder_secret(value: Optional[str]) -> bool:
    """Return True if `value` is None, empty, a known placeholder, or `${...}` syntax."""
    if value is None:
        return True
    cleaned = str(value).strip()
    if not cleaned or cleaned.upper() in PLACEHOLDER_SECRETS:
        return True
    if _ENV_VAR_PATTERN.match(cleaned) is not None:
        return True
    return False


def resolve_secret_value(raw_value: Optional[str], default_env_var: str) -> str:
    """
    Resolve an API key or secret from explicit config string, `${VAR}` syntax, or `default_env_var`.
    """
    if raw_value is not None:
        cleaned = str(raw_value).strip()
        match = _ENV_VAR_PATTERN.match(cleaned)
        if match:
            var_name, fallback = match.group(1), match.group(2)
            env_val = os.environ.get(var_name, "")
            if env_val:
                return env_val
            if fallback:
                return fallback
            return os.environ.get(default_env_var, "")
        if not is_placeholder_secret(cleaned):
            return cleaned

    return os.environ.get(default_env_var, "")


def _expand_env_placeholders_in_dict(section: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(section)
    for k, v in out.items():
        if k == "api_key" or not isinstance(v, str):
            continue
        match = _ENV_VAR_PATTERN.match(v.strip())
        if match:
            var_name, fallback = match.group(1), match.group(2)
            out[k] = os.environ.get(var_name, fallback or "")
    return out


def load_pipeline_config(
    config_path: str = "pipeline/config.yaml",
    dotenv_path: Optional[str] = ".env",
) -> Dict[str, Any]:
    """
    Load `pipeline/config.yaml` and resolve `llm.api_key` and `embedding.api_key`
    from `CARTRIDGE_LLM_API_KEY` / `CARTRIDGE_EMBEDDING_API_KEY` (and `.env` if present).
    """
    if dotenv_path:
        load_dotenv_if_present(dotenv_path)

    resolved_config_path = config_path
    if not os.path.isfile(resolved_config_path) and config_path == "pipeline/config.yaml":
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        candidate = os.path.join(repo_root, "pipeline", "config.yaml")
        if os.path.isfile(candidate):
            resolved_config_path = candidate

    with open(resolved_config_path, "r", encoding="utf-8") as f:
        config: Dict[str, Any] = yaml.safe_load(f) or {}

    llm_cfg = _expand_env_placeholders_in_dict(config.get("llm") or {})
    llm_cfg["api_key"] = resolve_secret_value(
        llm_cfg.get("api_key"),
        default_env_var="CARTRIDGE_LLM_API_KEY",
    )
    config["llm"] = llm_cfg

    emb_cfg = _expand_env_placeholders_in_dict(config.get("embedding") or {})
    emb_cfg["api_key"] = resolve_secret_value(
        emb_cfg.get("api_key"),
        default_env_var="CARTRIDGE_EMBEDDING_API_KEY",
    )
    config["embedding"] = emb_cfg

    return config
