"""
Unified Dual-Backend Interactive Cartridge Player (`play.py`).

Supports both Apple Silicon MLX (`mlx`) and PyTorch/CUDA/MPS/CPU (`torch`) backends via
`pipeline.backends`, and runs legacy v1 (`repe_vector` + `global_vector`), v2.0
(`sae_soft_clamp` + `lexical_match_only` + `logic_prompt`), and v2.1 (Mother-Furnace
multi-layer bidirectional `group_b_threshold_band` / `group_a_active_only` with per-layer
envelopes and attention-sink protection) cartridges from a single `CartridgePlayer` interface.
"""

import argparse
from dataclasses import replace
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Union

try:
    import readline  # noqa: F401
except ImportError:
    pass

from pipeline.backends import (
    CartridgeBackend,
    CartridgeRuntimeConfig,
    create_backend,
    get_transformer_layers,
    load_cartridge_bundle,
    parse_layers,
    resolve_model_path,
)
from pipeline.backends.base import (
    LEGAL_V2_1_CLAMP_MODES,
    validate_v2_1_precision,
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass


class Colors:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"


CHAT_TEMPLATES: Dict[str, str] = {
    "chatml": (
        "{% for message in messages %}"
        "{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n'}}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    ),
    "llama3": (
        "{% set loop_messages = messages %}"
        "{% for message in loop_messages %}"
        "{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'"
        " + message['content'] | trim + '<|eot_id|>' %}"
        "{% if loop.index0 == 0 %}{% set content = (bos_token or '') + content %}{% endif %}"
        "{{ content }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}{% endif %}"
    ),
    "llama2": (
        "{% for message in messages %}"
        "{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}"
        "{% elif message['role'] == 'assistant' %}{{ message['content'] + ' </s><s>' }}"
        "{% else %}{{ '<<SYS>>\\n' + message['content'] + '\\n<</SYS>>\\n\\n' }}"
        "{% endif %}"
        "{% endfor %}"
    ),
    "default": (
        "{% for message in messages %}"
        "{{ message['role'].title() + ': ' + message['content'] + '\\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ 'Assistant: ' }}{% endif %}"
    ),
}

_QUANT_SUFFIX_RE = re.compile(
    r"[-_](?:4bit|8bit|awq|gptq|1m-4bit|int4|int8|bnb|fp16|bf16|mlx).*$",
    flags=re.IGNORECASE,
)


def _normalize_base_model_stem(model_id: str) -> str:
    if not model_id:
        return ""
    leaf = model_id.strip().rstrip("/\\").split("/")[-1]
    if leaf.startswith("models--"):
        parts = leaf.split("--")
        leaf = parts[-1] if parts else leaf
    return _QUANT_SUFFIX_RE.sub("", leaf).lower()


def _extract_model_identifier(model_path: str) -> str:
    """
    Extract the model identifier segment(s) from a repo ID, HF cache snapshot path,
    or local model folder without false-matching parent directory names (e.g. 'codebase').
    """
    if not model_path:
        return ""
    cleaned = model_path.strip().rstrip("/\\")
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


def find_model_from_cache(
    model_name_or_path: str,
    search_roots: Optional[Sequence[str]] = None,
    quiet: bool = False,
) -> Optional[str]:
    """
    Locate a model from a local path or HuggingFace Hub cache directories
    (`/Users/kael/Library/XDG/data/ai-models/HF/hub`, `/Users/kael/workbench/HF/hub`,
     `$HF_HUB_CACHE`, `~/.cache/huggingface/hub`).
    """
    if not model_name_or_path:
        return None

    cand_input = os.path.expanduser(model_name_or_path.strip())
    if os.path.exists(cand_input):
        resolved_local = resolve_model_path(cand_input, auto_download=False)
        if os.path.exists(resolved_local):
            return resolved_local

    roots: List[str] = []
    if search_roots is not None:
        roots.extend(os.path.expanduser(r) for r in search_roots if r)
    else:
        for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
            env_val = os.environ.get(env_key)
            if env_val:
                roots.append(os.path.expanduser(env_val))
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            roots.append(os.path.join(os.path.expanduser(hf_home), "hub"))
        roots.extend(
            [
                "/Users/kael/Library/XDG/data/ai-models/HF/hub",
                "/Users/kael/Library/XDG/data/ai-models/HF",
                "/Users/kael/workbench/HF/hub",
                os.path.expanduser("~/.cache/huggingface/hub"),
            ]
        )

    if not quiet:
        print(
            f"{Colors.BLUE}Searching for model '{model_name_or_path}' in local HF cache...{Colors.ENDC}",
            flush=True,
        )

    raw_lower = model_name_or_path.strip().lower()
    repo_leaf = raw_lower.split("/")[-1]
    exact_hf_dir = (
        f"models--{raw_lower.replace('/', '--')}" if "/" in raw_lower else None
    )

    seen_roots = set()
    for root in roots:
        norm_root = os.path.abspath(root)
        if norm_root in seen_roots or not os.path.isdir(norm_root):
            continue
        seen_roots.add(norm_root)

        ranked_matches: List[tuple] = []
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
                if not quiet:
                    print(f"{Colors.BLUE}Found cached model: {resolved}{Colors.ENDC}", flush=True)
                return resolved

    # Final offline fallback via huggingface_hub local cache resolver
    if search_roots is None:
        try:
            resolved = resolve_model_path(model_name_or_path, auto_download=False)
            if resolved and os.path.isdir(resolved):
                return resolved
        except Exception:
            pass

    return None


def infer_model_path_from_cartridge(
    cartridge_dir: str,
    search_roots: Optional[Sequence[str]] = None,
    quiet: bool = False,
) -> Optional[str]:
    """Read `base_model` from `<cartridge_dir>/manifest.json` and resolve it from cache."""
    manifest_path = os.path.join(cartridge_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        return None
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return None

    base_model = str(meta.get("base_model", "")).strip()
    if not base_model:
        return None
    if not quiet:
        print(
            f"{Colors.BLUE}Cartridge manifest specifies base_model='{base_model}'. Resolving...{Colors.ENDC}",
            flush=True,
        )
    return find_model_from_cache(base_model, search_roots=search_roots, quiet=quiet)


def _is_v2_1_cartridge(cfg: CartridgeRuntimeConfig) -> bool:
    return (cfg.clamp_mode in LEGAL_V2_1_CLAMP_MODES) or any(
        sl.clamp_mode in LEGAL_V2_1_CLAMP_MODES
        for slices in cfg.layer_slices.values()
        for sl in slices
    )


def _manifest_is_v2_1(manifest: Dict[str, Any]) -> bool:
    style = manifest.get("style") if isinstance(manifest.get("style"), dict) else {}
    cog = manifest.get("cognition") if isinstance(manifest.get("cognition"), dict) else {}
    logic = manifest.get("logic") if isinstance(manifest.get("logic"), dict) else {}
    if isinstance(style.get("files"), dict) and style["files"]:
        return True
    if str(style.get("clamp_mode", "")).strip().lower() in LEGAL_V2_1_CLAMP_MODES:
        return True
    if cog and ("files" in cog or "file" in cog):
        return True
    if isinstance(logic.get("files"), dict) and logic["files"]:
        return True
    if str(logic.get("clamp_mode", "")).strip().lower() in LEGAL_V2_1_CLAMP_MODES:
        return True
    return False


def _check_loaded_model_not_4bit(model: Any) -> None:
    if model is None:
        return
    if getattr(model, "is_loaded_in_4bit", False):
        raise ValueError("4-bit quantized model is strictly forbidden for Cartridge v2.1!")
    for cfg_attr in ("config", "args"):
        cfg_obj = getattr(model, cfg_attr, None)
        if cfg_obj is None:
            continue
        if isinstance(cfg_obj, dict):
            q_info = cfg_obj.get("quantization") or cfg_obj.get("quantization_config")
            if isinstance(q_info, dict) and (q_info.get("bits") == 4 or q_info.get("load_in_4bit")):
                raise ValueError("4-bit quantized model is strictly forbidden for Cartridge v2.1!")
        else:
            q_info = getattr(cfg_obj, "quantization", None) or getattr(
                cfg_obj, "quantization_config", None
            )
            if isinstance(q_info, dict) and (q_info.get("bits") == 4 or q_info.get("load_in_4bit")):
                raise ValueError("4-bit quantized model is strictly forbidden for Cartridge v2.1!")
            if getattr(q_info, "load_in_4bit", False) or getattr(q_info, "bits", None) == 4:
                raise ValueError("4-bit quantized model is strictly forbidden for Cartridge v2.1!")
    if hasattr(model, "modules") and callable(model.modules):
        try:
            for mod in model.modules():
                if getattr(mod, "bits", None) == 4 or "4bit" in type(mod).__name__.lower():
                    raise ValueError(
                        f"4-bit quantized layer ({type(mod).__name__}) is strictly forbidden for Cartridge v2.1!"
                    )
        except ValueError:
            raise
        except Exception:
            pass


class CartridgePlayer:
    """
    Unified Dual-Backend (`auto | mlx | torch`) Cartridge Runtime Player.

    Supports both programmatic generation (`player.generate(...)`) and interactive terminal
    sessions (`player.chat_loop()`), cleanly handling Cartridge v1 (`repe_vector`),
    v2.0 (`sae_soft_clamp` + `lexical_match_only` + `logic_prompt`), and v2.1 (Mother-Furnace
    multi-layer bidirectional threshold-band clamping).
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        cartridge: Optional[Union[str, CartridgeRuntimeConfig]] = None,
        backend: Union[str, CartridgeBackend] = "auto",
        precision: str = "auto",
        device_map: str = "auto",
        instruct_mode: Union[str, bool] = "auto",
        template: Optional[str] = None,
        style_coeff: Optional[float] = None,
        concept_coeff: Optional[float] = None,
        logic_coeff: Optional[float] = None,
        max_tokens: int = 256,
        temperature: float = 0.7,
        auto_download: bool = False,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        quiet: bool = False,
    ):
        self.quiet = quiet
        self.precision = precision
        self.device_map = device_map
        self.max_tokens = int(max_tokens)
        self.temp = float(temperature)

        # Preserve explicit CLI/constructor overrides across cartridge loads
        self._style_coeff_override = float(style_coeff) if style_coeff is not None else None
        self._concept_coeff_override = float(concept_coeff) if concept_coeff is not None else None
        self._logic_coeff_override = float(logic_coeff) if logic_coeff is not None else None

        if isinstance(backend, CartridgeBackend):
            self.backend: CartridgeBackend = backend
        else:
            backend_kwargs: Dict[str, Any] = {}
            if str(backend).strip().lower() in ("torch", "pt", "pytorch", "cuda"):
                backend_kwargs["device_map"] = device_map
            self.backend = create_backend(backend, precision=precision, **backend_kwargs)

        # Resolve model_path and detect v2.1 constraints prior to loading weights
        base_model_hint = ""
        precheck_v2_1 = False
        if isinstance(cartridge, CartridgeRuntimeConfig):
            base_model_hint = cartridge.base_model
            precheck_v2_1 = _is_v2_1_cartridge(cartridge)
        elif isinstance(cartridge, str) and os.path.isfile(os.path.join(cartridge, "manifest.json")):
            try:
                with open(os.path.join(cartridge, "manifest.json"), "r", encoding="utf-8") as f:
                    raw_manifest = json.load(f)
                base_model_hint = str(raw_manifest.get("base_model", ""))
                precheck_v2_1 = _manifest_is_v2_1(raw_manifest)
            except Exception:
                base_model_hint = ""

        if precheck_v2_1:
            validate_v2_1_precision(self.precision)

        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
            self.model_path = model_path or base_model_hint or "in-memory-model"
            if precheck_v2_1:
                validate_v2_1_precision(self.model_path)
                _check_loaded_model_not_4bit(self.model)
        else:
            resolved_path = model_path
            if not resolved_path and isinstance(cartridge, str):
                resolved_path = infer_model_path_from_cartridge(cartridge, quiet=quiet)
            elif not resolved_path and base_model_hint:
                resolved_path = find_model_from_cache(base_model_hint, quiet=quiet)

            if not resolved_path:
                raise ValueError(
                    "Could not determine base model path. Provide --model_path or ensure "
                    "cartridge manifest.json specifies a cached 'base_model'."
                )

            cached = find_model_from_cache(resolved_path, quiet=True)
            self.model_path = cached if cached is not None else resolved_path

            if precheck_v2_1:
                validate_v2_1_precision(self.model_path)

            if not self.quiet:
                print(
                    f"{Colors.BLUE}Loading Base Model [{self.backend.name.upper()} | precision={self.precision}]: "
                    f"{self.model_path}...{Colors.ENDC}",
                    flush=True,
                )
            self.model, self.tokenizer = self.backend.load_model_and_tokenizer(
                self.model_path,
                auto_download=auto_download,
                precision=self.precision,
            )

        self.is_instruct = self._configure_instruct_and_template(
            instruct_mode=instruct_mode,
            template=template,
            base_model_hint=base_model_hint,
        )
        if not self.quiet:
            print(
                f"{Colors.GREEN}Instruct Mode: {'ON' if self.is_instruct else 'OFF'} "
                f"(Backend: {self.backend.name}){Colors.ENDC}",
                flush=True,
            )

        # Runtime cartridge state
        self.cartridge: Optional[CartridgeRuntimeConfig] = None
        self.metadata: Dict[str, Any] = {}
        self.style_layers: List[int] = []
        self.concept_layers: List[int] = []
        self.style_coeff: float = (
            self._style_coeff_override if self._style_coeff_override is not None else 1.0
        )
        self.concept_coeff: float = (
            self._concept_coeff_override if self._concept_coeff_override is not None else 0.5
        )
        self.logic_coeff: float = (
            self._logic_coeff_override if self._logic_coeff_override is not None else 1.0
        )
        self.step_mode: bool = False
        self._step_mode_user_toggled: bool = False

        if cartridge is not None:
            self.load_cartridge(cartridge)

    def _configure_instruct_and_template(
        self,
        instruct_mode: Union[str, bool],
        template: Optional[str],
        base_model_hint: str = "",
    ) -> bool:
        if template:
            if template not in CHAT_TEMPLATES:
                raise ValueError(
                    f"Unsupported template '{template}'. Expected one of {list(CHAT_TEMPLATES.keys())}."
                )
            self.tokenizer.chat_template = CHAT_TEMPLATES[template]
            if not self.quiet:
                print(f"{Colors.WARNING}Forced Chat Template: {template}{Colors.ENDC}", flush=True)
            return True

        if isinstance(instruct_mode, bool):
            return instruct_mode

        mode = str(instruct_mode or "auto").strip().lower()
        if mode == "true":
            return True
        if mode == "false":
            return False

        # Auto-detection:
        # 1) Explicit 'instruct' / 'chat' in model identifier or hint -> True
        # 2) Tokenizer carries a non-empty `chat_template` AND model identifier does not indicate
        #    a pretrained '-Base' checkpoint (covers post-trained Qwen/Qwen3-8B & Qwen/Qwen3.5-27B!)
        id_str = f"{_extract_model_identifier(self.model_path)} {_extract_model_identifier(base_model_hint)}".strip()
        if "instruct" in id_str or "chat" in id_str:
            return True
        has_chat_tmpl = bool(getattr(self.tokenizer, "chat_template", None))
        if has_chat_tmpl and "base" not in id_str:
            return True
        return False

    def is_v2_cartridge(self) -> bool:
        if self.cartridge is None:
            return True
        return (
            self.cartridge.version.startswith("2")
            or (self.cartridge.style_type == "sae_soft_clamp")
            or bool(self.cartridge.layer_slices)
            or (self.cartridge.clamp_mode in LEGAL_V2_1_CLAMP_MODES)
        )

    def load_cartridge(
        self,
        cartridge_or_dir: Union[str, CartridgeRuntimeConfig],
        use_cartridge_defaults: bool = True,
    ) -> CartridgeRuntimeConfig:
        """Load a v1, v2.0, or v2.1 Cartridge directory (or bind an in-memory `CartridgeRuntimeConfig`)."""
        if isinstance(cartridge_or_dir, CartridgeRuntimeConfig):
            cfg = cartridge_or_dir
        else:
            cfg = load_cartridge_bundle(cartridge_or_dir)

        if _is_v2_1_cartridge(cfg):
            validate_v2_1_precision(self.precision)
            if self.model_path and self.model_path != "in-memory-model":
                validate_v2_1_precision(self.model_path)
            _check_loaded_model_not_4bit(self.model)

        # Warn gently if cartridge base_model clearly mismatches loaded model_path
        if (
            cfg.base_model
            and self.model_path
            and self.model_path != "in-memory-model"
        ):
            expected_stem = _normalize_base_model_stem(cfg.base_model)
            actual_stem = _normalize_base_model_stem(_extract_model_identifier(self.model_path))
            if expected_stem and actual_stem and expected_stem not in actual_stem and actual_stem not in expected_stem:
                if not self.quiet:
                    print(
                        f"{Colors.WARNING}Warning: Cartridge targets base_model='{cfg.base_model}', "
                        f"while loaded model is '{os.path.basename(self.model_path.rstrip('/'))}'.{Colors.ENDC}",
                        flush=True,
                    )

        self.cartridge = cfg
        self.metadata = dict(cfg.manifest)
        self.style_layers = list(cfg.style_layers)
        self.concept_layers = list(cfg.concept_layers)

        if use_cartridge_defaults:
            self.style_coeff = (
                self._style_coeff_override
                if self._style_coeff_override is not None
                else float(cfg.style_coeff)
            )
            self.concept_coeff = (
                self._concept_coeff_override
                if self._concept_coeff_override is not None
                else float(cfg.concept_coeff)
            )
            self.logic_coeff = (
                self._logic_coeff_override
                if self._logic_coeff_override is not None
                else float(cfg.logic_coeff)
            )

        # Default to smooth full-response output on v2.0/v2.1 (prevents repetition collapse)
        if not self._step_mode_user_toggled:
            self.step_mode = False

        if not self.quiet:
            print(self.format_cartridge_info(), flush=True)

        return cfg

    def format_cartridge_info(self) -> str:
        """Build human-readable multi-line summary of the active Cartridge & runtime parameters."""
        if self.cartridge is None:
            return f"{Colors.WARNING}No Cartridge currently loaded (Base Model only).{Colors.ENDC}"

        c = self.cartridge
        lines = [
            f"{Colors.GREEN}✔ Cartridge '{c.name}' (v{c.version}) Loaded on [{self.backend.name.upper()}]{Colors.ENDC}",
            f"  - Base Model Target : {c.base_model or 'unspecified'}",
        ]

        if c.layer_slices:
            slot_descs: List[str] = []
            for l_idx in sorted(c.layer_slices.keys()):
                for sl in c.layer_slices[l_idx]:
                    a_pos = c.alpha_pos_by_layer.get(l_idx, sl.alpha_pos)
                    a_neg = c.alpha_neg_by_layer.get(l_idx, sl.alpha_neg)
                    max_r = c.max_delta_ratio_by_layer.get(
                        l_idx, sl.max_delta_ratio if sl.max_delta_ratio is not None else c.max_delta_ratio
                    )
                    slot_descs.append(
                        f"L{l_idx}({sl.role}:+{len(sl.pos_indices)}/-{len(sl.neg_indices)}, "
                        f"{sl.clamp_mode}, a+={a_pos}, a-={a_neg}, cap={max_r})"
                    )
            lines.append(
                f"  - v2.1 SAE Slices   : {'; '.join(slot_descs)} "
                f"[style_coeff={self.style_coeff}, skip_prefix={c.skip_prefix_positions}]"
            )
        elif c.style_type == "sae_soft_clamp" and c.W_enc_slice is not None:
            m_feats = int(c.W_enc_slice.shape[0])
            lines.append(
                f"  - Style Steering    : sae_soft_clamp ({m_feats} SAE features @ layers {self.style_layers}, "
                f"alpha={self.style_coeff}, beta={c.beta}, max_delta_ratio={c.max_delta_ratio}, "
                f"prefill={c.clamp_prefill_mode}, mode={c.clamp_mode})"
            )
        elif c.style_type == "repe_vector":
            lines.append(
                f"  - Style Steering    : repe_vector (layers {self.style_layers}, coeff={self.style_coeff})"
            )
        else:
            lines.append("  - Style Steering    : none")

        if c.concept_mode == "lexical_match_only":
            lines.append(
                f"  - Concept Steering  : lexical_match_only ({len(c.keyword_patches)} terms @ layers "
                f"{self.concept_layers}, coeff={self.concept_coeff})"
            )
        elif c.concept_mode == "global_vector" and c.global_concept_vector is not None:
            lines.append(
                f"  - Concept Steering  : global_vector (layers {self.concept_layers}, coeff={self.concept_coeff})"
            )
        else:
            lines.append(f"  - Concept Steering  : {c.concept_mode}")

        if c.logic_prompt is not None:
            n_soft = int(c.logic_prompt.shape[0])
            lines.append(
                f"  - Logic Soft Prompt : Active ({n_soft} prefix tokens, coeff={self.logic_coeff})"
            )
        else:
            lines.append("  - Logic Soft Prompt : None")

        lines.append(
            f"  - Generation        : max_tokens={self.max_tokens}, temp={self.temp}, "
            f"output={'Step-by-step' if self.step_mode else 'Full smooth'}"
        )
        return "\n".join(lines)

    def _format_instruct_messages(self, messages: List[Dict[str, str]]) -> str:
        if getattr(self.tokenizer, "chat_template", None) and hasattr(
            self.tokenizer, "apply_chat_template"
        ):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                try:
                    return self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except TypeError:
                    return self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                    )
        # Fallback if `--instruct true` was forced on a tokenizer without `chat_template`
        rendered = "".join(
            f"{m.get('role', 'user').title()}: {m.get('content', '')}\n" for m in messages
        )
        return rendered + "Assistant: "

    def _build_effective_cartridge(self, concept_text: Optional[str]) -> Optional[CartridgeRuntimeConfig]:
        if self.cartridge is None:
            return None

        # Preserve multi-layer v2.1 layer_slices & per-layer envelopes intact
        layer_slices_copy = {
            l_idx: list(slices) for l_idx, slices in self.cartridge.layer_slices.items()
        }

        if self.cartridge.concept_mode == "lexical_match_only":
            matched_patches = (
                {
                    term: vec
                    for term, vec in self.cartridge.keyword_patches.items()
                    if term and concept_text and term in concept_text
                }
                if self.cartridge.keyword_patches
                else {}
            )
            return replace(
                self.cartridge,
                style_layers=list(self.style_layers),
                concept_layers=list(self.concept_layers),
                keyword_patches=matched_patches,
                layer_slices=layer_slices_copy,
            )

        return replace(
            self.cartridge,
            style_layers=list(self.style_layers),
            concept_layers=list(self.concept_layers),
            layer_slices=layer_slices_copy,
        )

    def generate(
        self,
        user_input: str,
        hooks: bool = True,
        max_tokens: Optional[int] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        *,
        temp: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        raw_prompt: bool = False,
        concept_text: Optional[str] = None,
    ) -> str:
        """
        Generate a response with (`hooks=True`) or without (`hooks=False`) Cartridge steering.

        - Formats `prompt_string` via `tokenizer.apply_chat_template` when `self.is_instruct` is True
          (unless `raw_prompt=True`), or passes plain context when `self.is_instruct` is False.
        - Scopes `lexical_match_only` Concept matching strictly to `concept_text` / `user_input`
          so chat template boilerplate or prior multi-turn messages never trigger false concept patches.
        """
        eff_max_tokens = (
            int(max_tokens)
            if max_tokens is not None
            else (int(max_new_tokens) if max_new_tokens is not None else self.max_tokens)
        )
        eff_temp = self.temp if temp is None else float(temp)

        eff_concept_text = concept_text if concept_text is not None else user_input
        if not eff_concept_text and messages:
            for msg in reversed(messages):
                if msg.get("role") == "user" and msg.get("content"):
                    eff_concept_text = msg["content"]
                    break

        if raw_prompt:
            prompt_string = user_input
        elif self.is_instruct:
            msgs = (
                list(messages)
                if messages is not None
                else [{"role": "user", "content": user_input}]
            )
            prompt_string = self._format_instruct_messages(msgs)
        else:
            prompt_string = user_input

        add_special_tokens = not self.is_instruct

        if not hooks or self.cartridge is None:
            return self.backend.generate(
                self.model,
                self.tokenizer,
                prompt=prompt_string,
                cartridge=None,
                max_tokens=eff_max_tokens,
                temperature=eff_temp,
                add_special_tokens=add_special_tokens,
            )

        effective_cartridge = self._build_effective_cartridge(eff_concept_text)
        return self.backend.generate(
            self.model,
            self.tokenizer,
            prompt=prompt_string,
            cartridge=effective_cartridge,
            max_tokens=eff_max_tokens,
            temperature=eff_temp,
            add_special_tokens=add_special_tokens,
            style_coeff=self.style_coeff,
            concept_coeff=self.concept_coeff,
            logic_coeff=self.logic_coeff,
        )

    def remove_hooks(self) -> None:
        """Delegate hook cleanup to the underlying backend."""
        self.backend.remove_hooks(self.model)

    def chat_loop(self) -> None:
        """Interactive terminal REPL supporting dynamic steering controls and v1/v2/v2.1 inspection."""
        ver_str = f"v{self.cartridge.version}" if self.cartridge is not None else "Base"
        print(
            f"\n{Colors.BOLD}--- Cartridge Player Ready [{self.backend.name.upper()} | {ver_str}] ---{Colors.ENDC}"
        )
        print(
            "Commands: /style <alpha>, /concept <val>, /logic <val>, /temp <val>, "
            "/info, /mode, /step, /clear, /exit"
        )
        print(
            f"Current Config -> Style: {self.style_coeff}, Concept: {self.concept_coeff}, "
            f"Logic: {self.logic_coeff}, Temp: {self.temp}, MaxTokens: {self.max_tokens}"
        )

        context = ""
        messages: List[Dict[str, str]] = []
        continuous_mode = False
        print(
            f"{Colors.WARNING}Mode: Single-turn | Output: "
            f"{'Step-by-step' if self.step_mode else 'Full smooth'} "
            f"(use /mode and /step to toggle){Colors.ENDC}"
        )

        while True:
            try:
                user_input = input(f"\n{Colors.CYAN}User > {Colors.ENDC}").strip()
                if not user_input:
                    continue

                cmd_lower = user_input.lower()
                if cmd_lower in ("/exit", "/quit"):
                    break
                if cmd_lower == "/clear":
                    context = ""
                    messages = []
                    print(f"{Colors.WARNING}Context cleared.{Colors.ENDC}")
                    continue
                if cmd_lower == "/info":
                    print(self.format_cartridge_info())
                    continue
                if cmd_lower == "/mode":
                    continuous_mode = not continuous_mode
                    mode_str = "Continuous" if continuous_mode else "Single-turn"
                    print(f"{Colors.WARNING}Mode switched to: {mode_str}{Colors.ENDC}")
                    continue
                if cmd_lower == "/step":
                    self.step_mode = not self.step_mode
                    self._step_mode_user_toggled = True
                    step_str = "Step-by-step line pause" if self.step_mode else "Full smooth output"
                    print(f"{Colors.WARNING}Output mode switched to: {step_str}{Colors.ENDC}")
                    continue

                if cmd_lower.startswith("/style"):
                    try:
                        self.style_coeff = float(user_input.split()[1])
                        print(f"{Colors.WARNING}Style Coeff (alpha) set to {self.style_coeff}{Colors.ENDC}")
                    except (IndexError, ValueError):
                        print("Usage: /style <alpha>  (e.g. /style 1.0)")
                    continue
                if cmd_lower.startswith("/concept"):
                    try:
                        self.concept_coeff = float(user_input.split()[1])
                        print(f"{Colors.WARNING}Concept Coeff set to {self.concept_coeff}{Colors.ENDC}")
                    except (IndexError, ValueError):
                        print("Usage: /concept <val>  (e.g. /concept 0.5)")
                    continue
                if cmd_lower.startswith("/logic"):
                    try:
                        self.logic_coeff = float(user_input.split()[1])
                        print(f"{Colors.WARNING}Logic Coeff set to {self.logic_coeff}{Colors.ENDC}")
                    except (IndexError, ValueError):
                        print("Usage: /logic <val>  (e.g. /logic 1.0)")
                    continue
                if cmd_lower.startswith("/temp"):
                    try:
                        self.temp = float(user_input.split()[1])
                        print(f"{Colors.WARNING}Temperature set to {self.temp}{Colors.ENDC}")
                    except (IndexError, ValueError):
                        print("Usage: /temp <val>  (e.g. /temp 0.7)")
                    continue
                if cmd_lower.startswith("/layer"):
                    try:
                        max_l = len(get_transformer_layers(self.model))
                        self.style_layers = parse_layers(user_input.split()[1], max_l)
                        print(f"{Colors.WARNING}Style Layers set to {self.style_layers}{Colors.ENDC}")
                    except Exception:
                        print("Usage: /layer 15, /layer 15-20, /layer 20+")
                    continue
                if cmd_lower.startswith("/clayer"):
                    try:
                        max_l = len(get_transformer_layers(self.model))
                        self.concept_layers = parse_layers(user_input.split()[1], max_l)
                        print(f"{Colors.WARNING}Concept Layers set to {self.concept_layers}{Colors.ENDC}")
                    except Exception:
                        print("Usage: /clayer 10, /clayer 5-10")
                    continue

                print(
                    f"{Colors.BLUE}AI (S:{self.style_coeff} C:{self.concept_coeff} "
                    f"L:{self.logic_coeff} T:{self.temp})...{Colors.ENDC}",
                    end="",
                    flush=True,
                )

                if self.is_instruct:
                    if continuous_mode:
                        messages.append({"role": "user", "content": user_input})
                        resp = self.generate(
                            user_input,
                            hooks=True,
                            messages=messages,
                            concept_text=user_input,
                        )
                    else:
                        resp = self.generate(user_input, hooks=True)
                else:
                    if continuous_mode:
                        context += f'"{user_input}"\n'
                    else:
                        context = f'"{user_input}"\n'
                    resp = self.generate(
                        context,
                        hooks=True,
                        raw_prompt=True,
                        concept_text=user_input,
                    )

                clean_response = resp.strip("\r\n")
                print("\r" + " " * 64 + "\r", end="")

                is_legacy_v1_repe = (
                    self.cartridge is not None and not self.is_v2_cartridge()
                )

                if not self.step_mode and not is_legacy_v1_repe:
                    accepted_text = clean_response
                    print(f"{Colors.GREEN}AI > {accepted_text}{Colors.ENDC}")
                else:
                    lines = clean_response.split("\n")
                    prev_line: Optional[str] = None
                    accepted_lines: List[str] = []
                    non_empty_lines = [ln.strip() for ln in lines if ln.strip()]
                    for i, line_clean in enumerate(non_empty_lines):
                        if is_legacy_v1_repe and line_clean == prev_line:
                            break
                        print(f"{Colors.GREEN}AI > {line_clean}{Colors.ENDC}")
                        accepted_lines.append(line_clean)
                        prev_line = line_clean

                        if self.step_mode and i < len(non_empty_lines) - 1:
                            cont = input(
                                f"{Colors.CYAN}(Press Enter for next line, or type anything to stop){Colors.ENDC}"
                            )
                            if cont.strip():
                                break
                    accepted_text = "\n".join(accepted_lines)

                if continuous_mode and accepted_text.strip():
                    if self.is_instruct:
                        messages.append({"role": "assistant", "content": accepted_text.strip()})
                    else:
                        context += accepted_text.rstrip("\n") + "\n"

            except KeyboardInterrupt:
                print()
                break
            except Exception as e:
                print(f"\n{Colors.FAIL}Error: {e}{Colors.ENDC}")
                self.remove_hooks()


# Backward-compatibility alias for legacy v1 MLX scripts
MLXCartridgePlayer = CartridgePlayer


def build_arg_parser(default_backend: str = "auto") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified Dual-Backend (MLX / PyTorch) Cartridge Player"
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "mlx", "torch"],
        default=default_backend,
        help="Execution backend ('auto' resolves CUDA -> Apple MLX -> CPU PyTorch)",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["auto", "bf16", "fp16", "8bit", "4bit"],
        default="auto",
        help="Model loading precision (used by PyTorch/CUDA and MLX 8bit in-memory quantization)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path or HF repo ID of base model (optional if resolvable from cartridge manifest.json)",
    )
    parser.add_argument(
        "--cartridge",
        type=str,
        required=True,
        help="Path to Cartridge directory containing manifest.json",
    )
    parser.add_argument(
        "--instruct",
        type=str,
        choices=["true", "false", "auto"],
        default="auto",
        help="Use instruct chat template ('auto' checks model name and tokenizer.chat_template)",
    )
    parser.add_argument(
        "--template",
        type=str,
        choices=["chatml", "llama2", "llama3", "default"],
        default=None,
        help="Force a specific chat template",
    )
    parser.add_argument(
        "--style_coeff",
        type=float,
        default=None,
        help="Override style coefficient / alpha (defaults to cartridge manifest: 1.0 for v2, 0.5 for v1)",
    )
    parser.add_argument(
        "--concept_coeff",
        type=float,
        default=None,
        help="Override concept steering coefficient",
    )
    parser.add_argument(
        "--logic_coeff",
        type=float,
        default=None,
        help="Override logic soft prompt scaling coefficient",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate per turn (default: 256)",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7; use 0.0 for greedy)",
    )
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    default_backend: str = "auto",
) -> None:
    parser = build_arg_parser(default_backend=default_backend)
    args = parser.parse_args(argv)

    try:
        player = CartridgePlayer(
            model_path=args.model_path,
            cartridge=args.cartridge,
            backend=args.backend,
            precision=args.precision,
            instruct_mode=args.instruct,
            template=args.template,
            style_coeff=args.style_coeff,
            concept_coeff=args.concept_coeff,
            logic_coeff=args.logic_coeff,
            max_tokens=args.max_tokens,
            temperature=args.temp,
        )
    except ValueError as err:
        print(f"{Colors.FAIL}✘ {err}{Colors.ENDC}")
        return

    player.chat_loop()


__all__ = [
    "CHAT_TEMPLATES",
    "CartridgePlayer",
    "Colors",
    "MLXCartridgePlayer",
    "build_arg_parser",
    "find_model_from_cache",
    "infer_model_path_from_cartridge",
    "main",
    "parse_layers",
    "resolve_model_path",
]


if __name__ == "__main__":
    main()
