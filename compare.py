"""
Unified Dual-Backend Cartridge Comparison Tool (`compare.py`).
"""

# [BUG FIX & UPGRADE NOTE - Broken `play` Import & Multi-Cartridge Dual-Backend Comparison]
# 1. Problem fixed:
#    Legacy `compare.py` imported `from play import CartridgePlayer, Colors, find_model_from_cache`,
#    which immediately raised `ImportError` at startup because v1 `play.py` only defined
#    `MLXCartridgePlayer` (without `.generate(hooks=...)` or `find_model_from_cache`), while
#    `CartridgePlayer` and `find_model_from_cache` only existed in `play_pt.py`.
# 2. Method / logic used:
#    Unified `play.py` now exports `CartridgePlayer` and `find_model_from_cache` backed by
#    `pipeline.backends` (`MLXBackend` & `TorchBackend`). `compare.py` leverages
#    `player.generate(prompt, hooks=False | True)` symmetrically across MLX and PyTorch, and adds
#    optional 3-way comparison (`--cartridge_b` for Base vs Cartridge v1 vs Cartridge v2) plus
#    non-interactive evaluation modes (`--once <prompt>` and `--prompts <file>`).
# 3. Caveats for subsequent development:
#    - When comparing two cartridges (`--cartridge` and `--cartridge_b`) on a single loaded base
#      model instance, both cartridges MUST target compatible `base_model` architectures (matching
#      `d_model` and layer indices). A warning is emitted if their `manifest.json` `base_model`
#      stems diverge.
#    - Rebinding via `player.load_cartridge(...)` restores each cartridge's manifest default
#      coefficients (e.g., `style_coeff=0.5` for v1 `repe_vector` vs `alpha=1.0` for v2
#      `sae_soft_clamp`) unless explicit CLI overrides (`--style_coeff`, etc.) were supplied.
#    - Runtime hooks are always detached inside `finally` blocks per generation call, preventing
#      cross-column hook leakage between Base, Cartridge A, and Cartridge B.

import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Union

from pipeline.backends import CartridgeRuntimeConfig, load_cartridge_bundle
from play import (
    CartridgePlayer,
    Colors,
    find_model_from_cache,
    infer_model_path_from_cartridge,
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

_QUANT_STRIP_RE = re.compile(
    r"[-_](?:4bit|8bit|awq|gptq|1m-4bit|int4|int8|bnb|fp16|bf16|mlx).*$",
    flags=re.IGNORECASE,
)


def _stem_of_model(name: str) -> str:
    if not name:
        return ""
    leaf = name.strip().rstrip("/\\").split("/")[-1]
    return _QUANT_STRIP_RE.sub("", leaf).lower()


def load_prompts_file(path: str) -> List[str]:
    """Load evaluation prompts from a `.txt` (line-delimited) or `.json` file."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Prompts file not found: {path}")

    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        prompts: List[str] = []
        if isinstance(data, list):
            for item in data:
                if isinstance(item, str) and item.strip():
                    prompts.append(item.strip())
                elif isinstance(item, dict):
                    for key in ("prompt", "question", "input", "text"):
                        val = item.get(key)
                        if isinstance(val, str) and val.strip():
                            prompts.append(val.strip())
                            break
        return prompts

    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]


def _format_cartridge_tag(cfg: CartridgeRuntimeConfig) -> str:
    return f"{cfg.name} (v{cfg.version} · {cfg.style_type})"


def compare_single_prompt(
    player: CartridgePlayer,
    prompt: str,
    cartridge_a: Union[str, CartridgeRuntimeConfig],
    cartridge_b: Optional[Union[str, CartridgeRuntimeConfig]] = None,
    max_tokens: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run a single prompt through Base Model, Cartridge A, and optional Cartridge B
    on the same `CartridgePlayer` instance and return structured outputs.
    """
    cfg_a = (
        cartridge_a
        if isinstance(cartridge_a, CartridgeRuntimeConfig)
        else load_cartridge_bundle(cartridge_a)
    )
    cfg_b = (
        None
        if cartridge_b is None
        else (
            cartridge_b
            if isinstance(cartridge_b, CartridgeRuntimeConfig)
            else load_cartridge_bundle(cartridge_b)
        )
    )

    prev_quiet = player.quiet
    player.quiet = True
    try:
        if verbose:
            print("-" * 68)
            print(f"{Colors.BOLD}[Prompt]{Colors.ENDC} {prompt}\n")
            print(f"{Colors.CYAN}[Base Model] Generating...{Colors.ENDC}")

        resp_base = player.generate(prompt, hooks=False, max_tokens=max_tokens)
        if verbose:
            print(f"{Colors.CYAN}{resp_base.strip()}{Colors.ENDC}\n")

        player.load_cartridge(cfg_a)
        tag_a = _format_cartridge_tag(cfg_a)
        if verbose:
            print(
                f"{Colors.GREEN}[Cartridge A | {tag_a} | "
                f"S:{player.style_coeff} C:{player.concept_coeff} L:{player.logic_coeff}] Generating...{Colors.ENDC}"
            )
        resp_a = player.generate(prompt, hooks=True, max_tokens=max_tokens)
        if verbose:
            print(f"{Colors.GREEN}{resp_a.strip()}{Colors.ENDC}\n")

        resp_b: Optional[str] = None
        if cfg_b is not None:
            player.load_cartridge(cfg_b)
            tag_b = _format_cartridge_tag(cfg_b)
            if verbose:
                print(
                    f"{Colors.HEADER}[Cartridge B | {tag_b} | "
                    f"S:{player.style_coeff} C:{player.concept_coeff} L:{player.logic_coeff}] Generating...{Colors.ENDC}"
                )
            resp_b = player.generate(prompt, hooks=True, max_tokens=max_tokens)
            if verbose:
                print(f"{Colors.HEADER}{resp_b.strip()}{Colors.ENDC}\n")

        if verbose:
            print("-" * 68)
    finally:
        player.quiet = prev_quiet
        player.remove_hooks()

    return {
        "prompt": prompt,
        "base": resp_base,
        "cartridge_a": resp_a,
        "cartridge_b": resp_b,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified Cartridge Comparator (Base vs Cartridge A [vs Cartridge B])"
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "mlx", "torch"],
        default="auto",
        help="Execution backend ('auto' resolves CUDA -> Apple MLX -> CPU PyTorch)",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["auto", "bf16", "fp16", "8bit", "4bit"],
        default="auto",
        help="Model loading precision",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path or HF repo ID of base model (optional if resolvable from manifest.json)",
    )
    parser.add_argument(
        "--cartridge",
        type=str,
        required=True,
        help="Primary Cartridge directory (Cartridge A)",
    )
    parser.add_argument(
        "--cartridge_b",
        type=str,
        default=None,
        help="Optional second Cartridge directory (Cartridge B, e.g. compare v1 vs v2 side-by-side)",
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
        "--once",
        type=str,
        default=None,
        help="Run a single comparison prompt non-interactively and exit",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        default=None,
        help="Path to a .txt or .json file of prompts to evaluate non-interactively",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate per response (default: 256)",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7; use 0.0 for deterministic greedy decoding)",
    )
    parser.add_argument(
        "--style_coeff",
        type=float,
        default=None,
        help="Optional global override for style coefficient / alpha across compared cartridges",
    )
    parser.add_argument(
        "--concept_coeff",
        type=float,
        default=None,
        help="Optional global override for concept steering coefficient",
    )
    parser.add_argument(
        "--logic_coeff",
        type=float,
        default=None,
        help="Optional global override for logic soft prompt coefficient",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg_a = load_cartridge_bundle(args.cartridge)
    cfg_b = load_cartridge_bundle(args.cartridge_b) if args.cartridge_b else None

    if cfg_b is not None and cfg_a.base_model and cfg_b.base_model:
        stem_a = _stem_of_model(cfg_a.base_model)
        stem_b = _stem_of_model(cfg_b.base_model)
        if stem_a and stem_b and stem_a != stem_b:
            print(
                f"{Colors.WARNING}Warning: Cartridge A targets '{cfg_a.base_model}' while "
                f"Cartridge B targets '{cfg_b.base_model}'. Ensure d_model and layers match!{Colors.ENDC}",
                flush=True,
            )

    model_path = args.model_path
    if not model_path:
        model_path = infer_model_path_from_cartridge(args.cartridge)
    if not model_path and args.cartridge_b:
        model_path = infer_model_path_from_cartridge(args.cartridge_b)
    if not model_path and cfg_a.base_model:
        model_path = find_model_from_cache(cfg_a.base_model)

    if not model_path:
        print(
            f"{Colors.FAIL}Could not determine model path from cache. Please specify --model_path.{Colors.ENDC}"
        )
        return []

    player = CartridgePlayer(
        model_path=model_path,
        cartridge=cfg_a,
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

    print(f"\n{Colors.BOLD}=== Cartridge Comparator [{player.backend.name.upper()}] ==={Colors.ENDC}")
    header_parts = [
        f"{Colors.CYAN}Base Model{Colors.ENDC}",
        f"{Colors.GREEN}Cartridge A: {_format_cartridge_tag(cfg_a)}{Colors.ENDC}",
    ]
    if cfg_b is not None:
        header_parts.append(
            f"{Colors.HEADER}Cartridge B: {_format_cartridge_tag(cfg_b)}{Colors.ENDC}"
        )
    print(" vs ".join(header_parts))

    # Non-interactive batch / single-shot mode (`--once` and/or `--prompts`)
    batch_prompts: List[str] = []
    if args.once:
        batch_prompts.append(args.once.strip())
    if args.prompts:
        batch_prompts.extend(load_prompts_file(args.prompts))

    results: List[Dict[str, Any]] = []
    if batch_prompts:
        for p in batch_prompts:
            if not p:
                continue
            res = compare_single_prompt(
                player=player,
                prompt=p,
                cartridge_a=cfg_a,
                cartridge_b=cfg_b,
                max_tokens=args.max_tokens,
                verbose=True,
            )
            results.append(res)
        return results

    # Interactive comparison loop
    print("Type your prompt to compare outputs side-by-side. Type /exit to quit.\n")
    while True:
        try:
            user_input = input(f"{Colors.BOLD}Prompt > {Colors.ENDC}").strip()
            if not user_input:
                continue
            if user_input.lower() in ("/exit", "/quit"):
                break
            res = compare_single_prompt(
                player=player,
                prompt=user_input,
                cartridge_a=cfg_a,
                cartridge_b=cfg_b,
                max_tokens=args.max_tokens,
                verbose=True,
            )
            results.append(res)
        except KeyboardInterrupt:
            print()
            break
        except Exception as e:
            print(f"{Colors.FAIL}Error: {e}{Colors.ENDC}")
            player.remove_hooks()

    return results


__all__ = [
    "build_arg_parser",
    "compare_single_prompt",
    "load_prompts_file",
    "main",
]


if __name__ == "__main__":
    main()
