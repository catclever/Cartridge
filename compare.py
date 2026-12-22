"""
Unified Dual-Backend Cartridge Comparison Tool (`compare.py`).
"""

# [ARCHITECTURE NOTE - Multi-Cartridge Dual-Backend Comparison]
#   Unified `play.py` exports `CartridgePlayer` and `find_model_from_cache` backed by
#   `pipeline.backends` (`MLXBackend` & `TorchBackend`). `compare.py` leverages
#   `player.generate(prompt, hooks=False | True)` symmetrically across MLX and PyTorch, and
#   supports optional 3-way comparison (`--cartridge_b` for Base vs Cartridge A vs Cartridge B)
#   plus non-interactive evaluation modes (`--once <prompt>` and `--prompts <file>`).
#   Caveats:
#    - When comparing two cartridges (`--cartridge` and `--cartridge_b`) on a single loaded base
#      model instance, both cartridges MUST target compatible `base_model` architectures (matching
#      `d_model` and layer indices). A warning is emitted if their `manifest.json` `base_model`
#      stems diverge.
#    - Rebinding via `player.load_cartridge(...)` restores each cartridge's manifest default
#      coefficients (e.g., `alpha=1.0` for `sae_soft_clamp`) unless explicit CLI overrides
#      (`--style_coeff`, etc.) were supplied.
#    - Runtime hooks are always detached inside `finally` blocks per generation call, preventing
#      cross-column hook leakage between Base, Cartridge A, and Cartridge B.

import argparse
import copy
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Union

from pipeline.libs.hf_resolver import normalize_model_stem
from pipeline.runtime.bundle_io import (
    CartridgeRuntimeConfig,
    compose_cartridges,
    load_cartridge_bundle,
)
from pipeline.runtime.concept_atlas_v2 import (
    LEGAL_CONCEPT_V2_ONE_HOP_MODES,
    LEGAL_CONCEPT_V2_ROUTER_MODES,
    ConceptAtlasV2Config,
)
from pipeline.runtime.player import (
    CartridgePlayer,
    Colors,
    _load_and_merge_concept_atlases,
    find_model_from_cache,
    infer_model_path_from_cartridge,
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

_stem_of_model = normalize_model_stem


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
    extras: List[str] = []
    if cfg.slot2_cognition_bank is not None:
        extras.append(f"S2:L{','.join(map(str, cfg.slot2_cognition_bank.layers))}")
    if cfg.slot3_attitude_bank is not None:
        extras.append(f"S3:L{','.join(map(str, cfg.slot3_attitude_bank.steer_layers))}")
    if cfg.concept_atlas is not None and cfg.concept_atlas_enabled:
        extras.append(f"S4:Atlas({cfg.concept_atlas.num_capsules})")
    extra_str = f" · {'+'.join(extras)}" if extras else ""
    return f"{cfg.name} (v{cfg.version} · {cfg.style_type}{extra_str})"


def _apply_concept_overrides(
    cfg: CartridgeRuntimeConfig,
    args: argparse.Namespace,
    mounted_atlas: Optional[ConceptAtlasV2Config] = None,
) -> CartridgeRuntimeConfig:
    """Apply Slot 4 ConceptAtlas v2 CLI overrides cleanly onto a loaded CartridgeRuntimeConfig."""
    out = copy.deepcopy(cfg)
    if mounted_atlas is not None:
        out.concept_atlas = copy.deepcopy(mounted_atlas)
    if getattr(args, "no_concepts", False):
        out.concept_atlas_enabled = False
        out.faceted_concepts_enabled = False
    if getattr(args, "concept_stage", None) is not None:
        out.concept_stage = int(args.concept_stage)
    if getattr(args, "concept_persona", None) is not None:
        cp = str(args.concept_persona).strip()
        out.concept_persona = None if (not cp or cp.lower() in ("none", "off", "default")) else cp
    if getattr(args, "concept_router", None) is not None:
        out.concept_router_mode = str(args.concept_router).strip()
    if getattr(args, "concept_1hop", None) is not None:
        out.concept_1hop_mode = str(args.concept_1hop).strip()
    out.__post_init__()
    return out


def _format_slot23_telemetry_summary(player: CartridgePlayer) -> Optional[str]:
    cfg = player.cartridge
    if cfg is None:
        return None
    has_s2 = cfg.slot2_cognition_bank is not None and bool(getattr(player, "slot2_enabled", True))
    has_s3 = cfg.slot3_attitude_bank is not None and bool(getattr(player, "slot3_enabled", True))
    has_s4 = cfg.concept_atlas is not None and bool(getattr(player, "concept_atlas_enabled", True))
    if not has_s2 and not has_s3 and not has_s4:
        return None
    parts: List[str] = []
    if has_s2 and hasattr(player, "get_last_slot2_telemetry"):
        t2 = player.get_last_slot2_telemetry()
        parts.append(
            f"Slot2(calls={t2.get('total_calls', 0)}, active_toks={t2.get('active_tokens', 0)}, "
            f"max_g={float(t2.get('max_gate', 0.0)):.3f})"
        )
    if has_s3 and hasattr(player, "get_last_slot3_telemetry"):
        t3 = player.get_last_slot3_telemetry()
        parts.append(
            f"Slot3(fired={t3.get('fired', False)}, t0={t3.get('token0_fired', False)}, "
            f"dormant={t3.get('dormant_short_circuit', False)}, cl={t3.get('winning_cluster_id')})"
        )
    if has_s4 and hasattr(player, "get_last_concept_atlas_telemetry"):
        t4 = player.get_last_concept_atlas_telemetry()
        parts.append(
            f"Slot4(active={t4.get('capsule_active', False)}, ids={t4.get('final_capsule_ids', [])}, "
            f"wp={float(t4.get('world_prob', 0.0)):.3f})"
        )
    if has_s2 and has_s3 and hasattr(player, "get_last_cohab_telemetry"):
        tc = player.get_last_cohab_telemetry()
        jd = tc.get("joint_delta", {}) if isinstance(tc, dict) else {}
        parts.append(
            f"Cohab(cap_hits={jd.get('total_cap_hits', 0)}, "
            f"max_eff={float(jd.get('max_effective_ratio', 0.0)):.3f})"
        )
    return " | ".join(parts) if parts else None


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
            print(f"{Colors.GREEN}{resp_a.strip()}{Colors.ENDC}")
            tel_a = _format_slot23_telemetry_summary(player)
            if tel_a:
                print(f"{Colors.BLUE}  [Telemetry A] {tel_a}{Colors.ENDC}")
            print()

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
                print(f"{Colors.HEADER}{resp_b.strip()}{Colors.ENDC}")
                tel_b = _format_slot23_telemetry_summary(player)
                if tel_b:
                    print(f"{Colors.BLUE}  [Telemetry B] {tel_b}{Colors.ENDC}")
                print()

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
        help="Optional second Cartridge v2 directory (Cartridge B, e.g. compare two v2 cartridges side-by-side)",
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
    parser.add_argument(
        "--attitude_card",
        type=str,
        default=None,
        help="Optional donor Cartridge directory to supply the Slot 3 Attitude slot",
    )
    parser.add_argument(
        "--cohab_mode",
        type=str,
        choices=["mode_a", "mode_b"],
        default=None,
        help="Optional Slot 2 x Slot 3 cohabitation mode override ('mode_a' | 'mode_b')",
    )
    parser.add_argument(
        "--no_slot2",
        action="store_true",
        help="Disable Slot 2 multi-topic cognition across compared cartridges",
    )
    parser.add_argument(
        "--no_slot3",
        action="store_true",
        help="Disable Slot 3 ValueForest attitude across compared cartridges",
    )
    parser.add_argument(
        "--slot2_coeff",
        type=float,
        default=None,
        help="Optional global override for Slot 2 multi-topic cognition coefficient",
    )
    parser.add_argument(
        "--slot3_coeff",
        type=float,
        default=None,
        help="Optional global override for Slot 3 ValueForest attitude coefficient",
    )
    parser.add_argument(
        "--gearbox",
        type=str,
        default=None,
        help="Path to Gearbox v2 Turn-Local Ephemeral Clutch .safetensors file or directory",
    )
    parser.add_argument(
        "--no_gearbox",
        action="store_true",
        help="Disable Gearbox v2 Turn-Local Ephemeral Clutch even if mounted or configured",
    )
    parser.add_argument(
        "--gearbox_lang",
        type=str,
        choices=["zh", "en", "ja", "fr"],
        default=None,
        help="Override Gearbox v2 deterministic language router",
    )
    parser.add_argument(
        "--gearbox_fade_start",
        type=int,
        default=None,
        help="Override decode step at which Gearbox v2 additive mask fade starts (use -1 for no fade)",
    )
    parser.add_argument(
        "--concept_atlas",
        action="append",
        default=None,
        help="Path(s) to Slot 4 ConceptAtlas v2 .safetensors file or directory (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--concept_stage",
        type=int,
        default=None,
        help="Timeline stage lock (int >= 0 for ConceptAtlas v2) across compared cartridges",
    )
    parser.add_argument(
        "--concept_persona",
        type=str,
        default=None,
        help="Active subjective perspective persona ID for Slot 4 ConceptAtlas v2",
    )
    parser.add_argument(
        "--concept_router",
        type=str,
        choices=list(LEGAL_CONCEPT_V2_ROUTER_MODES),
        default=None,
        help="Override Slot 4 ConceptAtlas v2 router mode",
    )
    parser.add_argument(
        "--concept_1hop",
        type=str,
        choices=list(LEGAL_CONCEPT_V2_ONE_HOP_MODES),
        default=None,
        help="Override Slot 4 ConceptAtlas v2 1-hop entity follower mode",
    )
    parser.add_argument(
        "--no_concepts",
        action="store_true",
        help="Disable Slot 4 Concepts (ConceptAtlas v2 and legacy Faceted Concepts) across compared cartridges",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="pipeline/config.yaml",
        help="Path to pipeline YAML config for chassis defaults (default: pipeline/config.yaml)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg_a = load_cartridge_bundle(args.cartridge)
    cfg_b = load_cartridge_bundle(args.cartridge_b) if args.cartridge_b else None
    if args.attitude_card:
        cfg_a = compose_cartridges(
            cfg_a,
            attitude_from=args.attitude_card,
            cohab_mode=args.cohab_mode,
        )
        if cfg_b is not None:
            cfg_b = compose_cartridges(
                cfg_b,
                attitude_from=args.attitude_card,
                cohab_mode=args.cohab_mode,
            )

    mounted_atlas: Optional[ConceptAtlasV2Config] = (
        _load_and_merge_concept_atlases(args.concept_atlas) if args.concept_atlas else None
    )
    cfg_a = _apply_concept_overrides(cfg_a, args, mounted_atlas=mounted_atlas)
    if cfg_b is not None:
        cfg_b = _apply_concept_overrides(cfg_b, args, mounted_atlas=mounted_atlas)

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
        slot2_coeff=args.slot2_coeff,
        slot3_coeff=args.slot3_coeff,
        no_slot2=args.no_slot2,
        no_slot3=args.no_slot3,
        cohab_mode=args.cohab_mode,
        max_tokens=args.max_tokens,
        temperature=args.temp,
        gearbox_path=args.gearbox,
        no_gearbox=args.no_gearbox,
        gearbox_lang=args.gearbox_lang,
        gearbox_fade_start=args.gearbox_fade_start,
        concept_atlas_path=mounted_atlas,
        concept_stage=args.concept_stage,
        concept_persona=args.concept_persona,
        concept_router_mode=args.concept_router,
        concept_1hop_mode=args.concept_1hop,
        no_concepts=args.no_concepts,
        config_path=args.config,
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

    gb_cfg = player._gearbox_cfg or (player.cartridge.gearbox if player.cartridge is not None else None)
    if player.gearbox_active() and gb_cfg is not None:
        fade_step = (
            player.gearbox_fade_start
            if player._gearbox_fade_overridden
            else gb_cfg.fade_schedule.fade_start_step
        )
        print(
            f"{Colors.GREEN}Chassis Gearbox: ACTIVE ({gb_cfg.gearbox_id} | "
            f"langs={gb_cfg.langs}, lang={player.gearbox_lang or 'auto'}, fade_start={fade_step}){Colors.ENDC}"
        )
    else:
        print(f"{Colors.WARNING}Chassis Gearbox: OFF{Colors.ENDC}")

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
