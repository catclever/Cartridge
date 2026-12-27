#!/usr/bin/env python3
"""
Cartridge CLI & Interactive REPL Frontend (`play.py`).

Thin interactive CLI entrypoint wrapping `pipeline.runtime.player.CartridgePlayer`.
Supports v2.0 (`sae_soft_clamp` + `lexical_match_only` + `logic_prompt`), v2.1 multi-layer
bidirectional zero-softplus SAE slices + False Free Will v2 dynamic sensitization, v2.2 Slot 5
Synaptic Bridges, Gearbox v2 Turn-Local Ephemeral Clutches, and Slot 4 Concept Packs.
"""

import argparse
import sys
from typing import Optional, Sequence

try:
    import readline  # noqa: F401
except ImportError:
    pass

from pipeline.runtime.concept_atlas_v2 import (
    LEGAL_CONCEPT_V2_ONE_HOP_MODES,
    LEGAL_CONCEPT_V2_ROUTER_MODES,
)
from pipeline.runtime.player import (
    CHAT_TEMPLATES,
    GEARBOX_PERSON_PRESETS,
    CartridgePlayer,
    Colors,
    _check_loaded_model_not_4bit,
    _infer_loaded_model_hidden_size,
    _is_v2_1_cartridge,
    _manifest_is_v2_1,
    _resolve_chassis_anti_warmth_path,
    _resolve_chassis_default_gearbox_path,
    _resolve_chassis_gearbox_preset_path,
    find_model_from_cache,
    infer_model_path_from_cartridge,
    parse_layers,
    resolve_model_path,
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass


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
        required=False,
        default=None,
        help="Path to Cartridge directory containing manifest.json",
    )
    parser.add_argument(
        "--style_card",
        type=str,
        default=None,
        help="Optional donor Cartridge directory to supply the Style/Thought slot",
    )
    parser.add_argument(
        "--cognition_card",
        type=str,
        default=None,
        help="Optional donor Cartridge directory to supply the Slot 2 Cognition slot",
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
        help="Disable Slot 2 multi-topic cognition even if present in Cartridge manifest",
    )
    parser.add_argument(
        "--no_slot3",
        action="store_true",
        help="Disable Slot 3 compiled ValueForest attitude even if present in Cartridge manifest",
    )
    parser.add_argument(
        "--slot2_coeff",
        type=float,
        default=None,
        help="Override Slot 2 multi-topic cognition scaling coefficient",
    )
    parser.add_argument(
        "--slot3_coeff",
        type=float,
        default=None,
        help="Override Slot 3 ValueForest attitude scaling coefficient",
    )
    parser.add_argument(
        "--concept_card",
        type=str,
        default=None,
        help="Optional donor Cartridge directory to supply the Concept slot",
    )
    parser.add_argument(
        "--logic_card",
        type=str,
        default=None,
        help="Optional donor Cartridge directory to supply the Logic slot",
    )
    parser.add_argument(
        "--bridge",
        action="append",
        default=None,
        help="Mount a Slot 5 Synaptic Bridge .safetensors file (can be passed multiple times)",
    )
    parser.add_argument(
        "--bridge_coeff",
        type=float,
        default=None,
        help="Global scaling coefficient for Slot 5 Synaptic Bridges",
    )
    parser.add_argument(
        "--no_bridges",
        action="store_true",
        help="Disable all Slot 5 Synaptic Bridges even if present in manifest",
    )
    parser.add_argument(
        "--gearbox",
        type=str,
        default=None,
        help="Path to Gearbox v2 Turn-Local Ephemeral Clutch .safetensors file or directory",
    )
    parser.add_argument(
        "--gearbox_preset",
        type=str,
        choices=list(GEARBOX_PERSON_PRESETS),
        default=None,
        help=(
            "Mount a preloaded Gearbox v2 person preset from chassis registry "
            "(e.g. '0p_format', '0p_crisp_terse_t84', '0p_crisp_balanced_t144', "
            "'1p_embodied', '3p_narrator', '2p_direct'; mutually exclusive with --gearbox)"
        ),
    )
    parser.add_argument(
        "--early_voice",
        type=str,
        default=None,
        help="Path to optional #054 EarlyVoiceProjectorBank .safetensors file",
    )
    parser.add_argument(
        "--no_early_voice",
        action="store_true",
        help="Disable EarlyVoiceProjectorBank even if mounted or in manifest",
    )
    parser.add_argument(
        "--early_voice_coeff",
        type=float,
        default=None,
        help="Scaling coefficient for EarlyVoiceProjectorHook (default: None, preserves manifest/config value)",
    )
    parser.add_argument(
        "--early_voice_steady_decay_end_token",
        type=int,
        default=None,
        help="Optional decode token offset at which EarlyVoice/AntiWarmth steady tail decays to exact 0.0",
    )
    parser.add_argument(
        "--slot4_coact_slot2_scale",
        type=float,
        default=None,
        help="Turn-local Slot 2 backoff scale when Slot 4 concept capsules are active (default: None, preserves config 0.55)",
    )
    parser.add_argument(
        "--slot4_coact_early_voice_scale",
        type=float,
        default=None,
        help="Turn-local EarlyVoice backoff scale when Slot 4 concept capsules are active (default: None, preserves config 0.60)",
    )
    parser.add_argument(
        "--anti_warmth",
        action="store_true",
        help="Enable default AntiWarmthShellBank from chassis.anti_warmth_by_model in config.yaml",
    )
    parser.add_argument(
        "--anti_warmth_path",
        type=str,
        default=None,
        help="Explicit path to AntiWarmthShellBank .safetensors file (overrides default registry)",
    )
    parser.add_argument(
        "--anti_warmth_gamma",
        type=float,
        default=None,
        help="Suppression gamma for AntiWarmthShellHook (default: None, preserves manifest/config value)",
    )
    parser.add_argument(
        "--no_anti_warmth",
        action="store_true",
        help="Disable AntiWarmthShellBank even if enabled or in manifest",
    )
    parser.add_argument(
        "--no_gearbox",
        action="store_true",
        help="Disable Gearbox v2 Turn-Local Ephemeral Clutch even if mounted or in manifest",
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
        "--faceted_concepts",
        type=str,
        default=None,
        help="Path to Slot 4 Faceted Concept Pack .safetensors file or directory",
    )
    parser.add_argument(
        "--concept_atlas",
        action="append",
        default=None,
        help=(
            "Path(s) to Slot 4 ConceptAtlas v2 .safetensors file or directory "
            "(repeatable or comma-separated for multi-pack merge)"
        ),
    )
    parser.add_argument(
        "--concept_stage",
        type=int,
        default=None,
        help="Timeline stage lock (int >= 0 for ConceptAtlas v2, >= 1 for legacy Faceted Concepts)",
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
        "--concept_top_k",
        type=int,
        default=None,
        help="Override Slot 4 Faceted Concepts winning facet top_k (int >= 1)",
    )
    parser.add_argument(
        "--no_faceted_concepts",
        action="store_true",
        help="Disable Slot 4 Faceted Concepts even if mounted or in manifest",
    )
    parser.add_argument(
        "--no_concepts",
        action="store_true",
        help="Disable all Slot 4 Concepts (ConceptAtlas v2 and legacy Faceted Concepts)",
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
        help="Override style coefficient / alpha (defaults to cartridge manifest, typically 1.0)",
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
        "--warmth",
        type=float,
        default=None,
        help="Initial False Free Will v2 warmth s_0 in [0.0, 1.0]",
    )
    parser.add_argument(
        "--warmth_gamma",
        type=float,
        default=None,
        help="Per-turn exponential warmth decay gamma in (0.0, 1.0)",
    )
    parser.add_argument(
        "--no_auto_warmth",
        action="store_true",
        help="Disable automatic endogenous prompt resonance warmth triggering",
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
    parser.add_argument(
        "--config",
        type=str,
        default="pipeline/config.yaml",
        help="Path to pipeline YAML config for chassis defaults (default: pipeline/config.yaml)",
    )
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    default_backend: str = "auto",
) -> None:
    parser = build_arg_parser(default_backend=default_backend)
    args = parser.parse_args(argv)

    if (
        not args.cartridge
        and not args.attitude_card
        and not args.bridge
        and not args.gearbox
        and not args.gearbox_preset
        and not args.faceted_concepts
        and not args.concept_atlas
        and not args.early_voice
        and not args.anti_warmth
        and not args.anti_warmth_path
    ):
        parser.error(
            "Provide --cartridge, --attitude_card, --bridge, --gearbox, --gearbox_preset, "
            "--faceted_concepts, --concept_atlas, --early_voice, and/or --anti_warmth."
        )

    if args.gearbox and args.gearbox_preset:
        parser.error(
            "--gearbox and --gearbox_preset are mutually exclusive "
            "(Gearbox v2 enforces a single active clutch)."
        )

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
            warmth=args.warmth,
            warmth_gamma=args.warmth_gamma,
            no_auto_warmth=args.no_auto_warmth,
            style_card=args.style_card,
            cognition_card=args.cognition_card,
            attitude_card=args.attitude_card,
            concept_card=args.concept_card,
            logic_card=args.logic_card,
            cohab_mode=args.cohab_mode,
            slot2_coeff=args.slot2_coeff,
            slot3_coeff=args.slot3_coeff,
            no_slot2=args.no_slot2,
            no_slot3=args.no_slot3,
            bridge_files=args.bridge,
            bridge_coeff=args.bridge_coeff,
            no_bridges=args.no_bridges,
            gearbox_path=args.gearbox,
            gearbox_preset=args.gearbox_preset,
            no_gearbox=args.no_gearbox,
            gearbox_lang=args.gearbox_lang,
            gearbox_fade_start=args.gearbox_fade_start,
            faceted_concepts_path=args.faceted_concepts,
            no_faceted_concepts=args.no_faceted_concepts,
            concept_atlas_path=args.concept_atlas,
            concept_persona=args.concept_persona,
            concept_router_mode=args.concept_router,
            concept_1hop_mode=args.concept_1hop,
            no_concepts=args.no_concepts,
            concept_stage=args.concept_stage,
            concept_top_k=args.concept_top_k,
            early_voice_path=args.early_voice,
            no_early_voice=args.no_early_voice,
            early_voice_coeff=args.early_voice_coeff,
            early_voice_steady_decay_end_token=args.early_voice_steady_decay_end_token,
            slot4_coact_slot2_scale=args.slot4_coact_slot2_scale,
            slot4_coact_early_voice_scale=args.slot4_coact_early_voice_scale,
            anti_warmth=args.anti_warmth,
            anti_warmth_path=args.anti_warmth_path,
            anti_warmth_gamma=args.anti_warmth_gamma,
            no_anti_warmth=args.no_anti_warmth,
            config_path=args.config,
        )
    except (ValueError, FileNotFoundError) as err:
        print(f"{Colors.FAIL}✘ {err}{Colors.ENDC}")
        return

    player.chat_loop()


__all__ = [
    "CHAT_TEMPLATES",
    "CartridgePlayer",
    "Colors",
    "GEARBOX_PERSON_PRESETS",
    "_check_loaded_model_not_4bit",
    "_infer_loaded_model_hidden_size",
    "_is_v2_1_cartridge",
    "_manifest_is_v2_1",
    "_resolve_chassis_anti_warmth_path",
    "_resolve_chassis_default_gearbox_path",
    "_resolve_chassis_gearbox_preset_path",
    "build_arg_parser",
    "find_model_from_cache",
    "infer_model_path_from_cartridge",
    "main",
    "parse_layers",
    "resolve_model_path",
]


if __name__ == "__main__":
    main()
