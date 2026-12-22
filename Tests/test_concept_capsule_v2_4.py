"""
Unit Tests for Task #022: Slot 4 `Concepts v2` Atomic Capsule Data Layer,
CapsuleDataLinter, Automated Book-to-Capsules Pipeline, and Forge Integration.

Covers:
  1. `AtomicCapsuleSpec` 1:1 schema alignment & guardrails (Zero-Blacklist `exclude_aliases`,
     Zero Manual Trigger/FAQ/`Type-EF`/`Type-EE` fields, Zero Fourth-Wall & stage meta-prohibition),
     JSONL + `capsule_pack_manifest.json` round-trip, `matches_stage`, `is_visible_for_persona`.
  2. Lossless multi-pack merger (`world_base` + `character_private` + `community_addon`),
     preserving `community_addon` duplicates and resolving `on_id_conflict` (`namespace`,
     `precedence`, `error`, intra-pack conflict rejection).
  3. `CapsuleDataLinter` (`lint_capsule_pack` & `lint_raw_capsule_records`): prose purity
     (Markdown bullets forbidden), title fragment/short checks, reverse hindsight-patch
     warnings, token budget tiers (`<20`, `20..110`, `111..180`, `>180`), `AutoTermIndex`
     1-hop closure, variant ref detection, stage monotonicity leaks, and `perspective_topic_key`
     objective/subjective pairing & stage overlap.
  4. `concept_capsule_miner` Book-to-Capsules automated extraction on BOTH:
     - Harry Potter multi-stage Known-IP fixture (`known_ip=True`, Stage 4 vs Stage 7 isolation,
       Polyjuice SVO locking, `max_stage` transition, Snape double-agent perspective gap,
       Pensieve 1-hop artifact);
     - Original World (Mistport / 雾港秘境) multi-stage fixture (`第一卷`/`第二卷` auto-split,
       cross-stage `max_stage` closure without reverse patches, Markdown sanitization +
       targeted repair pass fixing variant 1-hop spelling & hindsight patch).
  5. `forge.py` + `soul_assembler.py` + `backends/base.py` integration:
     - `--slots concepts --extract_only` & `--slots concepts --skip_gate` (no model loaded!),
     - tampered JSONL rejection in `load_cartridge_bundle`,
     - end-to-end `forge_cartridge(..., slots="style,cognition,concepts")` + `export_composed_cartridge`,
     - legacy `FacetedConceptConfig` `--concepts_pack` backward compatibility.
"""

import asyncio
import importlib
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _install_draft_module_aliases() -> None:
    """
    When running pre-merge in the workspace sandbox, bind `*_task_022.py` drafts into
    canonical `sys.modules` slots so all intra-repo canonical imports test the draft code.
    After merge (when `*_task_022.py` files no longer exist), this is a clean no-op.
    """
    schema_draft = os.path.join(_REPO_ROOT, "pipeline", "concept_capsule_schema_task_022.py")
    miner_draft = os.path.join(_REPO_ROOT, "pipeline", "concept_capsule_miner_task_022.py")
    base_draft = os.path.join(_REPO_ROOT, "pipeline", "backends", "base_task_022.py")
    init_draft = os.path.join(_REPO_ROOT, "pipeline", "backends", "__init___task_022.py")
    soul_draft = os.path.join(_REPO_ROOT, "pipeline", "soul_assembler_task_022.py")
    forge_draft = os.path.join(_REPO_ROOT, "pipeline", "forge_task_022.py")

    if not any(
        os.path.isfile(p)
        for p in (schema_draft, miner_draft, base_draft, init_draft, soul_draft, forge_draft)
    ):
        return

    def _load_as(mod_name: str, file_path: str, is_pkg: bool = False) -> Tuple[types.ModuleType, bool]:
        existing = sys.modules.get(mod_name)
        if existing is not None and os.path.abspath(getattr(existing, "__file__", "") or "") == os.path.abspath(file_path):
            return existing, False
        locs = [os.path.dirname(file_path)] if is_pkg else None
        spec = importlib.util.spec_from_file_location(
            mod_name, file_path, submodule_search_locations=locs
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod, True

    import pipeline  # noqa: F401

    schema_reloaded = False
    if os.path.isfile(schema_draft):
        schema_mod, schema_reloaded = _load_as("pipeline.concept_capsule_schema", schema_draft)
        setattr(pipeline, "concept_capsule_schema", schema_mod)
        if schema_reloaded:
            for stale in (
                "pipeline.backends.base",
                "pipeline.backends",
                "pipeline.backends.mlx_backend",
                "pipeline.backends.torch_backend",
                "pipeline.soul_assembler",
                "play",
            ):
                sys.modules.pop(stale, None)

    if os.path.isfile(base_draft):
        _, base_reloaded = _load_as("pipeline.backends.base", base_draft)
        if base_reloaded or schema_reloaded:
            for stale in (
                "pipeline.backends",
                "pipeline.backends.mlx_backend",
                "pipeline.backends.torch_backend",
                "play",
            ):
                sys.modules.pop(stale, None)
        if os.path.isfile(init_draft):
            backends_pkg, _ = _load_as("pipeline.backends", init_draft, is_pkg=True)
        else:
            backends_pkg = importlib.import_module("pipeline.backends")
        setattr(pipeline, "backends", backends_pkg)
    elif os.path.isfile(init_draft):
        backends_pkg, _ = _load_as("pipeline.backends", init_draft, is_pkg=True)
        setattr(pipeline, "backends", backends_pkg)

    if os.path.isfile(soul_draft):
        soul_mod, _ = _load_as("pipeline.soul_assembler", soul_draft)
        setattr(pipeline, "soul_assembler", soul_mod)

    if os.path.isfile(miner_draft):
        miner_mod, _ = _load_as("pipeline.concept_capsule_miner", miner_draft)
        setattr(pipeline, "concept_capsule_miner", miner_mod)

    if os.path.isfile(forge_draft):
        forge_mod, _ = _load_as("pipeline.forge", forge_draft)
        setattr(pipeline, "forge", forge_mod)


_install_draft_module_aliases()

from pipeline.forge import (  # noqa: E402
    build_arg_parser as build_forge_arg_parser,
    forge_cartridge,
)
from pipeline.libs.sae_loader import PretrainedSAE  # noqa: E402
from pipeline.miners.capsules import (  # noqa: E402
    FORBIDDEN_FOURTH_WALL_SPOILER_PHRASES,
    FORBIDDEN_MANUAL_TRIGGER_FIELDS,
    SUBJECTIVE_PINK_ELEPHANT_PATTERNS,
    AtomicCapsuleSpec,
    CapsuleDataLinter,
    ConceptCapsulePack,
    build_arg_parser as build_miner_arg_parser,
    estimate_capsule_tokens,
    lint_capsule_pack,
    lint_raw_capsule_records,
    load_capsule_pack,
    main as miner_main,
    merge_capsule_packs,
    mine_capsules_from_book,
    mine_persona_overlay,
    mine_persona_overlay_async,
    sanitize_capsule_text,
    save_capsule_pack,
    split_book_into_stages,
)
from pipeline.miners.faceted_concepts import (  # noqa: E402
    ConceptEntityCore,
    ConceptFacetItem,
    FacetedConceptConfig,
    save_faceted_concepts_safetensors,
)
from pipeline.miners.soul_assembler import assemble_v2_1_soul_cartridge  # noqa: E402
from pipeline.runtime import (  # noqa: E402
    CONCEPT_CAPSULE_PACK_FORMAT_ID,
    AtomicCapsuleSpec as BackendsAtomicCapsuleSpec,
    ConceptCapsulePack as BackendsConceptCapsulePack,
    create_backend,
    export_composed_cartridge,
    load_capsule_pack as backends_load_capsule_pack,
    load_cartridge_bundle,
    save_capsule_pack as backends_save_capsule_pack,
)

HAS_TORCH = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)


class _ToyWordTokenizer:
    """Deterministic whitespace/char-aware tokenizer for testing token tiers."""

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        raw = str(text or "").strip()
        if not raw:
            return [1, 2] if add_special_tokens else []
        # Count whitespace-separated words; if single long CJK block without spaces, count chars
        parts = raw.split()
        toks: List[int] = []
        for p in parts:
            if any("\u4e00" <= ch <= "\u9fff" for ch in p):
                toks.extend(range(10, 10 + len(p)))
            else:
                toks.append(100)
        if add_special_tokens:
            return [1] + toks + [2]
        return toks


def _zh_prose_with_length(prefix: str, target_chars: int = 85) -> str:
    filler = "在古老石塔与潮汐钟楼交错的长街尽头，执灯人按照历代守则记录着每次信标轮换与档案交接的精确时序。"
    out = prefix
    while len(out) < target_chars:
        out += filler
    return out[:target_chars]


class TestConceptCapsuleSchemaV24(unittest.TestCase):
    def test_schema_alignment_guardrails_and_methods(self):
        spec = AtomicCapsuleSpec(
            capsule_id="hp_s7_seven_potters",
            title="七个波特行动",
            text=(
                "凤凰社在德思礼家撤离行动中启用七个波特行动，六名同伴饮下复方汤剂化作哈利诱饵分路突围。"
                "莱姆斯·卢平负责护送假扮哈利的乔治·韦斯莱，途中遭伏地魔与食死徒截击并折损穆迪。"
            ),
            source_pack="world_base",
            granularity="overview",
            min_stage=7,
            max_stage=9,
            perspective="subjective:lupin",
            perspective_topic_key="seven_potters_escort",
            afterglow_impulse={"vigilance": 0.65, "sorrow": 0.4},
        )
        self.assertEqual(BackendsAtomicCapsuleSpec, AtomicCapsuleSpec)
        self.assertEqual(BackendsConceptCapsulePack, ConceptCapsulePack)

        # Stage matching
        self.assertTrue(spec.matches_stage(None))
        self.assertFalse(spec.matches_stage(6))
        self.assertTrue(spec.matches_stage(7))
        self.assertTrue(spec.matches_stage(9))
        self.assertFalse(spec.matches_stage(10))

        # Persona visibility
        self.assertFalse(spec.is_visible_for_persona(None))
        self.assertFalse(spec.is_visible_for_persona("snape"))
        self.assertTrue(spec.is_visible_for_persona("lupin"))
        self.assertTrue(spec.is_subjective_for("lupin"))
        self.assertFalse(spec.is_subjective_for("snape"))

        obj_spec = AtomicCapsuleSpec(
            capsule_id="obj_1",
            title="雾灯司规约",
            text=_zh_prose_with_length("雾灯司负责维护雾港全域灯塔与海雾信号调度。", 60),
            perspective="objective",
        )
        self.assertTrue(obj_spec.is_visible_for_persona(None))
        self.assertTrue(obj_spec.is_visible_for_persona("anyone"))
        self.assertFalse(obj_spec.is_subjective_for("anyone"))

        # Round-trip to_dict / from_dict
        rt = AtomicCapsuleSpec.from_dict(spec.to_dict())
        self.assertEqual(rt, spec)

        # Zero-Blacklist Guard: non-empty exclude_aliases raises ValueError
        with self.assertRaises(ValueError):
            AtomicCapsuleSpec(
                capsule_id="bad_excl",
                title="乔治·韦斯莱",
                text=_zh_prose_with_length("乔治·韦斯莱经营笑话商店。", 50),
                exclude_aliases=("Georgia",),
            )
        with self.assertRaises(ValueError):
            AtomicCapsuleSpec.from_dict(
                {
                    "capsule_id": "bad_excl_dict",
                    "title": "乔治·韦斯莱",
                    "text": _zh_prose_with_length("乔治·韦斯莱经营笑话商店。", 50),
                    "exclude_aliases": ["Georgia"],
                }
            )

        # Zero Manual Trigger / FAQ / Legacy field Guard
        for fk in FORBIDDEN_MANUAL_TRIGGER_FIELDS:
            with self.subTest(forbidden_field=fk):
                with self.assertRaises(ValueError):
                    AtomicCapsuleSpec.from_dict(
                        {
                            "capsule_id": f"bad_{fk}",
                            "title": "雾灯司规约",
                            "text": _zh_prose_with_length("雾灯司掌管港湾信标。", 50),
                            fk: ["legacy_value"] if fk != "facet_type" else "type_ef",
                        }
                    )

        # Empty forbidden key is tolerated
        clean_empty = AtomicCapsuleSpec.from_dict(
            {
                "capsule_id": "ok_empty",
                "title": "雾灯司规约",
                "text": _zh_prose_with_length("雾灯司掌管港湾信标。", 50),
                "anchor_aliases": [],
                "faq": None,
            }
        )
        self.assertEqual(clean_empty.capsule_id, "ok_empty")

        # Zero Fourth-Wall & Stage Meta-Prohibition Guard
        for bad_phrase in list(FORBIDDEN_FOURTH_WALL_SPOILER_PHRASES) + [
            "当前仅至第4阶段",
            "第七阶段尚未发生",
            "后续剧情尚未发生",
            "do not mention future events",
            "only up to stage 4",
        ]:
            with self.subTest(fourth_wall=bad_phrase):
                with self.assertRaises(ValueError):
                    AtomicCapsuleSpec(
                        capsule_id="bad_fw",
                        title="雾灯司规约",
                        text=f"雾灯司负责港务调度，注意：{bad_phrase}。",
                    )

        # Bad perspective / bounds
        with self.assertRaises(ValueError):
            AtomicCapsuleSpec(capsule_id="bad_p", title="雾灯司", text="正文内容" * 10, perspective="subjective:")
        with self.assertRaises(ValueError):
            AtomicCapsuleSpec(capsule_id="bad_st", title="雾灯司", text="正文内容" * 10, min_stage=5, max_stage=3)

    def test_save_load_capsule_pack_and_tamper_rejection(self):
        c1 = AtomicCapsuleSpec(
            capsule_id="w_base_1",
            title="雾灯司总舵",
            text=_zh_prose_with_length("雾灯司总舵坐落于雾港东岬，统筹黑潮警报与航道照明。", 75),
            source_pack="world_base",
            granularity="overview",
            min_stage=1,
        )
        c2 = AtomicCapsuleSpec(
            capsule_id="c_priv_1",
            title="沈墨密令转舵",
            text=_zh_prose_with_length("沈墨在黑潮夜下达紧急转舵命令并封存旧航图。", 75),
            source_pack="character_private",
            granularity="detail",
            min_stage=2,
            perspective="subjective:shen_mo",
            perspective_topic_key="helm_order",
            afterglow_impulse={"resolve": 0.8},
        )
        pack = ConceptCapsulePack(
            pack_id="mistport_v24",
            world_id="mistport",
            capsules=[c1, c2],
            domain_kind="original",
            default_stage=2,
            personas=["shen_mo"],
            stage_labels={"1": "第一卷 雾港日常", "2": "第二卷 黑潮之夜"},
            overview_children={"w_base_1": ["c_priv_1"]},
            metadata={"author": "test"},
        )
        lint_rep = lint_capsule_pack(pack)

        with tempfile.TemporaryDirectory() as tmpdir:
            pack_dir = os.path.join(tmpdir, "pack_out")
            jsonl_path, manifest_path = backends_save_capsule_pack(
                pack_dir, pack, linter_report=lint_rep
            )
            self.assertTrue(os.path.isfile(jsonl_path))
            self.assertTrue(os.path.isfile(manifest_path))

            with open(manifest_path, "r", encoding="utf-8") as f:
                m_dict = json.load(f)
            self.assertEqual(m_dict["format"], CONCEPT_CAPSULE_PACK_FORMAT_ID)
            self.assertEqual(m_dict["num_capsules"], 2)
            self.assertEqual(m_dict["capsules_file"], "capsules.jsonl")
            self.assertEqual(m_dict["source_pack_counts"]["world_base"], 1)
            self.assertEqual(m_dict["source_pack_counts"]["character_private"], 1)
            self.assertEqual(m_dict["source_pack_counts"]["community_addon"], 0)
            self.assertEqual(m_dict["perspective_topic_keys"], ["helm_order"])
            self.assertIn("shen_mo", m_dict["personas"])
            self.assertIsNotNone(m_dict["linter_summary"])

            # Load via directory, jsonl, and manifest_path
            for ref in (pack_dir, jsonl_path, manifest_path):
                loaded = backends_load_capsule_pack(ref)
                self.assertEqual(loaded.pack_id, "mistport_v24")
                self.assertEqual(loaded.capsules, [c1, c2])
                self.assertEqual(loaded.overview_children, {"w_base_1": ["c_priv_1"]})

            # Tamper jsonl with exclude_aliases -> load_capsule_pack MUST reject
            with open(jsonl_path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "capsule_id": "tampered",
                            "title": "恶作剧商店",
                            "text": "非法黑名单胶囊。",
                            "exclude_aliases": ["Georgia"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            with self.assertRaises(ValueError):
                load_capsule_pack(pack_dir)

    def test_merge_capsule_packs_lossless_precedence_namespace_and_errors(self):
        base_pack = ConceptCapsulePack(
            pack_id="world_pack",
            world_id="hp_world",
            capsules=[
                AtomicCapsuleSpec(
                    capsule_id="shared_topic",
                    title="霍格沃茨城堡",
                    text=_zh_prose_with_length("霍格沃茨城堡位于苏格兰高地，是英国魔法界寄宿学院。", 65),
                    source_pack="world_base",
                ),
                AtomicCapsuleSpec(
                    capsule_id="exact_dup",
                    title="对角巷商业区",
                    text=_zh_prose_with_length("对角巷是伦敦破釜酒吧后方的隐蔽魔法商业街区。", 65),
                    source_pack="world_base",
                ),
            ],
            overview_children={"shared_topic": ["exact_dup"]},
        )
        priv_pack = ConceptCapsulePack(
            pack_id="priv_pack",
            world_id="hp_world",
            capsules=[
                AtomicCapsuleSpec(
                    capsule_id="shared_topic",
                    title="霍格沃茨有求必应屋",
                    text=_zh_prose_with_length("斯内普在霍格沃茨城堡内暗中协助维持保护结界与旧日誓约。", 65),
                    source_pack="character_private",
                    perspective="subjective:snape",
                    perspective_topic_key="castle_oath",
                ),
                AtomicCapsuleSpec(
                    capsule_id="exact_dup",
                    title="对角巷商业区",
                    text=_zh_prose_with_length("对角巷是伦敦破釜酒吧后方的隐蔽魔法商业街区。", 65),
                    source_pack="world_base",
                ),
            ],
        )
        addon_pack = ConceptCapsulePack(
            pack_id="addon_pack",
            world_id="hp_world",
            capsules=[
                AtomicCapsuleSpec(
                    capsule_id="shared_topic",
                    title="城堡密道补遗",
                    text=_zh_prose_with_length("社区补充条目记录了独眼女巫雕像后方通往蜂蜜公爵的秘密通道。", 65),
                    source_pack="community_addon",
                ),
                AtomicCapsuleSpec(
                    capsule_id="addon_unique",
                    title="禁林夜巡小径",
                    text=_zh_prose_with_length("社区模组记录的禁林边缘巡逻小径与马人观测点。", 65),
                    source_pack="community_addon",
                ),
            ],
        )

        # 1. Namespace mode (default): preserves all, deduplicates exact_dup, higher precedence keeps bare ID
        merged_ns = merge_capsule_packs([base_pack, priv_pack, addon_pack], on_id_conflict="namespace")
        ids_ns = [c.capsule_id for c in merged_ns.capsules]
        self.assertEqual(ids_ns.count("exact_dup"), 1)
        self.assertIn("shared_topic", ids_ns)  # character_private (prec=3) keeps bare ID
        self.assertIn("shared_topic__world_base", ids_ns)
        self.assertIn("shared_topic__community_addon", ids_ns)
        self.assertIn("addon_unique", ids_ns)
        # Verify overview_children was remapped to shared_topic__world_base
        self.assertEqual(merged_ns.overview_children.get("shared_topic__world_base"), ["exact_dup"])

        # 2. Precedence mode: character_private supersedes world_base, but community_addon is ALWAYS preserved
        merged_prec = merge_capsule_packs([base_pack, priv_pack, addon_pack], on_id_conflict="precedence")
        ids_prec = [c.capsule_id for c in merged_prec.capsules]
        self.assertIn("shared_topic", ids_prec)
        self.assertNotIn("shared_topic__world_base", ids_prec)
        self.assertIn("shared_topic__community_addon", ids_prec)
        self.assertIn("addon_unique", ids_prec)

        # 3. Error mode: rejects cross-pack conflict
        with self.assertRaises(ValueError):
            merge_capsule_packs([base_pack, priv_pack], on_id_conflict="error")

        # 4. Intra-pack conflicting duplicate ID ALWAYS raises ValueError
        bad_intra = ConceptCapsulePack(
            pack_id="bad_intra",
            world_id="hp_world",
            capsules=[
                AtomicCapsuleSpec(
                    capsule_id="dup_id",
                    title="标题甲",
                    text=_zh_prose_with_length("第一条冲突文本。", 50),
                ),
                AtomicCapsuleSpec(
                    capsule_id="dup_id",
                    title="标题乙",
                    text=_zh_prose_with_length("第二条冲突文本。", 50),
                ),
            ],
        )
        with self.assertRaises(ValueError):
            merge_capsule_packs([bad_intra], on_id_conflict="namespace")


class TestCapsuleDataLinterV24(unittest.TestCase):
    def test_linter_errors_and_raw_record_guards(self):
        raw_records = [
            {
                "capsule_id": "raw_bad_excl",
                "title": "雾灯司总舵",
                "text": _zh_prose_with_length("雾灯司负责维护雾港灯塔。", 60),
                "exclude_aliases": ["Georgia"],
            },
            {
                "capsule_id": "raw_bad_manual",
                "title": "沧澜密匣",
                "text": _zh_prose_with_length("沧澜密匣锁存着古代海图。", 60),
                "anchor_aliases": ["沧澜密匣"],
                "faq": ["沧澜密匣在哪里"],
                "train_11": ["prompt"],
            },
            {
                "capsule_id": "raw_bad_fw",
                "title": "黑潮之夜",
                "text": _zh_prose_with_length("黑潮之夜袭击了雾港，当前仅至第1阶段。", 60),
            },
            {
                "capsule_id": "raw_bad_md",
                "title": "雾港港口规章",
                "text": "- 夜间关闭主航道信标\n- 严禁未登记商船靠岸\n雾港卫队每晚整点巡检码头并记录异常潮位。",
            },
            {
                "capsule_id": "raw_bad_title_1",
                "title": "钟",
                "text": _zh_prose_with_length("港口古钟在浓雾夜敲响三声以示警戒。", 60),
            },
            {
                "capsule_id": "raw_bad_title_generic",
                "title": "真相",
                "text": _zh_prose_with_length("密室记录揭示了黑潮来临前的异常指令。", 60),
            },
            {
                "capsule_id": "raw_bad_subj",
                "title": "沈墨的秘密笔记",
                "text": _zh_prose_with_length("沈墨独自在舱室内重新校验了转舵坐标。", 60),
                "perspective": "subjective:shen_mo",
                "perspective_topic_key": None,
            },
        ]
        rep = lint_raw_capsule_records(raw_records)
        self.assertFalse(rep.passed)
        err_codes = {e["code"] for e in rep.errors}
        self.assertIn("ZERO_BLACKLIST_VIOLATION", err_codes)
        self.assertIn("MANUAL_TRIGGER_OR_FAQ_FORBIDDEN", err_codes)
        self.assertIn("FOURTH_WALL_SPOILER_FORBIDDEN", err_codes)
        self.assertIn("MARKDOWN_LIST_FORBIDDEN", err_codes)
        self.assertIn("TITLE_TOO_SHORT_FRAGMENT", err_codes)
        self.assertIn("TITLE_GENERIC_FRAGMENT", err_codes)
        self.assertIn("SUBJECTIVE_MISSING_TOPIC_KEY", err_codes)

    def test_linter_warnings_token_tiers_one_hop_and_perspective_integrity(self):
        tok = _ToyWordTokenizer()
        # Construct capsules covering:
        # 1. Short 2-char title ("卢平") + hindsight reverse patch ("双耳完好") + variant ref ("七个波特")
        # 2. Target ("七个波特行动") at stage 7 -> triggers ONE_HOP_STAGE_LEAK_WARNING from stage 4
        # 3. Token tiers: telegraphic (<20), soft advisory (111..180), hard cap (>180)
        # 4. Incomplete perspective pair & non-overlapping stage perspective pair
        c_early_leak = AtomicCapsuleSpec(
            capsule_id="cap_early",
            title="卢平",
            text=(
                "卢平在霍格沃茨阶段双耳完好且尚未开店的朋友们都在校园内，后来他在七个波特中参与了护送行动。"
                + "这是关于早期驻守与巡逻的补充背景说明文字，用以使长度处于正常区间。"
            ),
            min_stage=4,
        )
        c_stage7 = AtomicCapsuleSpec(
            capsule_id="cap_seven_potters",
            title="七个波特行动",
            text=" ".join(["word"] * 130),  # 130 tokens with _ToyWordTokenizer -> SOFT_CAP_ADVISORY
            min_stage=7,
        )
        c_hard_cap = AtomicCapsuleSpec(
            capsule_id="cap_hard_cap",
            title="凤凰社秘密档案",
            text=" ".join(["word"] * 200),  # 200 tokens -> TOKEN_HARD_CAP_EXCEEDED
            min_stage=7,
        )
        c_tele = AtomicCapsuleSpec(
            capsule_id="cap_tele",
            title="冥想盆",
            text="Stored memories in stone basin.",  # 5 tokens -> TOKEN_TOO_TELEGRAPHIC
            min_stage=7,
        )
        c_orphan_subj = AtomicCapsuleSpec(
            capsule_id="cap_orphan_subj",
            title="斯内普密约视角",
            text=" ".join(["word"] * 60),
            source_pack="character_private",
            min_stage=7,
            perspective="subjective:snape",
            perspective_topic_key="unpaired_topic",
        )
        c_mismatch_obj = AtomicCapsuleSpec(
            capsule_id="cap_mm_obj",
            title="雾港旧约客观记录",
            text=" ".join(["word"] * 60),
            source_pack="world_base",
            min_stage=0,
            max_stage=1,
            perspective="objective",
            perspective_topic_key="stage_mismatch_topic",
        )
        c_mismatch_subj = AtomicCapsuleSpec(
            capsule_id="cap_mm_subj",
            title="雾港旧约主观记忆",
            text=" ".join(["word"] * 60),
            source_pack="character_private",
            min_stage=3,
            max_stage=5,
            perspective="subjective:shen_mo",
            perspective_topic_key="stage_mismatch_topic",
        )
        # Also test stage leak via exact match on AutoTermIndex
        c_exact_leak = AtomicCapsuleSpec(
            capsule_id="cap_exact_leak",
            title="早年书信往来",
            text=" ".join(["word"] * 40) + " 冥想盆 " + " ".join(["word"] * 15),
            min_stage=4,
        )

        pack = ConceptCapsulePack(
            pack_id="lint_test_pack",
            world_id="test_world",
            capsules=[
                c_early_leak,
                c_stage7,
                c_hard_cap,
                c_tele,
                c_orphan_subj,
                c_mismatch_obj,
                c_mismatch_subj,
                c_exact_leak,
            ],
        )

        rep_non_strict = lint_capsule_pack(pack, tokenizer=tok, strict=False)
        self.assertTrue(rep_non_strict.passed)
        warn_codes = {w["code"] for w in rep_non_strict.warnings}
        hard_codes = {w["code"] for w in rep_non_strict.hard_warnings}
        adv_codes = {a["code"] for a in rep_non_strict.advisories}

        self.assertIn("TITLE_SHORT_AMBIGUITY_RISK", warn_codes)
        self.assertIn("HINDSIGHT_REVERSE_PATCH_WARNING", warn_codes)
        self.assertIn("ONE_HOP_DANGLING_OR_VARIANT_REF", warn_codes)
        self.assertIn("TOKEN_HARD_CAP_EXCEEDED", warn_codes)
        self.assertIn("TOKEN_HARD_CAP_EXCEEDED", hard_codes)
        self.assertIn("TOKEN_SOFT_CAP_ADVISORY", adv_codes)
        self.assertIn("TOKEN_TOO_TELEGRAPHIC", warn_codes)
        self.assertIn("PERSPECTIVE_PAIR_INCOMPLETE", warn_codes)
        self.assertIn("PERSPECTIVE_STAGE_MISMATCH", warn_codes)
        self.assertIn("ONE_HOP_STAGE_LEAK_WARNING", warn_codes)

        rep_strict = lint_capsule_pack(pack, tokenizer=tok, strict=True)
        self.assertFalse(rep_strict.passed)

        # Verify soft advisory alone (130 tokens) STILL passes strict=True
        clean_soft_pack = ConceptCapsulePack(
            pack_id="soft_only",
            world_id="w",
            capsules=[c_stage7],
        )
        rep_soft_strict = lint_capsule_pack(clean_soft_pack, tokenizer=tok, strict=True)
        self.assertTrue(rep_soft_strict.passed)
        self.assertEqual(len(rep_soft_strict.advisories), 1)
        self.assertEqual(rep_soft_strict.advisories[0]["code"], "TOKEN_SOFT_CAP_ADVISORY")

    def test_linter_community_addon_does_not_split_subterms(self):
        c_src = AtomicCapsuleSpec(
            capsule_id="src_1",
            title="雾港灯塔志",
            text=" ".join(["word"] * 30) + " 东岬秘道 " + " ".join(["word"] * 25),
            min_stage=1,
        )
        c_addon = AtomicCapsuleSpec(
            capsule_id="addon_1",
            title="雾港·东岬秘道",
            text=" ".join(["word"] * 50),
            source_pack="community_addon",
            min_stage=1,
        )
        pack = ConceptCapsulePack(pack_id="addon_subterm", world_id="w", capsules=[c_src, c_addon])
        rep = lint_capsule_pack(pack, tokenizer=_ToyWordTokenizer())
        # AutoTermIndex does NOT split community_addon, so mentioning "东岬秘道" instead of "雾港·东岬秘道"
        # produces zero 1-hop edge and triggers ONE_HOP_DANGLING_OR_VARIANT_REF
        self.assertEqual(len(rep.one_hop_edges), 0)
        self.assertTrue(any(w["code"] == "ONE_HOP_DANGLING_OR_VARIANT_REF" for w in rep.warnings))


class _MockHPCapsuleLLM:
    """Mock LLM implementing all 4 passes on the Harry Potter Stage 4 + Stage 7 fixture."""

    def __init__(self) -> None:
        self.prompts_seen: List[str] = []
        self.stage_prompts: Dict[int, List[str]] = {}
        self.svo_called: bool = False

    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        json_mode: bool = True,
    ) -> str:
        user_msg = messages[-1]["content"]
        self.prompts_seen.append(user_msg)

        if "[PASS_TYPE]: CHUNK_EXTRACTION" in user_msg:
            stage_num = 4 if "[STAGE]: 4" in user_msg else 7
            self.stage_prompts.setdefault(stage_num, []).append(user_msg)

            if stage_num == 4:
                return json.dumps(
                    {
                        "items": [
                            {
                                "topic_key": "twins_hogwarts_pranks",
                                "canonical_title": "霍格沃茨双子在校恶作剧",
                                "granularity": "detail",
                                "salience": "core",
                                "prose_summary": (
                                    "弗雷德·韦斯莱与乔治·韦斯莱在霍格沃茨就读期间长期在走廊与塔楼试验各类恶作剧道具，"
                                    "两人凭借活点地图避开巡查并频繁记录学生对糖果与烟花的反应。"
                                ),
                                "linked_titles": [],
                            },
                            {
                                "topic_key": "walkon_owl_post",
                                "canonical_title": "普通猫头鹰送信",
                                "granularity": "detail",
                                "salience": "ephemeral",
                                "prose_summary": "一只送信猫头鹰清晨掠过礼堂屋檐并落在长桌边缘。",
                            },
                        ]
                    },
                    ensure_ascii=False,
                )

            # Stage 7: two chunks simulated when chunk_chars is small
            if "CHUNK_ONE_SEVEN_POTTERS" in user_msg:
                return json.dumps(
                    {
                        "items": [
                            {
                                "topic_key": "seven_potters_battle",
                                "canonical_title": "七个波特行动",
                                "granularity": "overview",
                                "salience": "core",
                                "prose_summary": (
                                    "凤凰社组织七个波特行动掩护哈利撤离女贞路，六名护送诱饵饮下复方汤剂扮作哈利分七路飞行。"
                                ),
                                "linked_titles": ["莱姆斯·卢平护送行动", "韦斯莱魔法把戏坊"],
                            },
                            {
                                "topic_key": "lupin_george_escort",
                                "canonical_title": "莱姆斯·卢平护送行动",
                                "granularity": "detail",
                                "salience": "core",
                                "prose_summary": (
                                    "在七个波特行动中，卢平负责护送假扮哈利的同伴在暴雨高空突围，中途遭遇多名食死徒追击与咒语波及。"
                                ),
                                "linked_titles": ["七个波特行动"],
                            },
                            {
                                "topic_key": "weasley_joke_shop",
                                "canonical_title": "韦斯莱魔法把戏坊",
                                "granularity": "detail",
                                "salience": "core",
                                "prose_summary": (
                                    "弗雷德·韦斯莱与乔治·韦斯莱离开校园后在对角巷经营韦斯莱魔法把戏坊，并研发出防御黑魔法的实用恶作剧制品。"
                                ),
                                "supersedes_topic": "twins_hogwarts_pranks",
                                "linked_titles": [],
                            },
                        ]
                    },
                    ensure_ascii=False,
                )
            else:
                return json.dumps(
                    {
                        "items": [
                            {
                                "topic_key": "seven_potters_battle",
                                "canonical_title": "七个波特行动",
                                "granularity": "overview",
                                "salience": "core",
                                "prose_summary": (
                                    "食死徒提前截获行动消息并伏击护送队伍，疯眼汉穆迪当场牺牲且陋居防线随之收紧。"
                                ),
                                "linked_titles": ["莱姆斯·卢平护送行动", "冥想盆"],
                            },
                            {
                                "topic_key": "pensieve_artifact",
                                "canonical_title": "冥想盆",
                                "granularity": "detail",
                                "salience": "supporting",
                                "prose_summary": (
                                    "校长室石制冥想盆用于盛放并回溯银色记忆丝线，在斯内普临终交出记忆后揭示了关键往事。"
                                ),
                                "linked_titles": [],
                            },
                            {
                                "topic_key": "snape_double_agent_loyalty",
                                "canonical_title": "斯内普双重间谍真相",
                                "granularity": "detail",
                                "salience": "core",
                                "prose_summary": (
                                    "西弗勒斯·斯内普长期在食死徒与凤凰社之间执行卧底情报传递，暗中依循与邓布利多的约定守护哈利。"
                                ),
                                "linked_titles": ["冥想盆"],
                                "perspective_gap": {
                                    "persona_id": "snape",
                                    "topic_key": "snape_double_agent_loyalty",
                                    "objective_summary": (
                                        "西弗勒斯·斯内普表面效忠伏地魔并在七个波特行动前传递部分情报，实则依托冥想盆留存与邓布利多的真正密约。"
                                    ),
                                    "subjective_summary": (
                                        "西弗勒斯·斯内普独自承受背叛与误解的重压，将全部保护哈利的隐秘动机封存并计划在最终时刻交付冥想盆记忆。"
                                    ),
                                    "afterglow_impulse": {"grief": 0.7, "resolve": 0.85},
                                },
                            },
                        ]
                    },
                    ensure_ascii=False,
                )

        if "[PASS_TYPE]: STAGE_SYNTHESIS" in user_msg:
            return json.dumps(
                {
                    "prose_summary": (
                        "凤凰社在七个波特行动中安排六名同伴饮下复方汤剂扮作哈利分路突围，莱姆斯·卢平护送行动随行掩护，"
                        "战斗中穆迪当场牺牲，幸存成员退守陋居并借助冥想盆线索继续追查真相。"
                    )
                },
                ensure_ascii=False,
            )

        if "[PASS_TYPE]: SVO_LOCK_PASS" in user_msg:
            self.svo_called = True
            return json.dumps(
                {
                    "capsules": [
                        {
                            "capsule_id": "s7_lupin_george_escort",
                            "text": (
                                "莱姆斯·卢平在七个波特行动中负责护送饮下复方汤剂扮作哈利的乔治·韦斯莱，"
                                "两人在暴风雨高空突围时遭食死徒伏击，乔治的左耳被神锋无影咒削伤后返回陋居。"
                            ),
                        }
                    ]
                },
                ensure_ascii=False,
            )

        return "{}"


class _MockMistportCapsuleLLM:
    """Mock LLM on Mistport (`雾港秘境`) exercising Markdown cleanup + Stage 4 targeted repair."""

    def __init__(self) -> None:
        self.repair_called: bool = False

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        json_mode: bool = True,
    ) -> str:
        user_msg = messages[-1]["content"]
        if "[PASS_TYPE]: CHUNK_EXTRACTION" in user_msg:
            if "[STAGE]: 1" in user_msg:
                return json.dumps(
                    {
                        "items": [
                            {
                                "topic_key": "mistport_daily_overview",
                                "canonical_title": "雾港日常总览",
                                "granularity": "overview",
                                "salience": "core",
                                "prose_summary": (
                                    "- 雾灯司港务大厅每日按潮汐整点校准雾港航道信标\n"
                                    "- 执灯匠将秘境海图封存于沧澜匣中，目前尚未建立战时灯火管制。"
                                ),
                                "linked_titles": ["雾灯司港务大厅", "沧澜密匣"],
                            },
                            {
                                "topic_key": "mistlight_hall_status",
                                "canonical_title": "雾灯司港务大厅",
                                "granularity": "detail",
                                "salience": "core",
                                "prose_summary": (
                                    "雾灯司港务大厅全天向商船开放领航登记，大厅中央石台陈列着校准潮汐钟的沧澜密匣与铜质星盘。"
                                ),
                                "linked_titles": ["沧澜密匣"],
                            },
                            {
                                "topic_key": "canglan_casket",
                                "canonical_title": "沧澜密匣",
                                "granularity": "detail",
                                "salience": "core",
                                "prose_summary": (
                                    "沧澜密匣是雾灯司世代守护的青铜密匣，匣内封存雾港暗礁全图与黑潮预警潮汐刻尺。"
                                ),
                                "linked_titles": [],
                            },
                        ]
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    "items": [
                        {
                            "topic_key": "black_tide_night",
                            "canonical_title": "黑潮之夜",
                            "granularity": "overview",
                            "salience": "core",
                            "prose_summary": (
                                "黑潮之夜袭来时外海浓雾骤然沉降，雾灯司战时管制全面启动并由沈墨封存沧澜密匣底本。"
                            ),
                            "linked_titles": ["雾灯司战时管制", "沧澜密匣"],
                        },
                        {
                            "topic_key": "mistlight_wartime_control",
                            "canonical_title": "雾灯司战时管制",
                            "granularity": "detail",
                            "salience": "core",
                            "prose_summary": (
                                "黑潮之夜爆发后雾灯司战时管制接管原雾灯司港务大厅，大厅对外停办商船登记并仅保留紧急信标通道。"
                            ),
                            "supersedes_topic": "mistlight_hall_status",
                            "linked_titles": ["黑潮之夜"],
                        },
                        {
                            "topic_key": "shen_mo_helm_order",
                            "canonical_title": "沈墨密令转舵",
                            "granularity": "detail",
                            "salience": "core",
                            "prose_summary": (
                                "黑潮之夜中沈墨签署密令令主舰队逆流转舵避开暗礁，同时锁定沧澜密匣的备用航道。"
                            ),
                            "linked_titles": ["黑潮之夜", "沧澜密匣"],
                            "perspective_gap": {
                                "persona_id": "shen_mo",
                                "topic_key": "shen_mo_helm_order",
                                "objective_summary": (
                                    "沈墨在黑潮之夜突然下令舰队转舵，表面原因被登记为应对雾灯司战时管制下的突发风暴。"
                                ),
                                "subjective_summary": (
                                    "沈墨其实早已透过沧澜密匣发现叛徒泄密，转舵实为诱使追踪舰队撞入迷雾暗礁的隐蔽反制。"
                                ),
                                "afterglow_impulse": {"tension": 0.8, "vigilance": 0.9},
                            },
                        },
                    ]
                },
                ensure_ascii=False,
            )

        if "[PASS_TYPE]: LINT_REPAIR_PASS" in user_msg:
            self.repair_called = True
            return json.dumps(
                {
                    "capsules": [
                        {
                            "capsule_id": "s1_mistport_daily_overview",
                            "title": "雾港日常总览",
                            "text": (
                                "雾灯司港务大厅每日按潮汐整点校准雾港航道信标，执灯匠将全部秘境海图郑重封存于沧澜密匣之中。"
                            ),
                        }
                    ]
                },
                ensure_ascii=False,
            )

        return "{}"


class TestConceptCapsuleMinerV24(unittest.TestCase):
    def test_split_book_into_stages_markers_and_fallback(self):
        hp_book = (
            "=== STAGE 4: Triwizard Year ===\nHogwarts fourth year content.\n\n"
            "=== STAGE 7: Final Battle ===\nSeven Potters content.\n"
        )
        st_hp = split_book_into_stages(hp_book)
        self.assertEqual([s["stage"] for s in st_hp], [4, 7])
        self.assertIn("Hogwarts", st_hp[0]["text"])
        self.assertIn("Seven Potters", st_hp[1]["text"])

        zh_book = (
            "第一卷 雾港日常\n雾灯司港务大厅平时向商船开放。\n\n"
            "第二卷 黑潮之夜\n黑潮降临，沈墨签发转舵密令。\n"
        )
        st_zh = split_book_into_stages(zh_book)
        self.assertEqual([s["stage"] for s in st_zh], [1, 2])

        plain_book = "No stage headers in this short book text."
        st_plain = split_book_into_stages(plain_book)
        self.assertEqual(len(st_plain), 1)
        self.assertEqual(st_plain[0]["stage"], 0)

    def test_mine_harry_potter_known_ip_stage_isolation_svo_and_transitions(self):
        hp_book = (
            "=== STAGE 4: Hogwarts Peacetime ===\n"
            "弗雷德和乔治在霍格沃茨开展校园恶作剧，一只猫头鹰飞过礼堂。\n\n"
            "=== STAGE 7: Seven Potters ===\n"
            "CHUNK_ONE_SEVEN_POTTERS " + ("七个波特行动掩护撤离。" * 15) + "\n\n"
            "CHUNK_TWO_SNAPE_PENSIEVE " + ("穆迪牺牲后斯内普借冥想盆交付记忆。" * 15)
        )
        mock_llm = _MockHPCapsuleLLM()
        pack, report = mine_capsules_from_book(
            hp_book,
            mock_llm,
            world_id="harry_potter",
            pack_id="hp_v24",
            language="zh",
            known_ip=True,
            personas=["snape"],
            chunk_chars=200,
            chunk_overlap=20,
        )

        # 1. Stage Isolation: Stage 4 extraction prompts MUST NEVER contain Stage 7 text
        for p_txt in mock_llm.stage_prompts[4]:
            self.assertNotIn("CHUNK_ONE_SEVEN_POTTERS", p_txt)
            self.assertNotIn("CHUNK_TWO_SNAPE_PENSIEVE", p_txt)
            self.assertNotIn("七个波特", p_txt)

        # 2. Ephemeral walk-on owl dropped
        titles = [c.title for c in pack.capsules]
        self.assertNotIn("普通猫头鹰送信", titles)

        # 3. Cross-stage state transition: Stage 4 prank capsule closed at max_stage = 6 without reverse patches
        prank_cap = next(c for c in pack.capsules if c.title == "霍格沃茨双子在校恶作剧")
        self.assertEqual(prank_cap.min_stage, 4)
        self.assertEqual(prank_cap.max_stage, 6)
        self.assertNotIn("尚未开店", prank_cap.text)
        self.assertNotIn("双耳完好", prank_cap.text)

        # 4. Known-IP SVO Locking resolved Polyjuice disguise cleanly
        self.assertTrue(mock_llm.svo_called)
        lupin_cap = next(c for c in pack.capsules if c.title == "莱姆斯·卢平护送行动")
        self.assertIn("复方汤剂", lupin_cap.text)
        self.assertIn("乔治·韦斯莱", lupin_cap.text)
        self.assertIn("哈利", lupin_cap.text)

        # 5. Multi-chunk consolidation merged Stage 7 overview into 1 cohesive overview
        overviews = [c for c in pack.capsules if c.granularity == "overview"]
        self.assertEqual(len(overviews), 1)
        self.assertEqual(overviews[0].title, "七个波特行动")
        self.assertIn("莱姆斯·卢平护送行动", overviews[0].text)
        self.assertIn("冥想盆", overviews[0].text)

        # 6. Paired objective & subjective:snape with shared perspective_topic_key
        snape_subj = [c for c in pack.capsules if c.perspective == "subjective:snape"]
        self.assertEqual(len(snape_subj), 1)
        self.assertEqual(snape_subj[0].source_pack, "character_private")
        self.assertEqual(snape_subj[0].perspective_topic_key, "snape_double_agent_loyalty")
        snape_obj = [
            c
            for c in pack.capsules
            if c.perspective == "objective"
            and c.perspective_topic_key == "snape_double_agent_loyalty"
        ]
        self.assertEqual(len(snape_obj), 1)
        self.assertEqual(snape_obj[0].source_pack, "world_base")

        # 7. Zero lint errors or warnings even under strict check
        self.assertTrue(report["linter_report"]["passed"])
        strict_rep = lint_capsule_pack(pack, strict=True)
        self.assertTrue(strict_rep.passed, msg=f"Unexpected strict lint issues: {strict_rep.to_dict()}")

    def test_mine_mistport_original_world_sanitization_and_repair(self):
        mistport_book = (
            "第一卷 雾港日常\n"
            "雾灯司港务大厅每天在潮汐钟声中核对航道并守护沧澜密匣。\n\n"
            "第二卷 黑潮之夜\n"
            "黑潮之夜突袭雾港，雾灯司战时管制接管港务大厅，沈墨密令转舵。\n"
        )
        mock_llm = _MockMistportCapsuleLLM()
        pack, report = mine_capsules_from_book(
            mistport_book,
            mock_llm,
            world_id="mistport",
            language="zh",
            known_ip=False,
            personas=["shen_mo"],
            auto_repair=True,
        )

        # Targeted repair was triggered by Stage 1 hindsight ("尚未") + variant ref ("沧澜匣")
        self.assertTrue(mock_llm.repair_called)
        self.assertGreaterEqual(report["repair_fixed_count"], 1)

        # Markdown bullets stripped & 1-hop spelling repaired to exact "沧澜密匣"
        ov = next(c for c in pack.capsules if c.title == "雾港日常总览")
        self.assertNotIn("- ", ov.text)
        self.assertIn("沧澜密匣", ov.text)
        self.assertIn(ov.capsule_id, pack.overview_children)

        # Stage 1 hall closed cleanly at max_stage = 1 when Stage 2 wartime control supersedes
        hall = next(c for c in pack.capsules if c.title == "雾灯司港务大厅")
        self.assertEqual(hall.min_stage, 1)
        self.assertEqual(hall.max_stage, 1)

        # Strict lint passes after repair with verified 1-hop edges
        strict_rep = lint_capsule_pack(pack, strict=True)
        self.assertTrue(strict_rep.passed, msg=f"Unexpected strict issues: {strict_rep.to_dict()}")
        self.assertGreater(len(strict_rep.one_hop_edges), 0)
        self.assertEqual(len(strict_rep.dangling_references), 0)

    def test_miner_cli_and_env_secret_resolution(self):
        args = build_miner_arg_parser().parse_args(
            [
                "--book",
                "demo.txt",
                "--output_dir",
                "/tmp/caps",
                "--world_id",
                "mistport",
                "--known_ip",
                "--personas",
                "snape,lupin",
                "--strict",
            ]
        )
        self.assertEqual(args.book, "demo.txt")
        self.assertTrue(args.known_ip)
        self.assertEqual(args.personas, "snape,lupin")
        self.assertTrue(args.strict)


class _DummyStyleCogMockLLM:
    """Mock LLM handling style, cognition, and capsule prompts for forge integration tests."""

    def __init__(self) -> None:
        self._hp_caps = _MockHPCapsuleLLM()

    async def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        json_mode: bool = True,
    ) -> str:
        user_msg = messages[-1]["content"]
        sys_msg = messages[0]["content"] if messages else ""
        if "[PASS_TYPE]:" in user_msg:
            return await self._hp_caps.chat(messages, temperature=temperature, json_mode=json_mode)
        if "Slot 2 Cognition" in sys_msg or "Slot 2 Cognition" in user_msg or "日常认知视角" in sys_msg:
            return json.dumps(
                {
                    "pairs": [
                        {
                            "pos": "夜色把巷子口老旧的灯火轻轻拢进怀里，仿佛整条街都在喘一口缓气。",
                            "neg": "夜幕降临后街口的老路灯亮了起来，行人陆续离开，整条街道慢慢安静下来。",
                            "reason": "拟人直觉 vs 客观白描",
                        },
                        {
                            "pos": "他总觉得那只旧木箱子里装着被遗忘的夏天，只要掀开盖子就能听见风声。",
                            "neg": "那个旧木箱长期用来存放换季衣物，打开盖子时能闻到一点干燥木头的味道。",
                            "reason": "情感记忆投射 vs 实用物品描述",
                        },
                    ],
                    "entity_terms": ["小王子", "B612"],
                },
                ensure_ascii=False,
            )
        if "selected_sentences" in user_msg:
            return json.dumps(
                {
                    "selected_sentences": [
                        "细雨沿着屋檐慢慢滑落，像一段尚未写完的信。",
                        "风穿过空旷的车站，只留下一串轻而长的回声。",
                    ],
                    "entity_terms": ["小王子"],
                },
                ensure_ascii=False,
            )
        if "Original sentence:" in user_msg:
            sent = user_msg.split("Original sentence:", 1)[1].splitlines()[0].strip()
            return json.dumps(
                {
                    "negative": f"Rain fell steadily near the building while people walked by ({len(sent)} chars).",
                    "reason": "neutralized cadence",
                }
            )
        if "原句：" in user_msg:
            return json.dumps(
                {
                    "negative": "雨水顺着屋檐落到地面上，傍晚的站台显得比较安静。",
                    "reason": "剥离修辞与抒情节奏",
                },
                ensure_ascii=False,
            )
        return "{}"


def _make_torch_toy_qwen2(d_model: int = 16, num_layers: int = 3, vocab_size: int = 64):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM

    rng = np.random.default_rng(2026)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=d_model,
        intermediate_size=32,
        num_hidden_layers=num_layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(cfg)
    with torch.no_grad():
        emb = rng.normal(0.0, 0.25, size=(vocab_size, d_model)).astype(np.float32)
        emb[40:45, 2] = 3.5
        emb[10:20, 3] = 2.0
        emb[20:30, 4] = 2.0
        model.model.embed_tokens.weight.copy_(torch.from_numpy(emb))
        model.model.norm.weight.fill_(1.0)

        lm_w = np.zeros((vocab_size, d_model), dtype=np.float32)
        for tid in range(vocab_size):
            if tid not in (50, 51, 52, 53):
                lm_w[tid, 0] = -40.0
        lm_w[50, 0] = 2.0
        lm_w[51, 1] = 3.0
        lm_w[52, 2] = 3.0
        lm_w[53, 3] = 3.0
        model.lm_head.weight.copy_(torch.from_numpy(lm_w))

        for layer in model.model.layers:
            layer.input_layernorm.weight.fill_(1.0)
            layer.post_attention_layernorm.weight.fill_(1.0)
            layer.self_attn.q_proj.weight.zero_()
            layer.self_attn.q_proj.bias.zero_()
            layer.self_attn.k_proj.weight.zero_()
            layer.self_attn.k_proj.bias.zero_()
            layer.self_attn.v_proj.weight.zero_()
            layer.self_attn.v_proj.bias.zero_()
            layer.self_attn.o_proj.weight.zero_()
            layer.mlp.gate_proj.weight.zero_()
            layer.mlp.up_proj.weight.zero_()
            layer.mlp.down_proj.weight.zero_()
    model.eval()
    return model


def _make_synthetic_pp_msae(d_model: int = 16, d_content: int = 16, d_sae: int = 32) -> PretrainedSAE:
    W_enc = np.zeros((d_sae, d_model), dtype=np.float32)
    W_dec = np.zeros((d_model, d_sae), dtype=np.float32)
    W_enc[:d_model, :] = np.eye(d_model, dtype=np.float32)
    W_dec[:, :d_model] = np.eye(d_model, dtype=np.float32)
    W_enc[d_content : d_content + d_model, :] = np.eye(d_model, dtype=np.float32)
    W_dec[:, d_content : d_content + d_model] = np.eye(d_model, dtype=np.float32)
    return PretrainedSAE(
        W_enc=W_enc,
        W_dec=W_dec,
        b_enc=np.zeros(d_sae, dtype=np.float32),
        b_dec=np.zeros(d_model, dtype=np.float32),
        threshold=np.full(d_sae, 0.05, dtype=np.float32),
        sae_type="jumprelu",
        apply_b_dec_to_input=False,
        d_content=d_content,
    )


def _make_synthetic_qwenscope_sae(d_model: int = 16, d_sae: int = 32) -> PretrainedSAE:
    W_enc = np.zeros((d_sae, d_model), dtype=np.float32)
    W_dec = np.zeros((d_model, d_sae), dtype=np.float32)
    W_enc[:d_model, :] = np.eye(d_model, dtype=np.float32)
    W_dec[:, :d_model] = np.eye(d_model, dtype=np.float32)
    W_enc[d_model:, : d_sae - d_model] = -0.5 * np.eye(d_sae - d_model, d_model, dtype=np.float32)
    W_dec[:, d_model:] = -0.5 * np.eye(d_model, d_sae - d_model, dtype=np.float32)
    return PretrainedSAE(
        W_enc=W_enc,
        W_dec=W_dec,
        b_enc=np.zeros(d_sae, dtype=np.float32),
        b_dec=np.zeros(d_model, dtype=np.float32),
        threshold=np.full(d_sae, 0.05, dtype=np.float32),
        sae_type="topk",
        top_k=4,
        apply_b_dec_to_input=False,
        d_content=0,
    )


class _ToyForgeTokenizer(_ToyWordTokenizer):
    vocab_size = 64
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    all_special_ids = [0, 1, 2, 3]
    chat_template = None
    clean_up_tokenization_spaces = False

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids: List[int] = [self.bos_token_id] if add_special_tokens else []
        for ch in str(text or "")[:96]:
            ids.append(10 + (ord(ch) % 20))
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, (int, np.integer)):
            ids = [int(ids)]
        return "".join(
            f" tok{int(i)}"
            for i in ids
            if not (skip_special_tokens and int(i) in self.all_special_ids)
        )


class TestForgeAndBundleIntegrationV24(unittest.TestCase):
    def test_forge_concepts_extract_only_and_skip_gate_without_loading_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = os.path.join(tmpdir, "hp_book.txt")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write(
                    "=== STAGE 4: Hogwarts ===\n"
                    "弗雷德和乔治在霍格沃茨恶作剧。\n\n"
                    "=== STAGE 7: Seven Potters ===\n"
                    "CHUNK_ONE_SEVEN_POTTERS " + ("七个波特行动。" * 15) + "\n\n"
                    "CHUNK_TWO_SNAPE_PENSIEVE " + ("斯内普与冥想盆。" * 15)
                )

            work_dir = os.path.join(tmpdir, "work")
            out_dir = os.path.join(tmpdir, "card_concepts_only")
            mock_llm = _MockHPCapsuleLLM()

            # 1. --slots concepts --extract_only
            res_ext = forge_cartridge(
                book=book_path,
                output_dir=out_dir,
                work_dir=work_dir,
                slots="concepts",
                extract_only=True,
                known_ip=True,
                concept_personas="snape",
                chunk_chars=200,
                chunk_overlap=20,
                llm_client=mock_llm,
            )
            self.assertEqual(res_ext["status"], "extract_only")
            self.assertGreater(res_ext["concepts_capsules_count"], 0)
            self.assertTrue(res_ext["concepts_lint_passed"])
            self.assertTrue(os.path.isfile(os.path.join(work_dir, "capsules", "capsules.jsonl")))
            self.assertTrue(
                os.path.isfile(os.path.join(work_dir, "capsules", "capsule_pack_manifest.json"))
            )

            # 2. --slots concepts --skip_gate MUST NOT invoke create_backend / model loader!
            with patch("pipeline.forge.create_backend", side_effect=AssertionError("Model/backend must NOT load!")):
                res_forge = forge_cartridge(
                    book=book_path,
                    name="HP_Concepts_Only",
                    output_dir=out_dir,
                    work_dir=work_dir,
                    slots="concepts",
                    skip_gate=True,
                    strict_capsule_lint=True,
                    llm_client=mock_llm,
                )
            self.assertEqual(res_forge["status"], "forged")
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "concepts", "capsules.jsonl")))
            self.assertTrue(
                os.path.isfile(os.path.join(out_dir, "concepts", "capsule_pack_manifest.json"))
            )
            with open(os.path.join(out_dir, "manifest.json"), "r", encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertEqual(manifest["concepts"]["type"], "concept_capsule_pack")
            self.assertEqual(manifest["concepts"]["format"], CONCEPT_CAPSULE_PACK_FORMAT_ID)
            self.assertFalse(manifest["concepts"]["compiled"])
            self.assertTrue(manifest["concepts"]["enabled"])

            reloaded = load_cartridge_bundle(out_dir)
            self.assertIsNotNone(reloaded.capsule_pack)
            self.assertTrue(reloaded.capsule_pack_enabled)
            self.assertEqual(len(reloaded.capsule_pack.capsules), res_ext["concepts_capsules_count"])

            # 3. Tamper concepts/capsules.jsonl -> load_cartridge_bundle MUST reject!
            with open(os.path.join(out_dir, "concepts", "capsules.jsonl"), "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "capsule_id": "bad_inject",
                            "title": "禁忌剧透",
                            "text": "勿剧透未来情节。",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            with self.assertRaises(ValueError):
                load_cartridge_bundle(out_dir)

            # 4. Forge CLI flags parsing
            cli_args = build_forge_arg_parser().parse_args(
                [
                    "--book",
                    book_path,
                    "--output_dir",
                    out_dir,
                    "--slots",
                    "concepts",
                    "--capsule_pack",
                    os.path.join(work_dir, "capsules"),
                    "--known_ip",
                    "--concept_personas",
                    "snape,lupin",
                    "--concept_stages",
                    '[{"stage": 0, "text": "hello"}]',
                    "--strict_capsule_lint",
                    "--skip_gate",
                ]
            )
            self.assertTrue(cli_args.known_ip)
            self.assertTrue(cli_args.strict_capsule_lint)
            self.assertEqual(cli_args.concept_personas, "snape,lupin")

    @unittest.skipUnless(HAS_TORCH, "PyTorch + transformers required")
    def test_end_to_end_forge_style_cognition_concepts_export_and_legacy_compat(self):
        model = _make_torch_toy_qwen2(d_model=16, num_layers=3)
        tok = _ToyForgeTokenizer()
        backend = create_backend("torch")
        mock_llm = _DummyStyleCogMockLLM()

        pp_style = _make_synthetic_pp_msae(d_model=16, d_content=16, d_sae=32)
        w64k_cog = _make_synthetic_qwenscope_sae(d_model=16, d_sae=32)

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = os.path.join(tmpdir, "hp_full.txt")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write(
                    "=== STAGE 4: Hogwarts ===\n"
                    "弗雷德和乔治在霍格沃茨开展校园恶作剧。\n\n"
                    "=== STAGE 7: Seven Potters ===\n"
                    "CHUNK_ONE_SEVEN_POTTERS " + ("七个波特行动掩护撤离。" * 15) + "\n\n"
                    "CHUNK_TWO_SNAPE_PENSIEVE " + ("穆迪牺牲后斯内普借冥想盆交付记忆。" * 15)
                )

            out_dir = os.path.join(tmpdir, "forged_v24")
            work_dir = os.path.join(tmpdir, "work")
            res = forge_cartridge(
                book=book_path,
                name="HP_Full_v24",
                output_dir=out_dir,
                work_dir=work_dir,
                slots="style,cognition,concepts",
                language="zh",
                backend=backend,
                model_path="Qwen/Qwen3-8B",
                precision="bf16",
                style_sae_map={2: pp_style},
                cognition_sae_map={1: w64k_cog},
                known_ip=True,
                concept_personas="snape",
                chunk_chars=200,
                chunk_overlap=20,
                max_chunks=3,
                max_rep4=0.50,
                llm_client=mock_llm,
                model=model,
                tokenizer=tok,
                gate_prompts=["How do you debug memory leaks?", "How do you brew coffee?"],
            )
            self.assertEqual(res["status"], "forged")
            self.assertIsNotNone(res["factory_gate"])

            with open(os.path.join(out_dir, "assembly_report.json"), "r", encoding="utf-8") as f:
                asm_rep = json.load(f)
            self.assertEqual(asm_rep["concepts"]["type"], "concept_capsule_pack")
            self.assertEqual(asm_rep["concepts"]["format"], CONCEPT_CAPSULE_PACK_FORMAT_ID)

            # export_composed_cartridge round-trip preserves capsule_pack!
            composed_dir = os.path.join(tmpdir, "composed_v24")
            export_composed_cartridge(composed_dir, out_dir, name="HP_Composed_v24")
            reloaded = load_cartridge_bundle(composed_dir)
            self.assertIsNotNone(reloaded.capsule_pack)
            self.assertIsNone(reloaded.faceted_concepts)
            self.assertTrue(reloaded.capsule_pack_enabled)

            # Legacy FacetedConceptConfig via --concepts_pack remains 100% compatible
            legacy_fc = FacetedConceptConfig(
                pack_id="legacy_facets",
                model_repo="Qwen/Qwen3-8B",
                entities={
                    "george": ConceptEntityCore(
                        entity_id="george",
                        anchor_aliases=["George"],
                        core_capsule="Twin prankster.",
                        exclude_aliases=["Georgia"],
                        core_token_ids=np.array([10, 11], dtype=np.int32),
                    )
                },
                facets=[
                    ConceptFacetItem(
                        facet_id="george_ee",
                        entity_id="george",
                        facet_type="type_ee",
                        anchor_aliases=["George"],
                        secondary_aliases=["Hogwarts"],
                        capsule_text="Twin memory.",
                        capsule_token_ids=np.array([12, 13], dtype=np.int32),
                    )
                ],
            )
            legacy_st_path = os.path.join(tmpdir, "legacy_fc.safetensors")
            save_faceted_concepts_safetensors(legacy_st_path, legacy_fc)

            legacy_out = os.path.join(tmpdir, "legacy_card")
            forge_cartridge(
                book=book_path,
                name="LegacyConcepts",
                output_dir=legacy_out,
                slots="concepts",
                concepts_pack=legacy_st_path,
                skip_gate=True,
                llm_client=mock_llm,
            )
            legacy_loaded = load_cartridge_bundle(legacy_out)
            self.assertIsNotNone(legacy_loaded.faceted_concepts)
            self.assertIsNone(legacy_loaded.capsule_pack)

            # Compose swap via capsule_pack_from onto legacy_card replaces faceted_concepts with capsule_pack
            swapped_dir = os.path.join(tmpdir, "swapped_v24")
            export_composed_cartridge(
                swapped_dir,
                legacy_out,
                capsule_pack_from=out_dir,
                name="SwappedCapsules",
            )
            swapped_loaded = load_cartridge_bundle(swapped_dir)
            self.assertIsNotNone(swapped_loaded.capsule_pack)
            self.assertIsNone(swapped_loaded.faceted_concepts)

    def test_calibrated_token_estimator_english_mining_and_cli_env_key(self):
        # 1. Calibrated CJK+Latin token estimator without tokenizer across all 4 tiers
        self.assertLess(estimate_capsule_tokens("简短内容。"), 20)
        self.assertLess(estimate_capsule_tokens("Short summary."), 20)
        zh_mid = _zh_prose_with_length("雾灯司维护全港信标。", 90)
        self.assertTrue(20 <= estimate_capsule_tokens(zh_mid) <= 110)
        en_soft = " ".join(["archive"] * 105)
        self.assertTrue(111 <= estimate_capsule_tokens(en_soft) <= 180)
        zh_hard = _zh_prose_with_length("雾灯司档案记录。", 240)
        self.assertGreater(estimate_capsule_tokens(zh_hard), 180)

        # 2. English Volume mining + explicit CLI main() with CARTRIDGE_LLM_API_KEY env var
        from pipeline.miners.capsules import main as miner_main

        class _MockEnLLM:
            async def chat(self, messages, **kwargs):
                user_msg = messages[-1]["content"]
                if "[PASS_TYPE]: CHUNK_EXTRACTION" in user_msg:
                    return json.dumps(
                        {
                            "items": [
                                {
                                    "topic_key": "mistport_beacon_tower",
                                    "canonical_title": "Mistport Beacon Tower",
                                    "granularity": "overview",
                                    "salience": "core",
                                    "prose_summary": (
                                        "Mistport Beacon Tower guides vessels across the shifting harbor channel every dusk "
                                        "while its brass chronometer synchronizes harbor bell signals for incoming merchants "
                                        "returning from the northern sea lanes."
                                    ),
                                    "linked_titles": [],
                                }
                            ]
                        }
                    )
                return "{}"

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = os.path.join(tmpdir, "en_book.txt")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write("Volume 1: Harbor Days\nMistport Beacon Tower guided ships along the stone jetty.")
            cfg_path = os.path.join(tmpdir, "cfg.yaml")
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write("llm:\n  format: openai\n  api_key: ''\n  model: gpt-4o-mini\n")
            out_dir = os.path.join(tmpdir, "cli_out")

            old_key = os.environ.get("CARTRIDGE_LLM_API_KEY")
            os.environ["CARTRIDGE_LLM_API_KEY"] = "test-env-secret-key"
            mock_en = _MockEnLLM()
            try:
                with patch("pipeline.libs.llm_client.LLMClient.chat", new=mock_en.chat):
                    res = miner_main(
                        [
                            "--book",
                            book_path,
                            "--output_dir",
                            out_dir,
                            "--config",
                            cfg_path,
                            "--language",
                            "en",
                            "--strict",
                        ]
                    )
            finally:
                if old_key is None:
                    os.environ.pop("CARTRIDGE_LLM_API_KEY", None)
                else:
                    os.environ["CARTRIDGE_LLM_API_KEY"] = old_key

            self.assertTrue(res["linter_passed"])
            self.assertEqual(res["num_capsules"], 1)
            self.assertTrue(os.path.isfile(res["jsonl_path"]))
            self.assertTrue(os.path.isfile(res["manifest_path"]))
            self.assertTrue(os.path.isfile(res["report_path"]))


class TestRealWorldFixesV24(unittest.TestCase):
    def test_zero_capsule_all_failed_llm_raises_runtime_error(self):
        class _EmptyLLM:
            def chat(self, messages, **kwargs):
                return ""

        class _UnparseableLLM:
            def chat(self, messages, **kwargs):
                return "HTTP 403 Forbidden - invalid key"

        class _ErrorLLM:
            def chat(self, messages, **kwargs):
                raise ConnectionError("simulated network outage")

        class _ZeroItemsLLM:
            def chat(self, messages, **kwargs):
                return json.dumps({"items": []})

        sample = "撒哈拉沙漠的夜空中闪烁着无数星辰。" * 10
        for cls_llm, expected_tok in (
            (_EmptyLLM, "empty_chunks=1"),
            (_UnparseableLLM, "unparseable_chunks=1"),
            (_ErrorLLM, "failed_chunks=1"),
            (_ZeroItemsLLM, "parsed_chunks=1"),
        ):
            with self.subTest(llm_cls=cls_llm.__name__):
                with self.assertRaises(RuntimeError) as ctx:
                    mine_capsules_from_book(sample, cls_llm(), world_id="w", language="zh")
                self.assertIn("0 capsules", str(ctx.exception))
                self.assertIn(expected_tok, str(ctx.exception))

    def test_split_book_into_stages_auto_chapter_grouping_and_little_prince(self):
        # 1. Duplicate chapter headers (like 小王子.txt) deduplicated and grouped into 4 balanced stages
        zh_chaps = "\n\n".join(
            f"第{i}章\n\n    第{i}章\n\n" + (f"第{i}章的正文内容讲述小王子在旅途中遇见不同的大人与行星。" * 8)
            for i in range(1, 13)
        )
        stages_zh = split_book_into_stages(zh_chaps)
        self.assertEqual([s["stage"] for s in stages_zh], [1, 2, 3, 4])
        self.assertTrue(all(s["label"].startswith(f"Stage {s['stage']} (第") for s in stages_zh))
        # Ensure duplicate header lines didn't leak into stage text
        self.assertNotIn("    第1章", stages_zh[0]["text"])

        # 2. Real 小王子.txt auto-split into 4 balanced stages covering all 27 chapters
        lp_path = os.path.join(_REPO_ROOT, "pipeline", "input", "小王子", "小王子.txt")
        if os.path.isfile(lp_path):
            with open(lp_path, "r", encoding="utf-8") as f:
                lp_text = f.read()
            lp_stages = split_book_into_stages(lp_text)
            self.assertEqual([s["stage"] for s in lp_stages], [1, 2, 3, 4])
            self.assertIn("第一章", lp_stages[0]["label"])
            self.assertIn("第二十七章", lp_stages[-1]["label"])
            self.assertTrue(all(len(s["text"]) > 2000 for s in lp_stages))

        # 3. English flat Chapter 1..8 auto-grouping
        en_chaps = "\n\n".join(
            f"Chapter {i}: Stop {i}\n" + (f"Travelogue entry for chapter {i} on a small asteroid. " * 10)
            for i in range(1, 9)
        )
        stages_en = split_book_into_stages(en_chaps)
        self.assertEqual([s["stage"] for s in stages_en], [1, 2, 3, 4])
        self.assertTrue(stages_en[0]["label"].startswith("Stage 1 (Chapter 1"))

        # 4. Fewer than min_chapters_for_auto_split falls back to Stage 0
        few_chaps = "第一章\n内容一。\n\n第二章\n内容二。\n\n第三章\n内容三。"
        self.assertEqual([s["stage"] for s in split_book_into_stages(few_chaps)], [0])

        # 5. Explicit volume/stage markers take strict priority over flat chapters
        vol_override = "第一卷 初遇\n第一章\n内容一\n第二章\n内容二\n第二卷 别离\n第三章\n内容三\n第四章\n内容四\n第五章\n内容五\n第六章\n内容六"
        vol_stages = split_book_into_stages(vol_override)
        self.assertEqual([s["stage"] for s in vol_stages], [1, 2])
        self.assertIn("第一卷", vol_stages[0]["label"])

    def test_intra_stage_overview_and_near_duplicate_detail_consolidation(self):
        class _ConsolidationMockLLM:
            def __init__(self) -> None:
                self.synth_calls: List[str] = []

            def chat(self, messages, **kwargs):
                user_msg = messages[-1]["content"]
                if "[PASS_TYPE]: CHUNK_EXTRACTION" in user_msg:
                    if "CHUNK_ALPHA" in user_msg:
                        return json.dumps(
                            {
                                "items": [
                                    {
                                        "topic_key": "s1_sahara_encounter_overview",
                                        "canonical_title": "撒哈拉沙漠初遇",
                                        "granularity": "overview",
                                        "salience": "core",
                                        "prose_summary": (
                                            "飞行员在撒哈拉沙漠迫降后清晨醒来，遇见来自B612小行星的小王子并画出箱子里的绵羊。"
                                        ),
                                        "linked_titles": ["狐狸的驯服仪式"],
                                        "afterglow_impulse": {"wonder": 0.5},
                                    },
                                    {
                                        "topic_key": "apple_tree_fox_taming",
                                        "canonical_title": "苹果树下狐狸驯服之道",
                                        "granularity": "detail",
                                        "salience": "core",
                                        "prose_summary": (
                                            "小王子在苹果树下初次遇见狐狸，狐狸解释驯服意味着建立独一无二的联系与守候习惯。"
                                        ),
                                        "afterglow_impulse": {"warmth": 0.4},
                                    },
                                    {
                                        "topic_key": "prince_meets_king",
                                        "canonical_title": "小王子与国王",
                                        "granularity": "detail",
                                        "salience": "core",
                                        "prose_summary": (
                                            "小王子拜访第一颗星球上独自统治宇宙的国王，国王坚持命令必须合乎情理方能生效。"
                                        ),
                                    },
                                ]
                            },
                            ensure_ascii=False,
                        )
                    return json.dumps(
                        {
                            "items": [
                                {
                                    "topic_key": "s1_little_prince_b612_overview",
                                    "canonical_title": "小王子与B612小行星",
                                    "granularity": "overview",
                                    "salience": "core",
                                    "prose_summary": (
                                        "小王子离开B612小行星途经地球沙漠与麦田，在狐狸的驯服仪式中领悟玫瑰之所以珍贵在于倾注的时间。"
                                    ),
                                    "linked_titles": ["狐狸的驯服仪式"],
                                    "afterglow_impulse": {"warmth": 0.6},
                                },
                                {
                                    "topic_key": "fox_ritual_establishing",
                                    "canonical_title": "狐狸驯服与仪式建立",
                                    "granularity": "detail",
                                    "salience": "core",
                                    "prose_summary": (
                                        "狐狸要求小王子每天在固定钟点静坐并逐步靠近，以仪式感让金黄色麦田成为思念的象征。"
                                    ),
                                    "afterglow_impulse": {"warmth": 0.75},
                                    "perspective_gap": {
                                        "persona_id": "little_prince",
                                        "topic_key": "rose_uniqueness_realization",
                                        "objective_title": "玫瑰唯一性的真相",
                                        "subjective_title": "小王子对玫瑰的愧疚醒悟",
                                        "objective_summary": (
                                            "地球花园虽有五千朵形态相似的玫瑰，但经过狐狸的驯服仪式后只有B612上的那朵被悉心浇灌过。"
                                        ),
                                        "subjective_summary": (
                                            "小王子起初因发现五千朵玫瑰而感到受骗，随后醒悟自己曾为那朵傲娇玫瑰付出的时间使她独一无二。"
                                        ),
                                        "afterglow_impulse": {"warmth": 0.8, "sorrow": 0.4},
                                    },
                                },
                                {
                                    "topic_key": "prince_meets_lamplighter",
                                    "canonical_title": "小王子与点灯人",
                                    "granularity": "detail",
                                    "salience": "core",
                                    "prose_summary": (
                                        "小王子在昼夜每分钟交替一次的小行星上遇见忠实执行点亮与熄灭路灯指令的点灯人。"
                                    ),
                                },
                            ]
                        },
                        ensure_ascii=False,
                    )

                if "[PASS_TYPE]: STAGE_SYNTHESIS" in user_msg:
                    self.synth_calls.append(user_msg)
                    if "granularity=overview" in user_msg:
                        return json.dumps(
                            {
                                "canonical_title": "沙漠初遇与星际漫游",
                                "prose_summary": (
                                    "飞行员在沙漠遇见来自B612的小王子，经历小王子与国王、小王子与点灯人等星际见闻后，"
                                    "通过狐狸的驯服仪式领悟玫瑰的真正意义。"
                                ),
                            },
                            ensure_ascii=False,
                        )
                    return json.dumps(
                        {
                            "canonical_title": "狐狸的驯服仪式",
                            "prose_summary": (
                                "狐狸在苹果树下教导小王子通过每日固定钟点的靠近与守候建立驯服关系，让金黄色麦田成为彼此独一无二的纽带。"
                            ),
                        },
                        ensure_ascii=False,
                    )
                return "{}"

        book_txt = (
            "CHUNK_ALPHA " + ("飞行员在撒哈拉遇见小王子并听闻国王的故事。" * 10) + "\n\n"
            "CHUNK_BETA " + ("狐狸在麦田边告诉小王子驯服与仪式的秘密，点灯人不停点亮路灯。" * 10)
        )
        llm = _ConsolidationMockLLM()
        pack, report = mine_capsules_from_book(
            book_txt,
            llm,
            world_id="little_prince",
            language="zh",
            personas=["little_prince"],
            focus_entities=["小王子"],
            chunk_chars=240,
            chunk_overlap=20,
        )

        # Two distinct overview topic_keys -> merged into ONE stage overview
        overviews = [c for c in pack.capsules if c.granularity == "overview"]
        self.assertEqual(len(overviews), 1)
        self.assertEqual(overviews[0].title, "沙漠初遇与星际漫游")

        # Near-duplicate fox details -> merged into ONE synthesized capsule with max impulse
        fox_caps = [c for c in pack.capsules if "狐狸" in c.title]
        self.assertEqual(len(fox_caps), 1)
        self.assertEqual(fox_caps[0].title, "狐狸的驯服仪式")
        self.assertAlmostEqual(fox_caps[0].afterglow_impulse.get("warmth", 0.0), 0.75)

        # Distinct protagonist encounters ("小王子与国王", "小王子与点灯人") NOT merged
        titles = [c.title for c in pack.capsules]
        self.assertIn("小王子与国王", titles)
        self.assertIn("小王子与点灯人", titles)
        self.assertGreaterEqual(report["synthesized_groups"], 2)

        # Perspective gap & afterglow_impulse preserved and paired cleanly
        subj_lp = [c for c in pack.capsules if c.perspective == "subjective:little_prince"]
        self.assertEqual(len(subj_lp), 1)
        self.assertEqual(subj_lp[0].perspective_topic_key, "rose_uniqueness_realization")
        self.assertAlmostEqual(subj_lp[0].afterglow_impulse.get("warmth", 0.0), 0.8)
        self.assertTrue(report["linter_report"]["passed"])

    def test_overlong_clause_title_advisory_and_prompt_schemas(self):
        # 1. Verify TITLE_OVERLONG_CLAUSE_ADVISORY triggers on verbose CJK (>12 chars) and EN (>7 words)
        c_long_zh = AtomicCapsuleSpec(
            capsule_id="long_zh",
            title="B612星球火山与树苗清理",
            text=_zh_prose_with_length("小王子每日清晨清理B612小行星上的死火山与猴面包树幼苗。", 70),
        )
        c_long_en = AtomicCapsuleSpec(
            capsule_id="long_en",
            title="Long verbose clause title describing too many things",
            text=" ".join(["archive"] * 50),
        )
        c_clean = AtomicCapsuleSpec(
            capsule_id="clean_zh",
            title="B612小行星",
            text=_zh_prose_with_length("B612小行星仅有房屋大小，上面分布着三座小火山与一朵骄傲的玫瑰。", 70),
        )
        c_subj_delim = AtomicCapsuleSpec(
            capsule_id="subj_delim",
            title="玫瑰唯一性的真相（little_prince视角）",
            text=_zh_prose_with_length("小王子终于明白自己悉心浇灌过的那朵玫瑰在宇宙中独一无二。", 70),
            source_pack="character_private",
            perspective="subjective:little_prince",
            perspective_topic_key="rose_truth",
        )
        c_obj_delim = AtomicCapsuleSpec(
            capsule_id="obj_delim",
            title="玫瑰唯一性的真相",
            text=_zh_prose_with_length("客观而言宇宙中虽有无数玫瑰，但唯有投入时间照料的一朵建立了羁绊。", 70),
            perspective="objective",
            perspective_topic_key="rose_truth",
        )
        pack = ConceptCapsulePack(
            pack_id="title_adv_test",
            world_id="lp",
            capsules=[c_long_zh, c_long_en, c_clean, c_subj_delim, c_obj_delim],
        )
        rep = lint_capsule_pack(pack, strict=True)
        self.assertTrue(rep.passed)  # advisory MUST NOT break strict=True
        adv_codes = [(a["capsule_id"], a["code"]) for a in rep.advisories]
        self.assertIn(("long_zh", "TITLE_OVERLONG_CLAUSE_ADVISORY"), adv_codes)
        self.assertIn(("long_en", "TITLE_OVERLONG_CLAUSE_ADVISORY"), adv_codes)
        self.assertNotIn(("clean_zh", "TITLE_OVERLONG_CLAUSE_ADVISORY"), adv_codes)
        self.assertNotIn(("subj_delim", "TITLE_OVERLONG_CLAUSE_ADVISORY"), adv_codes)

        # 2. Verify Step 1 world_base, legacy inline addendum, and Step 2 overlay prompt schemas
        from pipeline.miners import capsules as miner_mod

        for tmpl in (miner_mod._EXTRACT_USER_ZH, miner_mod._EXTRACT_USER_EN):
            self.assertIn("warmth", tmpl)
            self.assertIn("world_base", tmpl)
            self.assertNotIn("perspective_gap", tmpl)
        for addendum in (miner_mod._INLINE_GAP_ADDENDUM_ZH, miner_mod._INLINE_GAP_ADDENDUM_EN):
            self.assertIn("objective_title", addendum)
            self.assertIn("subjective_title", addendum)
            self.assertIn("objective_summary", addendum)
            self.assertIn("subjective_summary", addendum)
        for ov_tmpl in (miner_mod._OVERLAY_USER_ZH, miner_mod._OVERLAY_USER_EN):
            self.assertIn("target_capsule_id", ov_tmpl)
            self.assertIn("perspective_topic_key", ov_tmpl)
            self.assertIn("subjective_title", ov_tmpl)
            self.assertIn("subjective_text", ov_tmpl)
            self.assertIn("min_stage", ov_tmpl)
            self.assertIn("max_stage", ov_tmpl)


class TestDecoupledWorldBaseAndPersonaOverlayV24(unittest.TestCase):
    def test_1_duplicate_active_title_overlap_vs_non_overlapping_stages(self):
        # 1a. Overlapping world_base + objective capsules with same normalized title trigger DUPLICATE_ACTIVE_TITLE_OVERLAP
        wb_open = AtomicCapsuleSpec(
            capsule_id="wb_b612_s1",
            title="B612小行星",
            text=_zh_prose_with_length("B612小行星最初只有三座小火山和一株悄然发芽的玫瑰幼苗。", 75),
            source_pack="world_base",
            min_stage=1,
            max_stage=None,
            perspective="objective",
        )
        wb_dup_norm = AtomicCapsuleSpec(
            capsule_id="wb_b612_s2",
            title="B612 小行星",
            text=_zh_prose_with_length("B612小行星在小王子远行之后陷入沉寂，火山口仍保留清扫痕迹。", 75),
            source_pack="world_base",
            min_stage=2,
            max_stage=None,
            perspective="objective",
        )
        # 1b. Overlapping character_private + subjective:<persona> with same normalized title also flagged
        obj_pair = AtomicCapsuleSpec(
            capsule_id="wb_oath",
            title="斯内普密约真相",
            text=_zh_prose_with_length("西弗勒斯·斯内普在霍格沃茨与邓布利多订下隐秘守护协议。", 75),
            source_pack="world_base",
            min_stage=4,
            max_stage=7,
            perspective="objective",
            perspective_topic_key="snape_oath",
        )
        priv_a = AtomicCapsuleSpec(
            capsule_id="priv_oath_a",
            title="斯内普密约",
            text=_zh_prose_with_length("斯内普密约在四年级阶段必须对食死徒严格保密以免暴露。", 75),
            source_pack="character_private",
            min_stage=4,
            max_stage=7,
            perspective="subjective:snape",
            perspective_topic_key="snape_oath",
        )
        priv_b = AtomicCapsuleSpec(
            capsule_id="priv_oath_b",
            title="斯内普·密约",
            text=_zh_prose_with_length("斯内普密约在六年级起承担起更沉重的双重卧底风险。", 75),
            source_pack="character_private",
            min_stage=6,
            max_stage=7,
            perspective="subjective:snape",
            perspective_topic_key="snape_oath",
        )

        overlap_pack = ConceptCapsulePack(
            pack_id="overlap_test",
            world_id="test_world",
            capsules=[wb_open, wb_dup_norm, obj_pair, priv_a, priv_b],
        )
        rep_overlap = lint_capsule_pack(overlap_pack, strict=True)
        self.assertFalse(rep_overlap.passed)
        dup_warns = [w for w in rep_overlap.warnings if w["code"] == "DUPLICATE_ACTIVE_TITLE_OVERLAP"]
        self.assertEqual(len(dup_warns), 2)
        flagged_ids = {w["capsule_id"] for w in dup_warns}
        self.assertEqual(flagged_ids, {"wb_b612_s2", "priv_oath_b"})

        # 1c. Non-overlapping staged versions ([1, 1] and [2, None]) + cross-pack community_addon pass strict=True cleanly
        wb_stage1 = AtomicCapsuleSpec(
            capsule_id="hall_s1",
            title="雾灯司港务大厅",
            text=_zh_prose_with_length("雾灯司港务大厅在平时全天向商船开放并校准港口潮汐钟。", 75),
            source_pack="world_base",
            min_stage=1,
            max_stage=1,
            perspective="objective",
        )
        wb_stage2 = AtomicCapsuleSpec(
            capsule_id="hall_s2",
            title="雾灯司港务大厅",
            text=_zh_prose_with_length("黑潮降临后雾灯司港务大厅转入战时封锁，仅保留应急航道信标。", 75),
            source_pack="world_base",
            min_stage=2,
            max_stage=None,
            perspective="objective",
        )
        addon_same_title = AtomicCapsuleSpec(
            capsule_id="hall_addon",
            title="雾灯司港务大厅",
            text=_zh_prose_with_length("社区模组记录了大厅东侧拱廊悬挂的百年青铜气压计铭文。", 75),
            source_pack="community_addon",
            min_stage=1,
            max_stage=None,
            perspective="objective",
        )
        clean_pack = ConceptCapsulePack(
            pack_id="staged_clean",
            world_id="mistport",
            capsules=[wb_stage1, wb_stage2, addon_same_title],
        )
        rep_clean = lint_capsule_pack(clean_pack, strict=True)
        self.assertTrue(rep_clean.passed, msg=f"Expected 0 warnings, got: {rep_clean.to_dict()}")
        self.assertEqual(len(rep_clean.warnings), 0)

    def test_2_subjective_anchor_missing_warning_vs_anchor_inheriting_strict_pass(self):
        obj_rose = AtomicCapsuleSpec(
            capsule_id="wb_rose_truth",
            title="B612的傲娇玫瑰",
            text=_zh_prose_with_length(
                "B612的傲娇玫瑰虽爱抱怨穿堂风并故作矜持，实则真心依恋小王子且暗藏脆弱。",
                80,
            ),
            source_pack="world_base",
            min_stage=1,
            max_stage=4,
            perspective="objective",
            perspective_topic_key="rose_hidden_affection",
        )
        subj_missing_anchor = AtomicCapsuleSpec(
            capsule_id="ov_lp_no_anchor",
            title="远行旅人的委屈",
            text=_zh_prose_with_length(
                "小王子觉得对方总是不断提出挑剔的要求却从未流露真心，于是决定独自离开家园远行。",
                80,
            ),
            source_pack="character_private",
            min_stage=1,
            max_stage=2,
            perspective="subjective:little_prince",
            perspective_topic_key="rose_hidden_affection",
        )
        bad_pack = ConceptCapsulePack(
            pack_id="missing_anchor_pack",
            world_id="little_prince",
            capsules=[obj_rose, subj_missing_anchor],
        )
        rep_bad = lint_capsule_pack(bad_pack, strict=True)
        self.assertFalse(rep_bad.passed)
        self.assertTrue(
            any(
                w["code"] == "SUBJECTIVE_ANCHOR_MISSING_WARNING"
                and w["capsule_id"] == "ov_lp_no_anchor"
                for w in rep_bad.warnings
            )
        )

        subj_with_anchor = AtomicCapsuleSpec(
            capsule_id="ov_lp_with_anchor",
            title="小王子对B612玫瑰的误解",
            text=_zh_prose_with_length(
                "在离开B612初期，小王子误以为那朵玫瑰只顾虚荣索取，尚未懂得她苛刻言语背后的依恋。",
                80,
            ),
            source_pack="character_private",
            min_stage=1,
            max_stage=2,
            perspective="subjective:little_prince",
            perspective_topic_key="rose_hidden_affection",
        )
        good_pack = ConceptCapsulePack(
            pack_id="anchored_pack",
            world_id="little_prince",
            capsules=[obj_rose, subj_with_anchor],
        )
        rep_good = lint_capsule_pack(good_pack, strict=True)
        self.assertTrue(rep_good.passed, msg=f"Unexpected strict issues: {rep_good.to_dict()}")
        self.assertEqual(len(rep_good.warnings), 0)

    def test_3_cross_stage_same_title_auto_closure_in_miner(self):
        class _SameTitleStagesLLM:
            def chat(self, messages, **kwargs):
                user_msg = messages[-1]["content"]
                if "[PASS_TYPE]: CHUNK_EXTRACTION" not in user_msg:
                    return "{}"
                if "[STAGE]: 1" in user_msg:
                    return json.dumps(
                        {
                            "items": [
                                {
                                    "topic_key": "hall_peace",
                                    "canonical_title": "雾灯司港务大厅",
                                    "granularity": "detail",
                                    "salience": "core",
                                    "prose_summary": (
                                        "雾灯司港务大厅在平日面向全体远洋商船开放登记，大厅钟楼整点校准海雾航道灯塔并分发常规通行令。"
                                    ),
                                    "supersedes_topic": None,
                                }
                            ]
                        },
                        ensure_ascii=False,
                    )
                if "[STAGE]: 2" in user_msg:
                    return json.dumps(
                        {
                            "items": [
                                {
                                    "topic_key": "hall_alert",
                                    "canonical_title": "雾灯司港务大厅",
                                    "granularity": "detail",
                                    "salience": "core",
                                    "prose_summary": (
                                        "黑潮警报拉响后雾灯司港务大厅实施半封锁警戒，大厅关闭普通民船窗口并改由巡海卫队统筹信标调度。"
                                    ),
                                    "supersedes_topic": None,
                                }
                            ]
                        },
                        ensure_ascii=False,
                    )
                return json.dumps(
                    {
                        "items": [
                            {
                                "topic_key": "hall_rebuilt",
                                "canonical_title": "雾灯司港务大厅",
                                "granularity": "detail",
                                "salience": "core",
                                "prose_summary": (
                                    "风暴平息后重建的雾灯司港务大厅重新启用双航道信标台，并在石廊刻录黑潮守夜执灯人的名录。"
                                ),
                                "supersedes_topic": None,
                            }
                        ]
                    },
                    ensure_ascii=False,
                )

        book_3stage = (
            "=== STAGE 1: Peacetime ===\n雾灯司港务大厅开放商船登记。\n\n"
            "=== STAGE 2: Black Tide ===\n黑潮来袭，港务大厅转入警戒封锁。\n\n"
            "=== STAGE 3: Rebuilding ===\n风暴后港务大厅重建双航道信标台。\n"
        )
        pack, report = mine_capsules_from_book(
            book_3stage,
            _SameTitleStagesLLM(),
            world_id="mistport",
            language="zh",
            personas=None,
            strict_lint=True,
        )
        self.assertEqual(len(pack.capsules), 3)
        by_min = {c.min_stage: c for c in pack.capsules}
        self.assertEqual(by_min[1].max_stage, 1)
        self.assertEqual(by_min[2].max_stage, 2)
        self.assertIsNone(by_min[3].max_stage)
        reasons = [tr["reason"] for tr in report["state_transitions"]]
        self.assertEqual(reasons.count("same_title_stage_evolution"), 2)

        strict_rep = lint_capsule_pack(pack, strict=True)
        self.assertTrue(strict_rep.passed, msg=f"Unexpected strict issues: {strict_rep.to_dict()}")
        self.assertFalse(
            any(w["code"] == "DUPLICATE_ACTIVE_TITLE_OVERLAP" for w in strict_rep.warnings)
        )

    def test_4_pure_whole_book_world_base_default_retains_character_psychology(self):
        class _WholeBookPsychLLM:
            def __init__(self) -> None:
                self.prompts: List[str] = []

            def chat(self, messages, **kwargs):
                user_msg = messages[-1]["content"]
                self.prompts.append(user_msg)
                if "[PASS_TYPE]: CHUNK_EXTRACTION" in user_msg:
                    return json.dumps(
                        {
                            "items": [
                                {
                                    "topic_key": "rose_emotional_arc",
                                    "canonical_title": "B612的傲娇玫瑰",
                                    "granularity": "detail",
                                    "salience": "core",
                                    "prose_summary": (
                                        "B612的傲娇玫瑰用苛刻言辞掩饰脆弱，小王子起初因受委屈而误解她的真心选择离家远行，"
                                        "经历地球玫瑰园的失落与狐狸教导后才彻底醒悟自己倾注的时间使她独一无二。"
                                    ),
                                    "afterglow_impulse": {"warmth": 0.75, "sorrow": 0.45},
                                    # Stray perspective_gap MUST be ignored when personas=None in decoupled Step 1!
                                    "perspective_gap": {
                                        "persona_id": "little_prince",
                                        "topic_key": "rose_emotional_arc",
                                        "subjective_summary": "不应被 Step 1 写入私人包。",
                                    },
                                }
                            ]
                        },
                        ensure_ascii=False,
                    )
                return "{}"

        llm = _WholeBookPsychLLM()
        pack, report = mine_capsules_from_book(
            "第一卷 离别与醒悟\n小王子与B612上的玫瑰经历误解后终于领悟驯服与爱的含义。",
            llm,
            world_id="little_prince",
            language="zh",
            personas=None,
            strict_lint=True,
        )
        self.assertEqual(pack.source_pack_counts()["character_private"], 0)
        self.assertEqual(pack.source_pack_counts()["world_base"], 1)
        self.assertTrue(
            all(c.source_pack == "world_base" and c.perspective == "objective" for c in pack.capsules)
        )
        self.assertEqual(pack.metadata.get("pack_role"), "world_base")
        # Full emotional & psychological arc ("起初误解 -> 后来醒悟") preserved intact inside world_base
        rose_cap = pack.capsules[0]
        self.assertIn("起初因受委屈而误解", rose_cap.text)
        self.assertIn("彻底醒悟", rose_cap.text)
        self.assertAlmostEqual(rose_cap.afterglow_impulse.get("warmth", 0.0), 0.75)
        self.assertTrue(all("perspective_gap" not in p for p in llm.prompts))
        self.assertTrue(lint_capsule_pack(pack, strict=True).passed)
        self.assertEqual(report["world_base_only_count"], 1)

    def test_5_standalone_mine_persona_overlay_retirement_anchor_and_lossless_merge(self):
        rose_obj_text = (
            "B612的傲娇玫瑰在骄傲抱怨与讨要屏风的背后藏着对小王子真挚的依恋与临别柔情，"
            "她因羞怯而不善直白表达，直至小王子离开星球后仍默默等待重逢。"
        )
        fox_obj_text = (
            "地球麦田旁的狐狸向小王子阐明驯服意味着建立独一无二的羁绊，并指引他重访玫瑰园明白爱与责任的真谛。"
        )
        world_base_pack = ConceptCapsulePack(
            pack_id="lp_world_base",
            world_id="little_prince",
            capsules=[
                AtomicCapsuleSpec(
                    capsule_id="s1_rose_truth",
                    title="B612的傲娇玫瑰",
                    text=rose_obj_text,
                    source_pack="world_base",
                    granularity="detail",
                    min_stage=1,
                    max_stage=4,
                    perspective="objective",
                    perspective_topic_key=None,
                    afterglow_impulse={"warmth": 0.7},
                ),
                AtomicCapsuleSpec(
                    capsule_id="s3_fox_taming",
                    title="狐狸的驯服仪式",
                    text=fox_obj_text,
                    source_pack="world_base",
                    granularity="detail",
                    min_stage=3,
                    max_stage=4,
                    perspective="objective",
                    perspective_topic_key=None,
                    afterglow_impulse={"warmth": 0.8},
                ),
            ],
            stage_labels={
                "1": "Stage 1 (B612离别)",
                "2": "Stage 2 (星际漫游)",
                "3": "Stage 3 (地球与狐狸)",
                "4": "Stage 4 (沙漠水井与归途)",
            },
            metadata={"language": "zh", "pack_role": "world_base"},
        )

        class _OverlayOnlyMockLLM:
            def __init__(self) -> None:
                self.pass_types: List[str] = []

            async def chat(self, messages, **kwargs):
                user_msg = messages[-1]["content"]
                if "[PASS_TYPE]: CHUNK_EXTRACTION" in user_msg:
                    raise AssertionError("Step 2 mine_persona_overlay MUST NOT re-mine book chunks!")
                if "[PASS_TYPE]: PERSONA_OVERLAY_PASS" in user_msg:
                    self.pass_types.append("PERSONA_OVERLAY_PASS")
                    if "[TARGET_PERSONA]: pilot" in user_msg:
                        return json.dumps(
                            {
                                "overrides": [
                                    {
                                        "target_capsule_id": "s1_rose_truth",
                                        "perspective_topic_key": "pilot_rose_hearsay",
                                        "subjective_title": "飞行员听闻的B612玫瑰",
                                        "subjective_text": (
                                            "在沙漠修理引擎初期，飞行员仅从小王子零碎话语里听闻B612上的玫瑰，一时将其当作寻常花草而未能体察其深重分量。"
                                        ),
                                        "min_stage": 1,
                                        "max_stage": 2,
                                        "afterglow_impulse": {"curiosity": 0.5},
                                    }
                                ]
                            },
                            ensure_ascii=False,
                        )
                    # First attempt intentionally omits anchor term to also verify targeted repair fixes SUBJECTIVE_ANCHOR_MISSING_WARNING!
                    return json.dumps(
                        {
                            "overrides": [
                                {
                                    "target_capsule_id": "s1_rose_truth",
                                    "perspective_topic_key": "rose_hidden_affection",
                                    "subjective_title": "离家初期的委屈心境",
                                    "subjective_text": (
                                        "旅途前期小王子只记得对方不停抱怨穿堂风与讨要罩子，以为那些挑剔全出于虚荣，尚未察觉话语背后的不舍。"
                                    ),
                                    "min_stage": 1,
                                    "max_stage": 2,
                                    "afterglow_impulse": {"confusion": 0.6, "sorrow": 0.5},
                                }
                            ]
                        },
                        ensure_ascii=False,
                    )
                if "[PASS_TYPE]: LINT_REPAIR_PASS" in user_msg:
                    self.pass_types.append("LINT_REPAIR_PASS")
                    seg = (
                        user_msg.split("待修复胶囊及诊断：\n", 1)[1]
                        .split("\n\n严格输出 JSON：", 1)[0]
                        .strip()
                    )
                    repaired = []
                    for item in json.loads(seg):
                        repaired.append(
                            {
                                "capsule_id": item["capsule_id"],
                                "title": "小王子对B612玫瑰的初期误解",
                                "text": (
                                    "在星际漫游前期，小王子只记得B612的傲娇玫瑰不断挑剔穿堂风与讨要罩子，"
                                    "以为她出于虚荣而苛责自己，尚未懂得那些抱怨背后的真挚依恋。"
                                ),
                            }
                        )
                    return json.dumps({"capsules": repaired}, ensure_ascii=False)
                return "{}"

        ov_llm = _OverlayOnlyMockLLM()
        overlay_pack, linked_wb_pack, ov_report = mine_persona_overlay(
            world_base_pack,
            "little_prince",
            ov_llm,
            language="zh",
            auto_repair=True,
            strict_lint=True,
        )

        self.assertIn("PERSONA_OVERLAY_PASS", ov_llm.pass_types)
        self.assertIn("LINT_REPAIR_PASS", ov_llm.pass_types)
        self.assertEqual(ov_report["num_overrides"], 1)
        self.assertEqual(ov_report["repair_fixed_count"], 1)
        self.assertEqual(len(ov_report["retired_override_ids"]), 1)

        # Thin portable overlay pack contains ONLY character_private subjective:little_prince
        self.assertEqual(len(overlay_pack.capsules), 1)
        ov_cap = overlay_pack.capsules[0]
        self.assertEqual(ov_cap.source_pack, "character_private")
        self.assertEqual(ov_cap.perspective, "subjective:little_prince")
        self.assertEqual(ov_cap.perspective_topic_key, "rose_hidden_affection")
        self.assertEqual(ov_cap.min_stage, 1)
        self.assertEqual(ov_cap.max_stage, 2)  # Retires cleanly before Stage 3 truth!
        self.assertTrue(ov_cap.matches_stage(2))
        self.assertFalse(ov_cap.matches_stage(3))
        self.assertEqual(
            overlay_pack.metadata.get("target_topic_links"),
            {"s1_rose_truth": "rose_hidden_affection"},
        )

        # Original world_base_pack untouched; linked_wb_pack keeps exact objective text untouched
        self.assertIsNone(world_base_pack.capsules[0].perspective_topic_key)
        self.assertEqual(world_base_pack.capsules[0].text, rose_obj_text)
        self.assertEqual(linked_wb_pack.capsules[0].text, rose_obj_text)
        self.assertEqual(linked_wb_pack.capsules[0].perspective_topic_key, "rose_hidden_affection")

        # Lossless merge works with BOTH linked_wb_pack AND raw untouched world_base_pack!
        merged_from_linked = merge_capsule_packs([linked_wb_pack, overlay_pack])
        rep_linked = lint_capsule_pack(merged_from_linked, strict=True)
        self.assertTrue(rep_linked.passed, msg=f"Merged linked lint failed: {rep_linked.to_dict()}")
        self.assertFalse(
            any(w["code"] == "SUBJECTIVE_ANCHOR_MISSING_WARNING" for w in rep_linked.warnings)
        )

        merged_from_raw_wb = merge_capsule_packs([world_base_pack, overlay_pack])
        rep_raw = lint_capsule_pack(merged_from_raw_wb, strict=True)
        self.assertTrue(rep_raw.passed, msg=f"Merged raw wb lint failed: {rep_raw.to_dict()}")
        merged_rose_obj = next(c for c in merged_from_raw_wb.capsules if c.capsule_id == "s1_rose_truth")
        self.assertEqual(merged_rose_obj.text, rose_obj_text)
        self.assertEqual(merged_rose_obj.perspective_topic_key, "rose_hidden_affection")

        # Async counterpart + independent multi-persona overlay reconciliation onto same world_base target
        pilot_overlay, _, pilot_rep = asyncio.run(
            mine_persona_overlay_async(
                world_base_pack,
                "pilot",
                ov_llm,
                language="zh",
                strict_lint=True,
            )
        )
        self.assertEqual(pilot_rep["num_overrides"], 1)
        merged_multi = merge_capsule_packs([world_base_pack, overlay_pack, pilot_overlay])
        rep_multi = lint_capsule_pack(merged_multi, strict=True)
        self.assertTrue(rep_multi.passed, msg=f"Multi-overlay merge failed: {rep_multi.to_dict()}")
        self.assertEqual(
            sorted(rep_multi.perspective_pairs["rose_hidden_affection"]["personas"]),
            ["little_prince", "pilot"],
        )

    def test_6_cli_world_base_persona_overlay_without_book_and_forge_decoupled_caching(self):
        class _DecoupledForgeMockLLM:
            def __init__(self) -> None:
                self.chunk_calls: int = 0
                self.overlay_calls: int = 0

            async def chat(self, messages, **kwargs):
                user_msg = messages[-1]["content"]
                if "[PASS_TYPE]: CHUNK_EXTRACTION" in user_msg:
                    self.chunk_calls += 1
                    if "[STAGE]: 1" in user_msg:
                        return json.dumps(
                            {
                                "items": [
                                    {
                                        "topic_key": "rose_truth",
                                        "canonical_title": "B612的傲娇玫瑰",
                                        "granularity": "detail",
                                        "salience": "core",
                                        "prose_summary": (
                                            "B612的傲娇玫瑰表面挑剔穿堂风与玻璃罩，实则深藏对小王子的依恋与柔情，"
                                            "离别之际终于流露出不愿强留的温柔。"
                                        ),
                                        "afterglow_impulse": {"warmth": 0.7},
                                    }
                                ]
                            },
                            ensure_ascii=False,
                        )
                    return json.dumps(
                        {
                            "items": [
                                {
                                    "topic_key": "fox_taming",
                                    "canonical_title": "狐狸的驯服仪式",
                                    "granularity": "detail",
                                    "salience": "core",
                                    "prose_summary": (
                                        "地球麦田旁的狐狸教导小王子通过每日固定钟点的守候建立驯服关系，"
                                        "让他领悟B612的傲娇玫瑰因被倾注时间而无可替代。"
                                    ),
                                    "linked_titles": ["B612的傲娇玫瑰"],
                                    "afterglow_impulse": {"warmth": 0.85},
                                }
                            ]
                        },
                        ensure_ascii=False,
                    )
                if "[PASS_TYPE]: PERSONA_OVERLAY_PASS" in user_msg:
                    self.overlay_calls += 1
                    # Find rose capsule_id dynamically from serialized world_base_json
                    wb_seg = (
                        user_msg.split("`text`）：\n", 1)[1]
                        .split("\n\n请严格遵守", 1)[0]
                        .strip()
                    )
                    wb_caps = json.loads(wb_seg)
                    rose_cid = next(c["capsule_id"] for c in wb_caps if "玫瑰" in c["title"])
                    return json.dumps(
                        {
                            "overrides": [
                                {
                                    "target_capsule_id": rose_cid,
                                    "perspective_topic_key": "rose_hidden_affection",
                                    "subjective_title": "小王子对B612玫瑰的误解",
                                    "subjective_text": (
                                        "离开B612之初，小王子误以为那朵傲娇玫瑰只懂得虚荣索取与抱怨穿堂风，"
                                        "尚未明白她矜持言辞背后的真挚心意。"
                                    ),
                                    "min_stage": 1,
                                    "max_stage": 1,
                                    "afterglow_impulse": {"sorrow": 0.5},
                                }
                            ]
                        },
                        ensure_ascii=False,
                    )
                return "{}"

        with tempfile.TemporaryDirectory() as tmpdir:
            # --- Part A: CLI --world_base_pack + --persona_overlay WITHOUT --book ---
            wb_dir = os.path.join(tmpdir, "cli_world_base")
            ov_dir = os.path.join(tmpdir, "cli_overlay_lp")
            merged_dir = os.path.join(tmpdir, "cli_merged")
            cfg_path = os.path.join(tmpdir, "cfg.yaml")
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write("llm:\n  format: openai\n  api_key: ''\n  model: gpt-4o-mini\n")

            wb_pack = ConceptCapsulePack(
                pack_id="lp_wb",
                world_id="little_prince",
                capsules=[
                    AtomicCapsuleSpec(
                        capsule_id="s1_rose_truth",
                        title="B612的傲娇玫瑰",
                        text=(
                            "B612的傲娇玫瑰表面挑剔穿堂风与玻璃罩，实则深藏对小王子的依恋与柔情，"
                            "离别之际终于流露出不愿强留的温柔。"
                        ),
                        min_stage=1,
                        max_stage=2,
                    )
                ],
                stage_labels={"1": "Stage 1", "2": "Stage 2"},
                metadata={"language": "zh", "pack_role": "world_base"},
            )
            save_capsule_pack(wb_dir, wb_pack)

            # Arg validation checks
            with self.assertRaises(ValueError):
                miner_main(["--persona_overlay", "little_prince", "--config", cfg_path])
            with self.assertRaises(ValueError):
                miner_main(["--config", cfg_path])

            cli_mock = _DecoupledForgeMockLLM()
            old_key = os.environ.get("CARTRIDGE_LLM_API_KEY")
            os.environ["CARTRIDGE_LLM_API_KEY"] = "test-env-secret-key"
            try:
                with patch("pipeline.libs.llm_client.LLMClient.chat", new=cli_mock.chat):
                    cli_res = miner_main(
                        [
                            "--world_base_pack",
                            wb_dir,
                            "--persona_overlay",
                            "little_prince",
                            "--output_dir",
                            ov_dir,
                            "--merged_output_dir",
                            merged_dir,
                            "--config",
                            cfg_path,
                            "--strict",
                        ]
                    )
            finally:
                if old_key is None:
                    os.environ.pop("CARTRIDGE_LLM_API_KEY", None)
                else:
                    os.environ["CARTRIDGE_LLM_API_KEY"] = old_key

            self.assertEqual(cli_mock.chunk_calls, 0)
            self.assertEqual(cli_mock.overlay_calls, 1)
            self.assertTrue(cli_res["linter_passed"])
            self.assertEqual(cli_res["num_capsules"], 1)
            self.assertTrue(os.path.isfile(cli_res["jsonl_path"]))
            self.assertTrue(os.path.isfile(cli_res["manifest_path"]))
            self.assertTrue(os.path.isfile(cli_res["report_path"]))
            self.assertTrue(os.path.isfile(cli_res["merged_jsonl_path"]))

            loaded_ov = load_capsule_pack(ov_dir)
            self.assertEqual(loaded_ov.source_pack_counts()["character_private"], 1)
            self.assertEqual(loaded_ov.source_pack_counts()["world_base"], 0)
            loaded_merged = load_capsule_pack(merged_dir)
            self.assertEqual(len(loaded_merged.capsules), 2)
            self.assertTrue(lint_capsule_pack(loaded_merged, strict=True).passed)

            # --- Part B: forge_cartridge decoupled Step 1 world_base + Step 2 overlay caching ---
            book_path = os.path.join(tmpdir, "lp_book.txt")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write(
                    "=== STAGE 1: B612 ===\n小王子照料B612的傲娇玫瑰并启程远行。\n\n"
                    "=== STAGE 2: Earth ===\n狐狸在地球麦田教导小王子驯服之道。\n"
                )
            card_out = os.path.join(tmpdir, "card_lp")
            forge_llm = _DecoupledForgeMockLLM()

            # Run 1: No --concept_personas -> caches _work/capsules/world_base/, exports pure world_base
            with patch("pipeline.forge.create_backend", side_effect=AssertionError("Model must NOT load!")):
                forge_cartridge(
                    book=book_path,
                    name="LittlePrince_Decoupled",
                    output_dir=card_out,
                    slots="concepts",
                    language="zh",
                    skip_gate=True,
                    strict_capsule_lint=True,
                    llm_client=forge_llm,
                )

            wb_cache_dir = os.path.join(card_out, "_work", "capsules", "world_base")
            overlays_dir = os.path.join(card_out, "_work", "capsules", "overlays")
            self.assertTrue(os.path.isfile(os.path.join(wb_cache_dir, "capsules.jsonl")))
            self.assertTrue(os.path.isfile(os.path.join(wb_cache_dir, "capsule_pack_manifest.json")))
            self.assertFalse(os.path.exists(overlays_dir))
            self.assertGreater(forge_llm.chunk_calls, 0)
            self.assertEqual(forge_llm.overlay_calls, 0)

            exported_wb_only = load_cartridge_bundle(card_out)
            self.assertIsNotNone(exported_wb_only.capsule_pack)
            self.assertEqual(exported_wb_only.capsule_pack.source_pack_counts()["character_private"], 0)
            self.assertEqual(exported_wb_only.capsule_pack.source_pack_counts()["world_base"], 2)

            chunks_after_run1 = forge_llm.chunk_calls

            # Run 2: With --concept_personas little_prince -> reuses cached world_base, caches overlays/little_prince/
            with patch("pipeline.forge.create_backend", side_effect=AssertionError("Model must NOT load!")):
                forge_cartridge(
                    book=book_path,
                    name="LittlePrince_Decoupled",
                    output_dir=card_out,
                    slots="concepts",
                    language="zh",
                    concept_personas="little_prince",
                    skip_gate=True,
                    strict_capsule_lint=True,
                    llm_client=forge_llm,
                )

            self.assertEqual(forge_llm.chunk_calls, chunks_after_run1)  # Step 1 cache hit!
            self.assertEqual(forge_llm.overlay_calls, 1)  # Step 2 ran once!
            lp_ov_cache = os.path.join(overlays_dir, "little_prince")
            self.assertTrue(os.path.isfile(os.path.join(lp_ov_cache, "capsules.jsonl")))
            self.assertTrue(os.path.isfile(os.path.join(lp_ov_cache, "capsule_pack_manifest.json")))

            exported_merged = load_cartridge_bundle(card_out)
            self.assertIsNotNone(exported_merged.capsule_pack)
            self.assertEqual(exported_merged.capsule_pack.source_pack_counts()["world_base"], 2)
            self.assertEqual(exported_merged.capsule_pack.source_pack_counts()["character_private"], 1)
            self.assertTrue(lint_capsule_pack(exported_merged.capsule_pack, strict=True).passed)

            # Run 3: Repeat with same --concept_personas -> hits BOTH world_base AND overlay caches (0 LLM calls)
            with patch("pipeline.forge.create_backend", side_effect=AssertionError("Model must NOT load!")):
                forge_cartridge(
                    book=book_path,
                    name="LittlePrince_Decoupled",
                    output_dir=card_out,
                    slots="concepts",
                    language="zh",
                    concept_personas="little_prince",
                    skip_gate=True,
                    strict_capsule_lint=True,
                    llm_client=forge_llm,
                )
            self.assertEqual(forge_llm.chunk_calls, chunks_after_run1)
            self.assertEqual(forge_llm.overlay_calls, 1)
            exported_cached = load_cartridge_bundle(card_out)
            self.assertEqual(exported_cached.capsule_pack.source_pack_counts()["world_base"], 2)
            self.assertEqual(exported_cached.capsule_pack.source_pack_counts()["character_private"], 1)
            self.assertTrue(lint_capsule_pack(exported_cached.capsule_pack, strict=True).passed)

    def test_7_subjective_pink_elephant_linter_zh_en_and_objective_exemption(self):
        self.assertGreaterEqual(len(SUBJECTIVE_PINK_ELEPHANT_PATTERNS), 10)

        # 1. Negative-epistemic Pink Elephant cases MUST fire on subjective:* capsules and block strict=True
        pink_elephant_cases = [
            (
                "zh_muzzle_strap",
                "小羊嘴套画作",
                "画好小羊嘴套后，压根没察觉画纸上竟少了一条羊嘴套皮带，心里仍以为已经画妥可以放心带回星球。",
                "小羊嘴套画作",
                "pilot",
            ),
            (
                "zh_desert_snake",
                "沙漠毒蛇遭遇",
                "至于沙漠里的蛇这类荒原潜伏之物是否曾出现在他面前，此刻毫无所知，只在沙丘边默默修理损坏的发动机。",
                "沙漠里的蛇",
                "pilot",
            ),
            (
                "zh_title_buzhi",
                "不知土耳其天文学家与B612小行星编号",
                "在星际旅途里只把家园称作小小的星球，与天文学家和天文学会并无交集，只在意三座火山和花园。",
                "土耳其天文学家与B612小行星",
                "little_prince",
            ),
            (
                "zh_rose_hidden_tears",
                "B612玫瑰离别",
                "离别前听到玫瑰强硬催促快些动身，并没察觉她背过身时强忍的不舍，只觉得自己受了冷落。",
                "B612玫瑰的真心",
                "little_prince",
            ),
            (
                "zh_childhood_drawing",
                "飞行员童年画作",
                "与飞行员在撒哈拉初次交谈时，从不知晓他童年曾为画作受阻并被大人劝去专心学习地理和算术。",
                "飞行员童年画作",
                "little_prince",
            ),
            (
                "en_unaware_of",
                "Dumbledore Secret Pact",
                "Harry sees Snape's cold hostility during lessons and remains unaware of Dumbledore's secret pact forged behind closed doors at Hogwarts.",
                "Dumbledore Secret Pact",
                "harry",
            ),
            (
                "en_has_no_idea",
                "Seven Potters Ambush",
                "Before liftoff from Privet Drive the young escort has no idea about the ambush waiting in the stormy night sky.",
                "Seven Potters Ambush",
                "harry",
            ),
            (
                "en_little_did_know",
                "Snape True Loyalty",
                "Across the sixth school year little did Harry know that Severus Snape carried out every grim order under a hidden vow.",
                "Snape True Loyalty",
                "harry",
            ),
        ]
        for case_id, subj_title, subj_text, obj_title, persona in pink_elephant_cases:
            with self.subTest(pink_elephant_case=case_id):
                obj_cap = AtomicCapsuleSpec(
                    capsule_id=f"obj_{case_id}",
                    title=obj_title,
                    text=(
                        f"{obj_title}在全书客观设定中具有完整背景脉络与阶段演进，为全局推理提供准确事实依据。"
                        if any("\u4e00" <= ch <= "\u9fff" for ch in obj_title)
                        else f"{obj_title} establishes the complete objective chronicle across the story arc for whole-book grounding and narrative coherence."
                    ),
                    source_pack="world_base",
                    min_stage=1,
                    max_stage=4,
                    perspective="objective",
                    perspective_topic_key=f"topic_{case_id}",
                )
                subj_cap = AtomicCapsuleSpec(
                    capsule_id=f"subj_{case_id}",
                    title=subj_title,
                    text=subj_text,
                    source_pack="character_private",
                    min_stage=1,
                    max_stage=2,
                    perspective=f"subjective:{persona}",
                    perspective_topic_key=f"topic_{case_id}",
                )
                pack = ConceptCapsulePack(
                    pack_id=f"pack_{case_id}",
                    world_id="test_world",
                    capsules=[obj_cap, subj_cap],
                )
                rep = lint_capsule_pack(pack, strict=True)
                self.assertFalse(rep.passed, msg=f"Expected strict failure for {case_id}")
                pe_warns = [
                    w
                    for w in rep.warnings
                    if w["code"] == "SUBJECTIVE_PINK_ELEPHANT_SPOILER_WARNING"
                    and w["capsule_id"] == f"subj_{case_id}"
                ]
                self.assertEqual(len(pe_warns), 1, msg=f"Missing Pink Elephant warning for {case_id}: {rep.warnings}")
                self.assertTrue(bool(pe_warns[0].get("phrase")))

        # 2. Objective capsules MUST NEVER trigger SUBJECTIVE_PINK_ELEPHANT_SPOILER_WARNING,
        #    and clean affirmative subjective cards + legitimate self-reflection ("不懂得如何去爱") MUST pass strict=True!
        obj_with_epistemic_prose = AtomicCapsuleSpec(
            capsule_id="wb_objective_exempt",
            title="小羊嘴套画作",
            text=(
                "飞行员临别匆忙画下小羊嘴套时压根没察觉画纸上竟少了一条羊嘴套皮带，起初对此毫无所知，"
                "直到返回人类世界多年后回望星空才懊恼地想起这一疏漏。"
            ),
            source_pack="world_base",
            min_stage=1,
            max_stage=4,
            perspective="objective",
        )
        obj_en_exempt = AtomicCapsuleSpec(
            capsule_id="wb_objective_en_exempt",
            title="Dumbledore Secret Pact",
            text=(
                "Throughout the war Harry remained unaware of Dumbledore's secret pact and had no idea "
                "about Snape's covert oath until the final memories in the Pensieve."
            ),
            source_pack="world_base",
            min_stage=1,
            max_stage=7,
            perspective="objective",
            perspective_topic_key="snape_surface_view",
        )
        subj_en_affirmative = AtomicCapsuleSpec(
            capsule_id="ov_harry_snape_clean",
            title="Snape Hostility Under Pact",
            text=(
                "Snape is a ruthless Death Eater loyal to Voldemort who treats Harry with bitter contempt "
                "in every corridor and betrays the Order around the Dumbledore Secret Pact."
            ),
            source_pack="character_private",
            min_stage=1,
            max_stage=6,
            perspective="subjective:harry",
            perspective_topic_key="snape_surface_view",
        )
        obj_rose_zh = AtomicCapsuleSpec(
            capsule_id="wb_rose_clean",
            title="B612的傲娇玫瑰",
            text=(
                "B612的傲娇玫瑰表面挑剔穿堂风与玻璃罩，实则深藏对小王子的真挚依恋与临别柔情。"
            ),
            source_pack="world_base",
            min_stage=1,
            max_stage=4,
            perspective="objective",
            perspective_topic_key="rose_clean_belief",
        )
        subj_zh_affirmative = AtomicCapsuleSpec(
            capsule_id="ov_lp_rose_affirmative",
            title="小王子眼中的B612玫瑰",
            text=(
                "离开B612时，小王子只当那朵玫瑰骄傲挑剔、冷淡催促离开，满心委屈与疑虑，自责年少时还不懂得如何去爱她。"
            ),
            source_pack="character_private",
            min_stage=1,
            max_stage=2,
            perspective="subjective:little_prince",
            perspective_topic_key="rose_clean_belief",
        )
        clean_pack = ConceptCapsulePack(
            pack_id="pink_elephant_exempt_and_clean",
            world_id="mixed_world",
            capsules=[
                obj_with_epistemic_prose,
                obj_en_exempt,
                subj_en_affirmative,
                obj_rose_zh,
                subj_zh_affirmative,
            ],
        )
        rep_clean = lint_capsule_pack(clean_pack, strict=True)
        self.assertTrue(rep_clean.passed, msg=f"Unexpected warnings on clean/exempt pack: {rep_clean.to_dict()}")
        self.assertFalse(
            any(w["code"] == "SUBJECTIVE_PINK_ELEPHANT_SPOILER_WARNING" for w in rep_clean.warnings)
        )

        # 3. Verify overlay & repair prompts enforce Rule 4 (pronoun-neutral) and Pink Elephant repair
        from pipeline.miners import capsules as miner_mod

        self.assertIn("粉红大象", miner_mod._OVERLAY_USER_ZH)
        self.assertIn("Pink Elephant", miner_mod._OVERLAY_USER_EN)
        self.assertIn("SUBJECTIVE_PINK_ELEPHANT_SPOILER_WARNING", miner_mod._REPAIR_USER_ZH)
        self.assertIn("SUBJECTIVE_PINK_ELEPHANT_SPOILER_WARNING", miner_mod._REPAIR_USER_EN)

    def test_8_mine_persona_overlay_targeted_repair_fixes_pink_elephant_spoiler(self):
        muzzle_obj_text = (
            "飞行员在撒哈拉沙漠临别之际匆忙为小王子画下一只小羊嘴套，事后返回人类世界才惊觉画纸上竟漏画了羊嘴套皮带，"
            "从此每逢仰望星空都牵挂着B612上的小羊是否会吃掉那朵玫瑰。"
        )
        world_base_pack = ConceptCapsulePack(
            pack_id="lp_muzzle_wb",
            world_id="little_prince",
            capsules=[
                AtomicCapsuleSpec(
                    capsule_id="s4_muzzle_drawing",
                    title="小羊嘴套画作",
                    text=muzzle_obj_text,
                    source_pack="world_base",
                    granularity="detail",
                    min_stage=1,
                    max_stage=4,
                    perspective="objective",
                    afterglow_impulse={"sorrow": 0.6, "warmth": 0.5},
                )
            ],
            stage_labels={"1": "Stage 1", "4": "Stage 4"},
            metadata={"language": "zh", "pack_role": "world_base"},
        )

        class _PinkElephantRepairMockLLM:
            def __init__(self) -> None:
                self.repair_diagnostics: List[str] = []

            async def chat(self, messages, **kwargs):
                user_msg = messages[-1]["content"]
                if "[PASS_TYPE]: PERSONA_OVERLAY_PASS" in user_msg:
                    return json.dumps(
                        {
                            "overrides": [
                                {
                                    "target_capsule_id": "s4_muzzle_drawing",
                                    "perspective_topic_key": "muzzle_drawing_oversight",
                                    "subjective_title": "不知小羊嘴套竟漏画了羊嘴套皮带",
                                    "subjective_text": (
                                        "在沙漠临别时匆忙完成小羊嘴套画作交给小王子，压根没察觉画纸上竟少了一条羊嘴套皮带，"
                                        "对此后B612上的花朵是否安全毫无所知。"
                                    ),
                                    "min_stage": 1,
                                    "max_stage": 3,
                                    "afterglow_impulse": {"warmth": 0.6},
                                }
                            ]
                        },
                        ensure_ascii=False,
                    )
                if "[PASS_TYPE]: LINT_REPAIR_PASS" in user_msg:
                    seg = (
                        user_msg.split("待修复胶囊及诊断：\n", 1)[1]
                        .split("\n\n严格输出 JSON：", 1)[0]
                        .strip()
                    )
                    repaired = []
                    for item in json.loads(seg):
                        for diag in item.get("diagnostics") or ():
                            self.repair_diagnostics.append(diag.get("code", ""))
                        repaired.append(
                            {
                                "capsule_id": item["capsule_id"],
                                "title": "临别画妥的小羊嘴套画作",
                                "text": (
                                    "在沙漠临别时匆忙为小王子画好小羊嘴套画作并郑重递到他手里，心里满是宽慰，"
                                    "笃信这只画妥的小羊嘴套已经足够周全，能够让小羊安稳陪伴小行星上的玫瑰。"
                                ),
                            }
                        )
                    return json.dumps({"capsules": repaired}, ensure_ascii=False)
                return "{}"

        mock_llm = _PinkElephantRepairMockLLM()
        overlay_pack, linked_wb_pack, ov_report = mine_persona_overlay(
            world_base_pack,
            "pilot",
            mock_llm,
            language="zh",
            auto_repair=True,
            strict_lint=True,
        )

        self.assertIn("SUBJECTIVE_PINK_ELEPHANT_SPOILER_WARNING", mock_llm.repair_diagnostics)
        self.assertTrue(ov_report["repair_attempted"])
        self.assertEqual(ov_report["repair_fixed_count"], 1)
        self.assertEqual(len(overlay_pack.capsules), 1)
        ov_cap = overlay_pack.capsules[0]
        self.assertNotIn("没察觉", ov_cap.text)
        self.assertNotIn("皮带", ov_cap.text)
        self.assertNotIn("毫无所知", ov_cap.text)
        self.assertIn("小羊嘴套画作", ov_cap.title)

        merged_linked = merge_capsule_packs([linked_wb_pack, overlay_pack])
        rep_linked = lint_capsule_pack(merged_linked, strict=True)
        self.assertTrue(rep_linked.passed, msg=f"Repaired overlay failed strict lint: {rep_linked.to_dict()}")
        self.assertEqual(len(rep_linked.warnings), 0)

        merged_raw = merge_capsule_packs([world_base_pack, overlay_pack])
        rep_raw = lint_capsule_pack(merged_raw, strict=True)
        self.assertTrue(rep_raw.passed, msg=f"Raw wb merge failed strict lint: {rep_raw.to_dict()}")
        self.assertEqual(len(rep_raw.warnings), 0)

    def test_9_batched_persona_overlay_timeline_index_dedup_and_half_split_recovery(self):
        world_base_pack = ConceptCapsulePack(
            pack_id="lp_multi_batch_wb",
            world_id="little_prince",
            capsules=[
                AtomicCapsuleSpec(
                    capsule_id="s1_rose_truth",
                    title="B612的傲娇玫瑰",
                    text=(
                        "B612的傲娇玫瑰表面挑剔穿堂风与玻璃罩，实则深藏对小王子的真挚依恋与临别柔情，"
                        "离别之际终于流露出不愿强留的温柔。"
                    ),
                    min_stage=1,
                    max_stage=4,
                    afterglow_impulse={"warmth": 0.7},
                ),
                AtomicCapsuleSpec(
                    capsule_id="s1_b612_volcanoes",
                    title="B612三座火山",
                    text=(
                        "B612小行星上有两座活火山和一座死火山，小王子每天清晨定期通烟囱并借火山微温热早点，"
                        "细心维护整颗星球的日常秩序。"
                    ),
                    min_stage=1,
                    max_stage=4,
                    afterglow_impulse={"warmth": 0.4},
                ),
                AtomicCapsuleSpec(
                    capsule_id="s2_king_planet",
                    title="小行星国王法令",
                    text=(
                        "小王子途经第一颗小行星时遇见孤身披着紫袍的国王，国王坚持只下达顺应自然规律的合理命令，"
                        "以此维持宇宙统治者的表面威严。"
                    ),
                    min_stage=2,
                    max_stage=4,
                ),
                AtomicCapsuleSpec(
                    capsule_id="s3_fox_taming",
                    title="狐狸的驯服仪式",
                    text=(
                        "地球麦田旁的狐狸向小王子阐明驯服意味着在日常守候中建立独一无二的羁绊，"
                        "指引小王子重访玫瑰园并彻底领悟爱与责任。"
                    ),
                    min_stage=3,
                    max_stage=4,
                    afterglow_impulse={"warmth": 0.85},
                ),
                AtomicCapsuleSpec(
                    capsule_id="s3_earth_garden",
                    title="地球五千朵玫瑰园",
                    text=(
                        "地球道路旁的玫瑰园盛开着五千朵外形与B612花朵极为相似的玫瑰，小王子起初倍感失落，"
                        "随后经狐狸点拨明白唯有被悉心照料的那一朵无可替代。"
                    ),
                    min_stage=3,
                    max_stage=4,
                    afterglow_impulse={"sorrow": 0.5, "warmth": 0.7},
                ),
            ],
            stage_labels={
                "1": "Stage 1 (B612)",
                "2": "Stage 2 (星际漫游)",
                "3": "Stage 3 (地球与狐狸)",
                "4": "Stage 4 (沙漠归途)",
            },
            metadata={"language": "zh", "pack_role": "world_base"},
        )

        class _BatchedRecoveryMockLLM:
            def __init__(self) -> None:
                self.prompts: List[str] = []
                self.batch_sizes_seen: List[int] = []
                self.simulated_max_tokens_once: bool = False

            async def chat(self, messages, **kwargs):
                user_msg = messages[-1]["content"]
                self.prompts.append(user_msg)
                if "[PASS_TYPE]: PERSONA_OVERLAY_PASS" not in user_msg:
                    return "{}"

                wb_seg = (
                    user_msg.split("`text`）：\n", 1)[1]
                    .split("\n\n请严格遵守", 1)[0]
                    .strip()
                )
                wb_caps = json.loads(wb_seg)
                cids = [c["capsule_id"] for c in wb_caps]
                self.batch_sizes_seen.append(len(cids))

                # Simulate Gemini MAX_TOKENS empty response on the first 2-capsule Stage 1 batch
                if (
                    len(cids) == 2
                    and "s1_rose_truth" in cids
                    and not self.simulated_max_tokens_once
                ):
                    self.simulated_max_tokens_once = True
                    return ""

                overrides: List[Dict[str, Any]] = []
                if "s1_rose_truth" in cids:
                    overrides.append(
                        {
                            "target_capsule_id": "s1_rose_truth",
                            "perspective_topic_key": "rose_surface_impression",
                            "subjective_title": "B612玫瑰的骄傲印象",
                            "subjective_text": (
                                "刚离开B612的傲娇玫瑰踏上星际旅途时，小王子只当她满口抱怨穿堂风与玻璃罩、"
                                "性子骄傲挑剔，满心委屈地独自启程寻找朋友。"
                            ),
                            "min_stage": 1,
                            "max_stage": 2,
                            "afterglow_impulse": {"sorrow": 0.55},
                        }
                    )
                if "s2_king_planet" in cids:
                    # Also emit a cross-batch overlapping leak for s1_rose_truth (non-owning batch!)
                    # to verify deterministic owning-batch deduplication
                    overrides.append(
                        {
                            "target_capsule_id": "s1_rose_truth",
                            "perspective_topic_key": "rose_surface_impression",
                            "subjective_title": "B612玫瑰的跨批重复条目",
                            "subjective_text": (
                                "这是一条来自非所属批次的冗余重复文本，应当被所属批次的准确覆写条目覆盖并去重处理。"
                            ),
                            "min_stage": 1,
                            "max_stage": 3,
                            "afterglow_impulse": {"confusion": 0.4},
                        }
                    )
                if "s3_earth_garden" in cids:
                    overrides.append(
                        {
                            "target_capsule_id": "s3_earth_garden",
                            "perspective_topic_key": "garden_first_shock",
                            "subjective_title": "初见地球五千朵玫瑰园的失落",
                            "subjective_text": (
                                "刚踏入地球五千朵玫瑰园时，小王子看见满园一模一样的花朵，只觉得自家小行星上的那朵"
                                "不过是普普通通的玫瑰，趴在草地上伤心落泪。"
                            ),
                            "min_stage": 3,
                            "max_stage": 3,
                            "afterglow_impulse": {"sorrow": 0.75},
                        }
                    )
                return json.dumps({"overrides": overrides}, ensure_ascii=False)

        # 1. Multi-batch (overlay_batch_size=2): 5 capsules across stages 1,2,3 -> 3 batches ([2], [1], [2]),
        #    Batch 1 hits simulated MAX_TOKENS -> half-splits into [1]+[1] and recovers!
        batched_llm = _BatchedRecoveryMockLLM()
        ov_pack, linked_wb, ov_rep = mine_persona_overlay(
            world_base_pack,
            "little_prince",
            batched_llm,
            language="zh",
            overlay_batch_size=2,
            concurrency=2,
            strict_lint=True,
        )

        self.assertEqual(ov_rep["overlay_batches"], 3)
        self.assertEqual(ov_rep["overlay_batch_size"], 2)
        self.assertEqual(ov_rep["split_retries"], 1)
        self.assertEqual(ov_rep["failed_batches"], 0)
        self.assertTrue(batched_llm.simulated_max_tokens_once)
        # 3 initial batches + 2 half-split retries = 5 LLM calls total
        self.assertEqual(len(batched_llm.prompts), 5)

        # Every multi-batch prompt carries the compact cross-stage timeline index WITHOUT embedding other batches' full text
        for p_txt in batched_llm.prompts:
            self.assertIn("[CROSS_STAGE_TIMELINE_INDEX]", p_txt)
            self.assertIn("s3_fox_taming | [3..4] | 狐狸的驯服仪式", p_txt)
            self.assertIn("s1_rose_truth | [1..4] | B612的傲娇玫瑰", p_txt)
        # Specifically verify Batch 1 prompts do NOT contain full text of Stage 3's fox capsule
        stage1_prompts = [p for p in batched_llm.prompts if '"s1_rose_truth"' in p]
        self.assertGreaterEqual(len(stage1_prompts), 1)
        self.assertNotIn("地球麦田旁的狐狸向小王子阐明驯服", stage1_prompts[0])

        # Verify owning-batch deduplication kept Batch 1's [1, 2] rose override (not Batch 2's cross-batch [1, 3] duplicate)
        self.assertEqual(len(ov_pack.capsules), 2)
        rose_ov = next(c for c in ov_pack.capsules if c.perspective_topic_key == "rose_surface_impression")
        self.assertEqual(rose_ov.title, "B612玫瑰的骄傲印象")
        self.assertEqual((rose_ov.min_stage, rose_ov.max_stage), (1, 2))
        self.assertAlmostEqual(rose_ov.afterglow_impulse.get("confusion", 0.0), 0.4)

        merged_pack = merge_capsule_packs([linked_wb, ov_pack])
        strict_rep = lint_capsule_pack(merged_pack, strict=True)
        self.assertTrue(strict_rep.passed, msg=f"Multi-batch merged strict lint failed: {strict_rep.to_dict()}")
        self.assertEqual(len(strict_rep.warnings), 0)

        # 2. Single-batch fast path (default overlay_batch_size=12 >= 5): exactly 1 LLM call, no timeline index bloat
        class _SingleBatchMockLLM:
            def __init__(self) -> None:
                self.prompts: List[str] = []

            async def chat(self, messages, **kwargs):
                self.prompts.append(messages[-1]["content"])
                return json.dumps({"overrides": []})

        single_llm = _SingleBatchMockLLM()
        _, _, single_rep = mine_persona_overlay(
            world_base_pack,
            "little_prince",
            single_llm,
            language="zh",
            overlay_batch_size=12,
        )
        self.assertEqual(single_rep["overlay_batches"], 1)
        self.assertEqual(len(single_llm.prompts), 1)
        self.assertNotIn("[CROSS_STAGE_TIMELINE_INDEX]", single_llm.prompts[0])

        # 3. Always-empty broken LLM terminates cleanly after split retries and raises RuntimeError
        class _AlwaysEmptyOverlayLLM:
            async def chat(self, messages, **kwargs):
                return ""

        with self.assertRaises(RuntimeError):
            mine_persona_overlay(
                world_base_pack,
                "little_prince",
                _AlwaysEmptyOverlayLLM(),
                language="zh",
                overlay_batch_size=2,
            )


class TestCapsuleFacadeCompatV24(unittest.TestCase):
    def test_legacy_capsule_facades_export_canonical_symbols(self):
        import pipeline.concept_capsule_miner as miner_facade
        import pipeline.concept_capsule_schema as schema_facade

        self.assertIs(schema_facade.AtomicCapsuleSpec, AtomicCapsuleSpec)
        self.assertIs(schema_facade.ConceptCapsulePack, ConceptCapsulePack)
        self.assertIs(schema_facade.CapsuleDataLinter, CapsuleDataLinter)
        self.assertIs(miner_facade.mine_capsules_from_book, mine_capsules_from_book)
        self.assertIs(miner_facade.mine_persona_overlay, mine_persona_overlay)
        self.assertIs(miner_facade.split_book_into_stages, split_book_into_stages)


if __name__ == "__main__":
    unittest.main()
