"""
Focused Unit & Real-Fixture Tests for Task #038:
Slot 4 ConceptAtlas v2 Auto Subword Extraction, Corpus DF/IDF Specificity Bonus,
Stage 3b Greedy MMR New Low-DF Query-Term Coverage Exemption, and
CapsuleDataLinter `COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import types
import unittest
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipeline.miners.capsules.linter import (  # noqa: E402
    CapsuleDataLinter,
    lint_capsule_pack,
    lint_raw_capsule_records,
)
from pipeline.miners.capsules.overlay_miner import mine_persona_overlay  # noqa: E402
from pipeline.miners.capsules.prompts import (  # noqa: E402
    _EXTRACT_USER_EN,
    _EXTRACT_USER_ZH,
    _OVERLAY_USER_EN,
    _OVERLAY_USER_ZH,
    _REPAIR_USER_EN,
    _REPAIR_USER_ZH,
    _SVO_USER_EN,
    _SVO_USER_ZH,
    _SYNTH_USER_EN,
    _SYNTH_USER_ZH,
)
from pipeline.miners.capsules.schema import (  # noqa: E402
    AtomicCapsuleSpec,
    ConceptCapsulePack,
    merge_capsule_packs,
)
from pipeline.miners.capsules.stage_splitter import _REPAIRABLE_ISSUE_CODES  # noqa: E402
from pipeline.miners.capsules.world_miner import mine_capsules_from_book  # noqa: E402
from pipeline.runtime.concept_atlas_v2 import (  # noqa: E402
    AutoTermIndex,
    CompiledCapsuleMeta,
    ConceptAtlasV2Config,
    ConceptAtlasV2Router,
    DynamicAbsorptionPolicy,
    DynamicCapsuleAbsorber,
    MoodCalibrationBank,
    ScoredCapsuleCandidate,
    _unit_norm,
    discover_overview_subsumed_children,
    load_concept_atlas_v2_safetensors,
    prepare_concept_atlas_probe_context,
)

_LP_ATLAS_DIR = Path(_REPO_ROOT) / "cartridges" / "Qwen3-8B_小王子_v2_6_full_mode_a" / "concepts"
_LP_CAPSULES_JSONL = _LP_ATLAS_DIR / "capsules.jsonl"
_LP_ATLAS_ST = _LP_ATLAS_DIR / "concept_atlas_v2.safetensors"


def _make_orth_basis(d: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((d, d)).astype(np.float64))
    return q.astype(np.float32)


def _load_lp_capsules() -> List[AtomicCapsuleSpec]:
    recs = [
        json.loads(line)
        for line in _LP_CAPSULES_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return [AtomicCapsuleSpec.from_dict(r) for r in recs]


class TestAutoTermIndexSubwordAndIDF(unittest.TestCase):
    """Verify compound-title CJK subword expansion, DF gating, non-pollution & IDF scoring."""

    def test_backward_compatible_4arg_init(self) -> None:
        idx = AutoTermIndex(
            {"小羊嘴套": ["a", "b"], "飞行员": ["a", "b", "c", "d", "e", "f", "g"]},
            {"小羊嘴套": ["a"]},
            {"a": frozenset({"小羊嘴套"}), "b": frozenset({"小羊嘴套"})},
            {"小羊嘴套": ["a"]},
        )
        self.assertEqual(idx.total_docs, 7)
        self.assertEqual(idx.df_by_term["小羊嘴套"], 2)
        self.assertEqual(idx.df_by_term["飞行员"], 7)
        self.assertEqual(idx.idf_excess("飞行员"), 0.0)
        self.assertIn("小羊嘴套", idx.low_df_terms)
        self.assertNotIn("飞行员", idx.low_df_terms)
        self.assertEqual(idx.get_query_title_terms("a"), frozenset({"小羊嘴套"}))

    def test_small_pack_under_6_docs_has_zero_idf_excess(self) -> None:
        caps = [
            AtomicCapsuleSpec("c1", "小羊嘴套", "飞行员画了小羊嘴套。"),
            AtomicCapsuleSpec("c2", "羊嘴套皮带", "羊嘴套皮带被遗漏了。"),
            AtomicCapsuleSpec("c3", "狐狸秘密", "狐狸说真正重要的东西眼睛看不见。"),
        ]
        idx = AutoTermIndex.build_from_capsules(caps)
        self.assertEqual(idx.total_docs, 3)
        self.assertIn("嘴套", idx.term_to_capsules)
        self.assertIn("皮带", idx.term_to_capsules)
        self.assertEqual(idx.idf_excess("皮带"), 0.0)
        self.assertEqual(idx.compute_idf_specificity_bonus("皮带怎么了", ["皮带"]), {})

    @unittest.skipUnless(_LP_CAPSULES_JSONL.is_file(), "Little Prince fixture required")
    def test_little_prince_subword_extraction_df_gate_and_isolation(self) -> None:
        caps = _load_lp_capsules()
        idx = AutoTermIndex.build_from_capsules(caps)
        n = len(caps)
        self.assertEqual(idx.total_docs, n)
        self.assertEqual(n, 42)

        # Missing compound subwords are now indexed
        self.assertIn("嘴套", idx.term_to_capsules)
        self.assertIn("皮带", idx.term_to_capsules)
        self.assertIn("小羊", idx.term_to_capsules)
        self.assertIn("羊嘴套", idx.term_to_capsules)
        self.assertIn("s4_forgotten_muzzle_strap", idx.term_to_capsules["皮带"])
        self.assertIn("ov_小王子_muzzle_strap_confidence_s4", idx.term_to_capsules["皮带"])
        self.assertIn("s4_sheep_muzzle", idx.term_to_capsules["嘴套"])
        self.assertIn("s4_forgotten_muzzle_strap", idx.term_to_capsules["嘴套"])
        self.assertIn("ov_小王子_muzzle_strap_confidence_s4", idx.term_to_capsules["嘴套"])

        # Subwords MUST NOT pollute exact_title_to_capsules (1-hop) or capsule_title_terms
        for sw in ("嘴套", "皮带", "小羊", "羊嘴套"):
            self.assertNotIn(sw, idx.exact_title_to_capsules)
            for cid in ("s4_sheep_muzzle", "s4_forgotten_muzzle_strap", "ov_小王子_muzzle_strap_confidence_s4"):
                self.assertNotIn(sw, idx.capsule_title_terms.get(cid, frozenset()))

        # Admitted subwords ARE exposed in capsule_subword_terms & get_query_title_terms
        self.assertIn("嘴套", idx.capsule_subword_terms.get("s4_sheep_muzzle", frozenset()))
        self.assertIn("皮带", idx.capsule_subword_terms.get("s4_forgotten_muzzle_strap", frozenset()))
        self.assertIn("皮带", idx.get_query_title_terms("ov_小王子_muzzle_strap_confidence_s4"))

        # High-DF generic role terms remain in term_to_capsules, but have 0 idf_excess
        for generic in ("王子", "小王子", "飞行员", "独一无二的花"):
            self.assertIn(generic, idx.term_to_capsules)
            self.assertEqual(idx.idf_excess(generic), 0.0)
            self.assertNotIn(generic, idx.low_df_terms)

        # High-corpus-DF subword-only expansions (>= 30%) are excluded
        for noisy_sw in ("独一无", "一无二", "独一", "无二", "沙漠"):
            self.assertNotIn(noisy_sw, idx.term_to_capsules)

        # Verify expected IDF excess ordering: 皮带 > 嘴套 > 小羊 > 飞行员 (0.0)
        exc_strap = idx.idf_excess("皮带")
        exc_muzzle = idx.idf_excess("嘴套")
        exc_sheep = idx.idf_excess("小羊")
        self.assertGreater(exc_strap, 0.70)
        self.assertGreater(exc_muzzle, 0.45)
        self.assertGreater(exc_strap, exc_muzzle)
        self.assertGreater(exc_muzzle, exc_sheep)
        self.assertGreater(exc_sheep, 0.0)

        # Verify `discover_overview_subsumed_children` is unaffected by `capsule_subword_terms`
        entries_with_sw = [CompiledCapsuleMeta(capsule=c, token_count=40) for c in caps]
        entries_no_sw = [CompiledCapsuleMeta(capsule=c, token_count=40) for c in caps]
        proto_same = np.ones((n, 8), dtype=np.float32)
        idx_no_sw = AutoTermIndex(
            idx.term_to_capsules,
            idx.exact_title_to_capsules,
            idx.capsule_title_terms,
            idx.canonical_title_to_capsules,
            capsule_subword_terms={},
            total_docs=n,
            df_by_term=idx.df_by_term,
        )
        discover_overview_subsumed_children(entries_with_sw, proto_same, idx)
        discover_overview_subsumed_children(entries_no_sw, proto_same, idx_no_sw)
        for ea, eb in zip(entries_with_sw, entries_no_sw):
            self.assertEqual(ea.subsumed_child_ids, eb.subsumed_child_ids)
            self.assertEqual(ea.resolved_granularity, eb.resolved_granularity)

    @unittest.skipUnless(_LP_CAPSULES_JSONL.is_file(), "Little Prince fixture required")
    def test_idf_bonus_non_overlapping_span_cover_and_cap(self) -> None:
        caps = _load_lp_capsules()
        idx = AutoTermIndex.build_from_capsules(caps)

        # Query contains `羊嘴套皮带` which overlaps `羊嘴套`, `嘴套`, `皮带`
        q_overlap = "羊嘴套皮带"
        matched, cands = idx.lookup_query_candidates(q_overlap)
        self.assertIn("羊嘴套皮带", matched)
        self.assertIn("皮带", matched)
        self.assertIn("嘴套", matched)

        bonuses = idx.compute_idf_specificity_bonus(q_overlap, matched, cands)
        # Non-overlapping cover: `s4_forgotten_muzzle_strap` MUST get credit for ONE span (<= 0.08 * exc),
        # NOT 0.08 * (exc_full + exc_strap + exc_muzzle)!
        single_expected = 0.08 * idx.idf_excess("羊嘴套皮带")
        self.assertAlmostEqual(bonuses["s4_forgotten_muzzle_strap"], single_expected, places=6)
        self.assertLessEqual(bonuses["s4_forgotten_muzzle_strap"], 0.15)
        # `s4_sheep_muzzle` does NOT contain `羊嘴套皮带`, so it still gets credit for `羊嘴套` (title hit)
        self.assertAlmostEqual(
            bonuses["s4_sheep_muzzle"], 0.08 * idx.idf_excess("羊嘴套"), places=6
        )
        # Generic-only query gives zero bonus across the entire atlas
        self.assertEqual(idx.compute_idf_specificity_bonus("飞行员和小王子", ["飞行员", "小王子"]), {})


class TestMMRLowDFCoverageExemption(unittest.TestCase):
    """Verify Stage 3b Greedy MMR coverage exemption & Stage 1 propagation."""

    def test_high_redundancy_exemption_and_penalty_exemption(self) -> None:
        basis = _make_orth_basis(24, seed=101)
        absorber = DynamicCapsuleAbsorber(DynamicAbsorptionPolicy(max_active_capsules=2))

        c_first = AtomicCapsuleSpec("c_muzzle", "小羊嘴套", "飞行员为小羊画了小羊嘴套。", source_pack="world_base")
        c_dup_new_term = AtomicCapsuleSpec(
            "c_strap", "羊嘴套皮带", "飞行员为小羊画小羊嘴套时忘了画羊嘴套皮带。", source_pack="world_base"
        )
        c_distractor = AtomicCapsuleSpec(
            "c_fox", "狐狸秘密", "狐狸说真正重要的东西用眼睛看不见。", source_pack="world_base"
        )

        # Make `c_strap` VERY redundant with `c_muzzle` (cos=0.95, n-gram overlap=0.80 -> max_r > 0.78!)
        v_first = basis[0]
        v_strap = _unit_norm(0.95 * basis[0] + 0.31 * basis[1])
        v_fox = basis[2]  # Orthogonal distractor (max_r=0.0) with slightly lower score

        cands = [
            ScoredCapsuleCandidate(
                c_first, 0.90, v_first, 50, "detail", (),
                frozenset({"小羊", "嘴套", "飞行"}), frozenset({"小羊嘴套"}), frozenset({"小羊", "嘴套"}),
            ),
            ScoredCapsuleCandidate(
                c_dup_new_term, 0.82, v_strap, 50, "detail", (),
                frozenset({"小羊", "嘴套", "皮带", "飞行"}), frozenset({"羊嘴套皮带"}), frozenset({"嘴套", "皮带"}),
            ),
            ScoredCapsuleCandidate(
                c_distractor, 0.81, v_fox, 50, "detail", (),
                frozenset({"狐狸", "秘密", "眼睛"}), frozenset({"狐狸秘密"}), frozenset(),
            ),
        ]
        sel = absorber.select(
            cands,
            user_text="飞行员画了嘴套，皮带怎么了？",
            low_df_terms=frozenset({"嘴套", "皮带", "狐狸"}),
        )
        # MUST NOT be dropped despite max_r >= 0.78, AND eff_red=0.0 beats orthogonal distractor `c_fox`!
        self.assertEqual(sel["selected_ids"], ["c_muzzle", "c_strap"])
        self.assertIn("c_strap", sel["mmr_coverage_exempt_ids"])
        self.assertNotIn("c_strap", sel["absorbed_duplicate_ids"])

    def test_high_df_term_does_not_trigger_exemption(self) -> None:
        basis = _make_orth_basis(24, seed=102)
        absorber = DynamicCapsuleAbsorber(DynamicAbsorptionPolicy(max_active_capsules=2))

        c_first = AtomicCapsuleSpec("c1", "小羊嘴套", "飞行员画了嘴套。", source_pack="world_base")
        c_high_df = AtomicCapsuleSpec("c2", "飞行员故事", "飞行员讲了一个旧故事。", source_pack="world_base")
        cands = [
            ScoredCapsuleCandidate(c_first, 0.90, basis[0], 50, "detail", (), frozenset({"嘴套"}), frozenset({"小羊嘴套"})),
            ScoredCapsuleCandidate(
                c_high_df, 0.75, _unit_norm(0.92 * basis[0] + 0.39 * basis[1]), 50, "detail", (),
                frozenset({"飞行"}), frozenset({"飞行员"}),
            ),
        ]
        # `飞行员` is NOT in low_df_terms -> NO exemption, fails anti-padding floor (0.75 < 0.90*0.90)!
        sel = absorber.select(
            cands,
            user_text="飞行员画了嘴套吗？",
            low_df_terms=frozenset({"嘴套"}),
        )
        self.assertEqual(sel["selected_ids"], ["c1"])
        self.assertEqual(sel["mmr_coverage_exempt_ids"], [])

    def test_stage1_override_propagates_query_terms_to_subjective_twin(self) -> None:
        basis = _make_orth_basis(24, seed=103)
        absorber = DynamicCapsuleAbsorber(DynamicAbsorptionPolicy(max_active_capsules=2))

        c_muzzle = AtomicCapsuleSpec("c_muzzle", "小羊嘴套", "飞行员画了小羊嘴套。", source_pack="world_base")
        # Objective card holds the query term `皮带`
        c_obj = AtomicCapsuleSpec(
            "c_strap_obj", "羊嘴套皮带", "飞行员忘了画皮带。",
            source_pack="world_base", perspective="objective", perspective_topic_key="strap_topic",
        )
        # Subjective twin title uses completely different wording (`小王子的安心`) without `皮带`!
        c_subj = AtomicCapsuleSpec(
            "c_strap_subj", "小王子的安心", "小王子以为画作已经完备妥当。",
            source_pack="character_private", perspective="subjective:小王子", perspective_topic_key="strap_topic",
        )
        c_dist = AtomicCapsuleSpec("c_fox", "狐狸秘密", "狐狸说了秘密。", source_pack="world_base")

        cands = [
            ScoredCapsuleCandidate(
                c_muzzle, 0.90, basis[0], 50, "detail", (),
                frozenset({"小羊", "嘴套"}), frozenset({"小羊嘴套"}), frozenset({"嘴套"}),
            ),
            ScoredCapsuleCandidate(
                c_obj, 0.80, _unit_norm(0.92 * basis[0] + 0.39 * basis[1]), 50, "detail", (),
                frozenset({"皮带", "嘴套"}), frozenset({"羊嘴套皮带"}), frozenset({"皮带", "嘴套"}),
            ),
            ScoredCapsuleCandidate(
                c_subj, 0.78, _unit_norm(0.92 * basis[0] + 0.39 * basis[1]), 50, "detail", (),
                frozenset({"完备", "安心"}), frozenset({"小王子的安心"}), frozenset(),
            ),
            ScoredCapsuleCandidate(
                c_dist, 0.81, basis[2], 50, "detail", (),
                frozenset({"狐狸", "秘密"}), frozenset({"狐狸秘密"}), frozenset(),
            ),
        ]
        sel = absorber.select(
            cands,
            active_persona="小王子",
            user_text="嘴套的皮带怎么了？",
            low_df_terms=frozenset({"嘴套", "皮带"}),
        )
        self.assertIn("c_strap_obj", sel["overridden_objective_ids"])
        self.assertEqual(sel["selected_ids"], ["c_muzzle", "c_strap_subj"])
        self.assertIn("c_strap_subj", sel["mmr_coverage_exempt_ids"])

    def test_community_addon_lower_precedence_still_dropped_with_new_term(self) -> None:
        basis = _make_orth_basis(24, seed=104)
        absorber = DynamicCapsuleAbsorber(DynamicAbsorptionPolicy(max_active_capsules=2))

        c_wb = AtomicCapsuleSpec("wb", "小羊嘴套", "飞行员画了小羊嘴套。", source_pack="world_base")
        c_comm = AtomicCapsuleSpec("comm", "社区皮带补录", "小羊嘴套的皮带补录。", source_pack="community_addon")
        cands = [
            ScoredCapsuleCandidate(
                c_wb, 0.90, basis[0], 50, "detail", (),
                frozenset({"小羊", "嘴套"}), frozenset({"小羊嘴套"}), frozenset({"嘴套"}),
            ),
            ScoredCapsuleCandidate(
                c_comm, 0.85, _unit_norm(0.95 * basis[0] + 0.31 * basis[1]), 50, "detail", (),
                frozenset({"小羊", "嘴套"}), frozenset({"社区皮带补录"}), frozenset({"皮带"}),
            ),
        ]
        sel = absorber.select(
            cands,
            user_text="小羊嘴套和皮带怎么了？",
            low_df_terms=frozenset({"嘴套", "皮带"}),
        )
        self.assertEqual(sel["selected_ids"], ["wb"])
        self.assertIn("comm", sel["absorbed_duplicate_ids"])

    def test_substring_aware_coverage_check(self) -> None:
        basis = _make_orth_basis(24, seed=105)
        absorber = DynamicCapsuleAbsorber(DynamicAbsorptionPolicy(max_active_capsules=2))

        # Selected card covers `羊嘴套皮带`, so candidate exposing only `皮带` is ALREADY covered
        c_full = AtomicCapsuleSpec("c_full", "羊嘴套皮带", "羊嘴套皮带遗漏了。", source_pack="world_base")
        c_sub = AtomicCapsuleSpec("c_sub", "皮带细节", "皮带很短。", source_pack="world_base")
        cands = [
            ScoredCapsuleCandidate(
                c_full, 0.90, basis[0], 50, "detail", (),
                frozenset({"羊嘴", "皮带"}), frozenset({"羊嘴套皮带"}), frozenset({"嘴套", "皮带"}),
            ),
            ScoredCapsuleCandidate(
                c_sub, 0.72, basis[1], 50, "detail", (),
                frozenset({"皮带"}), frozenset({"皮带"}), frozenset({"皮带"}),
            ),
        ]
        sel = absorber.select(
            cands,
            user_text="羊嘴套皮带怎么了？",
            low_df_terms=frozenset({"羊嘴套皮带", "嘴套", "皮带"}),
        )
        # Because `皮带` is a substring of covered `羊嘴套皮带`, `c_sub` is NOT exempt and fails 0.90 floor!
        self.assertEqual(sel["selected_ids"], ["c_full"])
        self.assertEqual(sel["mmr_coverage_exempt_ids"], [])


@unittest.skipUnless(_LP_ATLAS_ST.is_file(), "Compiled Little Prince atlas required")
class TestLittlePrinceRealFixtureCase4(unittest.TestCase):
    """Verify real Little Prince Case 4 routing for both persona=None and persona='小王子'."""

    def _build_inworld_window(
        self,
        atlas: ConceptAtlasV2Config,
        mix_weights: Dict[str, float],
    ) -> Dict[int, np.ndarray]:
        win: Dict[int, np.ndarray] = {}
        for lyr in atlas.default_fusion_layers:
            acc = np.zeros((atlas.d_model,), dtype=np.float32)
            for cid, w in mix_weights.items():
                idx = atlas.get_index(cid)
                assert idx is not None, f"Missing capsule {cid}"
                rs = int(atlas.dual_offsets[idx])
                re_ = int(atlas.dual_offsets[idx + 1])
                vec = _unit_norm(np.mean(atlas.dual_chunks_by_layer[lyr][rs:re_], axis=0))
                acc += float(w) * vec
            q_vec = _unit_norm(acc)
            # Invert dual mood centering so transform_window recovers `q_vec` cleanly
            mu = atlas.mood_bank.mu_interrog[lyr]
            raw = (q_vec * 2.0) + mu
            win[lyr] = np.stack([raw, raw], axis=0)
        return win

    def test_case4_muzzle_strap_queries_both_personas(self) -> None:
        atlas = load_concept_atlas_v2_safetensors(_LP_ATLAS_ST)
        router = ConceptAtlasV2Router(atlas)

        # Simulate challenging Case 4 hidden state where `s4_sheep_muzzle` and `s3_fox_secret`
        # are also strongly active alongside `s4_forgotten_muzzle_strap`.
        win_obj = self._build_inworld_window(
            atlas,
            {"s4_sheep_muzzle": 0.45, "s4_forgotten_muzzle_strap": 0.38, "s3_fox_secret": 0.30},
        )
        win_subj = self._build_inworld_window(
            atlas,
            {
                "s4_sheep_muzzle": 0.42,
                "s4_forgotten_muzzle_strap": 0.35,
                "ov_小王子_muzzle_strap_confidence_s4": 0.40,
                "s3_fox_secret": 0.28,
            },
        )

        queries = [
            "飞行员给小羊画了嘴套，为什么还是担心羊把花吃掉？皮带怎么了？",
            "飞行员画羊嘴套时忘了画皮带吗？",
            "小王子知不知道嘴套忘了画皮带？",
        ]

        for q in queries:
            with self.subTest(persona=None, query=q):
                r = router.route_turn(
                    q, win_obj, active_persona=None, current_stage=4, update_state=False
                )
                self.assertIn("嘴套", r["matched_terms"])
                self.assertIn("皮带", r["matched_terms"])
                self.assertIn("s4_forgotten_muzzle_strap", r["final_capsule_ids"])
                self.assertEqual(r["final_capsule_ids"][0], "s4_forgotten_muzzle_strap")
                # Primary budget must NOT be hijacked by `s3_fox_secret` (even if 1-hop follows a mention in `s4_sheep_muzzle`)
                self.assertNotIn("s3_fox_secret", r["selected_primary_ids"])
                self.assertIn("s4_forgotten_muzzle_strap", r["explain"]["idf_boosted_ids"])
                self.assertIn("idf_boosted_ids", r["telemetry"])
                self.assertIn("mmr_coverage_exempt_ids", r["telemetry"])
                self.assertLessEqual(len(r["final_capsule_ids"]), 3)
                total_tok = sum(atlas.get_entry(c).token_count for c in r["final_capsule_ids"])
                self.assertLessEqual(total_tok, 240)

            with self.subTest(persona="小王子", query=q):
                r = router.route_turn(
                    q, win_subj, active_persona="小王子", current_stage=4, update_state=False
                )
                self.assertIn("嘴套", r["matched_terms"])
                self.assertIn("皮带", r["matched_terms"])
                self.assertIn("ov_小王子_muzzle_strap_confidence_s4", r["final_capsule_ids"])
                self.assertEqual(r["final_capsule_ids"][0], "ov_小王子_muzzle_strap_confidence_s4")
                self.assertNotIn("s4_forgotten_muzzle_strap", r["final_capsule_ids"])
                self.assertNotIn("s3_fox_secret", r["final_capsule_ids"])
                self.assertLessEqual(len(r["final_capsule_ids"]), 3)
                total_tok = sum(atlas.get_entry(c).token_count for c in r["final_capsule_ids"])
                self.assertLessEqual(total_tok, 240)

    def test_1hop_never_leaks_stage1_overridden_objective_twin(self) -> None:
        # Regression from live Qwen3-8B Case 4 Q2: `ov_小王子_muzzle_strap_confidence_s4.text`
        # mentions `羊嘴套皮带`, so OneHopEntityFollower MUST NOT pull back the Stage-1-overridden
        # objective twin `s4_forgotten_muzzle_strap`!
        atlas = load_concept_atlas_v2_safetensors(_LP_ATLAS_ST)
        router = ConceptAtlasV2Router(atlas)
        win_subj = self._build_inworld_window(
            atlas,
            {"ov_小王子_muzzle_strap_confidence_s4": 0.55, "s4_forgotten_muzzle_strap": 0.45},
        )
        r = router.route_turn(
            "飞行员画羊嘴套时忘了画皮带吗？",
            win_subj,
            active_persona="小王子",
            current_stage=4,
            one_hop_mode="blind_all_hop",
            update_state=False,
        )
        self.assertIn("ov_小王子_muzzle_strap_confidence_s4", r["selected_primary_ids"])
        self.assertNotIn("s4_forgotten_muzzle_strap", r["followed_1hop_ids"])
        self.assertNotIn("s4_forgotten_muzzle_strap", r["final_capsule_ids"])

    def test_idf_bonus_never_bypasses_world_fisher_gate(self) -> None:
        atlas = load_concept_atlas_v2_safetensors(_LP_ATLAS_ST)
        router = ConceptAtlasV2Router(atlas)
        win_sec: Dict[int, np.ndarray] = {}
        for lyr in atlas.default_fusion_layers:
            w_dir = atlas.world_dir_dual[lyr]
            mu = atlas.mood_bank.mu_interrog[lyr]
            raw = (-2.0 * w_dir) + mu
            win_sec[lyr] = np.stack([raw, raw], axis=0)
        r = router.route_turn(
            "羊嘴套皮带在电商平台多少钱一条？",
            win_sec,
            active_persona=None,
            current_stage=4,
            update_state=False,
        )
        self.assertFalse(r["active"])
        self.assertEqual(r["short_circuit_reason"], "world_fisher_secular_reject")
        self.assertEqual(r["explain"]["idf_boosted_ids"], [])

    def test_pre_assistant_bare_prompt_short_circuits(self) -> None:
        atlas = load_concept_atlas_v2_safetensors(_LP_ATLAS_ST)
        router = ConceptAtlasV2Router(atlas)
        dummy_cfg = types.SimpleNamespace(
            concept_atlas=atlas,
            concept_atlas_enabled=True,
            concept_stage=4,
            concept_persona="小王子",
            concept_router_mode=None,
            concept_1hop_mode=None,
            concept_max_active=None,
            concept_max_tokens=None,
        )
        ctx, short_route = prepare_concept_atlas_probe_context(
            None, [10, 20, 30, 40], dummy_cfg, router, prompt_text="国家统计局公布第三季度物价指数。"
        )
        self.assertIsNone(ctx)
        self.assertFalse(short_route["capsule_active"])
        self.assertEqual(short_route["short_circuit_reason"], "missing_assistant_header")
        self.assertEqual(short_route["probe_forward_layers"], [])


class TestLinterCompoundMultiEntityAdvisory(unittest.TestCase):
    """Verify `COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY` on synthetic & real fixtures."""

    def test_synthetic_compound_flag_clean_pass_and_warning_promotion(self) -> None:
        recs = [
            {
                "capsule_id": "ent_a",
                "title": "星辰灯塔",
                "text": "星辰灯塔矗立在西海岸峭壁上。守灯人每晚准时点亮主灯指引归航船只。",
                "granularity": "detail",
            },
            {
                "capsule_id": "ent_b",
                "title": "青铜罗盘",
                "text": "青铜罗盘是旧海商留下的航海器物。指针在风暴夜仍能稳定指向北方。",
                "granularity": "detail",
            },
            {
                "capsule_id": "ent_c",
                "title": "银色怀表",
                "text": "银色怀表表盖刻着旧港徽记。发条上满后可走时整整三天三夜。",
                "granularity": "detail",
            },
            {
                "capsule_id": "bad_compound",
                "title": "暴雨夜航行",
                "text": "暴雨夜里船长带着星辰灯塔旧图、青铜罗盘与银色怀表冒雨穿过暗礁航道；抵达旧港后他将全部信物封存在密匣中，并叮嘱学徒明日清晨立即核对航标。",
                "granularity": "detail",
            },
        ]
        rep = lint_raw_capsule_records(recs, strict=True)
        adv_by_id = {
            a["capsule_id"]: a
            for a in rep.advisories
            if a["code"] == "COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY"
        }
        self.assertIn("bad_compound", adv_by_id)
        self.assertNotIn("ent_a", adv_by_id)
        self.assertNotIn("ent_b", adv_by_id)
        self.assertNotIn("ent_c", adv_by_id)
        meta = adv_by_id["bad_compound"]
        self.assertEqual(meta["severity"], "advisory")
        self.assertTrue(meta["has_semicolon"])
        self.assertEqual(meta["sentence_index"], 0)
        self.assertEqual(sorted(meta["mentioned_entities"]), ["星辰灯塔", "银色怀表", "青铜罗盘"])
        # Advisory alone MUST still pass strict=True!
        self.assertTrue(rep.passed)

        # `compound_as_warning=True` promotes it to warning & fails strict=True
        rep_warn = lint_raw_capsule_records(recs, strict=True, compound_as_warning=True)
        self.assertFalse(rep_warn.passed)
        warn_codes = {w["code"] for w in rep_warn.warnings if w["capsule_id"] == "bad_compound"}
        self.assertIn("COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY", warn_codes)

    @unittest.skipUnless(_LP_CAPSULES_JSONL.is_file(), "Little Prince fixture required")
    def test_little_prince_fixture_compound_advisory(self) -> None:
        caps = _load_lp_capsules()
        from pipeline.miners.capsules.schema import ConceptCapsulePack

        pack = ConceptCapsulePack(pack_id="lp_v26", world_id="little_prince", capsules=caps)
        rep = CapsuleDataLinter().lint_pack(pack, strict=False)
        flagged = {
            a["capsule_id"]: a
            for a in rep.advisories
            if a["code"] == "COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY"
        }
        self.assertIn("s4_sheep_muzzle", flagged)
        self.assertIn("s4_forgotten_muzzle_strap", flagged)
        self.assertTrue(flagged["s4_sheep_muzzle"]["has_semicolon"])
        self.assertGreaterEqual(len(flagged["s4_sheep_muzzle"]["mentioned_entities"]), 4)
        self.assertTrue(flagged["s4_forgotten_muzzle_strap"]["has_semicolon"])
        self.assertGreaterEqual(len(flagged["s4_forgotten_muzzle_strap"]["mentioned_entities"]), 4)
        # Clean 2-sentence subjective override MUST NOT be flagged
        self.assertNotIn("ov_小王子_muzzle_strap_confidence_s4", flagged)
        self.assertTrue(rep.passed)


class TestMinerCompoundAdvisoryAutoRepairAndPrompts(unittest.TestCase):
    """Task #039: Verify Single-Event Short Sentence prompts & miner auto_repair on compound advisories."""

    def test_prompts_and_repairable_codes_include_single_event_and_compound_advisory(self) -> None:
        self.assertIn("COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY", _REPAIRABLE_ISSUE_CODES)

        for tmpl in (_EXTRACT_USER_ZH, _OVERLAY_USER_ZH, _SYNTH_USER_ZH, _SVO_USER_ZH):
            self.assertIn("单句单事", tmpl)
            self.assertIn("分号", tmpl)

        for tmpl in (_EXTRACT_USER_EN, _OVERLAY_USER_EN, _SYNTH_USER_EN, _SVO_USER_EN):
            self.assertIn("Single-Event Short Sentence", tmpl)
            self.assertIn("semicolon", tmpl.lower())

        self.assertIn("COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY", _REPAIR_USER_ZH)
        self.assertIn("单句单事", _REPAIR_USER_ZH)
        self.assertIn("COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY", _REPAIR_USER_EN)
        self.assertIn("single-event short sentences", _REPAIR_USER_EN.lower())

    def test_world_miner_auto_repair_triggers_on_compound_advisory(self) -> None:
        book_text = (
            "== STAGE 1: 暴风雨前夜 ==\n"
            "西海岸矗立着星辰灯塔，守灯人持有青铜罗盘与银色怀表。"
            "在暴雨夜航行期间，老船长带着这些信物穿过暗礁航道抵达旧港并核对航标。"
        )

        class _WorldCompoundMockLLM:
            def __init__(self) -> None:
                self.repair_diagnostics: List[str] = []

            async def chat(self, messages: Sequence[Dict[str, str]], **kwargs: Any) -> str:
                user_msg = messages[-1]["content"]
                if "[PASS_TYPE]: CHUNK_EXTRACTION" in user_msg:
                    return json.dumps(
                        {
                            "items": [
                                {
                                    "topic_key": "starlight_lighthouse",
                                    "canonical_title": "星辰灯塔",
                                    "granularity": "detail",
                                    "salience": "core",
                                    "prose_summary": "星辰灯塔矗立在西海岸高耸的玄武岩峭壁上。守灯人每晚都会准时点亮主灯，为深夜归航的商船指引安全航道。",
                                    "linked_titles": [],
                                    "supersedes_topic": None,
                                    "afterglow_impulse": {"warmth": 0.4},
                                },
                                {
                                    "topic_key": "bronze_compass",
                                    "canonical_title": "青铜罗盘",
                                    "granularity": "detail",
                                    "salience": "core",
                                    "prose_summary": "青铜罗盘是旧海商留给后人的精密航海器物。无论风暴多么猛烈，它的指针在黑夜里依然能稳定指向正北方向。",
                                    "linked_titles": [],
                                    "supersedes_topic": None,
                                    "afterglow_impulse": {},
                                },
                                {
                                    "topic_key": "silver_pocket_watch",
                                    "canonical_title": "银色怀表",
                                    "granularity": "detail",
                                    "salience": "core",
                                    "prose_summary": "银色怀表精致的表盖上镌刻着旧港商会的古老徽记。只要将发条彻底上满，这枚怀表便能持续准确走时整整三天三夜。",
                                    "linked_titles": [],
                                    "supersedes_topic": None,
                                    "afterglow_impulse": {},
                                },
                                {
                                    "topic_key": "storm_night_voyage",
                                    "canonical_title": "暴雨夜航行",
                                    "granularity": "detail",
                                    "salience": "core",
                                    "prose_summary": (
                                        "暴雨夜里老船长带着星辰灯塔旧图、青铜罗盘与银色怀表冒雨穿过险峻的暗礁航道；"
                                        "抵达旧港码头后他迅速将全部信物妥善封存进铁盒，并叮嘱学徒明日清晨立刻核对航标。"
                                    ),
                                    "linked_titles": ["星辰灯塔", "青铜罗盘", "银色怀表"],
                                    "supersedes_topic": None,
                                    "afterglow_impulse": {"vigilance": 0.6},
                                },
                            ]
                        },
                        ensure_ascii=False,
                    )
                if "[PASS_TYPE]: STAGE_SYNTHESIS" in user_msg:
                    return "{}"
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
                                "title": item["title"],
                                "text": (
                                    "暴雨夜里老船长对照星辰灯塔旧图确认航向。他依托青铜罗盘稳稳穿过险峻的暗礁航道。"
                                    "船只靠岸后他收好银色怀表，并叮嘱学徒明晨核对旧港航标。"
                                ),
                            }
                        )
                    return json.dumps({"capsules": repaired}, ensure_ascii=False)
                return "{}"

        # 1. With auto_repair=True, COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY triggers repair and clears
        mock_repair = _WorldCompoundMockLLM()
        pack, report = mine_capsules_from_book(
            book_text,
            mock_repair,
            world_id="mist_harbor",
            language="zh",
            auto_repair=True,
            strict_lint=True,
        )
        self.assertIn("COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY", mock_repair.repair_diagnostics)
        self.assertTrue(report["repair_attempted"])
        self.assertEqual(report["repair_fixed_count"], 1)
        self.assertTrue(report["linter_report"]["passed"])
        final_adv_codes = [
            a["code"] for a in report["linter_report"].get("advisories", ())
        ]
        self.assertNotIn("COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY", final_adv_codes)
        voyage_cap = next(c for c in pack.capsules if c.title == "暴雨夜航行")
        self.assertNotIn("；", voyage_cap.text)

        # 2. With auto_repair=False, advisory remains non-blocking even with strict_lint=True
        mock_no_repair = _WorldCompoundMockLLM()
        _, no_rep_report = mine_capsules_from_book(
            book_text,
            mock_no_repair,
            world_id="mist_harbor",
            language="zh",
            auto_repair=False,
            strict_lint=True,
        )
        self.assertFalse(no_rep_report["repair_attempted"])
        self.assertEqual(mock_no_repair.repair_diagnostics, [])
        self.assertTrue(no_rep_report["linter_report"]["passed"])
        self.assertIn(
            "COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY",
            [a["code"] for a in no_rep_report["linter_report"].get("advisories", ())],
        )

    def test_overlay_miner_auto_repair_triggers_on_compound_advisory(self) -> None:
        wb_pack = ConceptCapsulePack(
            pack_id="harbor_wb",
            world_id="mist_harbor",
            capsules=[
                AtomicCapsuleSpec(
                    capsule_id="ent_lighthouse",
                    title="星辰灯塔",
                    text="星辰灯塔矗立在西海岸高耸的玄武岩峭壁上。守灯人每晚都会准时点亮主灯，为深夜归航的商船指引安全航道。",
                    source_pack="world_base",
                    granularity="detail",
                    min_stage=1,
                    max_stage=2,
                    perspective="objective",
                ),
                AtomicCapsuleSpec(
                    capsule_id="ent_compass",
                    title="青铜罗盘",
                    text="青铜罗盘是旧海商留给后人的精密航海器物。无论风暴多么猛烈，它的指针在黑夜里依然能稳定指向正北方向。",
                    source_pack="world_base",
                    granularity="detail",
                    min_stage=1,
                    max_stage=2,
                    perspective="objective",
                ),
                AtomicCapsuleSpec(
                    capsule_id="ent_watch",
                    title="银色怀表",
                    text="银色怀表精致的表盖上镌刻着旧港商会的古老徽记。只要将发条彻底上满，这枚怀表便能持续准确走时整整三天三夜。",
                    source_pack="world_base",
                    granularity="detail",
                    min_stage=1,
                    max_stage=2,
                    perspective="objective",
                ),
                AtomicCapsuleSpec(
                    capsule_id="ent_voyage",
                    title="暴雨夜航行",
                    text="暴雨夜里老船长暗中将旧港密信藏入夹层并驾船返航。他在甲板上看似镇定自若，实则早已计划交出商会控制权。",
                    source_pack="world_base",
                    granularity="detail",
                    min_stage=1,
                    max_stage=2,
                    perspective="objective",
                ),
            ],
            stage_labels={"1": "Stage 1", "2": "Stage 2"},
            metadata={"language": "zh", "pack_role": "world_base"},
        )

        class _OverlayCompoundMockLLM:
            def __init__(self) -> None:
                self.repair_diagnostics: List[str] = []

            async def chat(self, messages: Sequence[Dict[str, str]], **kwargs: Any) -> str:
                user_msg = messages[-1]["content"]
                if "[PASS_TYPE]: PERSONA_OVERLAY_PASS" in user_msg:
                    return json.dumps(
                        {
                            "overrides": [
                                {
                                    "target_capsule_id": "ent_voyage",
                                    "perspective_topic_key": "voyage_surface_duty",
                                    "subjective_title": "暴雨夜航行中的例行巡检",
                                    "subjective_text": (
                                        "学徒深信老船长在暴雨夜航行时只是带着星辰灯塔旧图、青铜罗盘与银色怀表穿过暗礁；"
                                        "靠港后船长照常清理甲板并认真清点木箱货单，准备明日清晨按照惯例核对码头灯号。"
                                    ),
                                    "min_stage": 1,
                                    "max_stage": 1,
                                    "afterglow_impulse": {"warmth": 0.5},
                                    "reason": "Apprentice only sees routine navigation at stage 1",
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
                                "title": item["title"],
                                "text": (
                                    "学徒看见老船长在暴雨夜航行中对照星辰灯塔旧图确认航线。"
                                    "船长稳稳握着青铜罗盘带领船员穿过暗礁。靠港后他收起银色怀表并吩咐明晨例行核对灯号。"
                                ),
                            }
                        )
                    return json.dumps({"capsules": repaired}, ensure_ascii=False)
                return "{}"

        mock_ov = _OverlayCompoundMockLLM()
        ov_pack, linked_wb, ov_report = mine_persona_overlay(
            wb_pack,
            "apprentice",
            mock_ov,
            language="zh",
            auto_repair=True,
            strict_lint=True,
        )
        self.assertIn("COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY", mock_ov.repair_diagnostics)
        self.assertTrue(ov_report["repair_attempted"])
        self.assertEqual(ov_report["repair_fixed_count"], 1)
        self.assertTrue(ov_report["merged_linter_report"]["passed"])
        merged_adv_codes = [
            a["code"] for a in ov_report["merged_linter_report"].get("advisories", ())
        ]
        self.assertNotIn("COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY", merged_adv_codes)
        self.assertEqual(len(ov_pack.capsules), 1)
        self.assertNotIn("；", ov_pack.capsules[0].text)

        merged_linked = merge_capsule_packs([linked_wb, ov_pack])
        rep_strict = lint_capsule_pack(merged_linked, strict=True)
        self.assertTrue(rep_strict.passed, msg=f"Merged pack failed strict lint: {rep_strict.to_dict()}")


if __name__ == "__main__":
    unittest.main()
