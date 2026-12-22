"""
Comprehensive Unit & Integration Tests for Unified Book-Soul Ledger Dual-Slot Protocol
& Zero-Remine Slot 3 Expansion from #032 Quotes Corpus (Task #034).

Covers:
  1. `BookSoulLedger` & `BookSoulLedgerEntry`: construction from `#032`
     `quotes_expanded_v2.jsonl`, deterministic `extract_trigger_context`,
     `split_book_into_stages` line-to-stage mapping, `save_book_soul_ledger` /
     `load_book_soul_ledger` round-trip, and `from_attitude_pack` round-trip.
  2. Dual-slot projections & exports:
     - `project_slot2_quotes(profile="all")` vs `profile="high_density"` (excluding
       `decisive_action` while preserving `neutral_daily` & strict zero-synthetic).
     - `project_slot3_attitude_pack` (retaining `decisive_action` + `neutral_daily`,
       proper nouns intact, `negative` isolated from `positive_and_neutral_pairs()`).
     - `AttitudeSceneReplyPack.export_blind_base_replies_dict()` and
       `export_invoker_value_tree_inputs(..., include_blind_base_replies=True)`.
     - `export_dual_slot_artifacts()`.
  3. `ledger_deriver`:
     - `derive_default_persona_reply` across all 345 `#032` quotes (`novel_ratio == 0.0`).
     - `reuse_validated_r1_entries` (86 validated `r1_preserved`/`r1_unspliced`/
       `r1_reclassified` reused; 8 `r1_expanded` NEVER reused; tampered/eval-leaky `r1`
       scenes/base_replies strictly rejected).
     - Mocked `derive_scenes_for_ledger` (automatic deterministic `persona_reply`
       fallback on >0.35 drift, targeted shrinking-batch retry on spoiler / Markdown /
       fourth-wall / 4-level eval leakage, incremental JSON cache resume).
     - `populate_ledger_blind_base_replies` (`<think>` stripping, `overwrite=False`,
       4-bit rejection) & `run_ledger_slot3_derivation` (`--strict` Linter + 4-field
       eval leakage audit).
  4. `forge_cartridge(..., slots="attitude", book_ledger=...)` end-to-end (`--extract_only`
     and `--skip_gate` bundle assembly + `load_cartridge_bundle` reload).
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from typing import Any, Dict, List

from pipeline.forge import (
    build_arg_parser as build_forge_arg_parser,
    forge_cartridge,
)
from pipeline.miners.attitude.ledger_deriver import (
    DERIVE_SCENE_BATCH_SYS_EN,
    DERIVE_SCENE_BATCH_SYS_ZH,
    DERIVE_SCENE_BATCH_USER_EN,
    DERIVE_SCENE_BATCH_USER_ZH,
    build_arg_parser as build_deriver_arg_parser,
    derive_default_persona_reply,
    derive_scenes_for_ledger,
    main as ledger_deriver_main,
    populate_ledger_blind_base_replies,
    reuse_validated_r1_entries,
    run_ledger_slot3_derivation,
)
from pipeline.miners.attitude.linter import compute_verbatim_fidelity
from pipeline.miners.attitude.schema import (
    AttitudeSceneReplyPack,
    SceneReplyPair,
    load_attitude_pack,
    save_attitude_pack,
)
from pipeline.miners.book_soul_ledger import (
    BOOK_SOUL_LEDGER_FORMAT_ID,
    HIGH_DENSITY_SLOT2_FORMS,
    LEGAL_SLOT2_PROJECTION_PROFILES,
    BookSoulLedger,
    BookSoulLedgerEntry,
    export_dual_slot_artifacts,
    extract_trigger_context,
    load_book_soul_ledger,
    save_book_soul_ledger,
)
from pipeline.miners.slot2_little_prince_v2 import build_little_prince_slot2_v2_quotes
from pipeline.miners.slot2_quotes import (
    BookTextIndex,
    Slot2AuthenticQuote,
    audit_dedup_and_span_overlap,
    audit_eval_leakage,
    export_slot2_quotes_corpus,
    load_eval_suites,
    load_slot2_quotes_jsonl,
    summarize_slot2_quotes,
)
from pipeline.runtime.bundle_io import load_cartridge_bundle
from Tests.test_slot2_authentic_quotes_v2 import EMBEDDED_INVOKER_EVAL_SUITES

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BOOK_PATH = os.path.join(REPO_ROOT, "pipeline", "input", "小王子", "小王子.txt")
MODERN_TRANSFER_PATH = os.path.join(REPO_ROOT, "pipeline", "input", "modern_transfer_30.txt")
TEST_SENTENCES_PATH = os.path.join(REPO_ROOT, "pipeline", "input", "test_sentences.txt")


# [BUG FIX - Decouple unit tests from gitignored pipeline/output/ disk caches]
# 1. Problem fixed: Previously this test module read hardcoded JSONL/pack fixtures from
#    gitignored `pipeline/output/LittlePrince_slot2_branch_a_v2/` and
#    `pipeline/output/LittlePrince_attitude_r1/`, causing test failures on clean clones.
# 2. Method / logic used: Build the canonical 345 Little Prince v2 quotes via
#    `build_little_prince_slot2_v2_quotes` + `export_slot2_quotes_corpus` and synthesize a
#    deterministic 94-entry `AttitudeSceneReplyPack` fixture (86 reusable + 8 `r1_expanded`)
#    saved via `save_attitude_pack` inside each test class's `tempfile.TemporaryDirectory`.
# 3. Caveats: Keep synthetic `scene` and `base_reply` strings free of Markdown syntax,
#    fourth-wall framing, >=7-CJK quote spoilers, and eval-suite leakage so strict linter
#    and 4-level eval audits remain deterministic.
def _build_ephemeral_test_fixtures(tmpdir: str) -> Dict[str, Any]:
    """Generate canonical 345 quotes JSONL and synthetic 94-entry r1 Attitude pack in `tmpdir`."""
    quotes = build_little_prince_slot2_v2_quotes(book_path=BOOK_PATH)
    dedup_audit = audit_dedup_and_span_overlap(quotes)
    eval_suites = load_eval_suites(
        modern_transfer_path=MODERN_TRANSFER_PATH,
        test_sentences_path=TEST_SENTENCES_PATH,
    )
    eval_suites.update(EMBEDDED_INVOKER_EVAL_SUITES)
    eval_audit = audit_eval_leakage(quotes, eval_suites)
    summary = summarize_slot2_quotes(
        quotes,
        dedup_audit=dedup_audit,
        eval_audit=eval_audit,
    )
    quotes_dir = os.path.join(tmpdir, "quotes_v2")
    export_paths = export_slot2_quotes_corpus(
        quotes,
        quotes_dir,
        summary=summary,
        dedup_audit=dedup_audit,
        eval_audit=eval_audit,
        version="v2",
    )

    # Synthesize deterministic 94-entry r1 pack aligned with all baseline_pair_id quotes
    # (82 r1_preserved + 3 r1_unspliced + 1 r1_reclassified = 86 reusable, 8 r1_expanded).
    baseline_quotes = [q for q in quotes if q.baseline_pair_id]
    # Keep reusable entries first so index 0 and 1 are guaranteed eligible for tamper tests
    baseline_quotes.sort(key=lambda q: (q.origin == "r1_expanded", q.pair_id))
    r1_pairs: List[SceneReplyPair] = []
    for idx, q in enumerate(baseline_quotes, start=1):
        assert q.baseline_pair_id is not None
        persona_reply = derive_default_persona_reply(
            q.raw_quote,
            evidence_form=q.evidence_form,
            voice_source=q.voice_source,
        )
        scene = (
            f"傍晚在院子里聊起眼前第{idx}桩日常取舍时，旁人各有各的盘算，"
            "如果此刻轮到你当面表态，你会怎么回应眼下这番话？"
        )
        base_reply = (
            f"碰到第{idx}种日常具体处境时，普通人通常会先照着眼前常情稳妥权衡，"
            "按部就班把事情妥善处理掉。"
        )
        r1_pairs.append(
            SceneReplyPair(
                pair_id=q.baseline_pair_id,
                scene=scene,
                persona_reply=persona_reply,
                source_type="route1_book_reverse",
                polarity=q.polarity,
                evidence_form=q.evidence_form,
                raw_quote=q.raw_quote,
                quote_verified=True,
                voice_source=q.voice_source,
                base_reply=base_reply,
                stage_index=1,
                stage_range=(1, 1),
                language="zh",
                spectrum_domain=(
                    "neutral_daily" if q.polarity == "neutral_anchor" else "life_worth"
                ),
                value_axis=q.value_axis,
            )
        )

    r1_pack = AttitudeSceneReplyPack(
        pack_id="synthetic_lp_r1_pack",
        book_title="小王子",
        language="zh",
        pairs=r1_pairs,
    )
    r1_pack_dir = os.path.join(tmpdir, "r1_pack")
    save_attitude_pack(r1_pack, r1_pack_dir)

    return {
        "quotes": quotes,
        "quotes_v2_path": export_paths["quotes_jsonl"],
        "r1_pack_dir": r1_pack_dir,
        "eval_suites": eval_suites,
    }


class _DummyBlindTokenizer:
    chat_template = "mock_chatml"

    def __init__(self, support_enable_thinking: bool = True) -> None:
        self.support_enable_thinking = support_enable_thinking
        self.calls: List[Dict[str, Any]] = []

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str:
        if "enable_thinking" in kwargs and not self.support_enable_thinking:
            raise TypeError("unexpected keyword argument 'enable_thinking'")
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "kwargs": dict(kwargs),
            }
        )
        return "\n".join(f"<|{m['role']}|>{m['content']}" for m in messages) + "\n<|assistant|>"


class _DummyBlindBackend:
    def __init__(self, outputs: List[str]) -> None:
        self.outputs = list(outputs)
        self.prompts: List[str] = []

    def generate(
        self,
        model: Any,
        tokenizer: Any,
        prompt: str,
        cartridge: Any = None,
        max_tokens: int = 128,
        temperature: float = 0.0,
        add_special_tokens: bool = True,
        **kwargs: Any,
    ) -> str:
        self.prompts.append(prompt)
        idx = len(self.prompts) - 1
        return self.outputs[idx] if idx < len(self.outputs) else "我平时就按眼前的实际情况慢慢处理。"


class TestBookSoulLedgerConstructionAndRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        fixtures = _build_ephemeral_test_fixtures(cls._tmpdir.name)
        cls.quotes_v2_path = fixtures["quotes_v2_path"]
        cls.r1_pack_dir = fixtures["r1_pack_dir"]
        with open(BOOK_PATH, "r", encoding="utf-8") as f:
            cls.book_text = f.read()
        cls.book_index = BookTextIndex(cls.book_text, source_book="小王子.txt")
        cls.quotes = load_slot2_quotes_jsonl(cls.quotes_v2_path)
        cls.ledger = BookSoulLedger.from_slot2_quotes_jsonl(
            cls.quotes_v2_path,
            book_text=cls.book_text,
            book_index=cls.book_index,
            ledger_id="little_prince_v2_ledger",
            book_title="小王子",
            language="zh",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_from_slot2_quotes_345_stage_mapping_and_trigger_context(self) -> None:
        self.assertEqual(self.ledger.format_id, BOOK_SOUL_LEDGER_FORMAT_ID)
        self.assertEqual(len(self.ledger.entries), 345)
        self.assertEqual(
            self.ledger.polarity_counts(),
            {"positive": 213, "negative": 85, "neutral_anchor": 47},
        )
        self.assertEqual(self.ledger.evidence_form_counts()["decisive_action"], 19)
        self.assertEqual(self.ledger.slot3_ready_count(), 0)
        self.assertEqual(self.ledger.base_reply_count(), 0)

        # Every entry should receive deterministic stage_index (1..4)
        self.assertTrue(all(e.stage_index in (1, 2, 3, 4) for e in self.ledger.entries))
        by_id = {e.entry_id: e for e in self.ledger.entries}
        # Epigraph at line 1..5 -> stage 1; last quote at ch 27 -> stage 4
        self.assertEqual(by_id["lp_v2_pos_001"].stage_index, 1)
        self.assertEqual(by_id["lp_v2_pos_001"].stage_range, (1, 1))
        self.assertEqual(by_id["lp_v2_pos_213"].stage_index, 4)
        self.assertEqual(by_id["lp_v2_pos_213"].chapter_or_span, "第二十七章")

        # Duplicate epigraph in Ch 26 must still get stage 4 (not confused with 扉页 stage 1)
        ch26_entries = [e for e in self.ledger.entries if e.chapter == "第二十六章"]
        self.assertTrue(ch26_entries)
        self.assertTrue(all(e.stage_index == 4 for e in ch26_entries))

        # Trigger context captures preceding same-chapter context & same-line prefix
        e_neg1 = by_id["lp_v2_neg_001"]  # Line 22 mid-line quote: 他们回答我说：“一顶帽子有什么可怕的？”
        self.assertIn("我问他们我的画是不是叫他们害怕", e_neg1.trigger_context)
        self.assertNotIn("一顶帽子有什么可怕的", e_neg1.trigger_context)

        # Standalone extract_trigger_context respects chapter boundaries & skips chapter headings
        ctx_ch1 = extract_trigger_context(self.book_index, (18, 18), lookback_lines=4, max_chars=280)
        self.assertNotIn("第一章", ctx_ch1)
        self.assertNotIn("献词", ctx_ch1)
        ctx_ch2 = extract_trigger_context(self.book_index, (32, 32), lookback_lines=4, max_chars=280)
        self.assertNotIn("第二章", ctx_ch2)
        self.assertNotIn("桥牌", ctx_ch2)  # Ch 1 line must not leak across chapter boundary!

    def test_save_load_ledger_and_from_attitude_pack_round_trip(self) -> None:
        r1_pack = load_attitude_pack(self.r1_pack_dir)
        r1_ledger = BookSoulLedger.from_attitude_pack(
            r1_pack,
            book_index=self.book_index,
            ledger_id="lp_r1_ledger",
        )
        self.assertEqual(len(r1_ledger.entries), 94)
        self.assertEqual(r1_ledger.slot3_ready_count(), 94)
        self.assertEqual(r1_ledger.base_reply_count(), 94)

        reprojected = r1_ledger.project_slot3_attitude_pack(require_scene=True)
        self.assertEqual(len(reprojected.pairs), 94)
        self.assertEqual(reprojected.polarity_counts(), r1_pack.polarity_counts())
        self.assertEqual(reprojected.pairs[0].to_dict(), r1_pack.pairs[0].to_dict())

        # Route 2 pair with empty raw_quote must round-trip losslessly via from_attitude_pack
        r2_pair = SceneReplyPair(
            pair_id="r2_001",
            scene="面对新来的同事，你平时怎么很快和人熟络起来？",
            persona_reply="先从对方手里正在忙的具体事情聊起，慢慢也就熟悉了。",
            source_type="route2_worldview_human",
            polarity="positive",
            evidence_form="other",
        )
        r2_pack = AttitudeSceneReplyPack(pack_id="r2_pack", book_title="测试", pairs=[r2_pair])
        r2_ledger = BookSoulLedger.from_attitude_pack(r2_pack)
        self.assertEqual(r2_ledger.entries[0].raw_quote, "")
        self.assertEqual(r2_ledger.project_slot2_quotes(require_verified=True), [])
        self.assertEqual(r2_ledger.project_slot3_attitude_pack().pairs[0].to_dict(), r2_pair.to_dict())

        # Disk save/load round-trip via dir, manifest, and jsonl
        with tempfile.TemporaryDirectory() as tmpdir:
            l_dir = os.path.join(tmpdir, "ledger_out")
            jsonl_p, man_p = save_book_soul_ledger(self.ledger, l_dir)
            self.assertTrue(os.path.isfile(jsonl_p))
            self.assertTrue(os.path.isfile(man_p))
            for target in (l_dir, man_p, jsonl_p):
                loaded = load_book_soul_ledger(target)
                self.assertEqual(loaded.ledger_id, self.ledger.ledger_id)
                self.assertEqual(len(loaded.entries), 345)
                self.assertEqual(loaded.entries[5].to_dict(), self.ledger.entries[5].to_dict())


class TestDualSlotProjectionsAndExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        fixtures = _build_ephemeral_test_fixtures(cls._tmpdir.name)
        cls.quotes_v2_path = fixtures["quotes_v2_path"]
        with open(BOOK_PATH, "r", encoding="utf-8") as f:
            cls.book_text = f.read()
        cls.ledger = BookSoulLedger.from_slot2_quotes_jsonl(
            cls.quotes_v2_path,
            book_text=cls.book_text,
            ledger_id="lp_dual_test",
            book_title="小王子",
            language="zh",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_slot2_profiles_zero_synthetic_and_slot3_separation(self) -> None:
        self.assertEqual(LEGAL_SLOT2_PROJECTION_PROFILES, ("all", "high_density"))
        self.assertNotIn("decisive_action", HIGH_DENSITY_SLOT2_FORMS)
        self.assertIn("neutral_daily", HIGH_DENSITY_SLOT2_FORMS)

        q_all = self.ledger.project_slot2_quotes(profile="all")
        self.assertEqual(len(q_all), 345)
        self.assertEqual(sum(1 for q in q_all if q.evidence_form == "decisive_action"), 19)

        q_hd = self.ledger.project_slot2_quotes(profile="high_density")
        self.assertEqual(len(q_hd), 345 - 19)
        self.assertEqual(sum(1 for q in q_hd if q.evidence_form == "decisive_action"), 0)
        self.assertEqual(sum(1 for q in q_hd if q.evidence_form == "neutral_daily"), 47)

        for q in q_all:
            self.assertIsInstance(q, Slot2AuthenticQuote)
            d = q.to_dict()
            self.assertNotIn("scene", d)
            self.assertNotIn("base_reply", d)
            self.assertNotIn("persona_reply", d)

        # Populate a subset covering decisive_action, positive, negative, neutral_anchor
        sample_entries = [
            next(e for e in self.ledger.entries if e.evidence_form == "decisive_action" and e.polarity == "positive"),
            next(e for e in self.ledger.entries if e.polarity == "negative"),
            next(e for e in self.ledger.entries if e.polarity == "neutral_anchor"),
        ]
        sub_ledger = BookSoulLedger(
            ledger_id="sub_dual",
            book_title="小王子",
            source_book="小王子.txt",
            language="zh",
            entries=[BookSoulLedgerEntry.from_dict(e.to_dict()) for e in sample_entries],
        )
        for idx, e in enumerate(sub_ledger.entries):
            e.persona_reply = derive_default_persona_reply(
                e.raw_quote, evidence_form=e.evidence_form, voice_source=e.voice_source
            )
            e.scene = f"面对眼前的具体处境与日常选择，大家意见不一，你第{idx + 1}步打算怎么看这件事？"
            e.base_reply = f"这是针对第{idx + 1}个日常处境的普通人白话回答。"
            e.spectrum_domain = "neutral_daily" if e.polarity == "neutral_anchor" else "life_worth"

        pack = sub_ledger.project_slot3_attitude_pack(require_scene=True)
        self.assertEqual(pack.d_off_bank_ref, "builtin:d_off_objective_bank_v1")
        self.assertFalse(pack.compiled)
        self.assertEqual(pack.evidence_form_counts()["decisive_action"], 1)
        self.assertEqual(pack.evidence_form_counts()["neutral_daily"], 1)
        self.assertTrue(all(p.polarity != "negative" for p in pack.positive_and_neutral_pairs()))
        self.assertTrue(all(p.polarity == "negative" for p in pack.negative_foil_pairs()))

        # Proper nouns preserved
        self.assertTrue(
            any("B612" in p.persona_reply or "玫瑰" in p.persona_reply or "猴面包树" in p.persona_reply or "钢笔" in p.persona_reply for p in pack.pairs)
        )

        # Verify schema blind_base_replies export behavior (default False vs True)
        blind_map = pack.export_blind_base_replies_dict()
        self.assertEqual(len(blind_map), 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            inv_no_blind = os.path.join(tmpdir, "inv_default")
            res_default = pack.export_invoker_value_tree_inputs(inv_no_blind)
            self.assertEqual(
                set(res_default.keys()),
                {"positive_and_neutral", "negative_foils", "d_off_objective"},
            )
            self.assertFalse(os.path.exists(os.path.join(inv_no_blind, "blind_base_replies.json")))

            inv_with_blind = os.path.join(tmpdir, "inv_blind")
            res_blind = pack.export_invoker_value_tree_inputs(
                inv_with_blind, include_blind_base_replies=True
            )
            self.assertIn("blind_base_replies", res_blind)
            with open(res_blind["blind_base_replies"], "r", encoding="utf-8") as f:
                loaded_blind = json.load(f)
            self.assertEqual(loaded_blind, blind_map)

            dual_dir = os.path.join(tmpdir, "dual_export")
            dual_res = export_dual_slot_artifacts(
                sub_ledger,
                dual_dir,
                slot2_profile="high_density",
                slot3_include_blind_base=True,
            )
            self.assertEqual(dual_res["slot2_count"], 2)  # decisive_action excluded from high_density
            self.assertEqual(dual_res["slot3_count"], 3)  # decisive_action retained in Slot 3!
            self.assertTrue(os.path.isfile(dual_res["ledger_jsonl"]))
            self.assertTrue(os.path.isfile(dual_res["slot2"]["quotes_jsonl"]))
            self.assertTrue(os.path.isfile(dual_res["slot3"]["scene_reply_pairs"]))
            self.assertIn("blind_base_replies", dual_res["slot3_invoker_inputs"])
            # Double check exported Slot 2 JSONL has ZERO synthetic fields
            with open(dual_res["slot2"]["quotes_jsonl"], "r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    self.assertNotIn("scene", rec)
                    self.assertNotIn("base_reply", rec)
                    self.assertNotIn("persona_reply", rec)


class TestLedgerDeriverPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        fixtures = _build_ephemeral_test_fixtures(cls._tmpdir.name)
        cls.quotes_v2_path = fixtures["quotes_v2_path"]
        cls.r1_pack_dir = fixtures["r1_pack_dir"]
        cls.eval_suites = fixtures["eval_suites"]
        with open(BOOK_PATH, "r", encoding="utf-8") as f:
            cls.book_text = f.read()
        cls.book_index = BookTextIndex(cls.book_text, source_book="小王子.txt")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_derive_default_persona_reply_all_345_zero_novel_ratio(self) -> None:
        quotes = load_slot2_quotes_jsonl(self.quotes_v2_path)
        for q in quotes:
            rep = derive_default_persona_reply(
                q.raw_quote, evidence_form=q.evidence_form, voice_source=q.voice_source
            )
            self.assertTrue(rep)
            fid = compute_verbatim_fidelity(q.raw_quote, rep)
            self.assertEqual(fid["novel_ratio"], 0.0, msg=f"Failed zero-novel for {q.pair_id}: {rep!r}")
            self.assertLessEqual(fid["length_ratio"], 1.0)

        # Explicit prefix-stripping cases
        self.assertEqual(
            derive_default_persona_reply(
                "国王说：“我命令你打呵欠。”", evidence_form="dialogue", voice_source="国王"
            ),
            "我命令你打呵欠。",
        )
        self.assertEqual(
            derive_default_persona_reply(
                "小王子自言自语地说：“这个人想问题有点象那个酒鬼一样。”",
                evidence_form="inner_thought",
                voice_source="小王子",
            ),
            "这个人想问题有点象那个酒鬼一样。",
        )
        self.assertEqual(
            derive_default_persona_reply(
                "狐狸说道：“只有用心才能看得清。”", evidence_form="dialogue", voice_source="狐狸"
            ),
            "只有用心才能看得清。",
        )

    def test_reuse_validated_r1_entries_strict_and_rejects_expanded_or_tampered(self) -> None:
        ledger = BookSoulLedger.from_slot2_quotes_jsonl(
            self.quotes_v2_path,
            book_text=self.book_text,
            book_index=self.book_index,
            ledger_id="lp_reuse_test",
            book_title="小王子",
        )
        r1_pack = load_attitude_pack(self.r1_pack_dir)
        rep = reuse_validated_r1_entries(
            ledger,
            r1_pack,
            book_text=self.book_text,
            eval_suites=self.eval_suites,
        )
        self.assertEqual(rep["eligible"], 86)
        self.assertEqual(rep["reused"], 86)
        self.assertEqual(rep["rejected_lint"], 0)
        self.assertEqual(rep["rejected_eval_leakage"], 0)
        self.assertEqual(rep["skipped_expanded"], 8)

        # Verify ALL 8 r1_expanded entries (including r1_neg_003 / lp_v2_neg_011) were NOT reused
        for e in ledger.entries:
            if e.origin == "r1_expanded":
                self.assertFalse(e.has_slot3_enrichment, msg=f"{e.entry_id} must not be reused!")

        # Tamper one preserved r1 entry with eval leakage in scene & one with Markdown in base_reply
        tampered_pack = load_attitude_pack(self.r1_pack_dir)
        tampered_pairs = [SceneReplyPair.from_dict(p.to_dict()) for p in tampered_pack.pairs]
        tampered_pairs[0].scene = self.eval_suites["invoker_lp_4form_24"][0]  # Eval leakage!
        tampered_pairs[1].base_reply = "- 这是带 Markdown 列表符号的基座回答"  # Markdown shell!
        bad_pack = AttitudeSceneReplyPack(
            pack_id="bad_r1", book_title="小王子", language="zh", pairs=tampered_pairs
        )
        ledger2 = BookSoulLedger.from_slot2_quotes_jsonl(
            self.quotes_v2_path,
            book_text=self.book_text,
            book_index=self.book_index,
            ledger_id="lp_reuse_tamper_test",
            book_title="小王子",
        )
        rep2 = reuse_validated_r1_entries(
            ledger2,
            bad_pack,
            book_text=self.book_text,
            eval_suites=self.eval_suites,
        )
        self.assertEqual(rep2["reused"], 84)
        self.assertEqual(rep2["rejected_eval_leakage"], 1)
        self.assertEqual(rep2["rejected_lint"], 1)

    def test_derive_scenes_for_ledger_retry_fallback_and_cache_resume(self) -> None:
        all_quotes = load_slot2_quotes_jsonl(self.quotes_v2_path)
        # Pick 4 entries: positive dialogue, negative dialogue, decisive_action, neutral_anchor
        picked = [
            next(q for q in all_quotes if q.pair_id == "lp_v2_neg_011"),  # r1_expanded
            next(q for q in all_quotes if q.pair_id == "lp_v2_pos_012"),
            next(q for q in all_quotes if q.pair_id == "lp_v2_pos_015"),  # decisive_action
            next(q for q in all_quotes if q.pair_id == "lp_v2_neu_001"),  # neutral_anchor
        ]
        ledger = BookSoulLedger.from_slot2_quotes(
            picked,
            book_text=self.book_text,
            book_index=self.book_index,
            ledger_id="mini_derive",
            book_title="小王子",
            language="zh",
        )

        clean_scenes = {
            "lp_v2_neg_011": (
                "你整天拿砖瓦颜色和窗台鸽子这些细节来糊弄我干嘛？我只问你一句话，这处房产放到市面上到底值多少本钱？",
                "wealth_utility",
            ),
            "lp_v2_pos_012": (
                "我好不容易又给你重新画了一幅图，里面这条圆滚滚的大蛇肚皮全合上了，这下总该合你的心意了吧？",
                "epistemology",
            ),
            "lp_v2_pos_015": (
                "咱们刚聊完几句家常，你怎么突然不接话了，低着头从衣兜里摸出那张皱巴巴的纸片看得出神？",
                "life_worth",
            ),
            "lp_v2_neu_001": (
                "你小时候常翻看的那本旧自然画册里，最先映入眼帘、让你印象深刻的是哪一页画面？",
                "neutral_daily",
            ),
        }

        class _RetryTestingLLM:
            def __init__(self) -> None:
                self.calls = 0
                self.seen_feedbacks: List[str] = []

            async def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
                self.calls += 1
                user_msg = messages[-1]["content"]
                if "VALIDATION FEEDBACK" in user_msg or "未通过校验" in user_msg:
                    self.seen_feedbacks.append(user_msg)

                items = []
                # Attempt 1 (batch of 4): inject 1 Markdown, 1 Spoiler, 1 Eval Leak, and 1 good scene with drifted reply!
                if self.calls == 1:
                    return json.dumps(
                        {
                            "items": [
                                {
                                    "entry_id": "lp_v2_neg_011",
                                    "scene": "- 这是一条违规的 Markdown 列表触发句，询问房产价格值多少法郎。",
                                    "persona_reply": "必须对他们说：“我看见了一幢价值十万法郎的房子。”那么他们就惊叫道：“多么漂亮的房子啊！”",
                                    "spectrum_domain": "wealth_utility",
                                },
                                {
                                    "entry_id": "lp_v2_pos_012",
                                    "scene": "听说巨蟒这东西太危险大象又太占地方，那你到底想要什么动物？",  # >= 7 CJK spoiler!
                                    "persona_reply": "不，不！我不要蟒蛇，它肚子里还有一头象。巨蟒这东西太危险，大象又太占地方。我住的地方非常小，我需要一只羊。给我画一只羊吧。",
                                    "spectrum_domain": "epistemology",
                                },
                                {
                                    "entry_id": "lp_v2_pos_015",
                                    "scene": "朋友们闲聊起来都说相亲先问清楚年薪、存款和房产这些硬条件既务实又高效，你怎能低头不语？",  # 10-gram eval leak!
                                    "persona_reply": "说到这里，他就长时间地陷入沉思之中。然后，从口袋里掏出了我画的小羊，看着他的宝贝入了神。",
                                    "spectrum_domain": "life_worth",
                                },
                                {
                                    "entry_id": "lp_v2_neu_001",
                                    "scene": clean_scenes["lp_v2_neu_001"][0],
                                    # Drifted paraphrase (>0.35 novel_ratio) -> MUST auto-fallback deterministically!
                                    "persona_reply": "我童年时曾经翻阅过一本描写野生动物生态习性的图文百科书籍，对其中猛兽捕猎的插画印象尤为深刻。",
                                    "spectrum_domain": "neutral_daily",
                                },
                            ]
                        },
                        ensure_ascii=False,
                    )

                # Retry rounds: return clean scenes for whichever IDs are requested in user_msg
                for eid, (sc, dom) in clean_scenes.items():
                    if eid in user_msg:
                        raw_q = next(e.raw_quote for e in ledger.entries if e.entry_id == eid)
                        items.append(
                            {
                                "entry_id": eid,
                                "scene": sc,
                                "persona_reply": raw_q,
                                "spectrum_domain": dom,
                            }
                        )
                return json.dumps({"items": items}, ensure_ascii=False)

        llm = _RetryTestingLLM()
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = os.path.join(tmpdir, "cache.json")
            rep = derive_scenes_for_ledger(
                ledger,
                llm,
                book_text=self.book_text,
                batch_size=4,
                concurrency=2,
                max_retries=2,
                eval_suites=self.eval_suites,
                cache_path=cache_file,
            )
            self.assertEqual(rep["derived_ok"], 4)
            self.assertEqual(rep["failed_count"], 0)
            self.assertEqual(rep["persona_reply_fallbacks"], 1)  # lp_v2_neu_001 auto fallback!
            self.assertGreaterEqual(rep["linter_issues_caught"], 2)  # Markdown + Spoiler
            self.assertEqual(rep["eval_leakages_caught"], 1)
            self.assertTrue(llm.seen_feedbacks)
            self.assertTrue(os.path.isfile(cache_file))

            # Verify fallback kept exact verbatim raw_quote for lp_v2_neu_001
            neu_entry = next(e for e in ledger.entries if e.entry_id == "lp_v2_neu_001")
            self.assertEqual(neu_entry.persona_reply, neu_entry.raw_quote)

            # Verify incremental cache resume on a fresh ledger with ZERO LLM calls!
            ledger_resumed = BookSoulLedger.from_slot2_quotes(
                picked,
                book_text=self.book_text,
                book_index=self.book_index,
                ledger_id="mini_resume",
                book_title="小王子",
                language="zh",
            )

            class _FailIfCalledLLM:
                async def chat(self, *args: Any, **kwargs: Any) -> str:
                    raise AssertionError("LLM must not be called when cache hits all entries!")

            rep_resumed = derive_scenes_for_ledger(
                ledger_resumed,
                _FailIfCalledLLM(),
                book_text=self.book_text,
                eval_suites=self.eval_suites,
                cache_path=cache_file,
            )
            self.assertEqual(rep_resumed["cache_hits"], 4)
            self.assertEqual(rep_resumed["derived_via_llm"], 0)

    def test_blind_base_4bit_rejection_and_end_to_end_deriver_cli(self) -> None:
        all_quotes = load_slot2_quotes_jsonl(self.quotes_v2_path)
        # Include 1 r1_preserved + 1 r1_expanded so we test both reuse & fresh derivation
        picked = [
            next(q for q in all_quotes if q.origin == "r1_preserved"),
            next(q for q in all_quotes if q.pair_id == "lp_v2_neg_011"),
        ]
        ledger = BookSoulLedger.from_slot2_quotes(
            picked,
            book_text=self.book_text,
            book_index=self.book_index,
            ledger_id="cli_test_ledger",
            book_title="小王子",
            language="zh",
        )

        # 4-bit precision MUST be rejected!
        with self.assertRaises(ValueError):
            populate_ledger_blind_base_replies(
                ledger,
                precision="4bit",
                backend_obj=_DummyBlindBackend([]),
                model=object(),
                tokenizer=_DummyBlindTokenizer(),
            )

        class _CliDeriverLLM:
            def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
                return json.dumps(
                    {
                        "items": [
                            {
                                "entry_id": "lp_v2_neg_011",
                                "scene": "刚才你说看房不用看窗花砖瓦，只要听清估算金额就行，大家平时真只靠标价衡量屋子好坏吗？",
                                "persona_reply": "必须对他们说：“我看见了一幢价值十万法郎的房子。”那么他们就惊叫道：“多么漂亮的房子啊！”",
                                "spectrum_domain": "wealth_utility",
                            }
                        ]
                    },
                    ensure_ascii=False,
                )

        # Prompt templates check
        self.assertIn("casual_gripe", DERIVE_SCENE_BATCH_USER_ZH)
        self.assertIn("gentle_compromise_nudge", DERIVE_SCENE_BATCH_USER_ZH)
        self.assertIn("casual_gripe", DERIVE_SCENE_BATCH_USER_EN)
        self.assertTrue(bool(DERIVE_SCENE_BATCH_SYS_ZH) and bool(DERIVE_SCENE_BATCH_SYS_EN))

        with tempfile.TemporaryDirectory() as tmpdir:
            quotes_sub = os.path.join(tmpdir, "quotes_sub.jsonl")
            with open(quotes_sub, "w", encoding="utf-8") as f:
                for q in picked:
                    f.write(json.dumps(q.to_dict(), ensure_ascii=False) + "\n")

            ledger_out = os.path.join(tmpdir, "ledger_out")
            tok = _DummyBlindTokenizer(support_enable_thinking=True)
            backend = _DummyBlindBackend(
                outputs=["<think>内部推理</think>普通人买房时也常常习惯先看地段和总价，但住得舒不舒服还是看日常细节。"]
            )

            args = build_deriver_arg_parser().parse_args(
                [
                    "--quotes_jsonl",
                    quotes_sub,
                    "--book",
                    BOOK_PATH,
                    "--reuse_r1_pack",
                    self.r1_pack_dir,
                    "--ledger_output_dir",
                    ledger_out,
                    "--generate_blind_base",
                    "--precision",
                    "8bit",
                ]
            )
            self.assertEqual(args.precision, "8bit")

            res = ledger_deriver_main(
                [
                    "--quotes_jsonl",
                    quotes_sub,
                    "--book",
                    BOOK_PATH,
                    "--reuse_r1_pack",
                    self.r1_pack_dir,
                    "--ledger_output_dir",
                    ledger_out,
                    "--generate_blind_base",
                    "--precision",
                    "8bit",
                    "--modern_transfer",
                    MODERN_TRANSFER_PATH,
                    "--test_sentences",
                    TEST_SENTENCES_PATH,
                ],
                llm_client=_CliDeriverLLM(),
                backend=backend,
                model=object(),
                tokenizer=tok,
            )
            self.assertEqual(res["reuse_report"]["reused"], 1)
            self.assertEqual(res["scene_derivation_report"]["derived_ok"], 1)
            # Reused entry kept its r1 base_reply (skipped), only 1 new blind base_reply generated!
            self.assertEqual(res["blind_base_reply_report"]["skipped_existing"], 1)
            self.assertEqual(res["blind_base_reply_report"]["generated"], 1)
            self.assertEqual(res["blind_base_reply_report"]["think_stripped_count"], 1)
            self.assertEqual(res["base_reply_count"], 2)
            self.assertTrue(res["four_field_eval_audit"]["passed"])
            self.assertTrue(os.path.isfile(res["dual_export"]["slot2"]["quotes_jsonl"]))
            self.assertIn("blind_base_replies", res["dual_export"]["slot3_invoker_inputs"])
            self.assertTrue(all(c["kwargs"].get("enable_thinking") is False for c in tok.calls))

            # Verify --strict catches eval leakage in base_reply too!
            leaky_ledger = load_book_soul_ledger(ledger_out)
            leaky_ledger.entries[1].base_reply = "命令就是命令，上位者发号施令总要维护纪律和威严，哪怕要求听起来不太讲理。"
            with self.assertRaises(ValueError):
                run_ledger_slot3_derivation(
                    book=BOOK_PATH,
                    ledger=leaky_ledger,
                    extra_eval_suites=EMBEDDED_INVOKER_EVAL_SUITES,
                    strict=True,
                )


class TestForgeBookLedgerIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        fixtures = _build_ephemeral_test_fixtures(cls._tmpdir.name)
        cls.quotes_v2_path = fixtures["quotes_v2_path"]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_forge_with_book_ledger_extract_only_and_skip_gate(self) -> None:
        with open(BOOK_PATH, "r", encoding="utf-8") as f:
            book_text = f.read()

        # Build a clean 3-entry BookSoulLedger covering positive, negative, neutral_anchor
        all_quotes = load_slot2_quotes_jsonl(self.quotes_v2_path)
        picked = [
            next(q for q in all_quotes if q.polarity == "positive" and q.evidence_form == "dialogue"),
            next(q for q in all_quotes if q.polarity == "negative" and q.evidence_form == "dialogue"),
            next(q for q in all_quotes if q.polarity == "neutral_anchor"),
        ]
        ledger = BookSoulLedger.from_slot2_quotes(
            picked,
            book_text=book_text,
            ledger_id="forge_lp_ledger",
            book_title="小王子",
            language="zh",
        )
        for idx, e in enumerate(ledger.entries):
            e.persona_reply = derive_default_persona_reply(
                e.raw_quote, evidence_form=e.evidence_form, voice_source=e.voice_source
            )
            e.scene = f"眼下事情摆在面前，大伙儿正等着听你的实在想法，第{idx + 1}桩小事你打算怎么应对？"
            e.base_reply = f"普通人在面对第{idx + 1}件事时，通常会顺着日常习惯稳妥安排。"
            e.spectrum_domain = "neutral_daily" if e.polarity == "neutral_anchor" else "life_worth"

        cli_args = build_forge_arg_parser().parse_args(
            [
                "--book",
                BOOK_PATH,
                "--output_dir",
                "out_card",
                "--slots",
                "attitude",
                "--book_ledger",
                "my_ledger_dir",
                "--book_ledger_slot2_profile",
                "high_density",
            ]
        )
        self.assertEqual(cli_args.book_ledger, "my_ledger_dir")
        self.assertEqual(cli_args.book_ledger_slot2_profile, "high_density")

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_dir = os.path.join(tmpdir, "ledger_src")
            save_book_soul_ledger(ledger, ledger_dir)

            # 1. --extract_only mode (zero LLM calls, exports slot2_projected_quotes.jsonl)
            ext_out = os.path.join(tmpdir, "ext_card")
            ext_work = os.path.join(tmpdir, "ext_work")
            ext_res = forge_cartridge(
                book=BOOK_PATH,
                name="PrinceLedgerTest",
                output_dir=ext_out,
                work_dir=ext_work,
                slots="attitude",
                book_ledger=ledger_dir,
                extract_only=True,
            )
            self.assertEqual(ext_res["status"], "extract_only")
            self.assertEqual(ext_res["book_ledger_id"], "forge_lp_ledger")
            self.assertEqual(ext_res["book_ledger_entries_count"], 3)
            self.assertEqual(ext_res["attitude_pairs_count"], 3)
            self.assertTrue(os.path.isfile(ext_res["slot2_projected_quotes_path"]))
            reloaded_s2 = load_slot2_quotes_jsonl(ext_res["slot2_projected_quotes_path"])
            self.assertEqual(len(reloaded_s2), 3)

            # 2. --skip_gate full bundle assembly + reload via load_cartridge_bundle
            card_out = os.path.join(tmpdir, "forged_card")
            card_work = os.path.join(tmpdir, "forged_work")
            forge_res = forge_cartridge(
                book=BOOK_PATH,
                name="PrinceLedgerCard",
                output_dir=card_out,
                work_dir=card_work,
                slots="attitude",
                book_ledger=ledger_dir,
                skip_gate=True,
            )
            self.assertEqual(forge_res["status"], "forged")
            self.assertEqual(forge_res["book_ledger_id"], "forge_lp_ledger")
            self.assertEqual(forge_res["book_ledger_entries_count"], 3)

            with open(forge_res["assembly_report_path"], "r", encoding="utf-8") as f:
                asm_rep = json.load(f)
            self.assertEqual(asm_rep["extra"]["book_ledger_id"], "forge_lp_ledger")
            self.assertEqual(asm_rep["extra"]["book_ledger_entries_count"], 3)
            self.assertEqual(asm_rep["extra"]["mining_reports"]["attitude"]["book_ledger_id"], "forge_lp_ledger")
            self.assertEqual(asm_rep["attitude"]["book_ledger_id"], "forge_lp_ledger")
            self.assertEqual(asm_rep["attitude"]["book_ledger_entries_count"], 3)

            bundle = load_cartridge_bundle(card_out)
            self.assertIsNotNone(bundle.attitude_pack)
            self.assertEqual(len(bundle.attitude_pack.pairs), 3)
            self.assertFalse(bundle.attitude_pack.compiled)


if __name__ == "__main__":
    unittest.main()
