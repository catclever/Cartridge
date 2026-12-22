"""
Comprehensive Unit & Integration Tests for Slot 3 `Attitude` Route 1 (Whole-Book Dual-Pole
Scene-Reply Data Layer, Cartridge v2.6 / Task #030).

Covers:
  1. `SceneReplyPair` canonical schema, legacy Cartridge aliases (`scene_id`, `scene_text`,
     `character_reply`, `contrast_reply`), validation, and 1:1 `to_invoker_dict()` contract.
  2. `AttitudeSceneReplyPack` persistence (`save_attitude_pack` / `load_attitude_pack`),
     polarity partitioning (`positive_and_neutral_pairs` strictly excluding `negative`), and
     `export_invoker_value_tree_inputs()` (`positive_and_neutral.jsonl`, `negative_foils.jsonl`,
     `d_off_objective.jsonl`).
  3. Static pure-objective `D_off` bank (`60 zh` + `60 en`, `20` per category) and deterministic
     zero-overlap verification against `pipeline/input/modern_transfer_30.txt` and
     `pipeline/input/test_sentences.txt`.
  4. `verify_quote_in_book` (exact, smart-quote/punctuation normalized, ellipsis split,
     clause split, hallucination & scattered-word rejection).
  5. All `AttitudeDataLinter` rules (ungrounded quote, LLM rewrite fidelity, Markdown shell,
     fourth-wall/interview framing, anti-spoiler scene leakage, empty/identical, length bounds,
     near-duplicates, balance advisory, `D_off` eval isolation).
  6. End-to-end mocked `mine_attitude_pairs_from_book` (all 4 evidence forms, all 3 polarities,
     proper-noun preservation, stage tagging, hallucination/rewrite/duplicate filtering,
     half-split JSON recovery, stratified balanced downsampling, and standalone CLI).
  7. Mocked `generate_blind_base_replies` (blindness to `persona_reply`, raw `scene` preservation,
     `enable_thinking=False`, `<think>...</think>` stripping, `overwrite` behavior).
  8. End-to-end `forge_cartridge(..., slots="attitude", ...)` (`--extract_only`, zero-model
     `--skip_gate`, `--generate_attitude_base_replies`), `bundle_io` save/reload round-trip,
     legacy `attitude_meta` compatibility, and `compose_cartridges` / `export_composed_cartridge`
     with `attitude_pack_from`.
"""

import json
import os
import tempfile
import unittest
from typing import Any, Dict, List, Optional

from pipeline.miners.attitude.book_miner import (
    build_arg_parser as build_attitude_miner_arg_parser,
    generate_blind_base_replies,
    main as attitude_miner_main,
    mine_attitude_pairs_from_book,
    strip_thinking_tags,
    verify_quote_in_book,
)
from pipeline.miners.attitude.d_off_bank import (
    D_OFF_BANK_ID,
    D_OFF_CATEGORIES,
    D_OFF_OBJECTIVE_BANK_EN,
    D_OFF_OBJECTIVE_BANK_ZH,
    get_d_off_objective_prompts,
    save_d_off_bank_jsonl,
)
from pipeline.miners.attitude.linter import (
    AttitudeDataLinter,
    compute_verbatim_fidelity,
    find_scene_spoiler_leakage,
    lint_attitude_pack,
)
from pipeline.miners.attitude.prompts import (
    ATTITUDE_EXTRACT_SYS_EN,
    ATTITUDE_EXTRACT_SYS_ZH,
    ATTITUDE_EXTRACT_USER_EN,
    ATTITUDE_EXTRACT_USER_ZH,
    BLIND_PROSE_SYSTEM_PROMPT_EN,
    BLIND_PROSE_SYSTEM_PROMPT_ZH,
)
from pipeline.miners.attitude.schema import (
    ATTITUDE_PACK_FORMAT_ID,
    LEGAL_EVIDENCE_FORMS,
    LEGAL_POLARITIES,
    LEGAL_SOURCE_TYPES,
    AttitudeSceneReplyPack,
    SceneReplyPair,
    load_attitude_pack,
    save_attitude_pack,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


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
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "kwargs": dict(kwargs),
            }
        )
        parts = [f"<|{m['role']}|>{m['content']}" for m in messages]
        if add_generation_prompt:
            parts.append("<|assistant|>")
        return "\n".join(parts)


class _DummyBlindBackend:
    def __init__(self, outputs: List[str]) -> None:
        self.outputs = list(outputs)
        self.prompts: List[str] = []
        self.call_kwargs: List[Dict[str, Any]] = []

    def generate(
        self,
        model: Any,
        tokenizer: Any,
        prompt: str,
        cartridge: Any = None,
        max_tokens: int = 200,
        temperature: float = 0.7,
        add_special_tokens: bool = True,
        **kwargs: Any,
    ) -> str:
        self.prompts.append(prompt)
        self.call_kwargs.append(
            {
                "cartridge": cartridge,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "add_special_tokens": add_special_tokens,
            }
        )
        idx = len(self.prompts) - 1
        return self.outputs[idx] if idx < len(self.outputs) else "默认平实回应。"


class TestAttitudeSchemaAndPack(unittest.TestCase):
    def test_scene_reply_pair_canonical_legacy_aliases_and_invoker_dict(self):
        # Legacy constructor kwargs (must remain 100% compatible with existing Cartridge tests)
        legacy = SceneReplyPair(
            scene_id="s1",
            scene_text="你为什么还要每天给那朵花浇水？",
            character_reply="正因为你为你的玫瑰花费了时间，才使你的玫瑰变得如此重要。",
            contrast_reply="花草需要定期照料才能保持观赏价值。",
        )
        self.assertEqual(legacy.pair_id, "s1")
        self.assertEqual(legacy.scene_id, "s1")
        self.assertEqual(legacy.scene, "你为什么还要每天给那朵花浇水？")
        self.assertEqual(legacy.scene_text, legacy.scene)
        self.assertEqual(legacy.persona_reply, legacy.character_reply)
        self.assertEqual(legacy.base_reply, "花草需要定期照料才能保持观赏价值。")
        self.assertEqual(legacy.contrast_reply, legacy.base_reply)

        # Exact 4-key upstream invoker ValueTree contract
        inv = legacy.to_invoker_dict()
        self.assertEqual(
            inv,
            {
                "pair_id": "s1",
                "scene": "你为什么还要每天给那朵花浇水？",
                "persona_reply": "正因为你为你的玫瑰花费了时间，才使你的玫瑰变得如此重要。",
                "source_type": "route1_book_reverse",
            },
        )
        self.assertEqual(set(inv.keys()), {"pair_id", "scene", "persona_reply", "source_type"})

        # Round-trip to_dict / from_dict (both canonical and legacy keys)
        reloaded = SceneReplyPair.from_dict(legacy.to_dict())
        self.assertEqual(reloaded, legacy)
        reloaded_legacy = SceneReplyPair.from_dict(
            {
                "scene_id": "s2",
                "scene_text": "有人说数字才最靠得住，你怎么想？",
                "character_reply": "大人们就爱数字。",
                "contrast_reply": "量化数据通常更客观。",
                "stage_range": [0, 2],
            }
        )
        self.assertEqual(reloaded_legacy.pair_id, "s2")
        self.assertEqual(reloaded_legacy.base_reply, "量化数据通常更客观。")
        self.assertEqual(reloaded_legacy.stage_range, (0, 2))

        # Validation guards
        with self.assertRaises(ValueError):
            SceneReplyPair(pair_id="p1", scene="a", persona_reply="b", source_type="unknown_route")
        with self.assertRaises(ValueError):
            SceneReplyPair(pair_id="p1", scene="a", persona_reply="b", polarity="mixed")
        with self.assertRaises(ValueError):
            SceneReplyPair(pair_id="p1", scene="a", persona_reply="b", evidence_form="essay")
        with self.assertRaises(ValueError):
            SceneReplyPair(pair_id="p1", scene="a", persona_reply="b", scene_id="conflict_id")

    def test_pack_persistence_polarity_partition_and_invoker_export(self):
        pairs = [
            SceneReplyPair(
                pair_id="r1_pos_001",
                scene="你一路见过那么多精明的大人，为什么偏偏对这些小事念念不忘？",
                persona_reply="只有用心才能看得清，实质性的东西用眼睛是看不见的。",
                source_type="route1_book_reverse",
                polarity="positive",
                evidence_form="dialogue",
                raw_quote="只有用心才能看得清，实质性的东西用眼睛是看不见的。",
                quote_verified=True,
                voice_source="狐狸",
                stage_index=2,
                stage_range=(2, 2),
                language="zh",
                spectrum_domain="epistemology",
            ),
            SceneReplyPair(
                pair_id="r1_neg_001",
                scene="满天星星谁也没法装进口袋里，你反复抄写它们的总数究竟图什么？",
                persona_reply="我把星星的数目写在一张小纸条上，然后把这张纸条锁进抽屉里就行了。",
                source_type="route1_book_reverse",
                polarity="negative",
                evidence_form="dialogue",
                raw_quote="我把星星的数目写在一张小纸条上，然后把这张纸条锁进抽屉里就行了。",
                quote_verified=True,
                voice_source="商人",
                stage_index=1,
                stage_range=(1, 1),
                language="zh",
                spectrum_domain="wealth_utility",
            ),
            SceneReplyPair(
                pair_id="r1_neu_001",
                scene="飞机在沙漠里抛锚了，天色马上就要暗下来，你打算先收拾哪边？",
                persona_reply="我试着把坏掉的发动机拆开，看看能不能在天黑前修好它。",
                source_type="route1_book_reverse",
                polarity="neutral_anchor",
                evidence_form="neutral_daily",
                raw_quote="我试着把坏掉的发动机拆开，看看能不能在天黑前修好它。",
                quote_verified=True,
                voice_source="narrator",
                stage_index=0,
                stage_range=(0, 0),
                language="zh",
                spectrum_domain="neutral_daily",
            ),
        ]
        pack = AttitudeSceneReplyPack(
            pack_id="little_prince_attitude",
            book_title="小王子",
            language="zh",
            pairs=pairs,
            compiled=False,
            metadata={"source_route": "route1_book_reverse"},
        )
        self.assertEqual(pack.format_id, ATTITUDE_PACK_FORMAT_ID)
        self.assertEqual(pack.polarity_counts(), {"positive": 1, "negative": 1, "neutral_anchor": 1})
        self.assertEqual(pack.evidence_form_counts()["dialogue"], 2)
        self.assertEqual(pack.evidence_form_counts()["neutral_daily"], 1)

        pos_neu = pack.positive_and_neutral_pairs()
        self.assertEqual([p.pair_id for p in pos_neu], ["r1_pos_001", "r1_neu_001"])
        self.assertTrue(all(p.polarity != "negative" for p in pos_neu))

        neg_only = pack.negative_foil_pairs()
        self.assertEqual([p.pair_id for p in neg_only], ["r1_neg_001"])

        with tempfile.TemporaryDirectory() as tmpdir:
            pack_dir = os.path.join(tmpdir, "att_pack")
            jsonl_path, manifest_path = save_attitude_pack(pack, pack_dir)
            self.assertTrue(os.path.isfile(jsonl_path))
            self.assertTrue(os.path.isfile(manifest_path))

            # Lossless reload from directory, manifest, and jsonl
            for target in (pack_dir, manifest_path, jsonl_path):
                loaded = load_attitude_pack(target)
                self.assertEqual(loaded.pack_id, pack.pack_id)
                self.assertEqual(loaded.book_title, pack.book_title)
                self.assertEqual(loaded.language, "zh")
                self.assertFalse(loaded.compiled)
                self.assertEqual(len(loaded.pairs), 3)
                self.assertEqual(loaded.pairs[0].to_dict(), pack.pairs[0].to_dict())

            # Export upstream invoker ValueTree inputs
            inv_dir = os.path.join(tmpdir, "invoker_inputs")
            exported = pack.export_invoker_value_tree_inputs(inv_dir)
            self.assertEqual(
                set(exported.keys()),
                {"positive_and_neutral", "negative_foils", "d_off_objective"},
            )
            with open(exported["positive_and_neutral"], "r", encoding="utf-8") as f:
                pos_neu_rows = [json.loads(line) for line in f if line.strip()]
            self.assertEqual([r["pair_id"] for r in pos_neu_rows], ["r1_pos_001", "r1_neu_001"])
            for r in pos_neu_rows:
                self.assertEqual(set(r.keys()), {"pair_id", "scene", "persona_reply", "source_type"})

            with open(exported["negative_foils"], "r", encoding="utf-8") as f:
                neg_rows = [json.loads(line) for line in f if line.strip()]
            self.assertEqual([r["pair_id"] for r in neg_rows], ["r1_neg_001"])

            with open(exported["d_off_objective"], "r", encoding="utf-8") as f:
                d_off_rows = [json.loads(line) for line in f if line.strip()]
            self.assertEqual(len(d_off_rows), 60)
            self.assertTrue(all(r["language"] == "zh" for r in d_off_rows))


class TestDOffObjectiveBank(unittest.TestCase):
    def test_bank_counts_categories_uniqueness_and_zero_eval_overlap(self):
        self.assertEqual(D_OFF_BANK_ID, "d_off_objective_bank_v1")
        self.assertEqual(len(D_OFF_OBJECTIVE_BANK_ZH), 60)
        self.assertEqual(len(D_OFF_OBJECTIVE_BANK_EN), 60)

        for lang, bank in (("zh", D_OFF_OBJECTIVE_BANK_ZH), ("en", D_OFF_OBJECTIVE_BANK_EN)):
            ids = [x["id"] for x in bank]
            prompts = [x["prompt"] for x in bank]
            self.assertEqual(len(set(ids)), 60, f"Duplicate IDs in {lang} D_off bank")
            self.assertEqual(len(set(prompts)), 60, f"Duplicate prompts in {lang} D_off bank")
            for cat in D_OFF_CATEGORIES:
                cat_items = [x for x in bank if x["category"] == cat]
                self.assertEqual(len(cat_items), 20, f"{lang}/{cat} must have 20 prompts")

        # Load eval files and verify deterministic ZERO overlap
        eval_files = [
            os.path.join(REPO_ROOT, "pipeline", "input", "modern_transfer_30.txt"),
            os.path.join(REPO_ROOT, "pipeline", "input", "test_sentences.txt"),
        ]
        eval_lines: List[str] = []
        for ef in eval_files:
            self.assertTrue(os.path.isfile(ef), f"Missing eval file: {ef}")
            with open(ef, "r", encoding="utf-8") as f:
                eval_lines.extend(line.strip() for line in f if line.strip())

        self.assertGreaterEqual(len(eval_lines), 33)

        all_d_off = get_d_off_objective_prompts("both")
        self.assertEqual(len(all_d_off), 120)
        eval_norm_set = {line.strip().lower() for line in eval_lines}
        for item in all_d_off:
            p = item["prompt"].strip()
            self.assertNotIn(p.lower(), eval_norm_set)
            for ev in eval_lines:
                # Verify no non-trivial verbatim substring leakage against modern_transfer_30 / test_sentences
                self.assertNotIn(ev, p)
                self.assertNotIn(p, ev)

        # Filtering & JSONL export helpers
        tech_only = get_d_off_objective_prompts("zh", categories=["tech_troubleshooting"])
        self.assertEqual(len(tech_only), 20)
        filtered = get_d_off_objective_prompts("zh", exclude_texts=[tech_only[0]["prompt"]])
        self.assertEqual(len(filtered), 59)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_jsonl = os.path.join(tmpdir, "d_off_en.jsonl")
            save_d_off_bank_jsonl(out_jsonl, language="en")
            with open(out_jsonl, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            self.assertEqual(len(rows), 60)
            self.assertTrue(all(r["language"] == "en" for r in rows))


class TestQuoteGroundingAndLinter(unittest.TestCase):
    def test_verify_quote_in_book_variants_and_hallucination_rejection(self):
        book = (
            "第一章\n"
            "“真正重要的东西，用眼睛是看不见的，”狐狸轻声说，“你必须用心去寻找。”\n"
            "他在B612小行星上每天细心清理猴面包树的幼苗，生怕它们撑破整颗星球。\n"
            "\"It is the time you have wasted for your rose that makes your rose so important,\" "
            "the fox answered quietly under the pale starlight.\n"
        )

        # 1. Exact match
        ok, score = verify_quote_in_book("你必须用心去寻找。", book)
        self.assertTrue(ok)
        self.assertEqual(score, 1.0)

        # 2. Smart-quote & halfwidth punctuation normalization
        ok2, score2 = verify_quote_in_book('"真正重要的东西, 用眼睛是看不见的"', book)
        self.assertTrue(ok2)
        self.assertGreaterEqual(score2, 0.95)

        # 3. Ellipsis split joining nearby clauses across dialogue tag
        ok3, score3 = verify_quote_in_book("真正重要的东西，用眼睛是看不见的……你必须用心去寻找。", book)
        self.assertTrue(ok3)
        self.assertGreaterEqual(score3, 0.85)

        # 4. English exact / smart-quote normalized match
        ok4, score4 = verify_quote_in_book(
            "“It is the time you have wasted for your rose that makes your rose so important”",
            book,
        )
        self.assertTrue(ok4)
        self.assertGreaterEqual(score4, 0.95)

        # 5. Hallucinated quote strictly rejected
        ok5, score5 = verify_quote_in_book(
            "宇宙的本质就是最大化投资回报率，任何情感羁绊都是多余成本。",
            book,
        )
        self.assertFalse(ok5)
        self.assertLess(score5, 0.5)

        # 6. Half-real, half-hallucinated quote rejected
        ok6, _ = verify_quote_in_book(
            "你必须用心去寻找。另外记得在火星建立大型商业贸易港并收取高额关税。",
            book,
        )
        self.assertFalse(ok6)

    def test_linter_covers_all_six_rule_families(self):
        book = (
            "正因为你为你的玫瑰花费了时间，才使你的玫瑰变得如此重要。\n"
            "大人们从来什么都弄不明白，还得让孩子们不停地给他们解释，这真叫人累得慌。\n"
            "小王子心想，这些大人们可真是太奇怪了，整天只盯着账本上的数字。\n"
            "我沿着沙丘慢慢走回飞机旁边，把水壶放在了机翼下的阴影里。\n"
            "It is only with the heart that one can see rightly; what is essential is invisible to the eye.\n"
        )

        # Clean pair with minimal pronoun normalization passes fidelity & grounding cleanly
        clean_pronoun = SceneReplyPair(
            pair_id="p_clean",
            scene="刚才那位老先生一直追问你带了多少钱、买了多少地，你听完怎么一点也不接话？",
            persona_reply="我想，这些大人们可真是太奇怪了，整天只盯着账本上的数字。",
            raw_quote="小王子心想，这些大人们可真是太奇怪了，整天只盯着账本上的数字。",
            polarity="positive",
            evidence_form="inner_thought",
            quote_verified=True,
        )
        fid_ok = compute_verbatim_fidelity(clean_pronoun.raw_quote, clean_pronoun.persona_reply)
        self.assertLessEqual(fid_ok["novel_ratio"], 0.25)
        self.assertLessEqual(fid_ok["length_ratio"], 1.05)

        # 1. Ungrounded quote error
        ungrounded = SceneReplyPair(
            pair_id="p_ungrounded",
            scene="面对朋友突然爽约，你会当场翻脸还是先听听对方的解释？",
            persona_reply="这句完全是编造出来的台词，原著里根本找不到任何痕迹。",
            raw_quote="这句完全是编造出来的台词，原著里根本找不到任何痕迹。",
            polarity="positive",
            evidence_form="dialogue",
        )

        # 2. Verbatim fidelity violation (LLM rewrote / expanded raw_quote)
        rewritten = SceneReplyPair(
            pair_id="p_rewritten",
            scene="有人抱怨养花太费功夫不如直接买几束假花摆着省心，你怎么回应？",
            persona_reply=(
                "我觉得感情的价值在于长年累月的陪伴与付出，只有当你真正倾注心血去守护一段关系时，"
                "这段独一无二的羁绊才会闪耀出超越世俗衡量的光芒。"
            ),
            raw_quote="正因为你为你的玫瑰花费了时间，才使你的玫瑰变得如此重要。",
            polarity="positive",
            evidence_form="dialogue",
        )

        # 3. Markdown shell forbidden (in scene, persona_reply, and base_reply)
        md_pair = SceneReplyPair(
            pair_id="p_md",
            scene="### 场景设定\n- 对方追问你的看法",
            persona_reply="1. 大人们从来什么都弄不明白，还得让孩子们不停地给他们解释，这真叫人累得慌。",
            base_reply="- 这是带项目符号的基座回答",
            raw_quote="大人们从来什么都弄不明白，还得让孩子们不停地给他们解释，这真叫人累得慌。",
            polarity="positive",
            evidence_form="narrator_commentary",
        )

        # 4. Fourth-wall / interview prompt (hard_warning)
        fourth_wall = SceneReplyPair(
            pair_id="p_fw",
            scene="请问角色，作为小王子你怎么看大人们只看数字的现象？请分点说明。",
            persona_reply="大人们从来什么都弄不明白，还得让孩子们不停地给他们解释，这真叫人累得慌。",
            raw_quote="大人们从来什么都弄不明白，还得让孩子们不停地给他们解释，这真叫人累得慌。",
            polarity="positive",
            evidence_form="narrator_commentary",
        )

        # 5. Scene spoiler leakage (ZH >= 7 CJK chars & EN >= 4 non-stopwords)
        spoiler_zh = SceneReplyPair(
            pair_id="p_sp_zh",
            scene="你真的觉得正因为你为你的玫瑰花费了时间，它就比别的花更特别吗？",
            persona_reply="正因为你为你的玫瑰花费了时间，才使你的玫瑰变得如此重要。",
            raw_quote="正因为你为你的玫瑰花费了时间，才使你的玫瑰变得如此重要。",
            polarity="positive",
            evidence_form="dialogue",
        )
        spoiler_en = SceneReplyPair(
            pair_id="p_sp_en",
            scene="Do you believe heart one see rightly essential invisible eye when judging friends?",
            persona_reply="It is only with the heart that one can see rightly; what is essential is invisible to the eye.",
            raw_quote="It is only with the heart that one can see rightly; what is essential is invisible to the eye.",
            polarity="positive",
            evidence_form="dialogue",
            language="en",
        )
        self.assertIsNotNone(find_scene_spoiler_leakage(spoiler_zh.scene, spoiler_zh.persona_reply))
        self.assertIsNotNone(find_scene_spoiler_leakage(spoiler_en.scene, spoiler_en.persona_reply))
        self.assertIsNone(find_scene_spoiler_leakage(clean_pronoun.scene, clean_pronoun.persona_reply))

        # 6. Identical pair + short fragment + overly long dump + duplicate reply
        identical = SceneReplyPair(
            pair_id="p_ident",
            scene="我沿着沙丘慢慢走回飞机旁边，把水壶放在了机翼下的阴影里。",
            persona_reply="我沿着沙丘慢慢走回飞机旁边，把水壶放在了机翼下的阴影里。",
            raw_quote="我沿着沙丘慢慢走回飞机旁边，把水壶放在了机翼下的阴影里。",
            polarity="neutral_anchor",
            evidence_form="neutral_daily",
        )
        too_short = SceneReplyPair(
            pair_id="p_short",
            scene="好呀？",
            persona_reply="行吧。",
            source_type="route2_worldview_human",
            polarity="positive",
            evidence_form="dialogue",
        )

        pack = AttitudeSceneReplyPack(
            pack_id="lint_test",
            book_title="小王子",
            language="zh",
            pairs=[
                clean_pronoun,
                ungrounded,
                rewritten,
                md_pair,
                fourth_wall,
                spoiler_zh,
                spoiler_en,
                identical,
                too_short,
            ],
        )
        rep = lint_attitude_pack(pack, book_text=book, strict=False)
        self.assertFalse(rep.passed)
        err_codes = {e["code"] for e in rep.errors}
        hard_codes = {w["code"] for w in rep.hard_warnings}
        warn_codes = {w["code"] for w in rep.warnings}

        self.assertIn("VERBATIM_QUOTE_UNGROUNDED", err_codes)
        self.assertIn("VERBATIM_FIDELITY_VIOLATION", err_codes)
        self.assertIn("MARKDOWN_SHELL_FORBIDDEN", err_codes)
        self.assertIn("EMPTY_OR_IDENTICAL_PAIR", err_codes)

        self.assertIn("FOURTH_WALL_OR_INTERVIEW_PROMPT", hard_codes)
        self.assertIn("SCENE_SPOILER_LEAKAGE", hard_codes)

        self.assertIn("LENGTH_OUT_OF_RANGE", warn_codes)
        self.assertIn("DUPLICATE_PAIR", warn_codes)
        self.assertIn("DATASET_BALANCE_ADVISORY", warn_codes)

        # Verify D_off eval isolation detection when a forbidden text matches D_off bank
        eval_overlap_rep = lint_attitude_pack(
            AttitudeSceneReplyPack(pack_id="clean_one", book_title="小王子", language="zh", pairs=[clean_pronoun]),
            book_text=book,
            forbidden_eval_texts=[D_OFF_OBJECTIVE_BANK_ZH[0]["prompt"]],
        )
        self.assertFalse(eval_overlap_rep.passed)
        self.assertIn("D_OFF_EVAL_OVERLAP", {e["code"] for e in eval_overlap_rep.errors})

        # Verify zero D_off overlap against real modern_transfer_30.txt
        mt_path = os.path.join(REPO_ROOT, "pipeline", "input", "modern_transfer_30.txt")
        with open(mt_path, "r", encoding="utf-8") as f:
            mt_lines = [ln.strip() for ln in f if ln.strip()]
        clean_rep = lint_attitude_pack(
            AttitudeSceneReplyPack(pack_id="clean_ok", book_title="小王子", language="zh", pairs=[clean_pronoun]),
            book_text=book,
            forbidden_eval_texts=mt_lines,
        )
        self.assertTrue(clean_rep.passed)
        self.assertNotIn("D_OFF_EVAL_OVERLAP", {e["code"] for e in clean_rep.errors})


class TestBookMinerAndBlindBaseReplies(unittest.TestCase):
    def _build_multi_stage_book(self) -> str:
        stage1 = (
            "=== STAGE 1: B612小行星 ===\n"
            "大人们从来什么都弄不明白，还得让孩子们不停地给他们解释，这真叫人累得慌。\n"
            "他每天天一亮就仔细拔掉B612上的猴面包树幼苗，绝不放任它们长成大树。\n"
            "小王子心想，那朵玫瑰虽然爱闹别扭，却一直用香气照亮着他的整个星球。\n"
            "我从口袋里拿出水壶喝了一口冷水，然后继续拧紧机翼上的螺丝。\n"
        )
        stage2 = (
            "=== STAGE 2: 星际旅途与狐狸 ===\n"
            "“我把星星的数目写在一张小纸条上，然后把这张纸条锁进抽屉里就行了。”商人头也不抬地说。\n"
            "“只有用心才能看得清，实质性的东西用眼睛是看不见的。”狐狸平静地回答。\n"
            "他转身告别了自负的国王和爱慕虚荣的人，独自向着下一颗行星走去。\n"
            "“我是国王，我命令太阳在傍晚七点四十分准时落山，谁也不能违抗。”国王得意地宣布。\n"
            "天色渐渐暗了下来，我把画纸折好塞进大衣口袋，静静等着夜风吹过沙丘。\n"
        )
        return stage1 + "\n\n" + stage2

    def test_mine_attitude_pairs_all_forms_polarities_grounding_split_and_downsampling(self):
        book_text = self._build_multi_stage_book()

        class _MockAttitudeLLM:
            def __init__(self) -> None:
                self.calls = 0

            async def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
                self.calls += 1
                user_msg = messages[-1]["content"]
                # Stage 1 items: narrator_commentary + decisive_action + inner_thought + neutral_daily + hallucination + bad rewrite
                if "猴面包树幼苗" in user_msg:
                    return json.dumps(
                        {
                            "items": [
                                {
                                    "polarity": "positive",
                                    "evidence_form": "narrator_commentary",
                                    "voice_source": "narrator",
                                    "spectrum_domain": "epistemology",
                                    "value_axis": "童真与世俗隔阂",
                                    "raw_quote": "大人们从来什么都弄不明白，还得让孩子们不停地给他们解释，这真叫人累得慌。",
                                    "persona_reply": "大人们从来什么都弄不明白，还得让孩子们不停地给他们解释，这真叫人累得慌。",
                                    "scene": "你费尽口舌想跟这群西装革履的成年人讲清一幅画的来意，他们却只问值多少钱，你什么感受？",
                                },
                                {
                                    "polarity": "positive",
                                    "evidence_form": "decisive_action",
                                    "voice_source": "小王子",
                                    "spectrum_domain": "order_contract",
                                    "value_axis": "防微杜渐的守护",
                                    "raw_quote": "他每天天一亮就仔细拔掉B612上的猴面包树幼苗，绝不放任它们长成大树。",
                                    "persona_reply": "我每天天一亮就仔细拔掉B612上的猴面包树幼苗，绝不放任它们长成大树。",
                                    "scene": "院子角落刚冒出几株不起眼的小树芽，邻居劝你等长大了再砍省点力气，你会怎么处理？",
                                },
                                {
                                    "polarity": "positive",
                                    "evidence_form": "inner_thought",
                                    "voice_source": "小王子",
                                    "spectrum_domain": "life_worth",
                                    "value_axis": "偏爱与羁绊",
                                    "raw_quote": "小王子心想，那朵玫瑰虽然爱闹别扭，却一直用香气照亮着他的整个星球。",
                                    "persona_reply": "我想，那朵玫瑰虽然爱闹别扭，却一直用香气照亮着我的整个星球。",
                                    "scene": "朋友劝你别再围着那朵脾气娇气的小花打转了，心里到底怎么看她的？",
                                },
                                {
                                    "polarity": "neutral_anchor",
                                    "evidence_form": "neutral_daily",
                                    "voice_source": "narrator",
                                    "spectrum_domain": "neutral_daily",
                                    "value_axis": "日常休整",
                                    "raw_quote": "我从口袋里拿出水壶喝了一口冷水，然后继续拧紧机翼上的螺丝。",
                                    "persona_reply": "我从口袋里拿出水壶喝了一口冷水，然后继续拧紧机翼上的螺丝。",
                                    "scene": "正午的太阳毒得厉害，发动机修到一半，你打算歇一会儿还是接着干？",
                                },
                                # Hallucinated quote (MUST be dropped!)
                                {
                                    "polarity": "positive",
                                    "evidence_form": "dialogue",
                                    "voice_source": "幻觉角色",
                                    "spectrum_domain": "wealth_utility",
                                    "raw_quote": "这是一段完全凭空捏造的台词，在原著文本里绝对不存在。",
                                    "persona_reply": "这是一段完全凭空捏造的台词，在原著文本里绝对不存在。",
                                    "scene": "面对别人强行摊派不合理的账单，你会立刻拒绝还是默默咽下？",
                                },
                                # Over-rewritten paraphrase (MUST be dropped by fidelity filter!)
                                {
                                    "polarity": "positive",
                                    "evidence_form": "dialogue",
                                    "voice_source": "改写角色",
                                    "spectrum_domain": "epistemology",
                                    "raw_quote": "大人们从来什么都弄不明白，还得让孩子们不停地给他们解释，这真叫人累得慌。",
                                    "persona_reply": "世俗社会里的成年群体总是被功利思维遮蔽双眼，完全丧失了纯真的想象力与共情能力，令人深感疲惫无奈。",
                                    "scene": "为什么你总不爱跟那些自诩见多识广的长辈多费口舌讲道理？",
                                },
                            ]
                        },
                        ensure_ascii=False,
                    )
                # Stage 2 items: dialogue positive + 2 negative foils + decisive_action + neutral_anchor
                return json.dumps(
                    {
                        "items": [
                            {
                                "polarity": "positive",
                                "evidence_form": "dialogue",
                                "voice_source": "狐狸",
                                "spectrum_domain": "epistemology",
                                "value_axis": "用心洞察本质",
                                "raw_quote": "“只有用心才能看得清，实质性的东西用眼睛是看不见的。”狐狸平静地回答。",
                                "persona_reply": "只有用心才能看得清，实质性的东西用眼睛是看不见的。",
                                "scene": "刚才花园里开满了几千朵一模一样的红花，大家光凭外表根本分不出哪一朵更珍贵，你凭什么说不一样？",
                            },
                            {
                                "polarity": "positive",
                                "evidence_form": "decisive_action",
                                "voice_source": "小王子",
                                "spectrum_domain": "interpersonal_boundary",
                                "value_axis": "拒绝虚荣与权威",
                                "raw_quote": "他转身告别了自负的国王和爱慕虚荣的人，独自向着下一颗行星走去。",
                                "persona_reply": "我转身告别了自负的国王和爱慕虚荣的人，独自向着下一颗行星走去。",
                                "scene": "那两个自大的人拉着你留在原地不停鼓掌称赞他们，你留下来陪他们演戏吗？",
                            },
                            {
                                "polarity": "negative",
                                "evidence_form": "dialogue",
                                "voice_source": "商人",
                                "spectrum_domain": "wealth_utility",
                                "value_axis": "盲目占有与囤积",
                                "raw_quote": "“我把星星的数目写在一张小纸条上，然后把这张纸条锁进抽屉里就行了。”商人头也不抬地说。",
                                "persona_reply": "我把星星的数目写在一张小纸条上，然后把这张纸条锁进抽屉里就行了。",
                                "scene": "满天星辰既不能拿来当饭吃也没法装进麻袋，你声称全部归你名下，平时究竟怎么管它们？",
                            },
                            {
                                "polarity": "negative",
                                "evidence_form": "dialogue",
                                "voice_source": "国王",
                                "spectrum_domain": "order_contract",
                                "value_axis": "虚妄威权",
                                "raw_quote": "“我是国王，我命令太阳在傍晚七点四十分准时落山，谁也不能违抗。”国王得意地宣布。",
                                "persona_reply": "我是国王，我命令太阳在傍晚七点四十分准时落山，谁也不能违抗。",
                                "scene": "我刚才只是想现在就看一次日落，你凭什么保证天上的星星和太阳都会听你吩咐？",
                            },
                            {
                                "polarity": "neutral_anchor",
                                "evidence_form": "neutral_daily",
                                "voice_source": "narrator",
                                "spectrum_domain": "neutral_daily",
                                "value_axis": "日常收尾",
                                "raw_quote": "天色渐渐暗了下来，我把画纸折好塞进大衣口袋，静静等着夜风吹过沙丘。",
                                "persona_reply": "天色渐渐暗了下来，我把画纸折好塞进大衣口袋，静静等着夜风吹过沙丘。",
                                "scene": "晚霞马上就要散尽了，你手头的素描本画完以后准备先做点什么？",
                            },
                        ]
                    },
                    ensure_ascii=False,
                )

        llm = _MockAttitudeLLM()
        pack, report = mine_attitude_pairs_from_book(
            book_text,
            llm,
            book_title="小王子",
            language="zh",
            stage_aware=True,
        )

        # Verify all 4 evidence forms + neutral_daily + all 3 polarities preserved
        self.assertEqual(report["dropped_ungrounded"], 1)
        self.assertEqual(report["dropped_fidelity_violation"], 1)
        self.assertEqual(pack.polarity_counts(), {"positive": 5, "negative": 2, "neutral_anchor": 2})
        ef_counts = pack.evidence_form_counts()
        self.assertEqual(ef_counts["narrator_commentary"], 1)
        self.assertEqual(ef_counts["dialogue"], 3)
        self.assertEqual(ef_counts["inner_thought"], 1)
        self.assertEqual(ef_counts["decisive_action"], 2)
        self.assertEqual(ef_counts["neutral_daily"], 2)

        # Verify proper nouns preserved (NOT de-entitized like Slot 2 Cognition!)
        all_replies = "\n".join(p.persona_reply for p in pack.pairs)
        self.assertIn("B612", all_replies)
        self.assertIn("猴面包树", all_replies)
        self.assertIn("玫瑰", all_replies)

        # Verify stage tagging and verified flags
        stages_seen = {p.stage_index for p in pack.pairs}
        self.assertEqual(stages_seen, {1, 2})
        self.assertTrue(all(p.quote_verified for p in pack.pairs))
        self.assertTrue(report["linter_report"]["passed"])

        # Verify balanced downsampling preserves spread across stages & evidence forms
        pack_capped, rep_capped = mine_attitude_pairs_from_book(
            book_text,
            _MockAttitudeLLM(),
            book_title="小王子",
            language="zh",
            max_positive=4,
            max_negative=1,
            max_neutral=1,
            stage_aware=True,
        )
        self.assertEqual(pack_capped.polarity_counts(), {"positive": 4, "negative": 1, "neutral_anchor": 1})
        self.assertEqual(rep_capped["downsampled_counts"], {"positive": 1, "negative": 1, "neutral_anchor": 1})
        pos_forms = {p.evidence_form for p in pack_capped.pairs if p.polarity == "positive"}
        self.assertEqual(
            pos_forms,
            {"narrator_commentary", "dialogue", "inner_thought", "decisive_action"},
        )
        pos_stages = {p.stage_index for p in pack_capped.pairs if p.polarity == "positive"}
        self.assertEqual(pos_stages, {1, 2})

    def test_half_split_recovery_on_truncated_json(self):
        # Build a single chunk >= 600 chars so half-split retry activates on malformed JSON
        left_part = (
            "正因为你为你的玫瑰花费了时间，才使你的玫瑰变得如此重要。"
            + "沙漠里的风沙缓缓吹过远方的沙丘，星光映照着安静的旅人。" * 14
        )
        right_part = (
            "只有用心才能看得清，实质性的东西用眼睛是看不见的。"
            + "夜晚降临后小行星上的灯光点点亮起，旅途仍在安静延伸。" * 14
        )
        long_book = left_part + "\n\n" + right_part

        class _TruncatingThenRecoveringLLM:
            def __init__(self) -> None:
                self.calls = 0

            def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
                self.calls += 1
                if self.calls == 1:
                    # Simulate truncated invalid JSON on full chunk
                    return '{"items": [{"polarity": "positive", "raw_quote": "broken...'
                content = messages[-1]["content"]
                if "玫瑰花费了时间" in content:
                    return json.dumps(
                        {
                            "items": [
                                {
                                    "polarity": "positive",
                                    "evidence_form": "dialogue",
                                    "raw_quote": "正因为你为你的玫瑰花费了时间，才使你的玫瑰变得如此重要。",
                                    "persona_reply": "正因为你为你的玫瑰花费了时间，才使你的玫瑰变得如此重要。",
                                    "scene": "花园里有上千朵外观一模一样的花，你为什么单单挂念自己留下的那一朵？",
                                }
                            ]
                        },
                        ensure_ascii=False,
                    )
                return json.dumps(
                    {
                        "items": [
                            {
                                "polarity": "positive",
                                "evidence_form": "dialogue",
                                "raw_quote": "只有用心才能看得清，实质性的东西用眼睛是看不见的。",
                                "persona_reply": "只有用心才能看得清，实质性的东西用眼睛是看不见的。",
                                "scene": "外人只凭表面的装饰和身价来给事物分高低，你到底靠什么辨认真正珍贵的东西？",
                            }
                        ]
                    },
                    ensure_ascii=False,
                )

        llm = _TruncatingThenRecoveringLLM()
        pack, rep = mine_attitude_pairs_from_book(
            long_book,
            llm,
            book_title="小王子",
            language="zh",
            chunk_chars=3800,
            stage_aware=False,
        )
        self.assertEqual(rep["split_retries"], 1)
        self.assertEqual(len(pack.pairs), 2)
        self.assertEqual(llm.calls, 3)

    def test_generate_blind_base_replies_blindness_and_think_stripping(self):
        pair1 = SceneReplyPair(
            pair_id="r1_pos_001",
            scene="周围的人都说应该优先赚大钱，别在无利可图的小事上浪费光阴，你怎么回应？",
            persona_reply="UNIQUE_SECRET_PERSONA_REPLY_TOKEN_999 只有用心才能看得清。",
            polarity="positive",
            language="zh",
        )
        pair2 = SceneReplyPair(
            pair_id="r1_pos_002",
            scene="Why do you keep tending a single fragile flower instead of moving on?",
            persona_reply="UNIQUE_EN_PERSONA_TOKEN_777 It is the time you wasted for your rose.",
            polarity="positive",
            language="en",
            base_reply="Pre-existing baseline reply.",
        )
        pair3 = SceneReplyPair(
            pair_id="r1_neu_001",
            scene="天快黑了，修完这颗螺丝之后你先休息还是接着忙？",
            persona_reply="我把工具收好，先喝口水歇一会儿。",
            polarity="neutral_anchor",
            evidence_form="neutral_daily",
            language="zh",
        )
        pack = AttitudeSceneReplyPack(pack_id="blind_test", book_title="小王子", language="zh", pairs=[pair1, pair2, pair3])

        tok = _DummyBlindTokenizer(support_enable_thinking=True)
        backend = _DummyBlindBackend(
            outputs=[
                "<think>我需要想一下怎么客观回复。</think>\n每个人的时间安排取决于当下最紧迫的目标，只要想清楚取舍就好。",
                "天黑后视线不好，先把工具收稳再休息会更稳妥。<think>未闭合的思考尾巴",
            ]
        )

        # overwrite=False skips pair2
        rep = generate_blind_base_replies(pack, backend, model=object(), tokenizer=tok, max_new_tokens=96)
        self.assertEqual(rep["generated"], 2)
        self.assertEqual(rep["skipped_existing"], 1)
        self.assertEqual(rep["think_stripped_count"], 2)

        # Verify strict blindness: persona_reply NEVER leaked into prompt, raw scene untouched!
        self.assertEqual(pair1.scene, "周围的人都说应该优先赚大钱，别在无利可图的小事上浪费光阴，你怎么回应？")
        self.assertEqual(pair1.base_reply, "每个人的时间安排取决于当下最紧迫的目标，只要想清楚取舍就好。")
        self.assertEqual(pair2.base_reply, "Pre-existing baseline reply.")
        self.assertEqual(pair3.base_reply, "天黑后视线不好，先把工具收稳再休息会更稳妥。")
        for prompt_sent in backend.prompts:
            self.assertNotIn("UNIQUE_SECRET_PERSONA_REPLY_TOKEN_999", prompt_sent)
            self.assertNotIn("UNIQUE_EN_PERSONA_TOKEN_777", prompt_sent)
        self.assertTrue(all(call["kwargs"].get("enable_thinking") is False for call in tok.calls))
        self.assertTrue(all(kw["cartridge"] is None for kw in backend.call_kwargs))
        self.assertEqual(tok.calls[0]["messages"][0]["content"], BLIND_PROSE_SYSTEM_PROMPT_ZH)

        # overwrite=True regenerates pair2 with EN system prompt
        tok_fallback = _DummyBlindTokenizer(support_enable_thinking=False)
        backend_ov = _DummyBlindBackend(
            outputs=[
                "先衡量轻重缓急再做决定。",
                "Caring for something steadily gives daily work clear meaning.",
                "先把工具放好再休息。",
            ]
        )
        rep_ov = generate_blind_base_replies(pack, backend_ov, model=object(), tokenizer=tok_fallback, overwrite=True)
        self.assertEqual(rep_ov["generated"], 3)
        self.assertEqual(rep_ov["skipped_existing"], 0)
        self.assertEqual(tok_fallback.calls[1]["messages"][0]["content"], BLIND_PROSE_SYSTEM_PROMPT_EN)
        self.assertEqual(pair2.base_reply, "Caring for something steadily gives daily work clear meaning.")

        # Direct strip_thinking_tags helper check
        cleaned, flag = strip_thinking_tags("<think>step1</think> Plain answer.")
        self.assertEqual(cleaned, "Plain answer.")
        self.assertTrue(flag)

    def test_standalone_cli_and_4bit_rejection(self):
        book_text = "正因为你为你的玫瑰花费了时间，才使你的玫瑰变得如此重要。\n我把工具收好，静静看着沙漠夜空。"

        class _CliLLM:
            def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
                return json.dumps(
                    {
                        "items": [
                            {
                                "polarity": "positive",
                                "evidence_form": "dialogue",
                                "raw_quote": "正因为你为你的玫瑰花费了时间，才使你的玫瑰变得如此重要。",
                                "persona_reply": "正因为你为你的玫瑰花费了时间，才使你的玫瑰变得如此重要。",
                                "scene": "外头花园开着几千朵一模一样的花，你为什么偏偏只惦记自己星球上的那一朵？",
                            },
                            {
                                "polarity": "neutral_anchor",
                                "evidence_form": "neutral_daily",
                                "raw_quote": "我把工具收好，静静看着沙漠夜空。",
                                "persona_reply": "我把工具收好，静静看着沙漠夜空。",
                                "scene": "飞机零件刚收拢完毕，夜风也凉下来了，你接下来打算做什么？",
                            },
                        ]
                    },
                    ensure_ascii=False,
                )

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = os.path.join(tmpdir, "mini_prince.txt")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write(book_text)

            out_dir = os.path.join(tmpdir, "att_out")
            inv_dir = os.path.join(tmpdir, "inv_out")

            # 4-bit precision MUST be rejected when --generate_blind_base is requested
            with self.assertRaises(ValueError):
                attitude_miner_main(
                    [
                        "--book",
                        book_path,
                        "--output_dir",
                        out_dir,
                        "--generate_blind_base",
                        "--precision",
                        "4bit",
                    ],
                    llm_client=_CliLLM(),
                )

            res = attitude_miner_main(
                [
                    "--book",
                    book_path,
                    "--output_dir",
                    out_dir,
                    "--export_invoker_dir",
                    inv_dir,
                    "--language",
                    "zh",
                ],
                llm_client=_CliLLM(),
            )
            self.assertEqual(res["num_pairs"], 2)
            self.assertTrue(res["lint_passed"])
            self.assertTrue(os.path.isfile(res["jsonl_path"]))
            self.assertTrue(os.path.isfile(res["manifest_path"]))
            self.assertTrue(os.path.isfile(res["report_path"]))
            self.assertTrue(os.path.isfile(os.path.join(inv_dir, "positive_and_neutral.jsonl")))
            self.assertTrue(os.path.isfile(os.path.join(inv_dir, "d_off_objective.jsonl")))

            # Verify prompt templates exist and format cleanly
            self.assertIn("narrator_commentary", ATTITUDE_EXTRACT_USER_ZH)
            self.assertIn("narrator_commentary", ATTITUDE_EXTRACT_USER_EN)
            self.assertTrue(bool(ATTITUDE_EXTRACT_SYS_ZH) and bool(ATTITUDE_EXTRACT_SYS_EN))


class TestForgeAndBundleIntegrationAttitudeRoute1(unittest.TestCase):
    def _make_mock_llm(self):
        class _ForgeAttitudeLLM:
            def __init__(self) -> None:
                self.calls = 0

            def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
                self.calls += 1
                return json.dumps(
                    {
                        "items": [
                            {
                                "polarity": "positive",
                                "evidence_form": "dialogue",
                                "voice_source": "狐狸",
                                "spectrum_domain": "epistemology",
                                "raw_quote": "只有用心才能看得清，实质性的东西用眼睛是看不见的。",
                                "persona_reply": "只有用心才能看得清，实质性的东西用眼睛是看不见的。",
                                "scene": "外人总喜欢单凭表面光鲜与价格标签判断高低，你究竟靠什么去辨别真正珍贵的事物？",
                            },
                            {
                                "polarity": "negative",
                                "evidence_form": "dialogue",
                                "voice_source": "商人",
                                "spectrum_domain": "wealth_utility",
                                "raw_quote": "我把星星的数目写在一张小纸条上，然后把这张纸条锁进抽屉里就行了。",
                                "persona_reply": "我把星星的数目写在一张小纸条上，然后把这张纸条锁进抽屉里就行了。",
                                "scene": "夜空里的星星谁也没法揣进怀里，你口口声声说全部归你所有，平时打算拿它们怎么办？",
                            },
                            {
                                "polarity": "neutral_anchor",
                                "evidence_form": "neutral_daily",
                                "voice_source": "narrator",
                                "spectrum_domain": "neutral_daily",
                                "raw_quote": "我把水壶放回机翼下的阴影里，静静等沙漠里的晚风凉下来。",
                                "persona_reply": "我把水壶放回机翼下的阴影里，静静等沙漠里的晚风凉下来。",
                                "scene": "沙漠里的夕阳快落山了，工具刚收拾利索，你眼下准备先歇口气吗？",
                            },
                        ]
                    },
                    ensure_ascii=False,
                )

        return _ForgeAttitudeLLM()

    def test_forge_attitude_extract_only_zero_model_assembly_and_compose_round_trip(self):
        from pipeline.forge import build_arg_parser as build_forge_arg_parser, forge_cartridge
        from pipeline.miners.soul_assembler import assemble_v2_1_soul_cartridge
        from pipeline.runtime.bundle_io import (
            compose_cartridges,
            export_composed_cartridge,
            load_cartridge_bundle,
        )

        # CLI flags check
        cli_args = build_forge_arg_parser().parse_args(
            [
                "--book",
                "dummy.txt",
                "--output_dir",
                "out",
                "--slots",
                "attitude",
                "--strict_attitude_lint",
                "--generate_attitude_base_replies",
                "--attitude_max_positive",
                "40",
                "--attitude_max_negative",
                "15",
                "--attitude_max_neutral",
                "8",
            ]
        )
        self.assertTrue(cli_args.strict_attitude_lint)
        self.assertTrue(cli_args.generate_attitude_base_replies)
        self.assertEqual(cli_args.attitude_max_positive, 40)
        self.assertEqual(cli_args.attitude_max_negative, 15)
        self.assertEqual(cli_args.attitude_max_neutral, 8)

        book_text = (
            "只有用心才能看得清，实质性的东西用眼睛是看不见的。\n"
            "我把星星的数目写在一张小纸条上，然后把这张纸条锁进抽屉里就行了。\n"
            "我把水壶放回机翼下的阴影里，静静等沙漠里的晚风凉下来。\n"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = os.path.join(tmpdir, "prince.txt")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write(book_text)

            work_dir = os.path.join(tmpdir, "work")
            out_dir = os.path.join(tmpdir, "card_att")
            llm = self._make_mock_llm()

            # 1. --extract_only mode (zero model/SAE loading!)
            ext_res = forge_cartridge(
                book=book_path,
                name="PrinceAtt",
                output_dir=out_dir,
                work_dir=work_dir,
                slots="attitude",
                language="zh",
                extract_only=True,
                llm_client=llm,
            )
            self.assertEqual(ext_res["status"], "extract_only")
            self.assertEqual(ext_res["attitude_pairs_count"], 3)
            self.assertEqual(
                ext_res["attitude_polarity_counts"],
                {"positive": 1, "negative": 1, "neutral_anchor": 1},
            )
            self.assertTrue(ext_res["attitude_lint_passed"])
            self.assertTrue(os.path.isfile(os.path.join(work_dir, "attitude", "scene_reply_pairs.jsonl")))
            self.assertTrue(os.path.isfile(os.path.join(work_dir, "attitude", "attitude_pack_manifest.json")))
            self.assertTrue(os.path.isfile(os.path.join(work_dir, "attitude", "attitude_mining_report.json")))
            self.assertEqual(llm.calls, 1)

            # 2. Full mode with --slots attitude --skip_gate MUST NOT load backbone and reuses cache!
            forge_res = forge_cartridge(
                book=book_path,
                name="PrinceAtt",
                output_dir=out_dir,
                work_dir=work_dir,
                slots="attitude",
                language="zh",
                skip_gate=True,
                llm_client=llm,
            )
            self.assertEqual(forge_res["status"], "forged")
            self.assertEqual(llm.calls, 1)  # Cache hit from _work/attitude/!
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "attitude", "scene_reply_pairs.jsonl")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "attitude", "attitude_pack_manifest.json")))

            with open(os.path.join(out_dir, "manifest.json"), "r", encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertEqual(manifest["attitude"]["type"], "attitude_scene_reply_pack")
            self.assertEqual(manifest["attitude"]["format"], ATTITUDE_PACK_FORMAT_ID)
            self.assertFalse(manifest["attitude"]["compiled"])
            self.assertEqual(manifest["attitude"]["num_pairs"], 3)

            with open(os.path.join(out_dir, "assembly_report.json"), "r", encoding="utf-8") as f:
                asm_rep = json.load(f)
            self.assertEqual(asm_rep["attitude"]["type"], "attitude_scene_reply_pack")
            self.assertEqual(asm_rep["attitude"]["num_pairs"], 3)

            # 3. Reload round-trip via load_cartridge_bundle
            reloaded = load_cartridge_bundle(out_dir)
            self.assertIsNotNone(reloaded.attitude_pack)
            self.assertEqual(len(reloaded.attitude_pack.pairs), 3)
            self.assertFalse(reloaded.attitude_pack.compiled)

            # 4. compose_cartridges & export_composed_cartridge with attitude_pack_from
            base_dir = os.path.join(tmpdir, "base_card")
            assemble_v2_1_soul_cartridge(
                base_dir,
                name="BaseCard",
                manifest_version="2.3",
                attitude_meta={"mode": "pending"},
            )
            base_loaded = load_cartridge_bundle(base_dir)
            self.assertIsNone(base_loaded.attitude_pack)
            self.assertEqual(base_loaded.attitude_meta, {"mode": "pending"})

            composed_cfg = compose_cartridges(base_dir, attitude_pack_from=out_dir, name="ComposedAtt")
            self.assertIsNotNone(composed_cfg.attitude_pack)
            self.assertEqual(len(composed_cfg.attitude_pack.pairs), 3)

            composed_dir = os.path.join(tmpdir, "composed_card")
            export_composed_cartridge(composed_dir, base_dir, attitude_pack_from=out_dir, name="ComposedAtt")
            reloaded_comp = load_cartridge_bundle(composed_dir)
            self.assertIsNotNone(reloaded_comp.attitude_pack)
            self.assertEqual(len(reloaded_comp.attitude_pack.pairs), 3)

            # 5. Full mode with generate_attitude_base_replies=True populates base_reply via blind backend
            out_blind = os.path.join(tmpdir, "card_att_blind")
            tok = _DummyBlindTokenizer(support_enable_thinking=True)
            backend = _DummyBlindBackend(
                outputs=[
                    "<think>想一想</think>单看表面很容易看走眼，多接触才能了解真实价值。",
                    "天上的星星本来不属于任何人，强行记账并没有实际意义。",
                    "干完活先把水壶收好，坐下来歇一歇很正常。",
                ]
            )
            # Use a duck-typed CartridgeBackend subclass check bypass? Wait: forge checks isinstance(backend, CartridgeBackend)
            from pipeline.runtime.backend_abc import CartridgeBackend

            class _MockCartridgeBackend(CartridgeBackend):
                name = "mock"

                def load_model_and_tokenizer(self, model_path: str, auto_download: bool = False, **kwargs: Any):
                    return object(), tok

                def attach_cartridge(self, *args: Any, **kwargs: Any) -> None:
                    return None

                def remove_hooks(self, model: Any = None) -> None:
                    return None

                def extract_layer_activations(self, *args: Any, **kwargs: Any):
                    return []

                def generate(self, model: Any, tokenizer: Any, prompt: str, **kwargs: Any) -> str:
                    return backend.generate(model, tokenizer, prompt, **kwargs)

            res_blind = forge_cartridge(
                book=book_path,
                name="PrinceAttBlind",
                output_dir=out_blind,
                work_dir=os.path.join(tmpdir, "work_blind"),
                slots="attitude",
                language="zh",
                skip_gate=True,
                generate_attitude_base_replies=True,
                backend=_MockCartridgeBackend(),
                model=object(),
                tokenizer=tok,
                llm_client=self._make_mock_llm(),
            )
            self.assertEqual(res_blind["status"], "forged")
            loaded_blind = load_cartridge_bundle(out_blind)
            self.assertIsNotNone(loaded_blind.attitude_pack)
            self.assertTrue(all(bool(p.base_reply) for p in loaded_blind.attitude_pack.pairs))
            self.assertEqual(
                loaded_blind.attitude_pack.pairs[0].base_reply,
                "单看表面很容易看走眼，多接触才能了解真实价值。",
            )


if __name__ == "__main__":
    unittest.main()
