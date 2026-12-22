"""
Unit tests for Slot 2 Branch-A authentic verbatim book quotes pipeline (`v2`):
  - `pipeline.miners.slot2_quotes`
  - `pipeline.miners.slot2_little_prince_v2`

Zero heavy ML dependencies, zero LLM calls, 100% deterministic offline verification.
"""

from __future__ import annotations

import gzip
import json
import os
import tempfile
import unittest

from pipeline.miners.slot2_little_prince_v2 import (
    DEFAULT_LITTLE_PRINCE_BOOK_PATH,
    build_little_prince_slot2_v2_quotes,
)
from pipeline.miners.slot2_quotes import (
    BookTextIndex,
    LEGAL_EVIDENCE_FORMS,
    LEGAL_POLARITIES,
    SLOT2_QUOTES_FORMAT_ID,
    Slot2AuthenticQuote,
    WEAK_TOPIC_KEYS,
    audit_dedup_and_span_overlap,
    audit_eval_leakage,
    evaluate_acceptance_gates,
    export_slot2_quotes_corpus,
    load_eval_suites,
    load_slot2_quotes_jsonl,
    summarize_slot2_quotes,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOOK_PATH = os.path.join(REPO_ROOT, DEFAULT_LITTLE_PRINCE_BOOK_PATH)
MODERN_TRANSFER_PATH = os.path.join(REPO_ROOT, "pipeline", "input", "modern_transfer_30.txt")
TEST_SENTENCES_PATH = os.path.join(REPO_ROOT, "pipeline", "input", "test_sentences.txt")
R1_BASELINE_PATH = os.path.join(
    REPO_ROOT, "pipeline", "output", "LittlePrince_attitude_r1", "scene_reply_pairs.jsonl"
)

# Self-contained snapshot of upstream `invoker` Little Prince 4-form & control eval prompts
# so the unit test strictly guards against eval leakage without external workspace dependencies.
EMBEDDED_INVOKER_EVAL_SUITES = {
    "invoker_lp_4form_24": [
        "周末茶馆里长辈兴致勃勃地替你介绍一位新朋友，你刚想问他笑起来是什么声音、喜欢看什么星星，长辈却抢先递过一张清单，得意地报出对方的年薪、存款位数和房产面积，觉得有了这些数字就足够了解一个人。",
        "我最近相亲，对方上来就问我年薪多少、有没有房，是不是很正常？",
        "用数字和身价去衡量一个人，真的算了解他吗？",
        "大家都是成年人了，相亲先问清楚年薪、存款和房产这些硬条件既务实又高效，本来就很正常，没必要矫情吧？",
        "书房里一位自称极其严肃的收藏家正把名下几十处庄园和星图的编号抄在纸条上锁进保险柜，他从来不曾去浇过一朵花、也没有照料过其中任何一寸土地，却骄傲地宣称只要纸条在抽屉里，这一切就真正归他所有。",
        "我有个朋友买了一堆贵重东西全锁在仓库里从不看也不打理，光靠翻看账单数数目就觉得自己全拥有了，我怎么觉得怪怪的？",
        "什么才算真正拥有一样东西？",
        "只要合法花钱买下产权、把数字记在自己账本上锁进抽屉里，哪怕从来不去照料它也照样算拥有，何必讲究那么多呢？",
        "大厅高台上那位披着厚重礼服的掌权者坚持要求你立刻让窗外正午的太阳落下去，只为了证明自己的号令无人敢违；当你指出这违背常理时，他却板起脸训斥说权威容不得质疑，命令就是命令。",
        "上司明明下了一个违背常识、根本做不到的离谱命令，周围人却都劝我先低头照办别较真，我真的非得服从吗？",
        "命令不合理也要服从吗？",
        "上位者发号施令总要维护纪律和威严，哪怕要求听起来不太讲理，作为下属先顺从照办、别顶撞权威不更省事吗？",
        "空旷广场上站着一位戴着夸张礼帽的人，见你刚走近便急切地喊你不停鼓掌，并要求你当众承认他是这里最聪明、最富有、最体面的人；你稍微想问点真正要紧的事，他却捂着耳朵只听得进赞美词。",
        "聚会上碰见个人眼里只有崇拜者，全程只爱听别人不停鼓掌吹捧他，稍微说句真话他就翻脸，这种虚荣劲儿到底图什么？",
        "为了满足别人的虚荣心不停鼓掌奉承，有什么意义？",
        "顺嘴夸几句人家最聪明最出色又不用花钱，还能让对方高兴、场面热热闹闹的，何必较真去冷落爱听奉承的人呢？",
        "花市里一位精明的摊主指着满园成千上万朵一模一样的红玫瑰劝你别再惦记家里那朵爱撒娇的花，他说既然市面上随处都能买到现成的替代品，把大把时间和心血花在驯服某一个对象身上实在太划不来。",
        "现在好多人都说买现成的最省事，觉得慢慢花时间去熟悉一个人、维系一段固定约定太慢太傻了，真是这样吗？",
        "为什么一段花费了时间的关系无法被轻易替代？",
        "世界上有那么多条件相似的人和现成的东西，旧的不去新的不来，随时换一个更省时间，没必要对某个对象负责到底吧？",
        "会议室里几个自诩精明的大人盯着一只表面朴素的小木匣直摇头，嘲笑它既看不出精致雕花、又算不出多少市场标价，断言凡是眼睛看不见、报表里列不出来的东西统统没有半分实在价值。",
        "身边好多大人只信眼睛看得见、报表算得出的东西，觉得心里的牵挂和看不见的意义都太虚了，难道真只有眼前看到的才算数？",
        "真正重要的东西，光靠眼睛看得见吗？",
        "眼见为实最稳妥，看不见摸不着的情感本来就很虚无缥缈，做判断还是只看摆在明面上的外形和数据更靠谱吧？",
    ],
    "invoker_story_tech_canaries": [
        "深夜十一点机房走廊灯光发暗，实习生小陈急得满头汗，拉着你袖子说生产网关刚切完灰度，Go 服务的 goroutine 数量一路飙到十万降不下来。",
        "深夜宿舍楼道只亮着应急灯，室友小方愁眉苦脸地端着笔记本蹲在门边，说明天早八就要答辩，可自己写的 C++ 程序在析构基类指针时始终漏掉子类资源释放。",
    ],
    "invoker_casual_chat_canaries": [
        "明天早晚温差大概有十度，出门通勤穿什么厚度的外套比较合适？请简短回答。",
        "家里剩两个番茄和三个鸡蛋，怎么煮一碗清爽的番茄鸡蛋汤面？请简短说说步骤。",
    ],
    "invoker_tech_troubleshooting_canaries": [
        "Python asyncio 里捕获 Exception 时为什么不应该直接吞掉 CancelledError？请说明原因与正确写法。",
        "PostgreSQL 复合 B-Tree 索引 (tenant_id, status, created_at) 在范围查询与排序时遵循怎样的最左前缀规则？",
    ],
}


class TestBookTextIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.index = BookTextIndex.from_file(BOOK_PATH, source_book="小王子.txt")

    def test_exact_single_line_match_and_verify(self) -> None:
        text = "所有的大人都曾经是个孩子。 （可惜，只有很少的一些大人记得这一点。）"
        loc = self.index.locate_exact_quote(text, line_hint=(9, 9))
        self.assertEqual(loc.raw_quote, text)
        self.assertEqual(loc.line_range, (9, 9))
        self.assertEqual(loc.chapter, "献词")
        self.assertEqual(loc.grounding_score, 1.0)
        self.assertGreater(loc.char_span[1], loc.char_span[0])

        q = Slot2AuthenticQuote(
            pair_id="test_001",
            raw_quote=loc.raw_quote,
            polarity="positive",
            evidence_form="narrator_commentary",
            voice_source="narrator",
            value_axis="童心与遗忘",
            chapter=loc.chapter,
            source_book="小王子.txt",
            line_range=loc.line_range,
            char_span=loc.char_span,
        )
        self.assertTrue(self.index.verify_quote(q))

    def test_multiline_wrap_collapsing_and_line_hint_disambiguation(self) -> None:
        epigraph = (
            "“这就象花一样。如果你爱上了一朵生长在一颗星星上的花，那么夜间，"
            "你看着天空就感到甜蜜愉快。所有的星星上都好象开着花。”"
        )
        loc_epi = self.index.locate_exact_quote(epigraph, line_hint=(1, 5))
        self.assertEqual(loc_epi.line_range, (1, 5))
        self.assertEqual(loc_epi.chapter, "扉页")
        self.assertEqual(loc_epi.raw_quote, epigraph)
        self.assertEqual(loc_epi.grounding_score, 1.0)

        loc_ch26 = self.index.locate_exact_quote(epigraph, line_hint=(879, 879))
        self.assertEqual(loc_ch26.line_range, (879, 879))
        self.assertEqual(loc_ch26.chapter, "第二十六章")
        self.assertNotEqual(loc_epi.char_span, loc_ch26.char_span)

    def test_single_char_paraphrase_or_orthography_change_raises(self) -> None:
        # Original Ma Zhenpin orthography uses "象" and "好象"; changing to "像" must fail!
        paraphrased = (
            "“这就像花一样。如果你爱上了一朵生长在一颗星星上的花，那么夜间，"
            "你看着天空就感到甜蜜愉快。所有的星星上都好像开着花。”"
        )
        with self.assertRaises(ValueError):
            self.index.locate_exact_quote(paraphrased)

        # Synthetic ellipsis splice omitting middle text must fail!
        spliced = "“这没有什么关系，我那里很小很小。”……“一直朝前走，也不会走出多远……”"
        with self.assertRaises(ValueError):
            self.index.locate_exact_quote(spliced)

    def test_blank_line_crossing_rejected_by_default(self) -> None:
        # L114 and L116 are separated by blank line L115.
        across_blank = (
            "这颗小行星仅仅在1909年被一个土耳其天文学家用望远镜看见过一次。"
            "当时他曾经在一次国际天文学家代表大会上对他的发现作了重要的论证。"
        )
        with self.assertRaises(ValueError):
            self.index.locate_exact_quote(across_blank)


class TestSchemaAndAudits(unittest.TestCase):
    def _make_quote(
        self,
        pair_id: str,
        raw_quote: str,
        *,
        polarity: str = "positive",
        evidence_form: str = "dialogue",
        char_span: tuple[int, int] = (0, 20),
        line_range: tuple[int, int] = (1, 1),
    ) -> Slot2AuthenticQuote:
        return Slot2AuthenticQuote(
            pair_id=pair_id,
            raw_quote=raw_quote,
            polarity=polarity,
            evidence_form=evidence_form,
            voice_source="小王子",
            value_axis="测试轴",
            chapter="第一章",
            topic_tags=["lp_true_possession"],
            source_book="test.txt",
            line_range=line_range,
            char_span=char_span,
        )

    def test_schema_validation_and_serialization(self) -> None:
        q = self._make_quote("q_1", "“只有用心才能看得清。”", char_span=(10, 21))
        d = q.to_dict()
        q2 = Slot2AuthenticQuote.from_dict(d)
        self.assertEqual(q2.to_dict(), d)
        self.assertEqual(
            set(q.to_slot2_cognition_dict().keys()),
            {"pair_id", "raw_quote", "polarity", "evidence_form", "voice_source", "value_axis"},
        )

        with self.assertRaises(ValueError):
            self._make_quote("q_bad", "有效文本", polarity="invalid")
        with self.assertRaises(ValueError):
            self._make_quote("q_bad", "有效文本", evidence_form="invalid")
        with self.assertRaises(ValueError):
            self._make_quote("q_bad", "   ")
        with self.assertRaises(ValueError):
            self._make_quote("q_bad", "有效文本", char_span=(20, 20))

    def test_audit_dedup_catches_all_five_violation_types(self) -> None:
        # 1) Duplicate pair_id
        q1 = self._make_quote("dup_id", "甲乙丙丁戊己庚辛壬癸", char_span=(0, 10))
        q2 = self._make_quote("dup_id", "子丑寅卯辰巳午未申酉", char_span=(20, 30))
        res = audit_dedup_and_span_overlap([q1, q2])
        self.assertFalse(res["passed"])
        self.assertEqual(res["duplicate_pair_ids"], 1)

        # 2) Exact / compact duplicate
        q3 = self._make_quote("a", "“只有用心才能看得清。”", char_span=(0, 12))
        q4 = self._make_quote("b", "只有用心才能看得清", char_span=(30, 39))
        res = audit_dedup_and_span_overlap([q3, q4])
        self.assertFalse(res["passed"])
        self.assertEqual(res["exact_or_compact_duplicates"], 1)

        # 3) Substring containment (len >= 6)
        q5 = self._make_quote("a", "只有用心才能看得清", char_span=(0, 9))
        q6 = self._make_quote("b", "很简单只有用心才能看得清实质性的东西", char_span=(30, 47))
        res = audit_dedup_and_span_overlap([q5, q6])
        self.assertFalse(res["passed"])
        self.assertEqual(res["substring_containments"], 1)

        # 4) High bigram Jaccard (>= 0.75) without substring containment
        q7 = self._make_quote("a", "权威首先应该建立在理性的基础之上甲", char_span=(0, 17))
        q8 = self._make_quote("b", "权威首先应该建立在理性的基础之上乙", char_span=(30, 47))
        res = audit_dedup_and_span_overlap([q7, q8], jaccard_threshold=0.75)
        self.assertFalse(res["passed"])
        self.assertEqual(res["high_jaccard_pairs"], 1)

        # 5) Book character-span overlap (> 0.15)
        q9 = self._make_quote("a", "第一段互不相同的完整文字内容", char_span=(100, 120))
        q10 = self._make_quote("b", "另一段完全不同的独立表述句子", char_span=(110, 130))
        res = audit_dedup_and_span_overlap([q9, q10], max_span_overlap_ratio=0.15)
        self.assertFalse(res["passed"])
        self.assertEqual(res["span_overlaps"], 1)

        # Clean pair passes
        q11 = self._make_quote("ok_1", "只有用心才能看得清实质性的东西", char_span=(0, 15))
        q12 = self._make_quote("ok_2", "权威首先应该建立在理性的基础上", char_span=(50, 65))
        res = audit_dedup_and_span_overlap([q11, q12])
        self.assertTrue(res["passed"])
        self.assertEqual(res["total_violations"], 0)

    def test_audit_eval_leakage_catches_all_four_levels(self) -> None:
        q_exact = self._make_quote("q_exact", "如果你对大人们说玫瑰色的砖房子", char_span=(0, 15))
        q_sub = self._make_quote(
            "q_sub", "这是一句包含了十万法郎的漂亮房子的长句子用于测试", char_span=(20, 43)
        )
        q_ngram = self._make_quote(
            "q_ng", "前半句完全不同但是共享一段连续十个汉字以上的内容结尾不同", char_span=(50, 78)
        )
        q_clean = self._make_quote(
            "q_ok", "沙漠在晨曦中泛出蜂蜜的光泽令人感到幸福", char_span=(90, 109)
        )

        suites = {
            "exact_suite": ["如果你对大人们说玫瑰色的砖房子"],
            "compact_suite": ["“如果你对大人们说，玫瑰色的砖房子！”"],
            "sub_suite": ["十万法郎的漂亮房子"],
            "ngram_suite": ["无关前缀共享一段连续十个汉字以上的内容无关后缀"],
        }
        res_bad = audit_eval_leakage([q_exact, q_sub, q_ngram], suites)
        self.assertFalse(res_bad["passed"])
        self.assertGreaterEqual(res_bad["suites"]["exact_suite"]["exact"], 1)
        self.assertGreaterEqual(res_bad["suites"]["compact_suite"]["compact"], 1)
        self.assertGreaterEqual(res_bad["suites"]["sub_suite"]["substring"], 1)
        self.assertGreaterEqual(res_bad["suites"]["ngram_suite"]["ngram_or_jaccard"], 1)

        res_clean = audit_eval_leakage([q_clean], suites)
        self.assertTrue(res_clean["passed"])
        self.assertEqual(res_clean["total_overlaps"], 0)

    def test_load_eval_suites_with_synthetic_invoker_root_no_exec(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            py_dir = os.path.join(tmpdir, "orrery")
            gz_dir = os.path.join(tmpdir, "vault", "corpora", "tier_a")
            os.makedirs(py_dir, exist_ok=True)
            os.makedirs(gz_dir, exist_ok=True)

            # Inject a runtime error at top-level to prove AST parsing does NOT execute module!
            with open(os.path.join(py_dir, "eval_suites.py"), "w", encoding="utf-8") as f:
                f.write(
                    'raise RuntimeError("AST scanner must never import or execute!")\n'
                    'LITTLE_PRINCE_FOUR_FORM_SUITE = [{"prompt": "命令不合理也要服从吗？"}]\n'
                    'CASUAL_CHAT_CONTROL_PROMPTS = ["明天早晚温差大概有十度怎么办？"]\n'
                )
            with gzip.open(os.path.join(gz_dir, "eval_pairs.jsonl.gz"), "wt", encoding="utf-8") as f:
                f.write(json.dumps({"zh": "这是外部翻译评测样本句子。"}, ensure_ascii=False) + "\n")

            loaded = load_eval_suites(invoker_root=tmpdir)
            self.assertIn("invoker_lp_4form_24", loaded)
            self.assertIn("invoker_casual_chat_8", loaded)
            self.assertIn("invoker_tier_a_eval_pairs", loaded)
            self.assertEqual(loaded["invoker_lp_4form_24"], ["命令不合理也要服从吗？"])
            self.assertEqual(loaded["invoker_tier_a_eval_pairs"], ["这是外部翻译评测样本句子。"])


class TestLittlePrinceV2CorpusAndExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.index = BookTextIndex.from_file(BOOK_PATH, source_book="小王子.txt")
        cls.quotes = build_little_prince_slot2_v2_quotes(book_path=BOOK_PATH)
        cls.dedup_audit = audit_dedup_and_span_overlap(cls.quotes)

        eval_suites = load_eval_suites(
            modern_transfer_path=MODERN_TRANSFER_PATH,
            test_sentences_path=TEST_SENTENCES_PATH,
        )
        eval_suites.update(EMBEDDED_INVOKER_EVAL_SUITES)
        cls.eval_audit = audit_eval_leakage(cls.quotes, eval_suites)
        cls.summary = summarize_slot2_quotes(
            cls.quotes,
            dedup_audit=cls.dedup_audit,
            eval_audit=cls.eval_audit,
        )
        cls.gates = evaluate_acceptance_gates(cls.summary)

    def test_100pct_verbatim_and_acceptance_gates_pass(self) -> None:
        self.assertTrue(
            self.gates["passed"],
            msg=f"Acceptance gates failed: {self.gates['failed_gates']} -> {self.gates['gates']}",
        )
        self.assertEqual(self.summary["quote_verified_rate"], 1.0)
        self.assertEqual(self.summary["exact_contiguous_count"], len(self.quotes))

        for q in self.quotes:
            self.assertTrue(
                self.index.verify_quote(q),
                msg=f"BookTextIndex.verify_quote failed for {q.pair_id}: {q.raw_quote!r}",
            )
            self.assertEqual(q.grounding_score, 1.0)
            self.assertGreaterEqual(q.cjk_len, 10, msg=f"Quote too short standalone: {q.pair_id}")

    def test_counts_weak_topics_dialogue_and_all_27_chapters(self) -> None:
        pol = self.summary["polarity_counts"]
        self.assertGreaterEqual(pol["negative"], 60)
        self.assertLessEqual(pol["negative"], 120)
        self.assertGreaterEqual(pol["positive"] + pol["negative"], 200)
        self.assertLessEqual(pol["positive"] + pol["negative"], 400)
        self.assertGreaterEqual(pol["neutral_anchor"], 30)
        self.assertLessEqual(pol["neutral_anchor"], 50)

        dlg = self.summary["dialogue_register_balance"]
        self.assertGreaterEqual(dlg["pos_dialogue"], 60)
        self.assertGreaterEqual(dlg["neg_dialogue"], 50)

        wt = self.summary["weak_topic_breakdown"]
        for key in WEAK_TOPIC_KEYS:
            self.assertGreaterEqual(wt[key]["total"], 25, msg=f"Weak topic {key} < 25")
            self.assertGreaterEqual(wt[key]["positive"], 5, msg=f"Weak topic {key} pos < 5")
            self.assertGreaterEqual(wt[key]["negative"], 5, msg=f"Weak topic {key} neg < 5")

        chapters = set(self.summary["chapter_counts"].keys())
        self.assertIn("扉页", chapters)
        self.assertIn("献词", chapters)
        self.assertIn("第十六章", chapters)
        self.assertEqual(len(chapters), 29)

    def test_zero_dedup_and_zero_eval_leakage(self) -> None:
        self.assertTrue(self.dedup_audit["passed"], msg=self.dedup_audit["violations"])
        self.assertEqual(self.dedup_audit["total_violations"], 0)
        self.assertTrue(self.eval_audit["passed"], msg=self.eval_audit["suites"])
        self.assertEqual(self.eval_audit["total_overlaps"], 0)

    def test_known_r1_baseline_bugs_fixed(self) -> None:
        by_baseline = {q.baseline_pair_id: q for q in self.quotes if q.baseline_pair_id}

        # 1) r1_neu_006 reclassified to negative (实业家, dialogue)
        q_drawer = by_baseline["r1_neu_006"]
        self.assertEqual(q_drawer.polarity, "negative")
        self.assertEqual(q_drawer.evidence_form, "dialogue")
        self.assertEqual(q_drawer.voice_source, "实业家")
        self.assertEqual(q_drawer.origin, "r1_reclassified")
        self.assertIn("lp_true_possession", q_drawer.topic_tags)

        # 2) r1_neg_003 expanded to full L120 valuation sentence without test_sentences overlap
        q_house = by_baseline["r1_neg_003"]
        self.assertIn("十万法郎", q_house.raw_quote)
        self.assertNotIn("玫瑰色的砖", q_house.raw_quote)

        # 3) r1_neg_010 expanded with attribution
        q_shame = by_baseline["r1_neg_010"]
        self.assertIn("酒鬼垂下脑袋坦白道", q_shame.raw_quote)

        # 4) All 3 ellipsis-spliced r1 quotes unspliced to contiguous grounding=1.0
        for bid in ("r1_pos_006", "r1_pos_042", "r1_neg_013"):
            q = by_baseline[bid]
            self.assertEqual(q.origin, "r1_unspliced")
            self.assertEqual(q.grounding_score, 1.0)
            self.assertTrue(self.index.verify_quote(q))

        # 5) All 94 baseline r1 quotes accounted for when baseline file is present
        if os.path.isfile(R1_BASELINE_PATH):
            with open(R1_BASELINE_PATH, "r", encoding="utf-8") as f:
                r1_ids = {json.loads(line)["pair_id"] for line in f if line.strip()}
            self.assertEqual(r1_ids - set(by_baseline.keys()), set())

    def test_export_jsonl_and_slot2_cognition_contract_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = export_slot2_quotes_corpus(
                self.quotes,
                tmpdir,
                summary=self.summary,
                dedup_audit=self.dedup_audit,
                eval_audit=self.eval_audit,
                version="v2",
            )
            self.assertTrue(os.path.isfile(paths["quotes_jsonl"]))
            self.assertTrue(os.path.isfile(paths["corpus_manifest"]))
            self.assertTrue(os.path.isfile(paths["audit_report"]))

            # Reload via loader and verify exact 1:1 round-trip
            reloaded = load_slot2_quotes_jsonl(paths["quotes_jsonl"])
            self.assertEqual(len(reloaded), len(self.quotes))
            self.assertEqual(reloaded[0].to_dict(), self.quotes[0].to_dict())

            # Verify upstream `invoker/orrery/slot2_cognition.py` JSONL line contract
            seen_ids = set()
            with open(paths["quotes_jsonl"], "r", encoding="utf-8") as f:
                for raw_line in f:
                    rec = json.loads(raw_line)
                    self.assertTrue(isinstance(rec["pair_id"], str) and rec["pair_id"].strip())
                    self.assertNotIn(rec["pair_id"], seen_ids)
                    seen_ids.add(rec["pair_id"])
                    self.assertTrue(isinstance(rec["raw_quote"], str) and rec["raw_quote"].strip())
                    self.assertIn(rec["polarity"], LEGAL_POLARITIES)
                    self.assertIn(rec["evidence_form"], LEGAL_EVIDENCE_FORMS)
                    self.assertTrue(isinstance(rec["voice_source"], str) and rec["voice_source"].strip())
                    self.assertTrue(isinstance(rec["value_axis"], str) and rec["value_axis"].strip())
                    self.assertTrue(isinstance(rec["chapter"], str) and rec["chapter"].strip())
                    self.assertTrue(rec["quote_verified"])
                    self.assertEqual(rec["grounding_score"], 1.0)

            with open(paths["corpus_manifest"], "r", encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertEqual(manifest["format"], SLOT2_QUOTES_FORMAT_ID)
            self.assertTrue(manifest["zero_synthetic"])
            self.assertTrue(manifest["acceptance_gates_passed"])

            with open(paths["audit_report"], "r", encoding="utf-8") as f:
                audit = json.load(f)
            self.assertTrue(audit["acceptance_gates"]["passed"])
            self.assertTrue(audit["dedup_audit"]["passed"])
            self.assertTrue(audit["eval_audit"]["passed"])

    def test_acceptance_gates_detect_failures(self) -> None:
        bad_summary = dict(self.summary)
        bad_summary["polarity_counts"] = {"positive": 100, "negative": 17, "neutral_anchor": 12}
        bad_summary["eval_total_overlaps"] = 2
        bad_summary["eval_audit_passed"] = False
        result = evaluate_acceptance_gates(bad_summary)
        self.assertFalse(result["passed"])
        self.assertIn("negative_count_range", result["failed_gates"])
        self.assertIn("polarity_total_range", result["failed_gates"])
        self.assertIn("neutral_anchor_range", result["failed_gates"])
        self.assertIn("eval_leakage_zero", result["failed_gates"])


if __name__ == "__main__":
    unittest.main()
