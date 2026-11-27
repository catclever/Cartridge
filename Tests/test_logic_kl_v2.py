"""
Comprehensive Unit Tests for LSA-Cartridge v2 Logic Pipeline (`Tests/test_logic_kl_v2.py`):
  1. `LogicMiner.augment_daily_dilemmas` & `LogicMiner.run(step="augment")` with mocked `LLMClient`:
     verifies proper-noun-free `worldview_summary` + `daily_questions` schema, active filtering of
     leaked source-book proper nouns ("小王子", "玫瑰", "狐狸", "B612", "猴面包树"), and backward
     compatibility with `"data"` in `logic_data.json`.
  2. `logic_trainer` In-Manifold Initialization across both `mlx` (standard + 4-bit quantized
     `QuantizedEmbedding` via `mx.dequantize`) and `torch` toy CausalLMs: verifies every initial
     soft-token L2 norm matches vocabulary mean norm `r_0` (`< 1e-3` diff).
  3. Two-Stage Top-K KL + Norm Anchor + Spherical-Shell Trust-Region Distillation across BOTH
     `mlx` (`@mx.compile` + `AdamW(weight_decay=0.0)`) and `torch` (`AdamW(weight_decay=0.0)`):
     verifies Stage A `.npz` caching, cross-backend `.npz` reload, significant loss reduction over
     15+ optimization steps, 100% frozen base model weights, manifold norm anchoring near `r_0`
     without radial stretch, clean `embed_tokens` restoration, and `load_cartridge_bundle` loading.
"""

import asyncio
import importlib.util
import json
import math
import os
import tempfile
import unittest
from typing import Any, Dict, List

import numpy as np

from pipeline.backends import get_embed_tokens, load_cartridge_bundle
from pipeline.logic_miner import LogicMiner
from pipeline.logic_trainer import (
    initialize_in_manifold_soft_prompt,
    load_teacher_topk_cache,
    run_stage_a_teacher_cache,
    run_stage_b_student_train,
)

HAS_MLX = importlib.util.find_spec("mlx.core") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


class MockLLMClient:
    """Deterministic async mock for `LLMClient` recording calls without network I/O."""

    def __init__(self, responses: List[Dict[str, Any]]):
        self.responses = [json.dumps(r, ensure_ascii=False) for r in responses]
        self.calls: List[List[Dict[str, str]]] = []
        self._cursor = 0

    async def chat(
        self,
        messages: List[Dict[str, str]],
        model: Any = None,
        temperature: Any = None,
        json_mode: bool = False,
    ) -> str:
        self.calls.append(messages)
        if not self.responses:
            return "{}"
        idx = min(self._cursor, len(self.responses) - 1)
        self._cursor += 1
        return self.responses[idx]


class LogicToyTokenizer:
    """Deterministic lightweight tokenizer mapping characters into `[8, 47]` (`vocab_size=48`)."""

    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    im_end_token_id = 4
    all_special_ids = [0, 1, 2, 3, 4]

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        body = [8 + (ord(ch) % 40) for ch in str(text)]
        if add_special_tokens:
            return [self.bos_token_id] + body + [self.eos_token_id]
        return body

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        chars: List[str] = []
        for raw_id in ids:
            tid = int(raw_id)
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            chars.append(chr(65 + ((max(8, tid) - 8) % 26)))
        return "".join(chars)


class TestLogicMinerAugmentation(unittest.TestCase):
    def setUp(self) -> None:
        self.sample_chains = [
            {
                "premise": "小王子在B612星球上每天清理猴面包树，并为他的玫瑰浇水。",
                "conclusion": "你永远要对你驯服的对象负责。",
                "reason": "持续投入的时间与照料创造了独一无二的情感联结与责任。",
            },
            {
                "premise": "狐狸告诉小王子，真正重要的东西用肉眼是看不见的。",
                "conclusion": "事物的本质价值需要用心去感受，而非依赖外在数字衡量。",
                "reason": "量化指标只能捕捉表象，内在意义源于真诚的关系。",
            },
        ]
        self.forbidden_nouns = ["小王子", "玫瑰", "狐狸", "B612", "猴面包树"]

    def test_augment_daily_dilemmas_strips_proper_nouns_and_enforces_schema(self) -> None:
        mock_responses = [
            {
                "forbidden_proper_nouns": self.forbidden_nouns,
                "worldview_summary": (
                    "1. 真正重要的事物无法单靠外在量化指标衡量，必须用心体会内在联结。\n"
                    "2. 在一段关系或事业中倾注的时间与耐心，赋予了彼此不可替代的意义与责任。\n"
                    "3. 面对离别时，共同创造的记忆会让无形的陪伴跨越物理距离。"
                ),
            },
            {
                "daily_questions": [
                    {
                        # Intentionally contaminated entry to verify active proper-noun filtering!
                        "question": "我应该怎样照顾B612星球上的那朵玫瑰？",
                        "law_ref": "对玫瑰花费时间带来责任",
                    },
                    {
                        "question": "工作后和大学挚友联系变少，害怕主动维系会显得打扰，我该如何面对这段友情？",
                        "law_ref": "倾注时间与真诚沟通建立不可替代的情感联结",
                    },
                    {
                        "question": "换一份薪资翻倍但毫无认同感的工作，还是留在收入普通却让我感到踏实的团队？",
                        "law_ref": "警惕单一数字指标掩盖事物的内在意义",
                    },
                    {
                        "question": "收养的流浪猫生病需要长期护理，周围人劝我放弃，我该怎样权衡精力与承诺？",
                        "law_ref": "主动建立联结意味着承担守护脆弱生命的责任",
                    },
                    {
                        "question": "家人搬去远方定居后总觉得空落落的，怎样才能从离别的失落中走出来？",
                        "law_ref": "真挚记忆使情感联结超越物理距离",
                    },
                    {
                        "question": "业余画画没有商业变现价值，被朋友说浪费时间，我还要继续坚持吗？",
                        "law_ref": "守护纯粹热爱与好奇心而非完全屈从功利主义",
                    },
                ]
            },
        ]
        mock_llm = MockLLMClient(mock_responses)

        with tempfile.TemporaryDirectory() as tmpdir:
            miner = LogicMiner(
                output_dir=tmpdir,
                language="Simplified Chinese",
                llm_client=mock_llm,  # type: ignore[arg-type]
            )
            result = asyncio.run(
                miner.augment_daily_dilemmas(
                    logic_chains=self.sample_chains,
                    num_questions=5,
                    batch_size=6,
                    source_hint="pipeline/input/小王子.txt",
                )
            )

            self.assertIn("worldview_summary", result)
            self.assertIn("daily_questions", result)
            summary = result["worldview_summary"]
            questions = result["daily_questions"]

            self.assertIsInstance(summary, str)
            self.assertGreater(len(summary), 20)
            self.assertEqual(len(questions), 5)

            for noun in self.forbidden_nouns:
                self.assertNotIn(noun, summary, f"Proper noun '{noun}' leaked into worldview_summary")

            for q_item in questions:
                self.assertIsInstance(q_item, dict)
                self.assertTrue(q_item.get("question"))
                self.assertTrue(q_item.get("law_ref"))
                for noun in self.forbidden_nouns:
                    self.assertNotIn(
                        noun,
                        q_item["question"],
                        f"Contaminated question with '{noun}' was not filtered out!",
                    )
                    self.assertNotIn(
                        noun,
                        q_item["law_ref"],
                        f"Proper noun '{noun}' leaked into law_ref!",
                    )

    def test_run_augment_on_existing_logic_json_preserves_data_backward_compat(self) -> None:
        mock_llm = MockLLMClient(
            [
                {
                    "forbidden_proper_nouns": self.forbidden_nouns,
                    "worldview_summary": "用心投入时间才能建立不可替代的意义与责任。",
                },
                {
                    "daily_questions": [
                        {
                            "question": "每天被短视频和消息通知切碎注意力，怎样找回专注生活的能力？",
                            "law_ref": "放慢脚步用心感受当下联结",
                        },
                        {
                            "question": "异地恋双方都很忙，每天十分钟固定通话真的有意义吗？",
                            "law_ref": "仪式感与持续投入创造独特价值",
                        },
                        {
                            "question": "团队考核只看KPI数字而忽视长期用户体验，我该如何坚持做对的事？",
                            "law_ref": "超越表象数字关注本质价值",
                        },
                    ]
                },
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            existing_path = os.path.join(tmpdir, "logic_data.json")
            legacy_payload = {
                "meta": {
                    "source": "pipeline/input/小王子.txt",
                    "count": len(self.sample_chains),
                    "language": "Simplified Chinese",
                },
                "data": self.sample_chains,
            }
            with open(existing_path, "w", encoding="utf-8") as f:
                json.dump(legacy_payload, f, ensure_ascii=False, indent=2)

            miner = LogicMiner(
                output_dir=tmpdir,
                language="Simplified Chinese",
                llm_client=mock_llm,  # type: ignore[arg-type]
            )
            updated = asyncio.run(
                miner.run(
                    step="augment",
                    num_questions=3,
                    existing_logic_json=existing_path,
                )
            )

            self.assertEqual(updated["data"], self.sample_chains)
            self.assertEqual(len(updated["daily_questions"]), 3)
            self.assertIn("worldview_summary", updated)

            with open(existing_path, "r", encoding="utf-8") as f:
                disk_json = json.load(f)
            self.assertEqual(disk_json["data"], self.sample_chains)
            self.assertEqual(len(disk_json["daily_questions"]), 3)
            self.assertEqual(disk_json["meta"]["daily_questions_count"], 3)


class TestTwoStageKLDistillationTrainer(unittest.TestCase):
    def setUp(self) -> None:
        self.vocab_size = 48
        self.d_model = 32
        self.num_soft_tokens = 4
        self.top_k = 16
        self.tokenizer = LogicToyTokenizer()

        rng = np.random.default_rng(2026)

        # Construct vocabulary embeddings with non-unit row norms (mean r_0 ~ 2.45)
        raw_emb = rng.normal(0.0, 1.0, size=(self.vocab_size, self.d_model)).astype(np.float32)
        raw_emb /= np.linalg.norm(raw_emb, axis=-1, keepdims=True) + 1e-8
        row_radii = np.linspace(1.9, 3.0, self.vocab_size, dtype=np.float32)

        # Inject a coherent worldview direction on tokens 28..45 so Teacher's C_worldview prefix
        # induces a crisp, learnable causal-attention logit shift on the r_0 sphere!
        worldview_dir = np.zeros((self.d_model,), dtype=np.float32)
        worldview_dir[0] = 1.0
        for tid in range(28, 46):
            blended = 0.35 * raw_emb[tid] + 0.85 * worldview_dir
            raw_emb[tid] = blended / (np.linalg.norm(blended) + 1e-8)

        self.embed_weights = (raw_emb * row_radii[:, None]).astype(np.float32)
        self.expected_r0 = float(np.mean(np.linalg.norm(self.embed_weights, axis=-1)))

        # Shared Causal Self-Attention + MLP weights for 2 layers (singular values ~ 1.6 so
        # q @ k.T / sqrt(d_model) spans realistic [-4, +4] attention logit range on the r_0 sphere)
        self.layer_params = []
        for _layer_i in range(2):
            eye = np.eye(self.d_model, dtype=np.float32)
            wq = (1.6 * eye + rng.normal(0.0, 0.15, (self.d_model, self.d_model))).astype(np.float32)
            wk = (1.6 * eye + rng.normal(0.0, 0.15, (self.d_model, self.d_model))).astype(np.float32)
            wv = (1.2 * eye + rng.normal(0.0, 0.12, (self.d_model, self.d_model))).astype(np.float32)
            wo = (1.2 * eye + rng.normal(0.0, 0.12, (self.d_model, self.d_model))).astype(np.float32)
            w_mlp = rng.normal(0.0, 0.10, (self.d_model, self.d_model)).astype(np.float32)
            self.layer_params.append((wq, wk, wv, wo, w_mlp))

        # Characters with high ord % 40 map into [28, 47] so Teacher System Prompt activates worldview_dir
        self.logic_data = {
            "meta": {"language": "English", "count": 2},
            "worldview_summary": (
                "True meaning comes from patient care, sincere time investment, "
                "and invisible inner bonds rather than superficial metrics."
            ),
            "daily_questions": [
                {
                    "question": "How do I balance career ambition with close friendships?",
                    "law_ref": "Time investment creates irreplaceable bonds",
                    "answer": "Invest quiet present time in the people you cherish.",
                },
                {
                    "question": "Why do numerical KPIs leave me feeling empty?",
                    "law_ref": "Invisible essence over outer figures",
                    "answer": "Numbers measure output but never capture inner meaning.",
                },
                {
                    "question": "How do we cope when a dear friend moves far away?",
                    "law_ref": "Memory transcends physical distance",
                    # Omit pre-filled answer on item 3 to exercise Stage A Teacher generation!
                },
                {
                    "question": "Is spending weekends on an unmarketable hobby a waste?",
                    "law_ref": "Care and curiosity make ordinary things unique",
                    "answer": "Devoting care to what you love gives it lasting value.",
                },
            ],
            "data": [
                {
                    "premise": "Time spent caring creates bond",
                    "conclusion": "Responsibility follows connection",
                    "reason": "Care creates uniqueness",
                }
            ],
        }

    def _build_mlx_causal_lm(self) -> Any:
        import mlx.core as mx
        import mlx.nn as nn

        d_model = self.d_model

        class ToyMLXAttnLayer(nn.Module):
            def __init__(self, wq, wk, wv, wo, w_mlp):
                super().__init__()
                self.q_proj = nn.Linear(d_model, d_model, bias=False)
                self.k_proj = nn.Linear(d_model, d_model, bias=False)
                self.v_proj = nn.Linear(d_model, d_model, bias=False)
                self.o_proj = nn.Linear(d_model, d_model, bias=False)
                self.mlp = nn.Linear(d_model, d_model, bias=False)

                self.q_proj.weight = mx.array(wq, dtype=mx.float32)
                self.k_proj.weight = mx.array(wk, dtype=mx.float32)
                self.v_proj.weight = mx.array(wv, dtype=mx.float32)
                self.o_proj.weight = mx.array(wo, dtype=mx.float32)
                self.mlp.weight = mx.array(w_mlp, dtype=mx.float32)

            def __call__(self, x, *args, **kwargs):
                bsz, seq_len, dim = x.shape
                q = self.q_proj(x)
                k = self.k_proj(x)
                v = self.v_proj(x)
                scores = (q @ mx.transpose(k, axes=(0, 2, 1))) * (1.0 / math.sqrt(dim))
                idx = mx.arange(seq_len)
                causal_mask = mx.where(idx[:, None] >= idx[None, :], 0.0, -1e9).astype(scores.dtype)
                attn = mx.softmax(scores + causal_mask[None, :, :], axis=-1)
                h = x + self.o_proj(attn @ v)
                return h + self.mlp(nn.relu(h))

        class ToyMLXBackbone(nn.Module):
            def __init__(self, emb_np, l_params):
                super().__init__()
                self.embed_tokens = nn.Embedding(emb_np.shape[0], d_model)
                self.embed_tokens.weight = mx.array(emb_np, dtype=mx.float32)
                self.layers = [ToyMLXAttnLayer(*lp) for lp in l_params]

            def __call__(self, input_ids):
                h = self.embed_tokens(input_ids)
                for layer in self.layers:
                    h = layer(h)
                return h

        class ToyMLXCausalLM(nn.Module):
            def __init__(self, emb_np, l_params):
                super().__init__()
                self.model = ToyMLXBackbone(emb_np, l_params)

            def __call__(self, input_ids):
                h = self.model(input_ids)
                # Exercises tied-embedding `as_linear` forwarding on PrefixEmbedMLX!
                return self.model.embed_tokens.as_linear(h)

        mdl = ToyMLXCausalLM(self.embed_weights, self.layer_params)
        mx.eval(mdl.parameters())
        return mdl

    def _build_torch_causal_lm(self) -> Any:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        d_model = self.d_model

        class ToyTorchAttnLayer(nn.Module):
            def __init__(self, wq, wk, wv, wo, w_mlp):
                super().__init__()
                self.q_proj = nn.Linear(d_model, d_model, bias=False)
                self.k_proj = nn.Linear(d_model, d_model, bias=False)
                self.v_proj = nn.Linear(d_model, d_model, bias=False)
                self.o_proj = nn.Linear(d_model, d_model, bias=False)
                self.mlp = nn.Linear(d_model, d_model, bias=False)
                with torch.no_grad():
                    self.q_proj.weight.copy_(torch.from_numpy(wq))
                    self.k_proj.weight.copy_(torch.from_numpy(wk))
                    self.v_proj.weight.copy_(torch.from_numpy(wv))
                    self.o_proj.weight.copy_(torch.from_numpy(wo))
                    self.mlp.weight.copy_(torch.from_numpy(w_mlp))

            def forward(self, x, *args, **kwargs):
                bsz, seq_len, dim = x.shape
                q = self.q_proj(x)
                k = self.k_proj(x)
                v = self.v_proj(x)
                scores = torch.matmul(q, k.transpose(1, 2)) * (1.0 / math.sqrt(dim))
                idx = torch.arange(seq_len, device=x.device)
                causal_mask = torch.where(
                    idx.unsqueeze(1) >= idx.unsqueeze(0), 0.0, -1e9
                ).to(dtype=scores.dtype)
                attn = torch.softmax(scores + causal_mask.unsqueeze(0), dim=-1)
                h = x + self.o_proj(torch.matmul(attn, v))
                return h + self.mlp(torch.relu(h))

        class ToyTorchBackbone(nn.Module):
            def __init__(self, emb_np, l_params):
                super().__init__()
                self.embed_tokens = nn.Embedding(emb_np.shape[0], d_model)
                with torch.no_grad():
                    self.embed_tokens.weight.copy_(torch.from_numpy(emb_np))
                self.layers = nn.ModuleList([ToyTorchAttnLayer(*lp) for lp in l_params])

            def forward(self, input_ids):
                h = self.embed_tokens(input_ids)
                for layer in self.layers:
                    h = layer(h)
                return h

        class ToyTorchCausalLM(nn.Module):
            def __init__(self, emb_np, l_params):
                super().__init__()
                self.model = ToyTorchBackbone(emb_np, l_params)

            def forward(self, input_ids):
                h = self.model(input_ids)
                # Exercises tied-weight `.weight` delegation on PrefixEmbedTorch!
                return F.linear(h, self.model.embed_tokens.weight)

        mdl = ToyTorchCausalLM(self.embed_weights, self.layer_params)
        mdl.eval()
        return mdl

    @unittest.skipUnless(HAS_MLX, "MLX not installed")
    def test_mlx_in_manifold_init_standard_and_quantized(self) -> None:
        import mlx.core as mx

        model = self._build_mlx_causal_lm()
        soft_init, r_0 = initialize_in_manifold_soft_prompt(
            model=model,
            tokenizer=self.tokenizer,
            logic_data=self.logic_data,
            num_soft_tokens=self.num_soft_tokens,
            backend_name="mlx",
        )
        self.assertEqual(soft_init.shape, (self.num_soft_tokens, self.d_model))
        self.assertAlmostEqual(r_0, self.expected_r0, places=5)
        row_norms = np.linalg.norm(soft_init, axis=-1)
        self.assertLess(float(np.max(np.abs(row_norms - r_0))), 1e-3)

        # Also verify quantized MLX embedding (`hasattr(orig_embed, "scales")`) via mx.dequantize
        q_model = self._build_mlx_causal_lm()
        q_model.model.embed_tokens = q_model.model.embed_tokens.to_quantized(group_size=32, bits=4)
        mx.eval(q_model.parameters())
        self.assertTrue(hasattr(q_model.model.embed_tokens, "scales"))

        q_soft_init, q_r0 = initialize_in_manifold_soft_prompt(
            model=q_model,
            tokenizer=self.tokenizer,
            logic_data=self.logic_data,
            num_soft_tokens=self.num_soft_tokens,
            backend_name="mlx",
        )
        self.assertEqual(q_soft_init.shape, (self.num_soft_tokens, self.d_model))
        q_norms = np.linalg.norm(q_soft_init, axis=-1)
        self.assertLess(float(np.max(np.abs(q_norms - q_r0))), 1e-3)
        self.assertLess(abs(q_r0 - self.expected_r0), 0.25)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_in_manifold_init(self) -> None:
        model = self._build_torch_causal_lm()
        soft_init, r_0 = initialize_in_manifold_soft_prompt(
            model=model,
            tokenizer=self.tokenizer,
            logic_data=self.logic_data,
            num_soft_tokens=self.num_soft_tokens,
            backend_name="torch",
        )
        self.assertEqual(soft_init.shape, (self.num_soft_tokens, self.d_model))
        self.assertAlmostEqual(r_0, self.expected_r0, places=5)
        row_norms = np.linalg.norm(soft_init, axis=-1)
        self.assertLess(float(np.max(np.abs(row_norms - r_0))), 1e-3)

    @unittest.skipUnless(HAS_MLX, "MLX not installed")
    def test_mlx_stage_a_cache_and_stage_b_compiled_kl_distillation(self) -> None:
        import mlx.core as mx
        import mlx.utils as mx_utils
        from pipeline.backends import create_backend

        model = self._build_mlx_causal_lm()
        orig_embed_ref = get_embed_tokens(model)
        before_snapshot = {
            k: np.array(v, dtype=np.float32, copy=True)
            for k, v in mx_utils.tree_flatten(model.parameters())
        }

        backend = create_backend("mlx")
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = run_stage_a_teacher_cache(
                model=model,
                tokenizer=self.tokenizer,
                backend=backend,
                logic_data=self.logic_data,
                output_dir=tmpdir,
                top_k_logits=self.top_k,
                teacher_max_tokens=6,
                teacher_temp=0.0,
                show_progress=False,
            )
            self.assertTrue(os.path.isfile(cache_path))

            reloaded = load_teacher_topk_cache(cache_path)
            self.assertEqual(len(reloaded["records"]), 4)
            self.assertEqual(reloaded["topk_logits"].dtype, np.float16)
            self.assertEqual(reloaded["topk_indices"].dtype, np.int32)
            self.assertEqual(reloaded["top_k"], self.top_k)

            train_res = run_stage_b_student_train(
                model=model,
                tokenizer=self.tokenizer,
                backend_name="mlx",
                cache_path=cache_path,
                output_dir=tmpdir,
                logic_data=self.logic_data,
                num_soft_tokens=self.num_soft_tokens,
                epochs=20,
                lr=5e-2,
                batch_size=4,
                kl_temp=2.0,
                lambda_norm=0.05,
                manifold_band_ratio=0.25,
                loss_type="kl",
                mode="standalone",
                cartridge_name="UnitTestLogicMLX",
                base_model_name="ToyQwen",
                show_progress=False,
            )

            losses = train_res["loss_history"]
            self.assertEqual(len(losses), 20)
            self.assertLess(
                losses[-1],
                losses[0] * 0.85,
                f"MLX KL distillation loss failed to decrease significantly: {losses[0]:.4f} -> {losses[-1]:.4f}",
            )

            # Verify base model weights are 100% unchanged & original embed_tokens is restored
            self.assertIs(get_embed_tokens(model), orig_embed_ref)
            mx.eval(model.parameters())
            after_snapshot = {
                k: np.array(v, dtype=np.float32)
                for k, v in mx_utils.tree_flatten(model.parameters())
            }
            self.assertEqual(set(before_snapshot.keys()), set(after_snapshot.keys()))
            for k in before_snapshot:
                self.assertEqual(
                    float(np.max(np.abs(after_snapshot[k] - before_snapshot[k]))),
                    0.0,
                    f"Frozen MLX parameter '{k}' mutated during Stage B!",
                )

            # Verify trained soft_prompt norms stay anchored near r_0 (within spherical shell band)
            trained_norms = np.linalg.norm(train_res["soft_prompt"], axis=-1)
            self.assertTrue(
                np.all(np.abs(trained_norms - train_res["r_0"]) < 0.35 * train_res["r_0"]),
                f"Soft prompt drifted off manifold sphere r_0={train_res['r_0']:.3f}: {trained_norms}",
            )

            # Verify exported logic_prompt.safetensors + manifest.json loads cleanly via load_cartridge_bundle
            bundle = load_cartridge_bundle(tmpdir)
            self.assertEqual(bundle.version, "2.0")
            self.assertIsNotNone(bundle.logic_prompt)
            self.assertEqual(bundle.logic_prompt.shape, (self.num_soft_tokens, self.d_model))
            self.assertLess(
                float(np.max(np.abs(bundle.logic_prompt - train_res["soft_prompt"]))), 1e-6
            )
            self.assertEqual(bundle.manifest["logic"]["trained_via"], "kl_distillation")
            self.assertAlmostEqual(bundle.manifest["logic"]["manifold_band_ratio"], 0.25, places=5)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
    def test_torch_stage_a_cache_cross_backend_reload_and_stage_b_kl_distillation(self) -> None:
        from pipeline.backends import create_backend

        model = self._build_torch_causal_lm()
        orig_embed_ref = get_embed_tokens(model)
        before_snapshot = {
            name: param.detach().cpu().numpy().copy()
            for name, param in model.named_parameters()
        }

        backend = create_backend("torch")
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = run_stage_a_teacher_cache(
                model=model,
                tokenizer=self.tokenizer,
                backend=backend,
                logic_data=self.logic_data,
                output_dir=tmpdir,
                top_k_logits=self.top_k,
                teacher_max_tokens=6,
                teacher_temp=0.0,
                show_progress=False,
            )
            self.assertTrue(os.path.isfile(cache_path))

            # If MLX is also available, verify cross-backend cache parity, loss drop & norm anchoring!
            if HAS_MLX:
                mlx_model = self._build_mlx_causal_lm()
                mlx_cross_dir = os.path.join(tmpdir, "mlx_from_torch_cache")
                cross_res = run_stage_b_student_train(
                    model=mlx_model,
                    tokenizer=self.tokenizer,
                    backend_name="mlx",
                    cache_path=cache_path,
                    output_dir=mlx_cross_dir,
                    logic_data=self.logic_data,
                    num_soft_tokens=self.num_soft_tokens,
                    epochs=15,
                    lr=5e-2,
                    batch_size=4,
                    kl_temp=2.0,
                    lambda_norm=0.05,
                    manifold_band_ratio=0.25,
                    show_progress=False,
                )
                self.assertLess(cross_res["loss_history"][-1], cross_res["loss_history"][0] * 0.9)
                cross_norms = np.linalg.norm(cross_res["soft_prompt"], axis=-1)
                self.assertTrue(
                    np.all(np.abs(cross_norms - cross_res["r_0"]) < 0.35 * cross_res["r_0"]),
                    f"Cross-backend MLX soft prompt drifted off r_0={cross_res['r_0']:.3f}: {cross_norms}",
                )

            train_res = run_stage_b_student_train(
                model=model,
                tokenizer=self.tokenizer,
                backend_name="torch",
                cache_path=cache_path,
                output_dir=tmpdir,
                logic_data=self.logic_data,
                num_soft_tokens=self.num_soft_tokens,
                epochs=20,
                lr=5e-2,
                batch_size=4,
                kl_temp=2.0,
                lambda_norm=0.05,
                manifold_band_ratio=0.25,
                loss_type="kl",
                mode="standalone",
                cartridge_name="UnitTestLogicTorch",
                base_model_name="ToyQwen",
                show_progress=False,
            )

            losses = train_res["loss_history"]
            self.assertEqual(len(losses), 20)
            self.assertLess(
                losses[-1],
                losses[0] * 0.85,
                f"Torch KL distillation loss failed to decrease significantly: {losses[0]:.4f} -> {losses[-1]:.4f}",
            )

            # Verify base model weights are 100% unchanged & original embed_tokens is restored
            self.assertIs(get_embed_tokens(model), orig_embed_ref)
            after_snapshot = {
                name: param.detach().cpu().numpy()
                for name, param in model.named_parameters()
            }
            self.assertEqual(set(before_snapshot.keys()), set(after_snapshot.keys()))
            for name in before_snapshot:
                self.assertEqual(
                    float(np.max(np.abs(after_snapshot[name] - before_snapshot[name]))),
                    0.0,
                    f"Frozen Torch parameter '{name}' mutated during Stage B!",
                )

            # Verify trained soft_prompt norms stay anchored near r_0 (within spherical shell band)
            trained_norms = np.linalg.norm(train_res["soft_prompt"], axis=-1)
            self.assertTrue(
                np.all(np.abs(trained_norms - train_res["r_0"]) < 0.35 * train_res["r_0"]),
                f"Soft prompt drifted off manifold sphere r_0={train_res['r_0']:.3f}: {trained_norms}",
            )

            # Verify exported logic_prompt.safetensors + manifest.json loads cleanly via load_cartridge_bundle
            bundle = load_cartridge_bundle(tmpdir)
            self.assertEqual(bundle.version, "2.0")
            self.assertIsNotNone(bundle.logic_prompt)
            self.assertEqual(bundle.logic_prompt.shape, (self.num_soft_tokens, self.d_model))
            self.assertLess(
                float(np.max(np.abs(bundle.logic_prompt - train_res["soft_prompt"]))), 1e-6
            )
            self.assertEqual(bundle.manifest["logic"]["trained_via"], "kl_distillation")
            self.assertAlmostEqual(bundle.manifest["logic"]["manifold_band_ratio"], 0.25, places=5)


if __name__ == "__main__":
    unittest.main()
