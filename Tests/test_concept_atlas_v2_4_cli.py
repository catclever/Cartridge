"""
Phase 2 Integration Tests for Task #035: Slot 4 Concepts v2 (`concept_atlas_v2_4`)
across `config.yaml`, `evaluate.py`, `forge.py`, `player.py`, `play.py`, and `compare.py`.

Covers:
  1. `config.yaml` `forge.slot4_concepts` defaults parsing (both YAML loader & `forge._resolve_forge_defaults`).
  2. `evaluate.py` `compute_pre_assistant_perplexity_gate` (dormant 0 false triggers + active Pre-Assistant
     co-spliced PPL check + `compute_perplexity_gate` attachment + `_describe_architecture` formatting).
  3. `forge.py` `--slots concepts` end-to-end compilation (`ConceptCapsulePack` -> `ConceptAtlasV2Config` ->
     `concepts/concept_atlas_v2.safetensors` + `manifest.json["concepts"]["format"] == "concept_atlas_v2_4"`),
     `--skip_concept_compile`, zero-model `--skip_gate` backward compatibility, and CLI flag parsing.
  4. `CartridgePlayer` single & multi-pack `--concept_atlas` mounting, stage 0 support, `/concepts persona`,
     `/concepts router`, `/concepts 1hop`, `/concepts stage`, `/concepts explain` provenance output formatting,
     `/concepts mount|unmount|on|off`, and `/clear` focus state reset.
  5. `play.py` & `compare.py` CLI argument parsers and cartridge override propagation for all new flags.
"""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

HAS_TORCH = importlib.util.find_spec("torch") is not None

import compare as compare_mod  # noqa: E402
import play as play_mod  # noqa: E402
from pipeline.backends.torch_backend import TorchBackend  # noqa: E402
from pipeline.evaluate import (  # noqa: E402
    _describe_architecture,
    compute_perplexity_gate,
    compute_pre_assistant_perplexity_gate,
)
from pipeline.forge import (  # noqa: E402
    _resolve_forge_defaults,
    build_arg_parser as build_forge_arg_parser,
    forge_cartridge,
)
from pipeline.libs.config_loader import load_pipeline_config  # noqa: E402
from pipeline.miners.capsules.atlas_assembler import compile_concept_atlas_v2  # noqa: E402
from pipeline.miners.capsules.schema import AtomicCapsuleSpec, ConceptCapsulePack  # noqa: E402
from pipeline.miners.faceted_concepts import (  # noqa: E402
    ConceptEntityCore,
    FacetedConceptConfig,
)
from pipeline.runtime.bundle_io import (  # noqa: E402
    CartridgeRuntimeConfig,
    load_cartridge_bundle,
    write_cartridge_bundle_files,
)
from pipeline.runtime.concept_atlas_v2 import (  # noqa: E402
    CONCEPT_ATLAS_V2_FORMAT_ID,
    LEGAL_CONCEPT_V2_ONE_HOP_MODES,
    LEGAL_CONCEPT_V2_ROUTER_MODES,
    ConceptAtlasV2Config,
    save_concept_atlas_v2_safetensors,
)
from pipeline.runtime.player import CartridgePlayer  # noqa: E402


def _resolve_config_yaml_path() -> str:
    return os.path.join(_REPO_ROOT, "pipeline", "config.yaml")


class _ToyChatTokenizer:
    """Deterministic ChatML tokenizer supporting `apply_chat_template`, `encode`, and `decode`."""

    IM_START_ID = 1001
    IM_END_ID = 1002
    USER_ID = 1003
    ASSISTANT_ID = 1004
    PAD_ID = 0
    EOS_ID = 1002
    chat_template = "chatml"

    def __init__(self) -> None:
        self.pad_token_id = self.PAD_ID
        self.eos_token_id = self.EOS_ID
        self.bos_token_id = None
        self.unk_token_id = 1
        self.all_special_ids = [self.PAD_ID, self.IM_START_ID, self.IM_END_ID]
        self._tok2id = {
            "<|im_start|>": self.IM_START_ID,
            "<|im_end|>": self.IM_END_ID,
            "user": self.USER_ID,
            "assistant": self.ASSISTANT_ID,
            "<pad>": self.PAD_ID,
        }
        self._id2tok = {v: k for k, v in self._tok2id.items()}
        self._char_to_id: Dict[str, int] = {}
        self._id_to_char: Dict[int, str] = {}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, self.unk_token_id)

    def _char_id(self, ch: str) -> int:
        cid = self._char_to_id.get(ch)
        if cid is None:
            cid = 10 + (ord(ch) % 450)
            self._char_to_id[ch] = cid
            self._id_to_char.setdefault(cid, ch)
        return cid

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> Any:
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        rendered = "".join(parts)
        if tokenize:
            return self.encode(rendered, add_special_tokens=False)
        return rendered

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        s = str(text or "")
        if s in self._tok2id:
            return [self._tok2id[s]]
        out: List[int] = []
        i = 0
        n = len(s)
        while i < n:
            if s.startswith("<|im_start|>user\n", i):
                out.extend([self.IM_START_ID, self.USER_ID])
                i += len("<|im_start|>user\n")
            elif s.startswith("<|im_start|>assistant\n", i):
                out.extend([self.IM_START_ID, self.ASSISTANT_ID])
                i += len("<|im_start|>assistant\n")
            elif s.startswith("<|im_start|>", i):
                out.append(self.IM_START_ID)
                i += len("<|im_start|>")
            elif s.startswith("<|im_end|>\n", i):
                out.append(self.IM_END_ID)
                i += len("<|im_end|>\n")
            elif s.startswith("<|im_end|>", i):
                out.append(self.IM_END_ID)
                i += len("<|im_end|>")
            else:
                out.append(self._char_id(s[i]))
                i += 1
        return out

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        parts: List[str] = []
        for tid in ids:
            t = int(tid)
            if t in self._id2tok:
                if not skip_special_tokens:
                    parts.append(self._id2tok[t])
            else:
                parts.append(self._id_to_char.get(t, "x"))
        return "".join(parts)


def _build_toy_torch_causal_lm(
    vocab_size: int = 1200,
    d_model: int = 24,
    num_layers: int = 4,
    seed: int = 91,
) -> Any:
    """Minimal Torch CausalLM with `model.embed_tokens`, `model.layers`, `lm_head`, and `generate`."""
    import torch
    import torch.nn as nn

    g = torch.Generator().manual_seed(seed)

    class _ToyAttn(nn.Module):
        def forward(self, x: torch.Tensor, attention_mask: Any = None) -> torch.Tensor:
            return x

    class _ToyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _ToyAttn()
            self.proj = nn.Linear(d_model, d_model)
            with torch.no_grad():
                self.proj.weight.copy_(
                    torch.randn((d_model, d_model), generator=g) * (0.2 / np.sqrt(d_model))
                )
                self.proj.bias.zero_()

        def forward(self, x: torch.Tensor, attention_mask: Any = None) -> torch.Tensor:
            h = self.self_attn(x, attention_mask=attention_mask)
            return h + 0.05 * torch.tanh(self.proj(h))

    class _ToyInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, d_model)
            with torch.no_grad():
                self.embed_tokens.weight.copy_(torch.randn((vocab_size, d_model), generator=g) * 0.25)
            self.layers = nn.ModuleList([_ToyLayer() for _ in range(num_layers)])

    class _ToyLMOutput:
        def __init__(self, logits: torch.Tensor) -> None:
            self.logits = logits

    class _ToyCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(
                hidden_size=d_model,
                num_hidden_layers=num_layers,
                vocab_size=vocab_size,
            )
            self.model = _ToyInner()
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(
                    torch.randn((vocab_size, d_model), generator=g) * (0.15 / np.sqrt(d_model))
                )

        def forward(
            self,
            input_ids: Optional[torch.Tensor] = None,
            inputs_embeds: Optional[torch.Tensor] = None,
            attention_mask: Any = None,
            **kwargs: Any,
        ) -> _ToyLMOutput:
            if inputs_embeds is not None:
                h = inputs_embeds
            else:
                assert input_ids is not None
                h = self.model.embed_tokens(input_ids)
            for lyr in self.model.layers:
                h = lyr(h, attention_mask=attention_mask)
            return _ToyLMOutput(self.lm_head(h))

        def generate(
            self,
            input_ids: torch.Tensor,
            max_new_tokens: int = 4,
            **kwargs: Any,
        ) -> torch.Tensor:
            seq = input_ids
            with torch.no_grad():
                for _ in range(max(1, int(max_new_tokens))):
                    out = self.forward(input_ids=seq)
                    nxt = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                    seq = torch.cat([seq, nxt], dim=1)
            return seq

    m = _ToyCausalLM()
    m.eval()
    return m


def _make_sample_packs() -> Tuple[ConceptCapsulePack, ConceptCapsulePack]:
    wb = ConceptCapsulePack(
        pack_id="lp_world_base",
        world_id="little_prince_v2",
        capsules=[
            AtomicCapsuleSpec(
                capsule_id="rose_b612",
                title="B612玫瑰玻璃罩",
                text="小王子在B612星球每天细心照料玫瑰玻璃罩里的花朵，并常去沙漠古井寻找甘甜泉水。",
                source_pack="world_base",
                granularity="detail",
                min_stage=0,
                max_stage=4,
                perspective="objective",
                perspective_topic_key="rose_truth",
                afterglow_impulse={"warmth": 0.6},
            ),
            AtomicCapsuleSpec(
                capsule_id="desert_well",
                title="沙漠古井",
                text="沙漠古井的泉水像星空赠予旅人的礼物，在清晨发出清脆的辘轳声响。",
                source_pack="world_base",
                granularity="detail",
                min_stage=0,
                max_stage=4,
                perspective="objective",
            ),
        ],
    )
    ov = ConceptCapsulePack(
        pack_id="lp_persona_overlay",
        world_id="little_prince_v2",
        capsules=[
            AtomicCapsuleSpec(
                capsule_id="rose_b612_lp",
                title="小王子眼中的那朵花",
                text="小王子笃信自己亲手照料的那朵花在全宇宙中独一无二，值得用一生去守候。",
                source_pack="character_private",
                granularity="detail",
                min_stage=0,
                max_stage=2,
                perspective="subjective:little_prince",
                perspective_topic_key="rose_truth",
                afterglow_impulse={"warmth": 0.9},
            ),
        ],
        metadata={"target_topic_links": {"rose_b612": "rose_truth"}},
    )
    return wb, ov


_TEST_MOOD_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("今天上午下了阵小雨，空气湿润了许多。", "今天上午是不是下了小雨？"),
    ("社区图书馆周一闭馆整理书架。", "社区图书馆周一是不是闭馆？"),
    ("手冲咖啡水温通常控制在九十度左右。", "手冲咖啡一般用多少度的水？"),
)
_TEST_SECULAR_NEGS: Tuple[str, ...] = (
    "国家统计局公布了第三季度居民消费价格指数环比变化。",
    "浏览器引擎优化了页面重排调度算法与长列表滚动帧率。",
    "高校实验室新购置的质谱仪完成校准验收并开放预约。",
)


class TestConfigSlot4Concepts(unittest.TestCase):
    """Test 1: `config.yaml` `forge.slot4_concepts` defaults parsing."""

    def test_config_yaml_and_forge_defaults_parse_slot4_concepts(self) -> None:
        cfg_path = _resolve_config_yaml_path()
        raw_cfg = load_pipeline_config(cfg_path)
        self.assertIn("forge", raw_cfg)
        s4 = raw_cfg["forge"]["slot4_concepts"]
        self.assertEqual(s4["probe_layers"], [12, 15, 18, 20, 22, 24])
        self.assertEqual(s4["fusion_layers"], [18, 22])
        self.assertEqual(s4["router_mode"], "dual_mood_centered")
        self.assertEqual(s4["one_hop_mode"], "semantic_gated_1hop")
        self.assertEqual(s4["max_active_capsules"], 3)
        self.assertEqual(s4["max_total_capsule_tokens"], 240)
        self.assertIsNone(s4["fade_start_step"])
        self.assertTrue(s4["compile_atlas"])

        forge_defs = _resolve_forge_defaults(cfg_path, "zh")
        self.assertEqual(forge_defs["slot4_concepts"], s4)


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestEvaluatePreAssistantPPLGateAndArch(unittest.TestCase):
    """Test 2: `compute_pre_assistant_perplexity_gate` & `_describe_architecture`."""

    def test_pre_assistant_ppl_gate_dormant_active_and_arch_label(self) -> None:
        tok = _ToyChatTokenizer()
        model = _build_toy_torch_causal_lm(d_model=24, num_layers=4, seed=101)
        backend = TorchBackend(precision="fp32", device_map="cpu")
        wb, ov = _make_sample_packs()

        atlas = compile_concept_atlas_v2(
            backend,
            model,
            tok,
            [wb, ov],
            model_repo="toy/qwen",
            probe_layers=(1, 3),
            default_fusion_layers=(1, 3),
            mood_pairs=_TEST_MOOD_PAIRS,
            secular_negatives=_TEST_SECULAR_NEGS,
        )
        # Keep Fisher bias high so neutral WMT21 passages stay strictly dormant (0 false triggers)
        for lyr in atlas.probe_layers:
            atlas.world_bias_dual[lyr] = 5.0
            atlas.sim_deadzone_dual[lyr] = 0.95

        cfg = CartridgeRuntimeConfig(
            name="ToyAtlasV24",
            version="2.4",
            base_model="toy/qwen",
            concept_atlas=atlas,
            concept_atlas_enabled=True,
        )

        # 1. `_describe_architecture` formatting
        arch_str = _describe_architecture(cfg)
        self.assertIn("ConceptAtlas v2.4 (3 capsules", arch_str)
        self.assertIn("router=dual_mood_centered", arch_str)
        self.assertIn("1hop=semantic_gated_1hop", arch_str)
        self.assertIn("fade=None", arch_str)

        wmt_passages = [
            "国家统计局公布了第三季度居民消费价格指数与工业生产者出厂价格环比变化。",
            "市政供水管道完成老旧铸铁管网更换后，片区水压稳定性显著提升。",
        ]

        # 2. Direct `compute_pre_assistant_perplexity_gate` with both dormant & active-mounted checks
        pre_gate = compute_pre_assistant_perplexity_gate(
            backend,
            model,
            tok,
            wmt_passages,
            cfg,
            max_ppl_ratio=1.25,
            force_active_check=True,
        )
        self.assertEqual(pre_gate["boundary"], "pre_assistant_header")
        self.assertEqual(pre_gate["num_passages"], 2)
        self.assertGreater(pre_gate["valid_tokens"], 0)
        self.assertEqual(pre_gate["false_triggers"], 0)
        self.assertEqual(pre_gate["false_trigger_rate"], 0.0)
        self.assertAlmostEqual(pre_gate["ppl_ratio"], 1.0, places=5)
        self.assertTrue(pre_gate["dormant_passed"])
        self.assertIsNotNone(pre_gate["active_mounted_check"])
        act_chk = pre_gate["active_mounted_check"]
        self.assertEqual(act_chk["forced_capsule_ids"], [atlas.entries[0].capsule.capsule_id])
        self.assertGreater(act_chk["valid_tokens"], 0)
        self.assertLessEqual(act_chk["ppl_ratio"], 1.25)
        self.assertTrue(act_chk["passed_gate"])
        self.assertTrue(pre_gate["passed_gate"])

        # 3. `compute_perplexity_gate` preserves legacy keys AND attaches `pre_assistant_concept_gate`
        ppl_res = compute_perplexity_gate(
            backend,
            model,
            tok,
            wmt_passages,
            cartridge=cfg,
            max_ppl_ratio=1.25,
        )
        for key in ("clean_ppl", "steered_ppl", "ppl_ratio", "passed_gate", "valid_tokens"):
            self.assertIn(key, ppl_res)
        self.assertIn("pre_assistant_concept_gate", ppl_res)
        self.assertEqual(ppl_res["pre_assistant_concept_gate"]["false_triggers"], 0)
        self.assertTrue(ppl_res["passed_gate"])


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestForgeConceptAtlasV2Integration(unittest.TestCase):
    """Test 3: `forge.py` `--slots concepts` compilation, `--skip_concept_compile`, and CLI flags."""

    def test_forge_cli_flags_parsing(self) -> None:
        parser = build_forge_arg_parser()
        args = parser.parse_args(
            [
                "--book",
                "demo.txt",
                "--output_dir",
                "/tmp/out_card",
                "--slots",
                "concepts",
                "--skip_concept_compile",
                "--concept_router",
                "zero_human_view_aligned",
                "--concept_1hop",
                "no_hop",
                "--concept_probe_layers",
                "12,18,22",
            ]
        )
        self.assertTrue(args.skip_concept_compile)
        self.assertEqual(args.concept_router, "zero_human_view_aligned")
        self.assertEqual(args.concept_1hop, "no_hop")
        self.assertEqual(args.concept_probe_layers, "12,18,22")

    def test_forge_concepts_e2e_compile_and_skip_compile_and_zero_model_compat(self) -> None:
        tok = _ToyChatTokenizer()
        model = _build_toy_torch_causal_lm(d_model=24, num_layers=4, seed=202)
        backend = TorchBackend(precision="fp32", device_map="cpu")
        wb, _ = _make_sample_packs()
        cfg_path = _resolve_config_yaml_path()

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = os.path.join(tmpdir, "book.txt")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write("小王子照料B612玫瑰玻璃罩，并在沙漠古井旁听见辘轳声响。")

            # 1. End-to-end compile with model + factory gate (includes pre_assistant_concept_gate)
            out_compiled = os.path.join(tmpdir, "card_compiled")
            res = forge_cartridge(
                book=book_path,
                name="LP_Atlas_V24",
                output_dir=out_compiled,
                slots="concepts",
                language="zh",
                backend=backend,
                model_path="Qwen/Qwen3-8B",
                precision="bf16",
                capsule_pack=wb,
                concept_router="zero_human_view_aligned",
                concept_1hop="no_hop",
                concept_probe_layers="1,3",
                config_path=cfg_path,
                model=model,
                tokenizer=tok,
                gate_prompts=[
                    "国家统计局公布了第三季度居民消费价格指数环比变化。",
                    "浏览器引擎优化了页面重排调度算法。",
                ],
                ppl_texts=[
                    "国家统计局公布了第三季度居民消费价格指数环比变化。",
                    "市政供水管道完成老旧铸铁管网更换后水压更加稳定。",
                ],
                max_rep4=1.0,
            )
            self.assertEqual(res["status"], "forged")
            self.assertTrue(res["concepts_atlas_compiled"])
            self.assertTrue(os.path.isfile(os.path.join(out_compiled, "concepts", "concept_atlas_v2.safetensors")))
            self.assertTrue(os.path.isfile(os.path.join(out_compiled, "concepts", "concept_atlas_v2_config.json")))
            self.assertTrue(os.path.isfile(os.path.join(out_compiled, "concepts", "capsules.jsonl")))

            with open(os.path.join(out_compiled, "manifest.json"), "r", encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertEqual(manifest["concepts"]["format"], CONCEPT_ATLAS_V2_FORMAT_ID)
            self.assertEqual(manifest["concepts"]["default_router_mode"], "zero_human_view_aligned")
            self.assertEqual(manifest["concepts"]["one_hop_policy"]["mode"], "no_hop")
            self.assertEqual(manifest["concepts"]["probe_layers"], [1, 3])
            self.assertEqual(manifest["concepts"]["capsules_file"], "concepts/capsules.jsonl")

            reloaded = load_cartridge_bundle(out_compiled)
            self.assertIsNotNone(reloaded.concept_atlas)
            self.assertIsNotNone(reloaded.capsule_pack)
            self.assertEqual(reloaded.concept_atlas.num_capsules, 2)
            self.assertEqual(reloaded.concept_atlas.default_router_mode, "zero_human_view_aligned")
            self.assertEqual(reloaded.concept_atlas.one_hop_policy.mode, "no_hop")

            # Verify Pre-Assistant PPL gate was executed & recorded in assembly_report.json
            self.assertIsNotNone(res["factory_gate"])
            self.assertIsNotNone(res["factory_gate"]["pre_assistant_concept_gate"])
            self.assertTrue(res["factory_gate"]["pre_assistant_concept_gate"]["passed_gate"])

            # 2. `--skip_concept_compile` skips compilation even when model is supplied
            out_skip = os.path.join(tmpdir, "card_skip_compile")
            res_skip = forge_cartridge(
                book=book_path,
                name="LP_SkipCompile",
                output_dir=out_skip,
                slots="concepts",
                language="zh",
                backend=backend,
                model_path="Qwen/Qwen3-8B",
                precision="bf16",
                capsule_pack=wb,
                skip_concept_compile=True,
                skip_gate=True,
                config_path=cfg_path,
                model=model,
                tokenizer=tok,
            )
            self.assertFalse(res_skip["concepts_atlas_compiled"])
            self.assertFalse(os.path.exists(os.path.join(out_skip, "concepts", "concept_atlas_v2.safetensors")))
            self.assertTrue(os.path.isfile(os.path.join(out_skip, "concepts", "capsules.jsonl")))
            reloaded_skip = load_cartridge_bundle(out_skip)
            self.assertIsNone(reloaded_skip.concept_atlas)
            self.assertIsNotNone(reloaded_skip.capsule_pack)

            # 3. `--skip_gate` + `--slots concepts` without model MUST NOT invoke `create_backend`
            out_nomodel = os.path.join(tmpdir, "card_no_model")
            with patch("pipeline.forge.create_backend", side_effect=AssertionError("Model must NOT load!")):
                res_nm = forge_cartridge(
                    book=book_path,
                    name="LP_NoModel",
                    output_dir=out_nomodel,
                    slots="concepts",
                    language="zh",
                    capsule_pack=wb,
                    skip_gate=True,
                    config_path=cfg_path,
                )
            self.assertFalse(res_nm["concepts_atlas_compiled"])
            self.assertIsNotNone(load_cartridge_bundle(out_nomodel).capsule_pack)


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestPlayerPlayCompareConceptAtlasV2(unittest.TestCase):
    """Test 4 & 5: `CartridgePlayer`, `/concepts` REPL, `play.py`, and `compare.py` CLI."""

    def test_player_multipack_mount_controls_explain_and_repl(self) -> None:
        tok = _ToyChatTokenizer()
        model = _build_toy_torch_causal_lm(d_model=24, num_layers=4, seed=303)
        backend = TorchBackend(precision="fp32", device_map="cpu")
        wb, ov = _make_sample_packs()

        atlas_wb = compile_concept_atlas_v2(
            backend,
            model,
            tok,
            wb,
            model_repo="toy/qwen",
            probe_layers=(1, 3),
            default_fusion_layers=(1, 3),
            mood_pairs=_TEST_MOOD_PAIRS,
            secular_negatives=_TEST_SECULAR_NEGS,
        )
        atlas_ov = compile_concept_atlas_v2(
            backend,
            model,
            tok,
            ov,
            model_repo="toy/qwen",
            probe_layers=(1, 3),
            default_fusion_layers=(1, 3),
            mood_pairs=_TEST_MOOD_PAIRS,
            secular_negatives=_TEST_SECULAR_NEGS,
        )
        # Lower world_bias & deadzone on random toy model so activation triggers deterministically
        for a in (atlas_wb, atlas_ov):
            for lyr in a.probe_layers:
                a.world_bias_dual[lyr] = -5.0
                a.sim_deadzone_dual[lyr] = -1.0
                a.world_bias_raw[lyr] = -5.0
                a.sim_deadzone_raw[lyr] = -1.0

        with tempfile.TemporaryDirectory() as tmpdir:
            st_wb, _ = save_concept_atlas_v2_safetensors(
                Path(tmpdir) / "wb" / "concept_atlas_v2.safetensors", atlas_wb
            )
            st_ov, _ = save_concept_atlas_v2_safetensors(
                Path(tmpdir) / "ov" / "concept_atlas_v2.safetensors", atlas_ov
            )

            # 1. Multi-pack mount via comma-separated string + stage=0 + persona="little_prince"
            player = CartridgePlayer(
                model=model,
                tokenizer=tok,
                backend="torch",
                precision="fp32",
                instruct_mode="true",
                concept_atlas_path=f"{st_wb},{st_ov}",
                concept_stage=0,
                concept_persona="little_prince",
                concept_router_mode="dual_mood_centered",
                concept_1hop_mode="semantic_gated_1hop",
                max_tokens=3,
                temperature=0.0,
                quiet=True,
                auto_chassis_gearbox=False,
            )
            self.assertIsNone(player.cartridge)
            self.assertEqual(player.concept_stage, 0)
            self.assertEqual(player.concept_persona, "little_prince")
            self.assertIn("ConceptAtlas v2.4 Standalone Active", player.format_cartridge_info())
            self.assertEqual(player._active_concept_atlas().num_capsules, 3)

            # Live generation triggers Fix #3 Co-Pull (`rose_b612_lp` does NOT mention `玫瑰玻璃罩`,
            # so `_apply_copull` pulls it via `perspective_topic_key="rose_truth"` and overrides `rose_b612`)
            _ = player.generate("为什么玫瑰玻璃罩需要挡风？")
            tel = player.get_last_concept_atlas_telemetry()
            self.assertTrue(tel["capsule_active"])
            self.assertIn("rose_b612_lp", tel["co_pulled_ids"])
            self.assertIn("rose_b612", tel["overridden_objective_ids"])
            self.assertIn("rose_b612_lp", tel["final_capsule_ids"])
            self.assertIn("rose_b612_lp", tel["focus_slots"])

            # Verify `load_cartridge` auto-mounts `cfg.concept_atlas` and resets focus state on swap
            bundle_dir = os.path.join(tmpdir, "auto_mount_cart")
            merged_for_cart = copy.deepcopy(player._active_concept_atlas())
            cart_cfg = CartridgeRuntimeConfig(
                name="AutoMountAtlas",
                version="2.4",
                base_model="toy/qwen",
                concept_atlas=merged_for_cart,
                concept_persona="little_prince",
                concept_stage=0,
            )
            write_cartridge_bundle_files(bundle_dir, cart_cfg, verify_reload=True)
            player.load_cartridge(bundle_dir)
            self.assertIsNotNone(player._active_concept_atlas())
            self.assertEqual(player._active_concept_atlas().num_capsules, 3)
            self.assertFalse(player.get_last_concept_atlas_telemetry()["capsule_active"])

            # Re-trigger a turn so REPL `/concepts explain` shows live provenance
            _ = player.generate("为什么玫瑰玻璃罩需要挡风？")
            tel = player.get_last_concept_atlas_telemetry()
            self.assertTrue(tel["capsule_active"])

            # Verify live explain panel contains all required provenance fields
            panel = player.format_concept_explain_panel(tel)
            for expected_tok in (
                "world_prob=",
                "sim_deadzone=",
                "router=dual_mood_centered",
                "matched_terms=",
                "pool_ids=",
                "co_pulled_ids=",
                "title_exact_boosted_ids=",
                "idf_boosted_ids=",
                "overridden_objective_ids=",
                "suppressed_overview_ids=",
                "absorbed_child_ids=",
                "absorbed_duplicate_ids=",
                "mmr_coverage_exempt_ids=",
                "primary_ids=",
                "followed_1hop_ids=",
                "final_ids=",
                "focus_slots=",
                "tokens=",
                "latency_ms=",
                "ACTIVE",
            ):
                self.assertIn(expected_tok, panel)

            # Verify dormant panel rendering
            dormant_panel = player.format_concept_explain_panel(
                {
                    "capsule_active": False,
                    "short_circuited": True,
                    "short_circuit_reason": "tech_veto",
                    "world_prob": 0.0,
                    "sim_deadzone": 0.35,
                }
            )
            self.assertIn("DORMANT", dormant_panel)
            self.assertIn("tech_veto", dormant_panel)

            # 2. REPL `/concepts` commands & `/clear` focus state reset
            buf = io.StringIO()
            with patch(
                "builtins.input",
                side_effect=[
                    "/concepts stats",
                    "/concepts explain",
                    "/concepts persona snape",
                    "/concepts router zero_human_view_aligned",
                    "/concepts 1hop no_hop",
                    "/concepts stage 2",
                    "/concepts off",
                    "/concepts on",
                    "/concepts stage all",
                    "/concepts persona none",
                    "/concepts router default",
                    "/concepts 1hop default",
                    "/clear",
                    "/concepts unmount",
                    f"/concepts mount {st_wb}",
                    "/exit",
                ],
            ):
                with redirect_stdout(buf):
                    player.chat_loop()

            out_txt = buf.getvalue()
            self.assertIn(CONCEPT_ATLAS_V2_FORMAT_ID, out_txt)
            self.assertIn("ConceptAtlas v2.4 Provenance", out_txt)
            self.assertIn("Concept persona set to snape", out_txt)
            self.assertIn("Concept router set to zero_human_view_aligned", out_txt)
            self.assertIn("Concept 1hop mode set to no_hop", out_txt)
            self.assertIn("Concept stage set to 2", out_txt)
            self.assertIn("ConceptAtlas v2.4 set to OFF", out_txt)
            self.assertIn("ConceptAtlas v2.4 set to ON", out_txt)
            self.assertIn("Concept stage set to all", out_txt)
            self.assertIn("Concept persona set to none", out_txt)
            self.assertIn("Concept router set to default", out_txt)
            self.assertIn("Concept 1hop mode set to default", out_txt)
            self.assertIn("ConceptAtlas v2.4 unmounted", out_txt)
            self.assertIn("Mounted ConceptAtlas v2.4", out_txt)

            # `/clear` + re-mount reset backend focus slots cleanly
            self.assertFalse(player.get_last_concept_atlas_telemetry()["capsule_active"])
            self.assertEqual(player._active_concept_atlas().num_capsules, 2)

            # 3. Legacy FacetedConceptConfig-only still enforces stage >= 1
            legacy_fc = FacetedConceptConfig(
                pack_id="legacy_only",
                entities={"g": ConceptEntityCore("g", ["George"], "Twin.")},
                facets=[],
            )
            player.unmount_concept_atlas()
            player.mount_faceted_concepts(legacy_fc)
            with self.assertRaises(ValueError):
                player.set_concept_stage(0)

    def test_play_and_compare_cli_parsers_and_overrides(self) -> None:
        # 1. `play.py` CLI parser
        p_parser = play_mod.build_arg_parser()
        p_args = p_parser.parse_args(
            [
                "--concept_atlas",
                "/tmp/a.safetensors",
                "--concept_atlas",
                "/tmp/b.safetensors",
                "--concept_stage",
                "0",
                "--concept_persona",
                "little_prince",
                "--concept_router",
                "dual_mood_centered",
                "--concept_1hop",
                "semantic_gated_1hop",
                "--no_concepts",
            ]
        )
        self.assertEqual(p_args.concept_atlas, ["/tmp/a.safetensors", "/tmp/b.safetensors"])
        self.assertEqual(p_args.concept_stage, 0)
        self.assertEqual(p_args.concept_persona, "little_prince")
        self.assertEqual(p_args.concept_router, "dual_mood_centered")
        self.assertEqual(p_args.concept_1hop, "semantic_gated_1hop")
        self.assertTrue(p_args.no_concepts)
        self.assertFalse(p_args.no_faceted_concepts)

        # Legacy faceted flags still intact on `play.py`
        p_legacy = p_parser.parse_args(
            [
                "--faceted_concepts",
                "/tmp/fc.safetensors",
                "--concept_stage",
                "4",
                "--concept_top_k",
                "2",
                "--no_faceted_concepts",
            ]
        )
        self.assertEqual(p_legacy.faceted_concepts, "/tmp/fc.safetensors")
        self.assertEqual(p_legacy.concept_stage, 4)
        self.assertEqual(p_legacy.concept_top_k, 2)
        self.assertTrue(p_legacy.no_faceted_concepts)

        # 2. `compare.py` CLI parser & `_apply_concept_overrides`
        c_parser = compare_mod.build_arg_parser()
        c_args = c_parser.parse_args(
            [
                "--cartridge",
                "/tmp/cart_a",
                "--concept_atlas",
                "/tmp/atlas.safetensors",
                "--concept_stage",
                "1",
                "--concept_persona",
                "snape",
                "--concept_router",
                "deep_residual_fusion",
                "--concept_1hop",
                "no_hop",
                "--no_concepts",
            ]
        )
        self.assertEqual(c_args.concept_atlas, ["/tmp/atlas.safetensors"])
        self.assertEqual(c_args.concept_stage, 1)
        self.assertEqual(c_args.concept_persona, "snape")
        self.assertEqual(c_args.concept_router, "deep_residual_fusion")
        self.assertEqual(c_args.concept_1hop, "no_hop")
        self.assertTrue(c_args.no_concepts)

        base_cfg = CartridgeRuntimeConfig(name="BaseCard", version="2.4", base_model="toy/qwen")
        overridden = compare_mod._apply_concept_overrides(base_cfg, c_args)
        self.assertFalse(overridden.concept_atlas_enabled)
        self.assertFalse(overridden.faceted_concepts_enabled)
        self.assertEqual(overridden.concept_stage, 1)
        self.assertEqual(overridden.concept_persona, "snape")
        self.assertEqual(overridden.concept_router_mode, "deep_residual_fusion")
        self.assertEqual(overridden.concept_1hop_mode, "no_hop")


class TestConceptExplainProvenance039(unittest.TestCase):
    """Task #039: Verify `format_concept_explain_panel` renders IDF & MMR exemption provenance."""

    @staticmethod
    def _make_stub_player() -> CartridgePlayer:
        player = CartridgePlayer.__new__(CartridgePlayer)
        player._concept_atlas_cfg = None
        player.cartridge = None
        player.concept_max_tokens = 240
        player.concept_router_mode = "dual_mood_centered"
        player.concept_1hop_mode = "semantic_gated_1hop"
        return player

    def test_explain_panel_renders_top_level_and_absorption_audit_fields(self) -> None:
        player = self._make_stub_player()

        # 1. Top-level telemetry fields
        panel_top = player.format_concept_explain_panel(
            {
                "capsule_active": True,
                "short_circuited": False,
                "world_prob": 0.9123,
                "sim_deadzone": 0.25,
                "co_pulled_ids": ["ov_lp_strap"],
                "title_exact_boosted_ids": ["s4_muzzle"],
                "idf_boosted_ids": ["s4_muzzle_strap", "s4_desert_well"],
                "overridden_objective_ids": ["s4_muzzle"],
                "mmr_coverage_exempt_ids": ["s4_muzzle_strap"],
                "selected_primary_ids": ["ov_lp_strap", "s4_muzzle_strap"],
                "final_capsule_ids": ["ov_lp_strap", "s4_muzzle_strap"],
                "capsule_num_tokens": 110,
                "capsule_text": "sample",
            }
        )
        self.assertIn("Boost/Pull :", panel_top)
        self.assertIn("idf_boosted_ids=['s4_muzzle_strap', 's4_desert_well']", panel_top)
        self.assertIn("Absorption :", panel_top)
        self.assertIn("mmr_coverage_exempt_ids=['s4_muzzle_strap']", panel_top)

        # 2. Fallback to nested `absorption_audit["mmr_coverage_exempt_ids"]` & `explain["idf_boosted_ids"]`
        panel_nested = player.format_concept_explain_panel(
            {
                "capsule_active": True,
                "short_circuited": False,
                "explain": {
                    "idf_boosted_ids": ["c_idf_nested"],
                },
                "absorption_audit": {
                    "overridden_objective_ids": ["c_obj"],
                    "mmr_coverage_exempt_ids": ["c_mmr_audit"],
                },
                "capsule_text": "nested",
            }
        )
        self.assertIn("idf_boosted_ids=['c_idf_nested']", panel_nested)
        self.assertIn("mmr_coverage_exempt_ids=['c_mmr_audit']", panel_nested)


if __name__ == "__main__":
    unittest.main()
