"""
Unit Tests for Cartridge v2.2 Book-to-Bridge Assembler, Packer & Verifier (#012).

Covers:
  1. `BridgeRuleRecipe` JSON round-trip & `type_e` (`anchor_aliases`) / `type_l` validation.
  2. Mocked `LLMClient` book extraction (`extract_bridge_recipes_from_book`) verifying
     `CARTRIDGE_LLM_API_KEY` env/.env loading, chunking, `type_e`/`type_l`, `anchor_aliases`,
     `heldout_2x2`, `consequence_continuations`, and `bridge_id` deduplication.
  3. `PretrainedSAE` mining parity: disjoint `A ∩ B == ∅`, `forbidden_indices` exclusion,
     negative `q85_neutral_pos` preservation (`G = theta - q85`), `d_content_guard`
     auto-inference & `B_delta` rejection, and `apply_b_dec_to_input` False vs True branching.
  4. Projected ISTA `M_pos >= 0` convergence & round-trip into `SynapticBridgeItem` +
     `bridge_verifier` Tier 1 gate parity + `compile_bridge_recipes` end-to-end on toy model.
  5. `bridge_verifier` Tier 1 + Tier 2 counterfactual `Delta-LogProb(C)` + Tier 3 quarantine
     catching defective (`10/01` leaky) bridges, hollow (`gate>0`, `margin_gain<=0`) bridges,
     and entity-leaking bridges, including real toy-model Teacher-Forcing forward passes.
  6. `Slot5BridgePacker` (preserving Slots 1-4 of an existing cartridge while adding Slot 5)
     and `assemble_v2_1_soul_cartridge(bridges=...)` 5-slot round-trip via `load_cartridge_bundle`.
"""

import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import httpx
import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _install_draft_module_aliases() -> None:
    """Bind `*_task_012.py` drafts into canonical `sys.modules` slots pre-merge; no-op post-merge."""
    base_draft = os.path.join(_REPO_ROOT, "pipeline", "backends", "base_task_012.py")
    if not os.path.isfile(base_draft):
        return

    def _load_as(mod_name: str, file_path: str) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    import pipeline  # noqa: F401
    import pipeline.backends as backends_pkg  # noqa: F401

    _load_as("pipeline.backends.base", base_draft)
    _load_as(
        "pipeline.backends.mlx_backend",
        os.path.join(_REPO_ROOT, "pipeline", "backends", "mlx_backend_task_012.py"),
    )
    _load_as(
        "pipeline.backends.torch_backend",
        os.path.join(_REPO_ROOT, "pipeline", "backends", "torch_backend_task_012.py"),
    )
    init_spec = importlib.util.spec_from_file_location(
        "pipeline.backends",
        os.path.join(_REPO_ROOT, "pipeline", "backends", "__init__.py"),
        submodule_search_locations=[os.path.join(_REPO_ROOT, "pipeline", "backends")],
    )
    assert init_spec is not None and init_spec.loader is not None
    reloaded_backends = importlib.util.module_from_spec(init_spec)
    sys.modules["pipeline.backends"] = reloaded_backends
    init_spec.loader.exec_module(reloaded_backends)
    setattr(pipeline, "backends", reloaded_backends)

    _load_as(
        "pipeline.bridge_verifier",
        os.path.join(_REPO_ROOT, "pipeline", "bridge_verifier_task_012.py"),
    )
    _load_as(
        "pipeline.bridge_assembler",
        os.path.join(_REPO_ROOT, "pipeline", "bridge_assembler_task_012.py"),
    )
    _load_as(
        "pipeline.soul_assembler",
        os.path.join(_REPO_ROOT, "pipeline", "soul_assembler_task_012.py"),
    )


_install_draft_module_aliases()

from pipeline.libs.llm_client import EmbeddingClient, LLMClient  # noqa: E402
from pipeline.libs.sae_loader import PretrainedSAE, save_sae_slice_safetensors  # noqa: E402
from pipeline.miners.bridges.bridge_assembler import (  # noqa: E402
    BridgeRuleRecipe,
    Slot5BridgePacker,
    _encode_jumprelu_numpy,
    build_arg_parser,
    build_default_bridge_verifier,
    compile_bridge_recipes,
    extract_bridge_recipes_from_book,
    fit_sparse_synaptic_bridge,
    load_bridge_recipes_json,
    main as assembler_main,
    mine_consequence_slice_with_q85,
    mine_disjoint_upstream_factors,
    save_bridge_recipes_json,
)
from pipeline.miners.bridges.bridge_verifier import (  # noqa: E402
    compute_bridge_seq_gate_np,
    compute_continuation_logprob_and_ppl,
    evaluate_bridge_truth_table_from_acts,
    filter_and_certify_bridges,
    scan_entity_leakage,
    verify_bridge_blind_generation,
    verify_bridge_counterfactual_logprob,
    verify_bridge_truth_table_prefill,
)
from pipeline.miners.soul_assembler import assemble_v2_1_soul_cartridge  # noqa: E402
from pipeline.runtime import (  # noqa: E402
    CartridgeRuntimeConfig,
    LayerSaeSlice,
    SynapticBridgeItem,
    create_backend,
    load_cartridge_bundle,
    load_synaptic_bridge_safetensors,
    save_synaptic_bridge_safetensors,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _check_mlx_runtime() -> bool:
    if importlib.util.find_spec("mlx.core") is None:
        return False
    try:
        import mlx.core as mx

        if hasattr(mx, "metal") and not mx.metal.is_available():
            return False
        arr = mx.array([1.0, 2.0], dtype=mx.float32) + 1.0
        mx.eval(arr)
        return True
    except Exception:
        return False


HAS_MLX_RUNTIME = _check_mlx_runtime()


class ToyBridgeTokenizer:
    vocab_size = 64
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    all_special_ids = [0, 1, 2, 3]
    chat_template = None

    def __init__(self, word_to_ids=None, id_to_text=None):
        self._word_to_ids = word_to_ids or {}
        self._id_to_text = id_to_text or {}

    def encode(self, text: str, add_special_tokens: bool = True):
        if text in self._word_to_ids:
            body = list(self._word_to_ids[text])
        else:
            body = []
            for tok in text.split():
                if tok in self._word_to_ids:
                    body.extend(self._word_to_ids[tok])
                else:
                    body.append(10 + (sum(ord(c) for c in tok) % 20))
            if not body:
                body = [10]
        if add_special_tokens:
            return [self.bos_token_id] + body + [self.eos_token_id]
        return body

    def decode(self, ids, skip_special_tokens: bool = True):
        if len(ids) == 1 and int(ids[0]) in self._id_to_text:
            return self._id_to_text[int(ids[0])]
        parts = []
        for idx in ids:
            tid = int(idx)
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            parts.append(self._id_to_text.get(tid, f"t{tid}"))
        return " ".join(parts)


def _make_torch_toy(embed_weights: np.ndarray, layer_weights):
    import torch
    import torch.nn as nn

    vocab_size, d_model = embed_weights.shape

    class ToyTorchLayer(nn.Module):
        def __init__(self, w_np):
            super().__init__()
            self.linear = nn.Linear(d_model, d_model, bias=False)
            with torch.no_grad():
                self.linear.weight.copy_(torch.from_numpy(w_np))

        def forward(self, x, *args, **kwargs):
            return x + self.linear(x)

    class ToyTorchCausalLM(nn.Module):
        def __init__(self, emb_np, w_list):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
            with torch.no_grad():
                self.model.embed_tokens.weight.copy_(torch.from_numpy(emb_np))
            self.model.layers = nn.ModuleList([ToyTorchLayer(w) for w in w_list])
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.from_numpy(emb_np))

        def forward(self, input_ids):
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            return self.lm_head(h)

    m = ToyTorchCausalLM(embed_weights, layer_weights)
    m.eval()
    return m


def _make_synthetic_sae(
    *,
    d_model: int = 16,
    d_sae: int = 32,
    d_content: int = 0,
    apply_b_dec_to_input: bool = False,
    b_enc_val: float = -0.35,
    theta_val: float = 0.25,
    b_dec_vec: np.ndarray | None = None,
    seed: int = 42,
) -> PretrainedSAE:
    rng = np.random.default_rng(seed)
    w_enc = np.zeros((d_sae, d_model), dtype=np.float32)
    w_dec = np.zeros((d_model, d_sae), dtype=np.float32)
    n_eye = min(d_model, d_sae)
    w_enc[:n_eye, :n_eye] = np.eye(n_eye, dtype=np.float32)
    w_dec[:n_eye, :n_eye] = np.eye(n_eye, dtype=np.float32)
    if d_sae > d_model:
        extra = rng.normal(0.0, 0.2, size=(d_sae - d_model, d_model)).astype(np.float32)
        norms = np.maximum(np.linalg.norm(extra, axis=1, keepdims=True), 1e-6)
        extra /= norms
        w_enc[d_model:, :] = extra
        w_dec[:, d_model:] = extra.T

    b_dec = (
        np.asarray(b_dec_vec, dtype=np.float32)
        if b_dec_vec is not None
        else rng.normal(0.0, 0.2, size=(d_model,)).astype(np.float32)
    )
    return PretrainedSAE(
        W_enc=w_enc,
        W_dec=w_dec,
        b_enc=np.full((d_sae,), b_enc_val, dtype=np.float32),
        b_dec=b_dec,
        threshold=np.full((d_sae,), theta_val, dtype=np.float32),
        sae_type="jumprelu",
        apply_b_dec_to_input=apply_b_dec_to_input,
        d_content=d_content,
    )


class TestGroup1RecipeSchema(unittest.TestCase):
    def test_recipe_json_roundtrip_and_type_validation(self):
        r_e = BridgeRuleRecipe(
            bridge_id="bronze_rain_hum",
            rule_name="Bronze Rain Acoustic Hum",
            src_layer=12,
            dst_layer=18,
            bridge_type="type_e",
            anchor_aliases=["青铜", "黄铜"],
            train_2x2={
                "00": ["晴朗的木桌"],
                "10": ["干燥的青铜钟"],
                "01": ["下雨的石阶"],
                "11": ["淋雨的青铜鼎"],
            },
            consequence_pairs=[("指尖感到低频震颤与嗡鸣", "表面映出柔和反光")],
            heldout_2x2={
                "00": ["干燥的木盒"],
                "10": ["干燥的黄铜镜"],
                "01": ["湿润的竹篱"],
                "11": ["雨中的黄铜铃"],
            },
            consequence_continuations=[
                {
                    "prompt_11": "暴雨打湿青铜门环，他伸手摸上去，",
                    "target_c": "指腹感到一阵低频震颤。",
                    "foil_c": "表面映出一道明亮光斑。",
                }
            ],
            source_spans=["雨落青铜则鸣"],
            entity_blacklist_terms=["小王子"],
        )
        r_l = BridgeRuleRecipe(
            bridge_id="craft_buyout_refusal",
            rule_name="Craft Buyout Refusal",
            src_layer=15,
            dst_layer=18,
            bridge_type="type_l",
            anchor_aliases=[],
            train_2x2={"00": ["a"], "10": ["b"], "01": ["c"], "11": ["d"]},
            consequence_pairs=[("守住纯粹热爱", "按月走量变现")],
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bridges_recipe.json")
            save_bridge_recipes_json([r_e, r_l], path)
            loaded = load_bridge_recipes_json(path)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0], r_e)
            self.assertEqual(loaded[1], r_l)
            self.assertEqual(loaded[0].bridge_type, "type_e")
            self.assertEqual(loaded[0].anchor_aliases, ["青铜", "黄铜"])
            self.assertEqual(loaded[1].bridge_type, "type_l")
            self.assertEqual(loaded[1].anchor_aliases, [])

        # Invalid bridge_type
        with self.assertRaises(ValueError):
            BridgeRuleRecipe(
                bridge_id="bad_type",
                rule_name="bad",
                src_layer=12,
                dst_layer=18,
                bridge_type="type_x",
            )
        # type_l must have empty anchor_aliases
        with self.assertRaises(ValueError):
            BridgeRuleRecipe(
                bridge_id="bad_l",
                rule_name="bad_l",
                src_layer=15,
                dst_layer=18,
                bridge_type="type_l",
                anchor_aliases=["forbidden_alias"],
            )
        # src_layer >= dst_layer rejected
        with self.assertRaises(ValueError):
            BridgeRuleRecipe(
                bridge_id="bad_layers",
                rule_name="bad_layers",
                src_layer=18,
                dst_layer=18,
                bridge_type="type_l",
            )


class TestGroup2BookLLMExtractor(unittest.TestCase):
    def test_llm_client_env_loading_and_mocked_book_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = os.path.join(tmp, ".env")
            with open(env_path, "w", encoding="utf-8") as f:
                f.write("CARTRIDGE_LLM_API_KEY=env_test_key_placeholder\n")

            with patch.dict(os.environ, {}, clear=True):
                client = LLMClient({"format": "openai", "api_key": ""}, dotenv_path=env_path)
                self.assertEqual(client.api_key, "env_test_key_placeholder")

            # Mock async LLMClient.chat across 2 chunks with duplicate rule in chunk 2
            chunk1_json = json.dumps(
                {
                    "recipes": [
                        {
                            "bridge_id": "Bronze Rain Hum",
                            "rule_name": "Bronze Rain Acoustic Hum",
                            "bridge_type": "type_e",
                            "anchor_aliases": ["青铜", "黄铜"],
                            "train_2x2": {
                                "00": ["干燥木桌"],
                                "10": ["干燥青铜"],
                                "01": ["湿润石阶"],
                                "11": ["淋雨青铜"],
                            },
                            "consequence_pairs": [["低频震颤与嗡鸣", "柔和的反光"]],
                            "heldout_2x2": {
                                "00": ["干燥布袋"],
                                "10": ["干燥黄铜"],
                                "01": ["雨中竹林"],
                                "11": ["雨中黄铜"],
                            },
                            "consequence_continuations": [
                                {
                                    "prompt_11": "雨中的青铜钟",
                                    "target_c": "发出低沉嗡鸣",
                                    "foil_c": "泛出亮金色光斑",
                                }
                            ],
                            "source_spans": ["暴雨打湿青铜"],
                            "entity_blacklist_terms": ["阿明"],
                        },
                        {
                            "bridge_id": "craft_pride",
                            "rule_name": "Craft Anti-Buyout",
                            "bridge_type": "type_l",
                            "anchor_aliases": ["should_be_cleared_for_type_l"],
                            "train_2x2": {
                                "00": ["日常通勤"],
                                "10": ["手工木勺"],
                                "01": ["商业KPI"],
                                "11": ["手工木勺被要求量产"],
                            },
                            "consequence_pairs": [["婉拒商业量产守住初心", "积极核算毛利接单"]],
                        },
                    ]
                },
                ensure_ascii=False,
            )
            chunk2_json = (
                "```json\n"
                + json.dumps(
                    {
                        "recipes": [
                            {
                                "bridge_id": "bronze_rain_hum",
                                "rule_name": "Bronze Rain Acoustic Hum",
                                "bridge_type": "type_e",
                                "anchor_aliases": ["青铜"],
                                "train_2x2": {
                                    "00": ["a"],
                                    "10": ["b"],
                                    "01": ["c"],
                                    "11": ["d"],
                                },
                                "consequence_pairs": [["嗡鸣", "反光"]],
                                "source_spans": ["第二段青铜遇雨微颤"],
                            },
                            {
                                "bridge_id": "bronze_rain_hum",
                                "rule_name": "Different Rule Same ID",
                                "bridge_type": "type_l",
                                "train_2x2": {
                                    "00": ["a2"],
                                    "10": ["b2"],
                                    "01": ["c2"],
                                    "11": ["d2"],
                                },
                                "consequence_pairs": [["t2", "f2"]],
                            },
                        ]
                    },
                    ensure_ascii=False,
                )
                + "\n```"
            )

            replies = iter([chunk1_json, chunk2_json])

            async def _fake_chat(messages, **kwargs):
                return next(replies)

            client.chat = _fake_chat  # type: ignore[method-assign]
            long_book = ("第一段故事正文。" * 40) + "\n\n" + ("第二段故事正文。" * 40)
            recipes = extract_bridge_recipes_from_book(
                long_book,
                client,
                chunk_chars=300,
                chunk_overlap=30,
                max_chunks=2,
            )
            self.assertEqual(len(recipes), 3)
            self.assertEqual([r.bridge_id for r in recipes], ["bronze_rain_hum", "craft_pride", "bronze_rain_hum_2"])
            self.assertEqual(recipes[0].bridge_type, "type_e")
            self.assertEqual(recipes[0].src_layer, 12)
            self.assertEqual(recipes[0].anchor_aliases, ["青铜", "黄铜"])
            self.assertEqual(len(recipes[0].source_spans), 2)
            self.assertEqual(recipes[1].bridge_type, "type_l")
            self.assertEqual(recipes[1].src_layer, 15)
            self.assertEqual(recipes[1].anchor_aliases, [])
            self.assertEqual(len(recipes[0].heldout_2x2["11"]), 1)
            self.assertEqual(len(recipes[0].consequence_continuations), 1)


class TestGroup3SAEMiningGuardsAndBranching(unittest.TestCase):
    def test_disjoint_upstream_negative_q85_d_content_guard_and_b_dec_branching(self):
        rng = np.random.default_rng(1203)
        d_model = 16
        d_content = 16
        d_sae = 24  # [0:16] B_content, [16:24] B_delta

        # 1. Test apply_b_dec_to_input False vs True branching
        b_dec_vec = np.full((d_model,), 2.0, dtype=np.float32)
        sae_false = _make_synthetic_sae(
            d_model=d_model,
            d_sae=d_sae,
            d_content=d_content,
            apply_b_dec_to_input=False,
            b_enc_val=-0.35,
            theta_val=0.25,
            b_dec_vec=b_dec_vec,
        )
        sae_true = _make_synthetic_sae(
            d_model=d_model,
            d_sae=d_sae,
            d_content=d_content,
            apply_b_dec_to_input=True,
            b_enc_val=-0.35,
            theta_val=0.25,
            b_dec_vec=b_dec_vec,
        )
        x_probe = np.full((4, d_model), 1.5, dtype=np.float32)
        _, pre_false, _ = _encode_jumprelu_numpy(sae_false, x_probe)
        _, pre_true, _ = _encode_jumprelu_numpy(sae_true, x_probe)
        # False: 1.5 - 0.35 = +1.15; True: (1.5 - 2.0) - 0.35 = -0.85
        self.assertTrue(np.allclose(pre_false[:, :d_model], 1.15, atol=1e-5))
        self.assertTrue(np.allclose(pre_true[:, :d_model], -0.85, atol=1e-5))

        # 2. Disjoint upstream A ∩ B == ∅ and forbidden_indices exclusion
        # Dim 0 & 1 for A, Dim 2 & 3 for B; Dim 0 is forbidden!
        n_tok = 20
        acts_00 = rng.normal(0.0, 0.02, size=(n_tok, d_model)).astype(np.float32)
        acts_10 = rng.normal(0.0, 0.02, size=(n_tok, d_model)).astype(np.float32)
        acts_10[:, 0] += 3.0
        acts_10[:, 1] += 2.5
        acts_01 = rng.normal(0.0, 0.02, size=(n_tok, d_model)).astype(np.float32)
        acts_01[:, 2] += 3.0
        acts_01[:, 3] += 2.5
        acts_11 = rng.normal(0.0, 0.02, size=(n_tok, d_model)).astype(np.float32)
        acts_11[:, 0] += 3.0
        acts_11[:, 1] += 2.5
        acts_11[:, 2] += 3.0
        acts_11[:, 3] += 2.5

        sl_a, sl_b, up_m = mine_disjoint_upstream_factors(
            sae_false,
            {"00": acts_00, "10": acts_10, "01": acts_01, "11": acts_11},
            layer=12,
            max_k_a=2,
            max_k_b=2,
            forbidden_indices=[0],
        )
        self.assertTrue(up_m["disjoint_verified"])
        self.assertTrue(set(sl_a.feature_indices.tolist()).isdisjoint(set(sl_b.feature_indices.tolist())))
        self.assertNotIn(0, sl_a.feature_indices.tolist())
        self.assertNotIn(0, sl_b.feature_indices.tolist())
        self.assertIn(1, sl_a.feature_indices.tolist())
        self.assertIn(2, sl_b.feature_indices.tolist())

        # 3. Downstream consequence slice: negative q85_neutral_pos preservation & auto d_content_guard
        pos_c = rng.normal(0.0, 0.02, size=(24, d_model)).astype(np.float32)
        pos_c[:, 4] += 2.8
        pos_c[:, 5] += 2.2
        ctrl_c = rng.normal(0.0, 0.02, size=(24, d_model)).astype(np.float32)
        ctrl_c[:, 6] += 2.5
        neu_c = rng.normal(0.0, 0.02, size=(24, d_model)).astype(np.float32)

        sl_c, down_m = mine_consequence_slice_with_q85(
            sae_false,
            pos_c,
            ctrl_c,
            neu_c,
            layer=18,
            forbidden_indices=[5],
            max_pos=2,
            max_neg=2,
        )
        self.assertEqual(sl_c.d_content_guard, d_content)
        self.assertEqual(down_m["d_content_guard"], d_content)
        self.assertTrue(np.all(sl_c.pos_indices < d_content))
        self.assertTrue(np.all(sl_c.neg_indices < d_content))
        self.assertNotIn(5, sl_c.pos_indices.tolist())
        self.assertIn(4, sl_c.pos_indices.tolist())
        # Negative q85_neutral_pos strictly preserved (~ -0.35), sensitivity_G = theta - q85 (~ 0.60)
        self.assertTrue(np.all(sl_c.q85_neutral_pos < 0.0))
        self.assertTrue(
            np.allclose(
                sl_c.sensitivity_G_pos,
                np.maximum(sl_c.theta_base_pos - sl_c.q85_neutral_pos, 0.0),
                atol=1e-5,
            )
        )

        # Override exceeding d_content MUST raise ValueError (protecting B_delta!)
        with self.assertRaises(ValueError):
            mine_consequence_slice_with_q85(
                sae_false,
                pos_c,
                ctrl_c,
                neu_c,
                layer=18,
                d_content_guard=d_content + 4,
            )

        # 4. Verify apply_b_dec_to_input=True end-to-end mining -> fit -> Tier 1 gate parity
        # Shift all activations by +b_dec_vec so sae_true sees identical centered inputs!
        sl_a_t, sl_b_t, _ = mine_disjoint_upstream_factors(
            sae_true,
            {
                "00": acts_00 + b_dec_vec[None, :],
                "10": acts_10 + b_dec_vec[None, :],
                "01": acts_01 + b_dec_vec[None, :],
                "11": acts_11 + b_dec_vec[None, :],
            },
            layer=12,
            max_k_a=2,
            max_k_b=2,
            forbidden_indices=[0],
        )
        sl_c_t, _ = mine_consequence_slice_with_q85(
            sae_true,
            pos_c + b_dec_vec[None, :],
            ctrl_c + b_dec_vec[None, :],
            neu_c + b_dec_vec[None, :],
            layer=18,
            forbidden_indices=[5],
            max_pos=2,
            max_neg=2,
        )
        br_t = fit_sparse_synaptic_bridge(
            "bdec_true_br",
            sl_a_t,
            sl_b_t,
            sl_c_t,
            {
                "00": [acts_00[:4] + b_dec_vec[None, :]],
                "10": [acts_10[:4] + b_dec_vec[None, :]],
                "01": [acts_01[:4] + b_dec_vec[None, :]],
                "11": [acts_11[:4] + b_dec_vec[None, :]],
            },
        )
        self.assertTrue(br_t.apply_b_dec_to_input_A)
        self.assertTrue(br_t.apply_b_dec_to_input_C)
        self.assertGreater(compute_bridge_seq_gate_np(br_t, acts_11[:4] + b_dec_vec[None, :]), 0.4)
        self.assertEqual(compute_bridge_seq_gate_np(br_t, acts_10[:4] + b_dec_vec[None, :]), 0.0)


class TestGroup4ISTAConvergenceAndCompilePipeline(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_projected_ista_convergence_and_compile_bridge_recipes(self):
        d_model = 16
        vocab_size = 32
        rng = np.random.default_rng(1204)

        # Construct orthogonal directions for A (dim 0), B (dim 1), C_pos (dim 2), C_neg (dim 3)
        embed_w = np.zeros((vocab_size, d_model), dtype=np.float32)
        embed_w[10] = np.zeros((d_model,), dtype=np.float32)
        embed_w[11, 0] = 3.0  # A only
        embed_w[12, 1] = 3.0  # B only
        embed_w[13, 0] = 3.0
        embed_w[13, 1] = 3.0  # A and B (1,1)
        embed_w[14, 2] = 3.0  # C_pos
        embed_w[15, 3] = 3.0  # C_neg
        for tid in range(16, vocab_size):
            embed_w[tid] = rng.normal(0.0, 0.01, size=(d_model,)).astype(np.float32)

        layer_ws = [np.zeros((d_model, d_model), dtype=np.float32) for _ in range(4)]
        model = _make_torch_toy(embed_w, layer_ws)
        tok = ToyBridgeTokenizer(
            word_to_ids={
                "p00": [10, 10, 10, 10],
                "p10": [10, 10, 11, 10],
                "p01": [10, 10, 12, 10],
                "p11": [10, 10, 11, 12],
                "c_pos": [10, 10, 14, 14],
                "c_ctrl": [10, 10, 15, 15],
                "neu": [10, 10, 16, 17],
            }
        )
        backend = create_backend("torch")

        sae_src = _make_synthetic_sae(
            d_model=d_model, d_sae=20, d_content=16, apply_b_dec_to_input=False, b_enc_val=-0.2, theta_val=0.2
        )
        sae_dst = _make_synthetic_sae(
            d_model=d_model, d_sae=20, d_content=16, apply_b_dec_to_input=False, b_enc_val=-0.2, theta_val=0.2
        )

        recipe = BridgeRuleRecipe(
            bridge_id="test_conj",
            rule_name="Test Conjunction",
            src_layer=0,
            dst_layer=2,
            bridge_type="type_e",
            anchor_aliases=["alias_a"],
            train_2x2={"00": ["p00"], "10": ["p10"], "01": ["p01"], "11": ["p11"]},
            consequence_pairs=[("c_pos", "c_ctrl")],
            heldout_2x2={"00": ["p00"], "10": ["p10"], "01": ["p01"], "11": ["p11"]},
        )

        def _tier1_verifier(bridge, recipe, seq_acts_by_cell, neutral_seq_acts):
            t1 = evaluate_bridge_truth_table_from_acts(
                bridge, seq_acts_by_cell, neutral_seq_acts, skip_prefix=0, margin=0.20
            )
            return {"certified": t1["passed_tier1"], "tier1": t1}

        bridges, rep = compile_bridge_recipes(
            [recipe],
            backend,
            model,
            tok,
            {0: sae_src, 2: sae_dst},
            ["neu"],
            verifier_fn=_tier1_verifier,
            skip_prefix=2,
            max_k_a=1,
            max_k_b=1,
            max_pos=1,
            max_neg=1,
        )
        self.assertEqual(rep["certified_count"], 1)
        br = bridges[0]
        self.assertIsInstance(br, SynapticBridgeItem)
        self.assertTrue(np.all(br.M_pos >= 0.0))
        self.assertGreater(float(np.max(br.M_pos)), 0.0)

        # Tier 1 gate parity check
        t1_prefill = verify_bridge_truth_table_prefill(
            br,
            backend,
            model,
            tok,
            recipe.heldout_2x2,
            neutral_texts=["neu"],
            skip_prefix=2,
            margin=0.20,
        )
        self.assertTrue(t1_prefill["passed_tier1"])
        self.assertGreater(t1_prefill["mean_s_11"], 0.4)
        self.assertEqual(t1_prefill["mean_s_10"], 0.0)
        self.assertEqual(t1_prefill["mean_s_01"], 0.0)
        self.assertEqual(t1_prefill["mean_s_00"], 0.0)
        self.assertEqual(t1_prefill["neutral_false_fire_rate"], 0.0)


class TestGroup5ThreeTierVerifierAndQuarantine(unittest.TestCase):
    def _make_bridge_and_acts(self, *, leaky_off: bool = False):
        d_model = 8
        sae_src = _make_synthetic_sae(
            d_model=d_model, d_sae=8, apply_b_dec_to_input=False, b_enc_val=-0.2, theta_val=0.2
        )
        sae_dst = _make_synthetic_sae(
            d_model=d_model, d_sae=8, apply_b_dec_to_input=False, b_enc_val=-0.2, theta_val=0.2
        )

        a10 = np.zeros((3, d_model), dtype=np.float32)
        a10[:, 0] = 3.0
        a01 = np.zeros((3, d_model), dtype=np.float32)
        a01[:, 1] = 3.0
        a11 = np.zeros((3, d_model), dtype=np.float32)
        a11[:, 0] = 3.0
        a11[:, 1] = 3.0
        a00 = np.zeros((3, d_model), dtype=np.float32)
        if leaky_off:
            # Make (1,0) also activate factor B slightly so bridge leaks on (1,0)
            a10[:, 1] = 3.0

        sl_a, sl_b, _ = mine_disjoint_upstream_factors(
            sae_src,
            {"00": a00, "10": a10, "01": a01, "11": a11},
            layer=0,
            max_k_a=1,
            max_k_b=1,
        )
        pos_c = np.zeros((4, d_model), dtype=np.float32)
        pos_c[:, 2] = 3.0
        ctrl_c = np.zeros((4, d_model), dtype=np.float32)
        ctrl_c[:, 3] = 3.0
        neu_c = np.zeros((4, d_model), dtype=np.float32)
        sl_c, _ = mine_consequence_slice_with_q85(
            sae_dst, pos_c, ctrl_c, neu_c, layer=2, max_pos=1, max_neg=1
        )
        seqs = {"00": [a00], "10": [a10], "01": [a01], "11": [a11]}
        br = fit_sparse_synaptic_bridge(
            "leaky_br" if leaky_off else "clean_br",
            sl_a,
            sl_b,
            sl_c,
            seqs,
        )
        return br, seqs, [a00]

    def test_tier1_tier2_tier3_quarantine_catches_leaky_hollow_and_entity_leak(self):
        clean_br, clean_seqs, neu_seqs = self._make_bridge_and_acts(leaky_off=False)
        leaky_br, leaky_seqs, _ = self._make_bridge_and_acts(leaky_off=True)

        # Tier 1 passes clean_br, fails leaky_br
        t1_clean = evaluate_bridge_truth_table_from_acts(clean_br, clean_seqs, neu_seqs)
        t1_leaky = evaluate_bridge_truth_table_from_acts(leaky_br, leaky_seqs, neu_seqs)
        self.assertTrue(t1_clean["passed_tier1"])
        self.assertFalse(t1_leaky["passed_tier1"])

        # Tier 2 counterfactual Delta-LogProb(C) catches hollow bridge (gate > 0 but margin_gain <= 0)
        conts = [{"prompt_11": "p11", "target_c": "target", "foil_c": "foil"}]

        def _good_logprob_fn(prompt, cont, use_bridge):
            if not use_bridge:
                return (-5.0, 3.0)
            return (-2.0, 2.5) if cont == "target" else (-5.2, 3.1)

        def _hollow_logprob_fn(prompt, cont, use_bridge):
            if not use_bridge:
                return (-5.0, 3.0)
            # Bridge turns on but lowers target prob or leaves margin <= 0!
            return (-5.1, 3.1) if cont == "target" else (-4.9, 2.9)

        t2_good = verify_bridge_counterfactual_logprob(clean_br, conts, logprob_fn=_good_logprob_fn)
        t2_hollow = verify_bridge_counterfactual_logprob(clean_br, conts, logprob_fn=_hollow_logprob_fn)
        self.assertTrue(t2_good["passed_tier2"])
        self.assertFalse(t2_good["is_hollow"])
        self.assertFalse(t2_hollow["passed_tier2"])
        self.assertTrue(t2_hollow["is_hollow"])

        # Tier 3 entity leakage scanner
        lk_clean = scan_entity_leakage(["指尖感到细密微震"], ["青铜", "小王子"])
        lk_dirty = scan_entity_leakage(["小王子摸到了青铜表面"], ["青铜", "小王子"])
        self.assertTrue(lk_clean["passed_leakage"])
        self.assertFalse(lk_dirty["passed_leakage"])

        # Pack-time certification & quarantine
        cert, quar, summary = filter_and_certify_bridges(
            [clean_br, leaky_br],
            tier1_reports={"clean_br": t1_clean, "leaky_br": t1_leaky},
            tier2_reports={"clean_br": t2_good, "leaky_br": t2_good},
            leakage_reports={"clean_br": lk_clean, "leaky_br": lk_dirty},
        )
        self.assertEqual([b.bridge_id for b in cert], ["clean_br"])
        self.assertEqual([q["bridge_id"] for q in quar], ["leaky_br"])
        self.assertEqual(summary["certified_count"], 1)
        self.assertEqual(summary["quarantined_count"], 1)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_tier2_real_toy_model_teacher_forcing_logprob(self):
        # Verify real Teacher-Forcing forward pass through TorchBackend increases target logprob!
        d_model = 16
        vocab_size = 32
        embed_w = np.zeros((vocab_size, d_model), dtype=np.float32)
        q, _ = np.linalg.qr(np.eye(d_model, dtype=np.float64))
        q = q.astype(np.float32)

        # Token 10: neutral, 11: A, 12: B, 13: target_C (along q[:, 2]), 14: foil_C (along q[:, 3])
        embed_w[11] = 2.5 * q[:, 0]
        embed_w[12] = 2.5 * q[:, 1]
        embed_w[13] = 2.5 * q[:, 2]
        embed_w[14] = 2.5 * q[:, 3]
        layer_ws = [np.zeros((d_model, d_model), dtype=np.float32) for _ in range(4)]

        br = SynapticBridgeItem(
            bridge_id="tf_bridge",
            src_layer=0,
            dst_layer=2,
            skip_prefix_positions=2,
            gate_deadzone=0.20,
            alpha_pos=4.0,
            alpha_neg=0.0,
            max_delta_ratio=0.50,
            A_feature_indices=np.array([0], dtype=np.int64),
            A_W_enc=q[:, 0:1].T.copy(),
            A_b_enc=np.array([0.0], dtype=np.float32),
            A_theta=np.array([0.2], dtype=np.float32),
            A_ref_levels_p75=np.array([1.0], dtype=np.float32),
            B_feature_indices=np.array([1], dtype=np.int64),
            B_W_enc=q[:, 1:2].T.copy(),
            B_b_enc=np.array([0.0], dtype=np.float32),
            B_theta=np.array([0.2], dtype=np.float32),
            B_ref_levels_p75=np.array([1.0], dtype=np.float32),
            C_pos_indices=np.array([2], dtype=np.int64),
            C_W_enc_pos=q[:, 2:3].T.copy(),
            C_b_enc_pos=np.array([0.5], dtype=np.float32),
            C_W_dec_pos=q[:, 2:3].copy(),
            C_theta_base_pos=np.array([0.1], dtype=np.float32),
            C_q85_neutral_pos=np.array([-0.2], dtype=np.float32),
            C_sensitivity_G_pos=np.array([0.3], dtype=np.float32),
            C_band_width_pos=np.array([0.1], dtype=np.float32),
            C_target_levels_pos=np.array([2.0], dtype=np.float32),
            M_pos=np.array([[2.5]], dtype=np.float32),
        )
        tok = ToyBridgeTokenizer(
            word_to_ids={
                "p11": [10, 10, 11, 12],
                "target": [13, 13],
                "foil": [14, 14],
            }
        )
        model = _make_torch_toy(embed_w, layer_ws)
        backend = create_backend("torch")

        lp_base, _ = compute_continuation_logprob_and_ppl(
            "p11", "target", use_bridge=False, bridge=br, backend=backend, model=model, tokenizer=tok
        )
        lp_br, _ = compute_continuation_logprob_and_ppl(
            "p11", "target", use_bridge=True, bridge=br, backend=backend, model=model, tokenizer=tok
        )
        self.assertGreater(lp_br, lp_base)

        t2 = verify_bridge_counterfactual_logprob(
            br,
            [{"prompt_11": "p11", "target_c": "target", "foil_c": "foil"}],
            backend=backend,
            model=model,
            tokenizer=tok,
            max_active_ppl_ratio=1.50,
            min_margin_gain=0.05,
        )
        self.assertTrue(t2["passed_tier2"])
        self.assertGreater(t2["mean_causal_margin_gain"], 0.1)


class TestGroup6PackerAndSoulAssemblerIntegration(unittest.TestCase):
    def _make_dummy_bridge(self, bridge_id: str = "demo_bridge", d_model: int = 12) -> SynapticBridgeItem:
        q, _ = np.linalg.qr(np.eye(d_model, dtype=np.float64))
        q = q.astype(np.float32)
        return SynapticBridgeItem(
            bridge_id=bridge_id,
            src_layer=12,
            dst_layer=18,
            d_content_guard=4096,
            A_feature_indices=np.array([1], dtype=np.int64),
            A_W_enc=q[:, 0:1].T.copy(),
            A_b_enc=np.array([0.0], dtype=np.float32),
            A_theta=np.array([0.2], dtype=np.float32),
            A_ref_levels_p75=np.array([1.0], dtype=np.float32),
            B_feature_indices=np.array([2], dtype=np.int64),
            B_W_enc=q[:, 1:2].T.copy(),
            B_b_enc=np.array([0.0], dtype=np.float32),
            B_theta=np.array([0.2], dtype=np.float32),
            B_ref_levels_p75=np.array([1.0], dtype=np.float32),
            C_pos_indices=np.array([3], dtype=np.int64),
            C_W_enc_pos=q[:, 2:3].T.copy(),
            C_b_enc_pos=np.array([0.0], dtype=np.float32),
            C_W_dec_pos=q[:, 2:3].copy(),
            C_theta_base_pos=np.array([0.2], dtype=np.float32),
            C_q85_neutral_pos=np.array([-0.2], dtype=np.float32),
            C_sensitivity_G_pos=np.array([0.4], dtype=np.float32),
            C_band_width_pos=np.array([0.1], dtype=np.float32),
            C_target_levels_pos=np.array([1.5], dtype=np.float32),
            M_pos=np.array([[2.0]], dtype=np.float32),
        )

    def test_slot5_packer_preserves_slots_1_to_4_and_soul_assembler_roundtrip(self):
        d_model = 12
        rng = np.random.default_rng(1206)
        q, _ = np.linalg.qr(rng.normal(size=(d_model, 4)).astype(np.float64))
        q = q.astype(np.float32)

        style_slice = {
            "W_enc_slice": q[:, 0:1].T.copy(),
            "W_dec_slice": q[:, 0:1].copy(),
            "b_enc_slice": np.array([0.5], dtype=np.float32),
            "theta_slice": np.array([0.1], dtype=np.float32),
            "band_width_slice": np.array([0.2], dtype=np.float32),
            "target_levels": np.array([1.5], dtype=np.float32),
            "feature_indices": np.array([4096], dtype=np.int32),
        }
        cog_slice = {
            "W_enc_pos": q[:, 1:2].T.copy(),
            "W_dec_pos": q[:, 1:2].copy(),
            "b_enc_pos": np.array([0.2], dtype=np.float32),
            "theta_pos": np.array([0.1], dtype=np.float32),
            "band_width_pos": np.array([0.2], dtype=np.float32),
            "target_levels_pos": np.array([1.2], dtype=np.float32),
            "pos_indices": np.array([10], dtype=np.int32),
            "W_enc_neg": np.zeros((0, d_model), dtype=np.float32),
            "W_dec_neg": np.zeros((d_model, 0), dtype=np.float32),
            "b_enc_neg": np.zeros((0,), dtype=np.float32),
            "theta_neg": np.zeros((0,), dtype=np.float32),
            "band_width_neg": np.zeros((0,), dtype=np.float32),
            "neg_indices": np.zeros((0,), dtype=np.int32),
        }
        br = self._make_dummy_bridge("bronze_hum", d_model=d_model)
        recipe = BridgeRuleRecipe(
            bridge_id="bronze_hum",
            rule_name="Bronze Hum",
            src_layer=12,
            dst_layer=18,
            bridge_type="type_e",
            anchor_aliases=["青铜"],
            train_2x2={"00": ["a"], "10": ["b"], "01": ["c"], "11": ["d"]},
            consequence_pairs=[("t", "f")],
        )

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Assemble 4-slot cartridge WITHOUT bridges (backward compat)
            base_4slot_dir = os.path.join(tmp, "soul_4slot")
            assemble_v2_1_soul_cartridge(
                base_4slot_dir,
                name="BaseSoul4Slot",
                base_model="Qwen/Qwen3-8B",
                style_slices={24: style_slice},
                cognition_slices={15: cog_slice},
            )
            cfg4 = load_cartridge_bundle(base_4slot_dir)
            self.assertEqual(cfg4.bridges, [])

            # 2. Slot5BridgePacker merges Slot 5 onto base_4slot_dir into new dir without mutating Slots 1-4
            merged_5slot_dir = os.path.join(tmp, "soul_5slot_packed")
            packer = Slot5BridgePacker()
            packer.pack(
                [br],
                merged_5slot_dir,
                base_cartridge_dir=base_4slot_dir,
                recipes=[recipe],
            )
            self.assertTrue(os.path.isfile(os.path.join(merged_5slot_dir, "bridge_assembly_report.json")))
            cfg5 = load_cartridge_bundle(merged_5slot_dir)
            self.assertEqual(len(cfg5.bridges), 1)
            self.assertEqual(cfg5.bridges[0].bridge_id, "bronze_hum")
            self.assertIn(24, cfg5.layer_slices)
            self.assertIn(15, cfg5.layer_slices)

            # 3. Direct assemble_v2_1_soul_cartridge(..., bridges=[br]) 5-slot round-trip
            direct_5slot_dir = os.path.join(tmp, "soul_5slot_direct")
            assemble_v2_1_soul_cartridge(
                direct_5slot_dir,
                name="DirectSoul5Slot",
                base_model="Qwen/Qwen3-8B",
                style_slices={24: style_slice},
                cognition_slices={15: cog_slice},
                bridges=[br],
                bridge_state_mode="per_turn_stateless",
                bridge_report={"certified_count": 1},
            )
            cfg_direct = load_cartridge_bundle(direct_5slot_dir)
            self.assertEqual(len(cfg_direct.bridges), 1)
            self.assertEqual(cfg_direct.bridges[0].bridge_id, "bronze_hum")
            self.assertEqual(cfg_direct.bridges_state_mode, "per_turn_stateless")
            with open(os.path.join(direct_5slot_dir, "assembly_report.json"), "r", encoding="utf-8") as f:
                rep_json = json.load(f)
            self.assertEqual(rep_json["bridges"]["count"], 1)

            # 4. Standalone Slot5BridgePacker
            standalone_dir = os.path.join(tmp, "standalone_bridges")
            packer.pack([br], standalone_dir, name="StandaloneBridges")
            cfg_standalone = load_cartridge_bundle(standalone_dir)
            self.assertEqual([b.bridge_id for b in cfg_standalone.bridges], ["bronze_hum"])

        # 5. CLI arg parser check
        args = build_arg_parser().parse_args(
            [
                "--backend",
                "torch",
                "--recipe",
                "bridges_recipe.json",
                "--sae-map",
                "12=/tmp/sae12",
                "18=/tmp/sae18",
                "--output-dir",
                "/tmp/out",
                "--skip-verify",
            ]
        )
        self.assertEqual(args.backend, "torch")
        self.assertEqual(args.sae_map, ["12=/tmp/sae12", "18=/tmp/sae18"])
        self.assertTrue(args.skip_verify)


class TestGroup7HardeningAndCLIGating(unittest.TestCase):
    def test_gemini_clients_use_header_auth_default_180s_timeout_and_sanitized_logs(self):
        secret = "AIzaSySecretUnitTestKey999"
        llm = LLMClient({"format": "gemini", "api_key": secret, "model": "gemini-4-hydrogen"})
        self.assertEqual(llm.timeout, 180.0)
        llm_none_timeout = LLMClient({"format": "gemini", "api_key": secret, "timeout": None})
        self.assertEqual(llm_none_timeout.timeout, 180.0)
        emb = EmbeddingClient({"format": "gemini", "api_key": secret, "model": "text-embedding-004"})

        captured_calls = []

        class _FakeResponse:
            def __init__(self, payload, status_code=200, url="https://example.test/v1beta"):
                self._payload = payload
                self.status_code = status_code
                self._url = url

            def raise_for_status(self):
                if self.status_code >= 400:
                    req = httpx.Request("POST", self._url)
                    resp = httpx.Response(self.status_code, request=req)
                    raise httpx.HTTPStatusError(
                        f"Client error for url '{self._url}?key={secret}'",
                        request=req,
                        response=resp,
                    )

            def json(self):
                return self._payload

        class _FakeAsyncClient:
            def __init__(self, headers=None, fail_mode=None):
                self.headers = headers or {}
                self.fail_mode = fail_mode

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def post(self, url, json=None):
                captured_calls.append({"url": url, "headers": dict(self.headers), "json": json})
                if self.fail_mode == "http_403":
                    return _FakeResponse({}, status_code=403, url=url)
                if self.fail_mode == "connect_secret":
                    raise httpx.ConnectError(f"Failed connecting to {url}?key={secret}")
                if url.endswith(":embedContent"):
                    return _FakeResponse({"embedding": {"values": [0.1, 0.2, 0.3]}})
                return _FakeResponse({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

        llm._get_client = lambda headers=None: _FakeAsyncClient(headers=headers)  # type: ignore[method-assign]
        emb._get_client = lambda headers=None: _FakeAsyncClient(headers=headers)  # type: ignore[method-assign]

        chat_out = asyncio.run(llm.chat([{"role": "user", "content": "hi"}]))
        emb_out = asyncio.run(emb.get_embedding("hello"))
        self.assertEqual(chat_out, "ok")
        self.assertEqual(emb_out, [0.1, 0.2, 0.3])
        self.assertEqual(len(captured_calls), 2)
        for call in captured_calls:
            self.assertNotIn("?key=", call["url"])
            self.assertNotIn(secret, call["url"])
            self.assertEqual(call["headers"].get("x-goog-api-key"), secret)

        # Verify error logs never leak API key or ?key= query string
        llm._get_client = lambda headers=None: _FakeAsyncClient(headers=headers, fail_mode="http_403")  # type: ignore[method-assign]
        with self.assertLogs("llm_client", level="ERROR") as cm_http:
            res_http = asyncio.run(llm.chat([{"role": "user", "content": "hi"}]))
        self.assertEqual(res_http, "")
        joined_http = "\n".join(cm_http.output)
        self.assertIn("403", joined_http)
        self.assertNotIn(secret, joined_http)
        self.assertNotIn("?key=", joined_http)

        emb._get_client = lambda headers=None: _FakeAsyncClient(headers=headers, fail_mode="connect_secret")  # type: ignore[method-assign]
        with self.assertLogs("llm_client", level="ERROR") as cm_conn:
            res_conn = asyncio.run(emb.get_embedding("hello"))
        self.assertEqual(res_conn, [])
        joined_conn = "\n".join(cm_conn.output)
        self.assertIn("ConnectError", joined_conn)
        self.assertNotIn(secret, joined_conn)
        self.assertNotIn("?key=", joined_conn)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_sae_loader_infers_apply_b_dec_false_only_for_official_qwen_scope_paths(self):
        import torch

        d_model, d_sae = 8, 16
        ckpt = {
            "W_enc": torch.randn(d_sae, d_model),
            "W_dec": torch.randn(d_model, d_sae),
            "b_enc": torch.zeros(d_sae),
            "b_dec": torch.ones(d_model),
        }

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Official HF cache directory pattern -> apply_b_dec_to_input == False
            qwen_dir = os.path.join(
                tmp, "models--Qwen--SAE-Res-Qwen3-8B-Base-W64K-L0_50", "snapshots", "rev1"
            )
            os.makedirs(qwen_dir, exist_ok=True)
            qwen_pt = os.path.join(qwen_dir, "layer12.sae.pt")
            torch.save(ckpt, qwen_pt)

            sae_qwen = PretrainedSAE.from_pretrained(qwen_pt)
            self.assertFalse(sae_qwen.apply_b_dec_to_input)

            # Explicit arg override still wins
            sae_qwen_override = PretrainedSAE.from_pretrained(qwen_pt, apply_b_dec_to_input=True)
            self.assertTrue(sae_qwen_override.apply_b_dec_to_input)

            # 2. Generic filename like test_core_v2.py MUST still default to True
            generic_pt = os.path.join(tmp, "Qwen-SAE-Res-W48-L0_6_layer12.sae.pt")
            torch.save(ckpt, generic_pt)
            sae_generic = PretrainedSAE.from_pretrained(generic_pt)
            self.assertTrue(sae_generic.apply_b_dec_to_input)

    def test_cli_hardening_flags_empty_book_guard_and_tier2_verifier_gating(self):
        # 1. CLI parser defaults and overrides
        default_args = build_arg_parser().parse_args(["--recipe", "r.json"])
        self.assertEqual(default_args.chunk_chars, 5500)
        self.assertEqual(default_args.chunk_overlap, 300)
        self.assertIsNone(default_args.max_chunks)
        self.assertEqual(default_args.max_rules_per_chunk, 2)
        self.assertEqual(default_args.apply_b_dec, "auto")
        self.assertAlmostEqual(default_args.min_margin_gain, 0.02, places=6)
        self.assertAlmostEqual(default_args.max_active_ppl_ratio, 1.25, places=6)

        custom_args = build_arg_parser().parse_args(
            [
                "--recipe",
                "r.json",
                "--chunk-chars",
                "4096",
                "--max-chunks",
                "5",
                "--max-rules-per-chunk",
                "4",
                "--apply-b-dec",
                "false",
                "--min-margin-gain",
                "0.05",
                "--max-active-ppl-ratio",
                "1.15",
            ]
        )
        self.assertEqual(custom_args.chunk_chars, 4096)
        self.assertEqual(custom_args.max_chunks, 5)
        self.assertEqual(custom_args.max_rules_per_chunk, 4)
        self.assertEqual(custom_args.apply_b_dec, "false")
        self.assertAlmostEqual(custom_args.min_margin_gain, 0.05, places=6)
        self.assertAlmostEqual(custom_args.max_active_ppl_ratio, 1.15, places=6)

        # 2. Empty book extraction raises RuntimeError without overwriting existing recipe JSON
        with tempfile.TemporaryDirectory() as tmp:
            book_path = os.path.join(tmp, "book.txt")
            recipe_path = os.path.join(tmp, "existing_recipe.json")
            cfg_path = os.path.join(tmp, "config.yaml")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write("Short story without conditional rules.")
            sentinel_payload = '{"version": "2.2", "recipes": [{"bridge_id": "keep_me"}]}'
            with open(recipe_path, "w", encoding="utf-8") as f:
                f.write(sentinel_payload)
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write('llm:\n  format: "gemini"\n  api_key: "test_key_valid"\n  model: "gemini-4-hydrogen"\n')

            with patch("pipeline.miners.bridges.bridge_assembler.extract_bridge_recipes_from_book", return_value=[]):
                with self.assertRaises(RuntimeError):
                    assembler_main(
                        [
                            "--book",
                            book_path,
                            "--recipe",
                            recipe_path,
                            "--config",
                            cfg_path,
                            "--extract-only",
                        ]
                    )
            with open(recipe_path, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), sentinel_payload)

        # 3. Tier 2 counterfactual gating inside CLI verification helper (passing vs hollow)
        verifier_helper_group = TestGroup5ThreeTierVerifierAndQuarantine()
        clean_br, clean_seqs, neu_seqs = verifier_helper_group._make_bridge_and_acts(leaky_off=False)
        recipe = BridgeRuleRecipe(
            bridge_id="clean_br",
            rule_name="Clean Rule",
            src_layer=0,
            dst_layer=2,
            bridge_type="type_l",
            train_2x2={"00": ["a"], "10": ["b"], "01": ["c"], "11": ["d"]},
            consequence_pairs=[("calm silence", "loud chatter")],
            consequence_continuations=[{"prompt_11": "p11", "target_c": "target", "foil_c": "foil"}],
        )
        verifier_fn = build_default_bridge_verifier(
            backend=None,
            model=None,
            tokenizer=None,
            max_active_ppl_ratio=1.25,
            min_margin_gain=0.05,
        )

        # Hollow Tier 2 result MUST fail certification even when Tier 1 & Tier 3 pass
        with patch(
            "pipeline.miners.bridges.bridge_verifier.compute_continuation_logprob_and_ppl",
            side_effect=[(-5.0, 2.0), (-5.2, 2.1), (-5.0, 2.0), (-4.8, 1.9)],
        ):
            res_hollow = verifier_fn(
                clean_br,
                recipe=recipe,
                seq_acts_by_cell=clean_seqs,
                neutral_seq_acts=neu_seqs,
            )
        self.assertTrue(res_hollow["tier1"]["passed_tier1"])
        self.assertIsNotNone(res_hollow["tier2"])
        self.assertFalse(res_hollow["tier2"]["passed_tier2"])
        self.assertFalse(res_hollow["certified"])

        # Strong Tier 2 margin gain passes certification
        with patch(
            "pipeline.miners.bridges.bridge_verifier.compute_continuation_logprob_and_ppl",
            side_effect=[(-5.0, 2.0), (-2.0, 1.8), (-5.0, 2.0), (-5.2, 2.1)],
        ):
            res_pass = verifier_fn(
                clean_br,
                recipe=recipe,
                seq_acts_by_cell=clean_seqs,
                neutral_seq_acts=neu_seqs,
            )
        self.assertTrue(res_pass["tier2"]["passed_tier2"])
        self.assertEqual(res_pass["leakage"]["bridge_id"], "clean_br")
        self.assertTrue(res_pass["certified"])

    def test_llm_layer_clamping_and_sae_layer_alignment(self) -> None:
        from pipeline.miners.bridges.bridge_assembler import _align_recipes_to_available_sae_layers

        hallucinated_payload = json.dumps(
            {
                "recipes": [
                    {
                        "bridge_id": "hallucinated_layers",
                        "rule_name": "Hallucinated Rule",
                        "bridge_type": "type_l",
                        "src_layer": 9,
                        "dst_layer": 21,
                        "anchor_aliases": [],
                        "train_2x2": {
                            "00": ["a"],
                            "10": ["b"],
                            "01": ["c"],
                            "11": ["d"],
                        },
                        "consequence_pairs": [["tgt", "ctrl"]],
                    }
                ]
            }
        )

        class _MockLLM:
            async def chat(self, **_kw):
                return hallucinated_payload

        extracted = extract_bridge_recipes_from_book(
            "One short book paragraph.",
            _MockLLM(),
            default_src_layer=15,
            concrete_src_layer=12,
            dst_layer=18,
            max_chunks=1,
            max_rules_per_chunk=1,
        )
        self.assertEqual(len(extracted), 1)
        self.assertEqual((extracted[0].src_layer, extracted[0].dst_layer), (15, 18))

        legacy_recipe = BridgeRuleRecipe(
            bridge_id="legacy_l20",
            rule_name="Legacy L20",
            src_layer=15,
            dst_layer=20,
            bridge_type="type_l",
            train_2x2={"00": ["a"], "10": ["b"], "01": ["c"], "11": ["d"]},
            consequence_pairs=[("t", "c")],
        )
        snapped = _align_recipes_to_available_sae_layers([legacy_recipe], [12, 15, 18])
        self.assertEqual((snapped[0].src_layer, snapped[0].dst_layer), (15, 18))

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_core_concept_bridge_preserves_anchor_aliases_and_new_defaults(self) -> None:
        # 1. Verify updated Core-Concept defaults on BridgeRuleRecipe & from_dict
        default_recipe = BridgeRuleRecipe(
            bridge_id="baobab_concept",
            rule_name="Baobab Planet Hazard",
            src_layer=12,
            dst_layer=18,
            bridge_type="type_e",
            anchor_aliases=["猴面包树", "baobab"],
            train_2x2={"00": ["a"], "10": ["b"], "01": ["c"], "11": ["d"]},
            consequence_pairs=[("猴面包树的根系会撑裂小行星", "猴面包树是非洲稀树草原常见的乔木")],
        )
        self.assertAlmostEqual(default_recipe.sensitization_kappa, 0.65, places=6)
        self.assertAlmostEqual(default_recipe.alpha_pos, 6.2, places=6)
        self.assertAlmostEqual(default_recipe.alpha_neg, 2.4, places=6)
        self.assertAlmostEqual(default_recipe.max_delta_ratio, 0.24, places=6)
        self.assertEqual(default_recipe.direct_anchor_k, 4)
        self.assertAlmostEqual(default_recipe.direct_gate_min, 0.50, places=6)
        self.assertAlmostEqual(default_recipe.direct_floor_scale, 0.80, places=6)

        from_dict_default = BridgeRuleRecipe.from_dict(
            {
                "bridge_id": "taming_redef",
                "src_layer": 15,
                "dst_layer": 18,
                "bridge_type": "type_e",
                "anchor_aliases": ["驯服"],
                "train_2x2": {"00": ["a"], "10": ["b"], "01": ["c"], "11": ["d"]},
                "consequence_pairs": [["驯服意味着建立独一无二的联系", "驯服是指训练动物服从指令"]],
            }
        )
        self.assertAlmostEqual(from_dict_default.sensitization_kappa, 0.65, places=6)
        self.assertAlmostEqual(from_dict_default.alpha_pos, 6.2, places=6)
        self.assertAlmostEqual(from_dict_default.alpha_neg, 2.4, places=6)
        self.assertAlmostEqual(from_dict_default.max_delta_ratio, 0.24, places=6)
        self.assertEqual(from_dict_default.direct_anchor_k, 4)
        self.assertAlmostEqual(from_dict_default.direct_gate_min, 0.50, places=6)
        self.assertAlmostEqual(from_dict_default.direct_floor_scale, 0.80, places=6)

        # Legacy explicit values in JSON remain respected
        from_dict_legacy = BridgeRuleRecipe.from_dict(
            {
                "bridge_id": "legacy_vals",
                "src_layer": 15,
                "dst_layer": 18,
                "alpha_pos": 4.5,
                "alpha_neg": 1.2,
                "max_delta_ratio": 0.22,
                "sensitization_kappa": 0.55,
            }
        )
        self.assertAlmostEqual(from_dict_legacy.alpha_pos, 4.5, places=6)
        self.assertAlmostEqual(from_dict_legacy.alpha_neg, 1.2, places=6)

        # 2. Verify compile_bridge_recipes & build_default_bridge_verifier preserve anchor_aliases
        #    at dst_layer and Tier 3, while still blacklisting/quarantining meta-book spoilers.
        d_model = 16
        vocab_size = 32
        rng = np.random.default_rng(2026)
        embed_w = np.zeros((vocab_size, d_model), dtype=np.float32)
        embed_w[11, 0] = 3.0  # A
        embed_w[12, 1] = 3.0  # B
        embed_w[14, 2] = 3.0  # C_pos
        embed_w[15, 3] = 3.0  # C_neg
        for tid in range(16, vocab_size):
            embed_w[tid] = rng.normal(0.0, 0.01, size=(d_model,)).astype(np.float32)

        model = _make_torch_toy(embed_w, [np.zeros((d_model, d_model), dtype=np.float32) for _ in range(4)])
        tok = ToyBridgeTokenizer(
            word_to_ids={
                "p00": [10, 10, 10, 10],
                "p10": [10, 10, 11, 10],
                "p01": [10, 10, 12, 10],
                "p11": [10, 10, 11, 12],
                "猴面包树 撑裂 小行星": [10, 10, 14, 14],
                "猴面包树 非洲 乔木": [10, 10, 15, 15],
                "《小王子》 圣埃克苏佩里 猴面包树": [10, 10, 14, 14],
                "neu": [10, 10, 16, 17],
            }
        )
        backend = create_backend("torch")
        sae_src = _make_synthetic_sae(
            d_model=d_model, d_sae=20, d_content=16, apply_b_dec_to_input=False, b_enc_val=-0.2, theta_val=0.2
        )
        sae_dst = _make_synthetic_sae(
            d_model=d_model, d_sae=20, d_content=16, apply_b_dec_to_input=False, b_enc_val=-0.2, theta_val=0.2
        )

        concept_recipe = BridgeRuleRecipe(
            bridge_id="baobab_hazard",
            rule_name="Baobab Planet Hazard",
            src_layer=0,
            dst_layer=2,
            bridge_type="type_e",
            anchor_aliases=["猴面包树"],
            train_2x2={"00": ["p00"], "10": ["p10"], "01": ["p01"], "11": ["p11"]},
            consequence_pairs=[("猴面包树 撑裂 小行星", "猴面包树 非洲 乔木")],
            entity_blacklist_terms=["圣埃克苏佩里"],
        )
        spoiler_recipe = BridgeRuleRecipe(
            bridge_id="baobab_spoiler",
            rule_name="Baobab Meta Spoiler",
            src_layer=0,
            dst_layer=2,
            bridge_type="type_e",
            anchor_aliases=["猴面包树"],
            train_2x2={"00": ["p00"], "10": ["p10"], "01": ["p01"], "11": ["p11"]},
            consequence_pairs=[("《小王子》 圣埃克苏佩里 猴面包树", "猴面包树 非洲 乔木")],
            entity_blacklist_terms=["圣埃克苏佩里"],
        )

        recorded_ban_calls = []
        from pipeline.miners.bridges import bridge_assembler as ba_mod

        orig_find_ent = ba_mod.find_entity_contaminated_features

        def _spy_find_ent(sae, items, tokenizer, terms, **kwargs):
            recorded_ban_calls.append((kwargs.get("partition_range"), list(terms)))
            return orig_find_ent(sae, items, tokenizer, terms, **kwargs)

        verifier_fn = build_default_bridge_verifier(
            backend=backend,
            model=model,
            tokenizer=tok,
            entity_terms=["《小王子》"],
        )
        with patch.object(ba_mod, "find_entity_contaminated_features", side_effect=_spy_find_ent):
            certified, report = compile_bridge_recipes(
                [concept_recipe, spoiler_recipe],
                backend,
                model,
                tok,
                {0: sae_src, 2: sae_dst},
                ["neu"],
                entity_terms=["《小王子》"],
                verifier_fn=verifier_fn,
                skip_prefix=2,
                max_k_a=1,
                max_k_b=1,
                max_pos=1,
                max_neg=1,
            )

        # Neither src_layer nor dst_layer blacklist calls may ban the concept's own anchor_aliases!
        self.assertTrue(recorded_ban_calls)
        for _, banned_terms in recorded_ban_calls:
            self.assertNotIn("猴面包树", banned_terms)
            self.assertIn("圣埃克苏佩里", banned_terms)
            self.assertIn("《小王子》", banned_terms)

        # Clean concept bridge mentioning "猴面包树" is certified; meta-spoiler bridge is quarantined!
        self.assertEqual([b.bridge_id for b in certified], ["baobab_hazard"])
        self.assertEqual([q["bridge_id"] for q in report["quarantined"]], ["baobab_spoiler"])
        self.assertTrue(report["per_bridge"]["baobab_hazard"]["verification"]["leakage"]["passed_leakage"])
        self.assertFalse(report["per_bridge"]["baobab_spoiler"]["verification"]["leakage"]["passed_leakage"])


def _make_mlx_toy(embed_weights: np.ndarray, layer_weights):
    import mlx.core as mx
    import mlx.nn as nn

    vocab_size, d_model = embed_weights.shape

    class ToyMLXLayer(nn.Module):
        def __init__(self, w_np):
            super().__init__()
            self.linear = nn.Linear(d_model, d_model, bias=False)
            self.linear.weight = mx.array(w_np, dtype=mx.float32)

        def __call__(self, x, *args, **kwargs):
            return x + self.linear(x)

    class ToyMLXBackbone(nn.Module):
        def __init__(self, emb_np, w_list):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, d_model)
            self.embed_tokens.weight = mx.array(emb_np, dtype=mx.float32)
            self.layers = [ToyMLXLayer(w) for w in w_list]

        def __call__(self, input_ids):
            h = self.embed_tokens(input_ids)
            for layer in self.layers:
                h = layer(h)
            return h

    class ToyMLXCausalLM(nn.Module):
        def __init__(self, emb_np, w_list):
            super().__init__()
            self.model = ToyMLXBackbone(emb_np, w_list)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            self.lm_head.weight = mx.array(emb_np, dtype=mx.float32)

        def __call__(self, input_ids):
            return self.lm_head(self.model(input_ids))

    return ToyMLXCausalLM(embed_weights, layer_weights)


class TestGroup8ConceptLeapHardening(unittest.TestCase):
    def _build_cold_start_bridge(
        self,
        q: np.ndarray,
        *,
        m_pos: float = 4.0,
        direct_anchor_k: int = 2,
        direct_gate_min: float = 0.50,
        direct_floor_scale: float = 0.80,
    ) -> SynapticBridgeItem:
        return SynapticBridgeItem(
            bridge_id="cold_start_br",
            src_layer=0,
            dst_layer=2,
            skip_prefix_positions=2,
            gate_deadzone=0.20,
            sensitization_kappa=0.65,
            alpha_pos=4.0,
            alpha_neg=0.0,
            max_delta_ratio=0.90,
            direct_anchor_k=direct_anchor_k,
            direct_gate_min=direct_gate_min,
            direct_floor_scale=direct_floor_scale,
            A_feature_indices=np.array([0], dtype=np.int64),
            A_W_enc=q[:, 0:1].T.copy(),
            A_b_enc=np.array([0.0], dtype=np.float32),
            A_theta=np.array([0.2], dtype=np.float32),
            A_ref_levels_p75=np.array([1.0], dtype=np.float32),
            B_feature_indices=np.array([1], dtype=np.int64),
            B_W_enc=q[:, 1:2].T.copy(),
            B_b_enc=np.array([0.0], dtype=np.float32),
            B_theta=np.array([0.2], dtype=np.float32),
            B_ref_levels_p75=np.array([1.0], dtype=np.float32),
            C_pos_indices=np.array([2, 3, 4], dtype=np.int64),
            C_W_enc_pos=q[:, 2:5].T.copy(),
            # Deeply negative b_enc (-3.0 << theta_eff ~ -0.1) so standard threshold/band clamping stays 0!
            C_b_enc_pos=np.array([-3.0, -3.0, -3.0], dtype=np.float32),
            C_W_dec_pos=q[:, 2:5].copy(),
            C_theta_base_pos=np.array([0.1, 0.1, 0.1], dtype=np.float32),
            C_q85_neutral_pos=np.array([-0.1, -0.1, -0.1], dtype=np.float32),
            C_sensitivity_G_pos=np.array([0.2, 0.2, 0.2], dtype=np.float32),
            C_band_width_pos=np.array([0.1, 0.1, 0.1], dtype=np.float32),
            C_target_levels_pos=np.array([1.0, 1.0, 1.0], dtype=np.float32),
            M_pos=np.full((3, 1), float(m_pos), dtype=np.float32),
        )

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_cold_start_anchor_ignition_and_dual_backend_parity(self) -> None:
        import torch

        d_model = 16
        vocab_size = 32
        q = np.eye(d_model, dtype=np.float32)
        embed_w = np.zeros((vocab_size, d_model), dtype=np.float32)
        embed_w[10] = 0.0  # neutral
        embed_w[11] = 2.0 * q[:, 0]  # strong A
        embed_w[12] = 2.0 * q[:, 1]  # strong B
        embed_w[13] = 0.65 * q[:, 0]  # weak A for 0 < s < 0.50
        embed_w[14] = 0.65 * q[:, 1]  # weak B for 0 < s < 0.50
        layer_ws = [np.zeros((d_model, d_model), dtype=np.float32) for _ in range(4)]

        tok = ToyBridgeTokenizer(
            word_to_ids={
                "p11_strong": [10, 10, 11, 12],
                "p11_weak": [10, 10, 13, 14],
                "p10_dormant": [10, 10, 11, 10],
            }
        )
        model_pt = _make_torch_toy(embed_w, layer_ws)
        backend_pt = create_backend("torch")

        # 1. Baseline without bridge
        ids_strong = torch.tensor([tok.encode("p11_strong", add_special_tokens=True)], dtype=torch.long)
        with torch.no_grad():
            logits_base = model_pt(ids_strong)[0, -2, :].numpy()  # last content token before EOS

        # 2. direct_anchor_k=0 on deeply negative pre_pos = -3.0 -> 0.0 delta!
        br_k0 = self._build_cold_start_bridge(q, m_pos=4.0, direct_anchor_k=0)
        cfg_k0 = CartridgeRuntimeConfig(
            name="k0", version="2.0", clamp_mode="group_b_threshold_band", bridges=[br_k0]
        )
        backend_pt.attach_cartridge(model_pt, cfg_k0, tokenizer=tok)
        try:
            with torch.no_grad():
                logits_k0 = model_pt(ids_strong)[0, -2, :].numpy()
        finally:
            backend_pt.remove_hooks(model_pt)
        self.assertLess(float(np.max(np.abs(logits_k0 - logits_base))), 1e-6)

        # 3. direct_anchor_k=2 with strong gate (s >= 0.50) ignites C_pos[:2] while C_pos[2] stays 0
        br_k2 = self._build_cold_start_bridge(
            q, m_pos=4.0, direct_anchor_k=2, direct_gate_min=0.50, direct_floor_scale=0.80
        )
        cfg_k2 = CartridgeRuntimeConfig(
            name="k2", version="2.0", clamp_mode="group_b_threshold_band", bridges=[br_k2]
        )
        backend_pt.attach_cartridge(model_pt, cfg_k2, tokenizer=tok)
        try:
            with torch.no_grad():
                logits_k2 = model_pt(ids_strong)[0, -2, :].numpy()
            # Weak gate: M_pos = 0.40 -> s = tanh(0.40 * 0.65 * 0.65) ~ 0.167? Use m_pos=0.85 -> s ~ 0.34 in (0.20, 0.50)
            ids_weak = torch.tensor([tok.encode("p11_weak", add_special_tokens=True)], dtype=torch.long)
            with torch.no_grad():
                logits_weak_base = logits_base * 0.0
            # dormant s==0
            ids_dormant = torch.tensor([tok.encode("p10_dormant", add_special_tokens=True)], dtype=torch.long)
            with torch.no_grad():
                logits_dormant = model_pt(ids_dormant)[0, -2, :].numpy()
        finally:
            backend_pt.remove_hooks(model_pt)

        # Compare hidden-state projection directly via layer 2 output
        layer2_outs_pt = {}
        for label, br_cfg in [("base", None), ("k2", cfg_k2)]:
            if br_cfg is not None:
                backend_pt.attach_cartridge(model_pt, br_cfg, tokenizer=tok)
            try:
                items = backend_pt.extract_layer_activations(
                    model_pt, tok, ["p11_strong"], target_layer=2, exclude_special_tokens=True, pooling="none"
                )
                layer2_outs_pt[label] = items[0].hidden_states[-1]
            finally:
                backend_pt.remove_hooks(model_pt)

        delta_strong = layer2_outs_pt["k2"] - layer2_outs_pt["base"]
        self.assertGreater(float(delta_strong[2]), 1.0)
        self.assertGreater(float(delta_strong[3]), 1.0)
        self.assertAlmostEqual(float(delta_strong[4]), 0.0, places=5)

        # 4. 0 < s_bridge < 0.50 -> zero direct drive (phi_t = 4.0 * 0.10 -> s = tanh(0.40) ~ 0.38)
        br_subgate = self._build_cold_start_bridge(
            q, m_pos=0.10, direct_anchor_k=2, direct_gate_min=0.50, direct_floor_scale=0.80
        )
        cfg_subgate = CartridgeRuntimeConfig(
            name="sub", version="2.0", clamp_mode="group_b_threshold_band", bridges=[br_subgate]
        )
        backend_pt.attach_cartridge(model_pt, cfg_subgate, tokenizer=tok)
        try:
            with torch.no_grad():
                logits_sub = model_pt(ids_strong)[0, -2, :].numpy()
            tel_sub = backend_pt.get_last_bridge_telemetry()["cold_start_br"]
        finally:
            backend_pt.remove_hooks(model_pt)
        self.assertTrue(tel_sub["triggered"])
        self.assertLess(tel_sub["max_gate_s"], 0.50)
        self.assertLess(float(np.max(np.abs(logits_sub - logits_base))), 1e-6)

        # 5. s_bridge == 0 (dormant) -> 0.0 delta
        with torch.no_grad():
            logits_dormant_base = model_pt(ids_dormant)[0, -2, :].numpy()
        self.assertLess(float(np.max(np.abs(logits_dormant - logits_dormant_base))), 1e-6)

        # 6. Torch/MLX parity (< 1e-5) when Metal runtime is available
        if HAS_MLX_RUNTIME:
            import mlx.core as mx

            model_mx = _make_mlx_toy(embed_w, layer_ws)
            backend_mx = create_backend("mlx")
            ids_mx = mx.array([tok.encode("p11_strong", add_special_tokens=True)], dtype=mx.int32)
            backend_mx.attach_cartridge(model_mx, cfg_k2, tokenizer=tok)
            try:
                logits_mx = np.array(model_mx(ids_mx))[0, -2, :]
            finally:
                backend_mx.remove_hooks(model_mx)
            self.assertLess(float(np.max(np.abs(logits_mx - logits_k2))), 1e-5)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_l18_four_slot_uncrowding_marginal_and_combined_caps(self) -> None:
        import torch

        d_model = 16
        vocab_size = 32
        q = np.eye(d_model, dtype=np.float32)
        embed_w = np.zeros((vocab_size, d_model), dtype=np.float32)
        embed_w[10] = 2.0 * q[:, 6]  # neutral base + v21 trigger dim 6
        embed_w[11] = 2.0 * q[:, 0] + 2.0 * q[:, 6]  # A + v21 trigger
        embed_w[12] = 2.0 * q[:, 1] + 2.0 * q[:, 6]  # B + v21 trigger
        layer_ws = [np.zeros((d_model, d_model), dtype=np.float32) for _ in range(4)]

        tok = ToyBridgeTokenizer(
            word_to_ids={
                "p11": [10, 10, 11, 12],
                "p10_dormant": [10, 10, 11, 10],
            }
        )
        model_pt = _make_torch_toy(embed_w, layer_ws)
        backend_pt = create_backend("torch")

        # Co-resident v21 slice at L2 that saturates layer_max_ratio=0.25 along dim 5!
        v21_slice = LayerSaeSlice(
            layer=2,
            role="style",
            clamp_mode="group_b_threshold_band",
            apply_b_dec_to_input=False,
            alpha_pos=5.0,
            alpha_neg=0.0,
            max_delta_ratio=0.25,
            W_enc_pos=q[:, 6:7].T.copy(),
            b_enc_pos=np.array([0.0], dtype=np.float32),
            W_dec_pos=q[:, 5:6].copy(),
            theta_pos=np.array([0.1], dtype=np.float32),
            band_width_pos=np.array([0.1], dtype=np.float32),
            target_levels_pos=np.array([2.0], dtype=np.float32),
            pos_indices=np.array([5], dtype=np.int64),
        )
        br = self._build_cold_start_bridge(
            q, m_pos=4.0, direct_anchor_k=2, direct_gate_min=0.50, direct_floor_scale=0.80
        )

        def _capture_l2(cfg: CartridgeRuntimeConfig | None, text: str) -> np.ndarray:
            ids = torch.tensor([tok.encode(text, add_special_tokens=True)], dtype=torch.long)
            captured = {}

            def _post_hook(_mod, _inp, out):
                captured["h_out"] = out.detach().cpu().numpy()[0, -2, :]

            if cfg is not None:
                backend_pt.attach_cartridge(model_pt, cfg, tokenizer=tok)
            spy_handle = model_pt.model.layers[2].register_forward_hook(_post_hook)
            try:
                with torch.no_grad():
                    model_pt(ids)
            finally:
                spy_handle.remove()
                backend_pt.remove_hooks(model_pt)
            return captured["h_out"]

        h_raw_11 = _capture_l2(None, "p11")
        h_raw_10 = _capture_l2(None, "p10_dormant")

        cfg_v21_only = CartridgeRuntimeConfig(
            name="v21_only",
            version="2.0",
            clamp_mode="group_b_threshold_band",
            layer_slices={2: [v21_slice]},
            max_delta_ratio=0.25,
            max_delta_ratio_by_layer={2: 0.25},
        )
        cfg_crowded = CartridgeRuntimeConfig(
            name="crowded",
            version="2.0",
            clamp_mode="group_b_threshold_band",
            layer_slices={2: [v21_slice]},
            max_delta_ratio=0.25,
            max_delta_ratio_by_layer={2: 0.25},
            bridges=[br],
            bridge_marginal_max_delta_ratio=0.0,
            bridge_combined_max_delta_ratio=0.38,
        )
        cfg_uncrowded = CartridgeRuntimeConfig(
            name="uncrowded",
            version="2.0",
            clamp_mode="group_b_threshold_band",
            layer_slices={2: [v21_slice]},
            max_delta_ratio=0.25,
            max_delta_ratio_by_layer={2: 0.25},
            bridges=[br],
            bridge_marginal_max_delta_ratio=0.22,
            bridge_combined_max_delta_ratio=0.38,
        )

        # 1. Dormant bridge (s == 0): uncrowded v2.2 == v2.1 bit-identical!
        h_v21_10 = _capture_l2(cfg_v21_only, "p10_dormant")
        h_uncrowd_10 = _capture_l2(cfg_uncrowded, "p10_dormant")
        self.assertLess(float(np.max(np.abs(h_uncrowd_10 - h_v21_10))), 1e-6)

        # 2. Active bridge (s >= 0.50): uncrowded gives > 1.5x C_pos projection vs crowded,
        #    while total delta norm stays <= 0.38 * ||x||_2!
        h_crowd_11 = _capture_l2(cfg_crowded, "p11")
        h_uncrowd_11 = _capture_l2(cfg_uncrowded, "p11")
        c_proj_crowd = float(np.linalg.norm((h_crowd_11 - h_raw_11)[2:4]))
        c_proj_uncrowd = float(np.linalg.norm((h_uncrowd_11 - h_raw_11)[2:4]))
        self.assertGreater(c_proj_uncrowd, 1.5 * c_proj_crowd)

        norm_x = float(np.linalg.norm(h_raw_11))
        total_delta_norm = float(np.linalg.norm(h_uncrowd_11 - h_raw_11))
        self.assertLessEqual(total_delta_norm, 0.38 * norm_x + 1e-5)

        # Sanity check MLX uncrowding parity if Metal is available
        if HAS_MLX_RUNTIME:
            import mlx.core as mx

            model_mx = _make_mlx_toy(embed_w, layer_ws)
            backend_mx = create_backend("mlx")
            ids_mx = mx.array([tok.encode("p11", add_special_tokens=True)], dtype=mx.int32)
            backend_mx.attach_cartridge(model_mx, cfg_uncrowded, tokenizer=tok)
            try:
                h_mx_logits = np.array(model_mx(ids_mx))[0, -2, :]
            finally:
                backend_mx.remove_hooks(model_mx)
            ids_pt = torch.tensor([tok.encode("p11", add_special_tokens=True)], dtype=torch.long)
            backend_pt.attach_cartridge(model_pt, cfg_uncrowded, tokenizer=tok)
            try:
                with torch.no_grad():
                    h_pt_logits = model_pt(ids_pt)[0, -2, :].numpy()
            finally:
                backend_pt.remove_hooks(model_pt)
            self.assertLess(float(np.max(np.abs(h_mx_logits - h_pt_logits))), 1e-5)

    def test_roundtrip_new_bridge_fields_and_verify_bridge_blind_generation(self) -> None:
        d_model = 12
        q = np.eye(d_model, dtype=np.float32)
        br = SynapticBridgeItem(
            bridge_id="baobab_rt",
            src_layer=12,
            dst_layer=18,
            direct_anchor_k=3,
            direct_gate_min=0.45,
            direct_floor_scale=0.85,
            A_feature_indices=np.array([0], dtype=np.int64),
            A_W_enc=q[:, 0:1].T.copy(),
            A_b_enc=np.array([0.0], dtype=np.float32),
            A_theta=np.array([0.2], dtype=np.float32),
            A_ref_levels_p75=np.array([1.0], dtype=np.float32),
            B_feature_indices=np.array([1], dtype=np.int64),
            B_W_enc=q[:, 1:2].T.copy(),
            B_b_enc=np.array([0.0], dtype=np.float32),
            B_theta=np.array([0.2], dtype=np.float32),
            B_ref_levels_p75=np.array([1.0], dtype=np.float32),
            C_pos_indices=np.array([2, 3, 4], dtype=np.int64),
            C_W_enc_pos=q[:, 2:5].T.copy(),
            C_b_enc_pos=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            C_W_dec_pos=q[:, 2:5].copy(),
            C_theta_base_pos=np.array([0.2, 0.2, 0.2], dtype=np.float32),
            C_q85_neutral_pos=np.array([-0.1, -0.1, -0.1], dtype=np.float32),
            C_sensitivity_G_pos=np.array([0.3, 0.3, 0.3], dtype=np.float32),
            C_band_width_pos=np.array([0.1, 0.1, 0.1], dtype=np.float32),
            C_target_levels_pos=np.array([1.5, 1.5, 1.5], dtype=np.float32),
            M_pos=np.ones((3, 1), dtype=np.float32),
        )
        recipe = BridgeRuleRecipe(
            bridge_id="baobab_rt",
            rule_name="Baobab Roundtrip",
            src_layer=12,
            dst_layer=18,
            bridge_type="type_e",
            anchor_aliases=["猴面包树"],
            train_2x2={"00": ["a"], "10": ["b"], "01": ["c"], "11": ["d"]},
            consequence_pairs=[("t", "f")],
            direct_anchor_k=3,
            direct_gate_min=0.45,
            direct_floor_scale=0.85,
        )

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Recipe JSON round-trip
            rec_path = os.path.join(tmp, "recipe.json")
            save_bridge_recipes_json([recipe], rec_path)
            loaded_rec = load_bridge_recipes_json(rec_path)[0]
            self.assertEqual(loaded_rec.direct_anchor_k, 3)
            self.assertAlmostEqual(loaded_rec.direct_gate_min, 0.45, places=6)
            self.assertAlmostEqual(loaded_rec.direct_floor_scale, 0.85, places=6)

            # 2. Safetensors save/load round-trip
            st_path = os.path.join(tmp, "baobab_rt.safetensors")
            save_synaptic_bridge_safetensors(st_path, br)
            loaded_br = load_synaptic_bridge_safetensors(st_path)
            self.assertEqual(loaded_br.direct_anchor_k, 3)
            self.assertAlmostEqual(loaded_br.direct_gate_min, 0.45, places=6)
            self.assertAlmostEqual(loaded_br.direct_floor_scale, 0.85, places=6)

            # 3. Slot5BridgePacker + load_cartridge_bundle round-trip
            packed_dir = os.path.join(tmp, "packed_cartridge")
            Slot5BridgePacker().pack(
                [br],
                packed_dir,
                name="PackedConceptLeap",
                recipes=[recipe],
                marginal_max_delta_ratio=0.22,
                combined_max_delta_ratio=0.38,
            )
            cfg_bundle = load_cartridge_bundle(packed_dir)
            self.assertAlmostEqual(cfg_bundle.bridge_marginal_max_delta_ratio, 0.22, places=6)
            self.assertAlmostEqual(cfg_bundle.bridge_combined_max_delta_ratio, 0.38, places=6)
            self.assertEqual(cfg_bundle.bridges[0].direct_anchor_k, 3)
            self.assertAlmostEqual(cfg_bundle.bridges[0].direct_gate_min, 0.45, places=6)
            self.assertAlmostEqual(cfg_bundle.bridges[0].direct_floor_scale, 0.85, places=6)

        # 4. verify_bridge_blind_generation with mock generate_fn
        blind_probes = [
            {
                "prompt_11": "住在只有房子大小的小行星上，该如何对待星球的火山？",
                "target_keywords": ["打扫", "烟囱", "早点"],
                "foil_keywords": ["板块运动", "岩浆"],
            },
            {
                "prompt_11": "既然约定做朋友，为什么还需要仪式？",
                "target_c": "仪式使某一天与其他日子不同，让人在四点前就开始幸福。",
                "foil_c": "仪式只是社交礼节和流程规范。",
            },
        ]

        def _mock_generate(prompt: str, use_bridge: bool) -> str:
            if not use_bridge:
                return "火山是板块运动和岩浆活动的结果，仪式只是普通社交礼节。"
            if "火山" in prompt:
                return "活火山和死火山都要像烟囱一样定期打扫，还能用来热早点。"
            return "仪式让某一天不同于其他日子，使人在四点前就开始幸福。"

        blind_rep = verify_bridge_blind_generation(br, blind_probes, generate_fn=_mock_generate)
        self.assertEqual(blind_rep["num_probes"], 2)
        self.assertEqual(blind_rep["triggered_count"], 2)
        self.assertTrue(blind_rep["passed_blind_generation"])
        self.assertGreater(blind_rep["total_target_hit_gain"], 0)
        self.assertGreater(blind_rep["total_foil_suppression"], 0)
        self.assertEqual(len(blind_rep["per_probe"]), 2)
        self.assertIn("base_text", blind_rep["per_probe"][0])
        self.assertIn("bridge_text", blind_rep["per_probe"][0])


class TestBridgeFacadeCompatV22(unittest.TestCase):
    def test_legacy_bridge_facades_match_canonical_miners_package(self):
        import pipeline.bridge_assembler as ba_facade
        import pipeline.bridge_verifier as bv_facade

        self.assertIs(ba_facade.Slot5BridgePacker, Slot5BridgePacker)
        self.assertIs(ba_facade.compile_bridge_recipes, compile_bridge_recipes)
        self.assertIs(bv_facade.verify_bridge_truth_table_prefill, verify_bridge_truth_table_prefill)
        self.assertIs(bv_facade.filter_and_certify_bridges, filter_and_certify_bridges)


if __name__ == "__main__":
    unittest.main()
