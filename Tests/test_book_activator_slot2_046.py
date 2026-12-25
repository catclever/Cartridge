"""
Sandboxed Unit Tests for Zero-Summary Whole-Book `BookActivator` Slot 2 Engine & Miner
(`Tests/test_book_activator_slot2_046.py`, Wave 1 Component A `_task_046`).

Uses `importlib.util.spec_from_file_location` + `sys.modules` aliasing so the `_task_046`
draft modules are tested directly without modifying any existing repository files.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

import numpy as np
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_and_alias_draft(draft_rel: str, canonical_name: str):
    draft_path = REPO_ROOT / draft_rel
    if not draft_path.is_file():
        # Post-merge fallback to canonical module name
        return __import__(canonical_name, fromlist=["*"])
    spec = importlib.util.spec_from_file_location(canonical_name, str(draft_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[canonical_name] = mod
    spec.loader.exec_module(mod)
    return mod


ba_rt = _load_and_alias_draft(
    "pipeline/runtime/book_activator_task_046.py",
    "pipeline.runtime.book_activator",
)
ba_miner = _load_and_alias_draft(
    "pipeline/miners/cognition_book_activator_task_046.py",
    "pipeline.miners.cognition_book_activator",
)

from pipeline.runtime.gearbox import TurnProbeIsolationSpec  # noqa: E402

BookActivatorLayerParam = ba_rt.BookActivatorLayerParam
BookActivatorSlot2Bank = ba_rt.BookActivatorSlot2Bank
BookActivatorSlot2Hook = ba_rt.BookActivatorSlot2Hook
CARTRIDGE_BOOK_ACTIVATOR_FORMAT_ID = ba_rt.CARTRIDGE_BOOK_ACTIVATOR_FORMAT_ID
UPSTREAM_BOOK_ACTIVATOR_FORMAT_ID = ba_rt.UPSTREAM_BOOK_ACTIVATOR_FORMAT_ID
DEFAULT_BOOK_ACTIVATOR_ALPHAS = ba_rt.DEFAULT_BOOK_ACTIVATOR_ALPHAS
DEFAULT_BOOK_ACTIVATOR_LAYERS = ba_rt.DEFAULT_BOOK_ACTIVATOR_LAYERS
DEFAULT_BOOK_ACTIVATOR_MAX_DELTA_RATIO = ba_rt.DEFAULT_BOOK_ACTIVATOR_MAX_DELTA_RATIO
DEFAULT_OUTLIER_MULTIPLIER = ba_rt.DEFAULT_OUTLIER_MULTIPLIER
_mlx_available = ba_rt._mlx_available
orthonormalize_columns = ba_rt.orthonormalize_columns
unit_vector_f64 = ba_rt.unit_vector_f64

BookPassage = ba_miner.BookPassage
build_proper_noun_substitution_pairs = ba_miner.build_proper_noun_substitution_pairs
capture_book_passages_with_chapter_context = ba_miner.capture_book_passages_with_chapter_context
compile_book_activator_slot2_bank = ba_miner.compile_book_activator_slot2_bank
extract_unlabeled_book_passages = ba_miner.extract_unlabeled_book_passages
fit_bipolar_1d_activator = ba_miner.fit_bipolar_1d_activator
fit_ccs_subspace = ba_miner.fit_ccs_subspace
fit_shell_basis_v_lit = ba_miner.fit_shell_basis_v_lit
mine_book_activator_slot2_bank = ba_miner.mine_book_activator_slot2_bank
prune_and_route_book_facets = ba_miner.prune_and_route_book_facets


def _make_synthetic_bank(
    *,
    d_model: int = 32,
    d_c: int = 8,
    k_sel: int = 4,
    layers: Sequence[int] = DEFAULT_BOOK_ACTIVATOR_LAYERS,
    score_mode: str = "subspace_energy",
    chat_gate_mode: str = "user_span_causal_mean_latch",
    tau_chat: float = 1.5,
    sat_chat: float = 4.0,
    tau_raw: float = 2.0,
    sat_raw: float = 5.0,
    rms: float = 4.0,
    max_delta_ratio: float = DEFAULT_BOOK_ACTIVATOR_MAX_DELTA_RATIO,
    gate_warmup_tokens: int = 2,
    seed: int = 7,
) -> BookActivatorSlot2Bank:
    rng = np.random.default_rng(seed)
    layer_params: Dict[int, BookActivatorLayerParam] = {}
    for l_i in layers:
        G = rng.normal(size=(d_model, 2 + d_c))
        Q = orthonormalize_columns(G)
        V_lit = Q[:, :2].astype(np.float32)
        W_ccs = Q[:, 2 : 2 + d_c].astype(np.float32)
        A_raw = rng.normal(size=(d_c, k_sel))
        A_units = np.stack([unit_vector_f64(A_raw[:, j]) for j in range(k_sel)], axis=1).astype(np.float32)
        U_steer = np.stack(
            [unit_vector_f64(W_ccs.astype(np.float64) @ A_units[:, j].astype(np.float64)) for j in range(k_sel)],
            axis=0,
        ).astype(np.float32)
        U_gate_basis = orthonormalize_columns(A_units.astype(np.float64)).astype(np.float32)
        mu_bg = rng.normal(scale=0.1, size=(d_model,)).astype(np.float32)
        mu_chat_obj = rng.normal(scale=0.3, size=(d_c,)).astype(np.float32)
        mu_raw_obj = np.zeros((d_c,), dtype=np.float32)
        sel_ids = tuple(range(0, k_sel * 2, 2))
        layer_params[int(l_i)] = BookActivatorLayerParam(
            layer=int(l_i),
            rms=rms,
            mu_bg=mu_bg,
            V_lit=V_lit,
            W_ccs=W_ccs,
            A_units=A_units,
            U_steer=U_steer,
            U_gate_basis=U_gate_basis,
            mu_chat_obj=mu_chat_obj,
            mu_raw_obj=mu_raw_obj,
            tau_chat=tau_chat,
            sat_chat=sat_chat,
            tau_raw=tau_raw,
            sat_raw=sat_raw,
            selected_unit_ids=sel_ids,
            diagnostics={"max_vlit_orthogonality_error": 0.0, "gate_subspace_rank": int(U_gate_basis.shape[1])},
        )
    return BookActivatorSlot2Bank(
        book_id="synthetic_prince",
        layer_params=layer_params,
        alpha_by_layer={int(l): DEFAULT_BOOK_ACTIVATOR_ALPHAS.get(int(l), 0.14) for l in layers},
        variant_name="k32_s2a_cog_mid",
        score_mode=score_mode,
        chat_gate_mode=chat_gate_mode,
        max_delta_ratio=max_delta_ratio,
        gate_warmup_tokens=gate_warmup_tokens,
        pruning_audit={
            "filter_mode": "s2a_auto_cog_filtered",
            "selected_unit_ids": list(range(0, k_sel * 2, 2)),
            "plot_or_local_facets": [{"unit_id": 1, "routing_reason": "single_chapter_local"}],
        },
    )


class _ToyCharTokenizer:
    """Deterministic char-level tokenizer with chat special tokens & BOS."""

    def __init__(self, bos_token_id: Optional[int] = 1) -> None:
        self.bos_token_id = bos_token_id
        self.eos_token_id = 2
        self._specials = {
            "<|im_start|>": 3,
            "<|im_end|>": 4,
        }
        self.special_token_ids = {1, 2, 3, 4}
        self.chat_template = "dummy"

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._specials.get(tok, -1)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kw) -> str:
        content = messages[-1]["content"]
        return f"<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids: List[int] = []
        if add_special_tokens and self.bos_token_id is not None:
            ids.append(self.bos_token_id)
        i = 0
        s = str(text)
        while i < len(s):
            matched = False
            for sp, sid in self._specials.items():
                if s.startswith(sp, i):
                    ids.append(sid)
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                ids.append(10 + (ord(s[i]) % 200))
                i += 1
        return ids


class _ToyIDBackend:
    """Synthetic deterministic backend supporting both `extract_multilayer_from_ids` and `extract_layer_activations`."""

    def __init__(self, d_model: int = 24, *, spike_token_ids: Optional[Set[int]] = None) -> None:
        self.d_model = d_model
        self.precision = "bf16"
        self.spike_token_ids = set(spike_token_ids or ())
        self.window_calls: List[List[int]] = []
        rng = np.random.default_rng(123)
        self.emb = rng.normal(scale=0.6, size=(256, d_model)).astype(np.float32)

    def _embed_ids(self, tids: Sequence[int], layer: int) -> np.ndarray:
        arr = np.zeros((len(tids), self.d_model), dtype=np.float32)
        layer_scale = 1.0 + 0.02 * float(layer)
        # Subtle causal context bias + clean token identity
        running = np.zeros((self.d_model,), dtype=np.float32)
        for i, tid in enumerate(tids):
            vec = self.emb[int(tid) % 256] * layer_scale
            running = 0.1 * running + 0.9 * vec
            arr[i] = running
            if int(tid) in self.spike_token_ids:
                arr[i] = arr[i] + 50.0 * np.ones((self.d_model,), dtype=np.float32)
        return arr

    def extract_multilayer_from_ids(self, _model: Any, win_ids: Sequence[int], layers: Sequence[int]) -> Dict[int, np.ndarray]:
        self.window_calls.append(list(win_ids))
        return {int(l): self._embed_ids(win_ids, int(l)) for l in layers}

    def extract_layer_activations(
        self,
        _model: Any,
        tokenizer: Any,
        texts: Sequence[str],
        target_layer: int,
        exclude_special_tokens: bool = True,
        pooling: str = "none",
    ) -> List[np.ndarray]:
        out = []
        for t in texts:
            ids = tokenizer.encode(t, add_special_tokens=False)
            if exclude_special_tokens:
                ids = [x for x in ids if x not in tokenizer.special_token_ids]
            if not ids:
                ids = [10]
            h = self._embed_ids(ids, int(target_layer))
            out.append(h if pooling == "none" else np.mean(h, axis=0))
        return out


class TestBookActivatorSlot2(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Chapter Parsing & Windowed Masked Pooling + Outlier Filtering
    # ------------------------------------------------------------------
    def test_extract_unlabeled_book_passages_zh_and_en(self) -> None:
        zh_book = (
            "第一章 相遇\n\n"
            "真正的本质往往用眼睛是看不见的，只有用心才能看得清楚。\n\n"
            "第二章 驯养\n\n"
            "如果你驯养了我，我们就彼此需要，你对我来说就是独一无二的。\n\n"
            "第三章 星球\n\n"
            "大人们总喜欢数字，却很少问一朵花的声音和清晨的光芒。"
        )
        zh_passages = extract_unlabeled_book_passages(zh_book, min_chars=16, max_chars=260, book_stem="lp_zh")
        self.assertEqual(len({p.chapter_id for p in zh_passages}), 3)
        self.assertEqual(zh_passages[0].chapter_name, "第一章 相遇")
        self.assertEqual(zh_passages[2].chapter_id, 2)

        en_book = (
            "Chapter 1 The Drawing\n\n"
            "Grown-ups never understand anything by themselves, and it is tiresome for children to explain.\n\n"
            "Chapter 2 The Fox\n\n"
            "It is only with the heart that one can see rightly; what is essential is invisible to the eye.\n\n"
            "Chapter 3 The Well\n\n"
            "The water we drank together was born of the walk under the stars and the song of the pulley."
        )
        en_passages = extract_unlabeled_book_passages(en_book, min_chars=20, max_chars=260, book_stem="lp_en")
        self.assertEqual(len({p.chapter_id for p in en_passages}), 3)
        self.assertEqual(en_passages[1].chapter_name, "Chapter 2 The Fox")

    def test_chapter_window_masking_and_outlier_filtering(self) -> None:
        tok = _ToyCharTokenizer(bos_token_id=1)
        spike_tid = 10 + (ord("!") % 200)
        backend = _ToyIDBackend(d_model=16, spike_token_ids={spike_tid})
        passages = [
            BookPassage("p0", "A" * 18, chapter_id=0, span_index_in_chapter=0, chapter_name="Ch0"),
            BookPassage("p1", "B" * 12 + "!" + "B" * 6, chapter_id=0, span_index_in_chapter=1, chapter_name="Ch0"),
            BookPassage("p2", "C" * 20, chapter_id=0, span_index_in_chapter=2, chapter_name="Ch0"),
        ]
        # Force sliding window so p2 gets preceding left context from p1
        means, meta = capture_book_passages_with_chapter_context(
            backend,
            None,
            tok,
            passages,
            layers=(18, 20),
            window_tokens=36,
            min_left_tokens=12,
            outlier_multiplier=5.0,
            skip_prefix_positions=1,
            return_metadata=True,
        )
        self.assertEqual(means[18].shape, (3, 16))
        self.assertEqual(means[20].shape, (3, 16))
        self.assertGreaterEqual(meta["n_forward_windows"], 2)
        self.assertGreater(meta["left_ctx_tokens"][2], 0)
        # Spike token '!' inside p1 MUST be filtered out -> finite normal norm matching non-spike B vectors
        self.assertTrue(np.all(np.isfinite(means[18])))
        self.assertLess(float(np.linalg.norm(means[18][1])), 5.0)
        # Exact token count for p1 excludes the single '!' spike token (19 - 1 = 18)
        self.assertEqual(meta["ntoks"][1], 18)

    # ------------------------------------------------------------------
    # 2. Fit-Time L2 Normalization vs Raw-Energy Inference
    # ------------------------------------------------------------------
    def test_fit_l2_normalize_prevents_outlier_hijack(self) -> None:
        rng = np.random.default_rng(11)
        d_c = 12
        # 4 distinct unit clusters (8 samples each) + 1 extreme 80x-norm outlier exclamation
        centers = np.eye(d_c, dtype=np.float64)[:4]
        Z_list = []
        for c in centers:
            for _ in range(8):
                Z_list.append(c + rng.normal(scale=0.05, size=(d_c,)))
        outlier_dir = unit_vector_f64(np.eye(d_c)[5])
        Z_list.append(80.0 * outlier_dir)
        Z = np.stack(Z_list, axis=0)

        res_norm = fit_bipolar_1d_activator(Z, k=4, fit_l2_normalize=True, seed=0, n_iters=60)
        atoms_n = res_norm["atoms"]
        self.assertEqual(atoms_n.shape, (d_c, 4))
        # Every atom strictly unit-norm
        np.testing.assert_allclose(np.linalg.norm(atoms_n, axis=0), np.ones(4), atol=1e-6)
        # None of the 4 learned atoms should be hijacked by the single 80x outlier!
        max_outlier_cos = float(np.max(np.abs(outlier_dir @ atoms_n)))
        self.assertLess(max_outlier_cos, 0.5)
        # Raw energy inference preserves the 80x outlier magnitude in `signed_raw`
        self.assertGreater(float(np.max(np.abs(res_norm["signed_raw"][-1]))), 0.1)
        self.assertTrue(res_norm["fit_l2_normalize"])
        # Determinism check
        res_repeat = fit_bipolar_1d_activator(Z, k=4, fit_l2_normalize=True, seed=0, n_iters=60)
        np.testing.assert_allclose(atoms_n, res_repeat["atoms"], atol=1e-12)

    # ------------------------------------------------------------------
    # 3. Rule 3 Auto-Pruning & Cognitive-vs-Plot Facet Routing
    # ------------------------------------------------------------------
    def test_rule3_pruning_and_cognitive_vs_plot_routing(self) -> None:
        d_c = 6
        # Construct 6 atoms:
        #   0: cognitive A (high cross-chapter spread + high PN invariance)
        #   1: cognitive B (high cross-chapter spread + high PN invariance)
        #   2: single-chapter local plot facet (fires ONLY in chapter 0)
        #   3: duplicate of unit 0 (cos > 0.99)
        #   4: dead unit (zero firing)
        #   5: entity-locked facet (cross-chapter spread, LOW PN invariance)
        A = np.eye(d_c, dtype=np.float64)
        A[:, 3] = unit_vector_f64(A[:, 0] + 0.05 * A[:, 1])  # near-duplicate of 0

        passages: List[BookPassage] = []
        Z_rows: List[np.ndarray] = []
        # 4 chapters, 3 passages for cog 0 & cog 1 & entity-locked 5
        for ch in range(4):
            passages.append(BookPassage(f"c{ch}_u0", "t" * 30, chapter_id=ch))
            Z_rows.append(4.0 * A[:, 0])
            passages.append(BookPassage(f"c{ch}_u1", "t" * 30, chapter_id=ch))
            Z_rows.append(4.0 * A[:, 1])
            passages.append(BookPassage(f"c{ch}_u5", "t" * 30, chapter_id=ch))
            Z_rows.append(4.0 * A[:, 5])
        # Single-chapter burst for unit 2 strictly in chapter 0
        for j in range(6):
            passages.append(BookPassage(f"c0_plot_{j}", "t" * 30, chapter_id=0))
            Z_rows.append(5.0 * A[:, 2])
        # Cross-chapter firing for near-duplicate unit 3 so Rule 3 exercises `duplicate` pruning
        for ch in range(4):
            passages.append(BookPassage(f"c{ch}_u3", "t" * 30, chapter_id=ch))
            Z_rows.append(4.0 * A[:, 3])
        Z_book = np.stack(Z_rows, axis=0)

        # PN substitution pairs: units 0,1 invariant; unit 5 flips sign/orthogonally
        Z_pn_orig = np.array(
            [
                4.0 * A[:, 0] + 3.0 * A[:, 1] + 4.0 * A[:, 5],
                2.0 * A[:, 0] + 5.0 * A[:, 1] + 2.0 * A[:, 5],
                5.0 * A[:, 0] + 1.0 * A[:, 1] + 5.0 * A[:, 5],
            ],
            dtype=np.float64,
        )
        Z_pn_sub = np.array(
            [
                4.0 * A[:, 0] + 3.0 * A[:, 1] - 4.0 * A[:, 5],
                2.0 * A[:, 0] + 5.0 * A[:, 1] - 2.0 * A[:, 5],
                5.0 * A[:, 0] + 1.0 * A[:, 1] - 5.0 * A[:, 5],
            ],
            dtype=np.float64,
        )

        audit = prune_and_route_book_facets(
            A,
            Z_book,
            passages,
            Z_pn_orig=Z_pn_orig,
            Z_pn_sub=Z_pn_sub,
            filter_mode="s2a_auto_cog_filtered",
            cog_keep_ratio=0.66,
            max_single_chapter_share=0.65,
            dup_cos_threshold=0.85,
            min_keep=2,
            top_m=1,
        )
        self.assertIn(4, audit["rule3_pruned"]["dead"])
        self.assertIn(2, audit["rule3_pruned"]["local"])
        self.assertIn(3, audit["rule3_pruned"]["duplicate"])
        self.assertEqual(audit["selected_unit_ids"], [0, 1])
        plot_ids = {row["unit_id"] for row in audit["plot_or_local_facets"]}
        self.assertEqual(plot_ids, {2, 3, 4, 5})

    # ------------------------------------------------------------------
    # 4. V_lit Orthogonality & Zero modern_lit in Deadzones
    # ------------------------------------------------------------------
    def test_v_lit_orthogonality_and_modern_lit_excluded_from_deadzones(self) -> None:
        rng = np.random.default_rng(19)
        D = 24
        H_lit = rng.normal(loc=1.5, scale=0.3, size=(20, D))
        H_obj = rng.normal(loc=0.0, scale=0.3, size=(20, D))
        H_chat = rng.normal(loc=-0.5, scale=0.3, size=(20, D))
        H_book = rng.normal(loc=0.3, scale=1.0, size=(24, D))
        passages = [BookPassage(f"p{i}", "book text content " * 3, chapter_id=i % 4) for i in range(24)]

        V_lit = fit_shell_basis_v_lit(H_lit, H_obj, rank=2)
        np.testing.assert_allclose(V_lit.T @ V_lit, np.eye(V_lit.shape[1]), atol=1e-10)
        ccs = fit_ccs_subspace(H_book, H_lit, H_obj, V_lit=V_lit, d_c=8, pca_dim=16, contrastive_lambda=0.5)
        self.assertLess(float(np.max(np.abs(ccs.W_ccs.T @ V_lit))), 1e-10)

        # Forbidden deadzone tag MUST raise ValueError
        with self.assertRaises(ValueError):
            compile_book_activator_slot2_bank(
                book_id="test",
                passages=passages,
                layers=(18,),
                book_by_layer={18: H_book},
                lit_bg_by_layer={18: H_lit},
                obj_raw_by_layer={18: H_obj},
                chat_obj_by_layer={18: H_chat},
                deadzone_source_tags=("d_off_objective", "modern_lit_bg"),
            )

        # Compile valid bank and assert strict V_lit orthogonality on U_steer & W_ccs
        bank = compile_book_activator_slot2_bank(
            book_id="orth_test",
            passages=passages,
            layers=(18, 20, 22),
            book_by_layer={18: H_book, 20: H_book, 22: H_book},
            lit_bg_by_layer={18: H_lit, 20: H_lit, 22: H_lit},
            obj_raw_by_layer={18: H_obj, 20: H_obj, 22: H_obj},
            chat_obj_by_layer={18: H_chat, 20: H_chat, 22: H_chat},
            d_c=8,
            pca_dim=16,
            k=6,
            n_iters_bipolar=20,
        )
        for l_i in bank.layers:
            lp = bank.layer_params[l_i]
            self.assertLess(float(np.max(np.abs(lp.U_steer @ lp.V_lit))), 1e-6)
            self.assertLess(float(np.max(np.abs(lp.W_ccs.T @ lp.V_lit))), 1e-6)
        self.assertIs(bank.metadata["cohab_orthogonalized_against_slot3"], False)
        self.assertTrue(bank.metadata["tier_a_modern_lit_excluded_from_tau"])

        # Perturbing ONLY modern_lit_bg magnitude inside deadzone-check: mu_raw_obj stays exact 0.0
        for l_i in bank.layers:
            np.testing.assert_allclose(bank.layer_params[l_i].mu_raw_obj, 0.0, atol=1e-7)

    # ------------------------------------------------------------------
    # 5. Canonical + Upstream Format Roundtrip & Redline Enforcement
    # ------------------------------------------------------------------
    def test_canonical_and_upstream_safetensors_roundtrip_and_redlines(self) -> None:
        bank = _make_synthetic_bank()
        # Duck-typing attributes compatible with Slot2CognitionBank
        self.assertEqual(bank.persona_id, "synthetic_prince")
        self.assertEqual(bank.layers, (18, 20, 22))
        self.assertEqual(bank.d_model, 32)
        self.assertEqual(bank.num_clusters, 4)
        self.assertEqual(bank.score_mode, "subspace_energy")
        self.assertEqual(bank.gate_mode, "causal_ema")
        self.assertEqual(bank.chat_gate_mode, "user_span_causal_mean_latch")
        self.assertEqual(bank.router_mode, "topk_r2")
        self.assertEqual(bank.router_ema_rho, bank.ema_rho)
        self.assertIs(bank.metadata["cohab_orthogonalized_against_slot3"], False)

        # Hard redline rejections
        for bad_kw in (
            {"softplus_floor": 0.05},
            {"apply_b_dec_to_input": True},
            {"steer_prefill_mask_mode": "steer_all"},
            {"skip_prefix_positions": 0},
        ):
            with self.assertRaises(ValueError):
                BookActivatorSlot2Bank(book_id="bad", layer_params=bank.layer_params, **bad_kw)

        with tempfile.TemporaryDirectory() as tmp:
            # Canonical roundtrip
            st_canon, cfg_canon = bank.save_safetensors(os.path.join(tmp, "canon.safetensors"))
            loaded_c = BookActivatorSlot2Bank.load_safetensors(st_canon)
            self.assertEqual(loaded_c.format_id, CARTRIDGE_BOOK_ACTIVATOR_FORMAT_ID)
            self.assertEqual(loaded_c.book_id, bank.book_id)
            self.assertEqual(loaded_c.layers, bank.layers)
            for l_i in bank.layers:
                np.testing.assert_allclose(loaded_c.layer_params[l_i].W_ccs, bank.layer_params[l_i].W_ccs, atol=0.0)
                np.testing.assert_allclose(loaded_c.layer_params[l_i].U_steer, bank.layer_params[l_i].U_steer, atol=0.0)
                self.assertEqual(loaded_c.layer_params[l_i].selected_unit_ids, bank.layer_params[l_i].selected_unit_ids)

            # Upstream invoker format roundtrip (exact keys matching k32_s2a_cog_mid_config.json)
            st_up, cfg_up = bank.save_safetensors(
                os.path.join(tmp, "k32_s2a_cog_mid.safetensors"),
                format_id=UPSTREAM_BOOK_ACTIVATOR_FORMAT_ID,
            )
            cfg_obj = json.loads(Path(cfg_up).read_text(encoding="utf-8"))
            self.assertEqual(cfg_obj["format"], UPSTREAM_BOOK_ACTIVATOR_FORMAT_ID)
            for req_key in ("book_id", "variant_name", "layers", "gate_metric", "alpha_by_layer", "layer_params", "pruning_audit", "compilation_metadata"):
                self.assertIn(req_key, cfg_obj)
            with safe_open(st_up, framework="numpy") as f:
                keys = set(f.keys())
            for l_i in (18, 20, 22):
                for suffix in ("mu_bg", "V_lit", "W_ccs", "A_units", "U_steer", "U_gate_basis", "mu_chat_obj", "mu_raw_obj"):
                    self.assertIn(f"L{l_i}.{suffix}", keys)

            loaded_u = BookActivatorSlot2Bank.load_safetensors(st_up)
            self.assertEqual(loaded_u.format_id, UPSTREAM_BOOK_ACTIVATOR_FORMAT_ID)
            self.assertEqual(loaded_u.persona_id, "synthetic_prince")
            self.assertEqual(loaded_u.score_mode, "subspace_energy")
            self.assertEqual(loaded_u.pruning_audit["selected_unit_ids"], bank.pruning_audit["selected_unit_ids"])

            # Delete sibling JSON to verify safetensors header fallback works
            os.remove(cfg_canon)
            loaded_hdr = BookActivatorSlot2Bank.load_safetensors(st_canon)
            self.assertEqual(loaded_hdr.book_id, bank.book_id)

    # ------------------------------------------------------------------
    # 6. Dual-Center Latch, Zero Decode Drift, Chunk Invariance & Parity
    # ------------------------------------------------------------------
    def _build_chat_signal(
        self, bank: BookActivatorSlot2Bank, layer: int, seq_len: int, *, active: bool, seed: int = 101
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        lp = bank.layer_params[layer]
        d = bank.d_model
        mu_chat_amb = lp.mu_chat_obj @ lp.W_ccs.T
        base = lp.mu_bg[None, :] + mu_chat_amb[None, :]
        noise = rng.normal(scale=0.04, size=(seq_len, d)).astype(np.float32)
        if active:
            sig = (lp.sat_chat * 1.4) * lp.U_steer[0][None, :] + (lp.sat_chat * 0.6) * lp.U_steer[1][None, :]
            return (base + noise + sig).astype(np.float32)
        return (base + noise).astype(np.float32)

    def test_chat_latch_dormant_short_circuit_and_zero_decode_drift(self) -> None:
        bank = _make_synthetic_bank(rms=4.0, tau_chat=1.5, sat_chat=4.0, gate_warmup_tokens=2)
        l0 = 18
        lp = bank.layer_params[l0]
        # User span [2, 10), splice span [11, 15), expected prefill = 16 (Token-0 at 15)
        iso = TurnProbeIsolationSpec(
            user_probe_span=(2, 10),
            splice_span=(11, 15),
            expected_prefill_tokens=16,
            gearbox_tokens=4,
        )

        # (A) Dormant turn: 64 adversarial high-energy decode tokens MUST stay exact 0.0 delta!
        h_dorm = self._build_chat_signal(bank, l0, 16, active=False, seed=21)
        hk_d = BookActivatorSlot2Hook(bank)
        hk_d.reset_turn(isolation=iso)
        out_pf = hk_d.apply_layer(l0, h_dorm)
        np.testing.assert_allclose(out_pf, h_dorm, atol=0.0)

        h_adv_dec = self._build_chat_signal(bank, l0, 1, active=True, seed=99)
        for _ in range(64):
            out_dec = hk_d.apply_layer(l0, h_adv_dec)
            self.assertIs(out_dec, h_adv_dec)  # exact O(1) identity short-circuit!
        aud_d = hk_d.summarize_turn_audit()
        self.assertTrue(aud_d["chat_gate_latched"])
        self.assertFalse(aud_d["decode_latched_triggered"])
        self.assertEqual(aud_d["decode_calls"], 64)
        self.assertEqual(aud_d["decode_short_circuits"], 64)
        self.assertEqual(aud_d["decode_short_circuit_rate"], 1.0)
        self.assertEqual(aud_d["tokens_fired"], 0)

        # (B) Active turn: [0, max(u1, s1)) == [0, 15) MUST have exact 0.0 delta; 64 decode steps have ZERO EMA drift!
        h_act = self._build_chat_signal(bank, l0, 16, active=True, seed=22)
        hk_a = BookActivatorSlot2Hook(bank)
        hk_a.reset_turn(isolation=iso)
        out_a_pf = hk_a.apply_layer(l0, h_act)
        # Strict post-user-span mask [0, 15) untouched (sinks, user prompt, <|im_end|>, splice_span)
        np.testing.assert_allclose(out_a_pf[:15], h_act[:15], atol=0.0)
        # Token-0 at pos 15 MUST fire!
        delta_t0 = out_a_pf[15] - h_act[15]
        self.assertGreater(float(np.linalg.norm(delta_t0)), 1e-3)

        # Feed 64 decode tokens equal to a fixed quiet base vector vs adversarial opposite vector:
        # delta MUST be IDENTICAL across all 64 steps (zero decode EMA drift)!
        h_dec_quiet = self._build_chat_signal(bank, l0, 1, active=False, seed=77)
        h_dec_opp = (
            lp.mu_bg[None, :]
            + (lp.mu_chat_obj @ lp.W_ccs.T)[None, :]
            - (lp.sat_chat * 1.2) * lp.U_steer[2][None, :]
        ).astype(np.float32)
        deltas_step = []
        for step in range(64):
            h_step = h_dec_quiet if (step % 2 == 0) else h_dec_opp
            out_step = hk_a.apply_layer(l0, h_step)
            d_step = out_step[0] - h_step[0]
            # Per-token norm ceiling
            self.assertLessEqual(
                float(np.linalg.norm(d_step)),
                float(np.linalg.norm(h_step[0])) * bank.max_delta_ratio + 1e-5,
            )
            deltas_step.append(d_step)
        # All even steps have identical h_norm -> bit-identical delta across steps 0..62!
        for step in range(2, 64, 2):
            np.testing.assert_allclose(deltas_step[step], deltas_step[0], atol=1e-6)
        # Even odd vs even steps share exact unit direction (same latched gate & routing)!
        u0 = unit_vector_f64(deltas_step[0])
        u1 = unit_vector_f64(deltas_step[1])
        self.assertGreater(float(np.dot(u0, u1)), 0.99999)

    def test_chunked_prefill_invariance_chat_and_raw(self) -> None:
        bank = _make_synthetic_bank(rms=4.0, tau_chat=1.5, sat_chat=4.0, tau_raw=1.5, sat_raw=4.0, gate_warmup_tokens=2)
        l0 = 20
        iso = TurnProbeIsolationSpec(
            user_probe_span=(2, 10),
            splice_span=(11, 15),
            expected_prefill_tokens=18,
            gearbox_tokens=4,
        )
        h_full = self._build_chat_signal(bank, l0, 18, active=True, seed=31)
        hk_full = BookActivatorSlot2Hook(bank)
        hk_full.reset_turn(isolation=iso)
        out_full = hk_full.apply_layer(l0, h_full)

        # Split inside [u0, u1), right at u1=10, inside splice_span [11, 15), and at s1=15
        for splits in ((5, 10, 13, 15), (6, 12), (3, 7, 10, 11, 14, 15, 16)):
            hk_c = BookActivatorSlot2Hook(bank)
            hk_c.reset_turn(isolation=iso)
            chunks = []
            prev = 0
            for sp in splits + (18,):
                chunks.append(hk_c.apply_layer(l0, h_full[prev:sp]))
                prev = sp
            out_chunked = np.concatenate(chunks, axis=0)
            diff = float(np.max(np.abs(out_full - out_chunked)))
            self.assertLessEqual(diff, 1e-5, msg=f"chat split {splits} diff={diff}")
            np.testing.assert_allclose(out_chunked[:15], h_full[:15], atol=0.0)

        # Raw mode chunked-prefill invariance with token_ids
        rng = np.random.default_rng(44)
        lp = bank.layer_params[l0]
        h_raw = (lp.mu_bg[None, :] + (lp.sat_raw * 1.5) * lp.U_steer[0][None, :] + rng.normal(scale=0.05, size=(12, 32))).astype(np.float32)
        tids = [100 + i for i in range(12)]
        hk_rf = BookActivatorSlot2Hook(bank)
        hk_rf.reset_turn(isolation=None, token_ids=tids)
        out_rf = hk_rf.apply_layer(l0, h_raw)
        hk_rc = BookActivatorSlot2Hook(bank)
        hk_rc.reset_turn(isolation=None, token_ids=tids)
        out_rc = np.concatenate(
            [
                hk_rc.apply_layer(l0, h_raw[:4]),
                hk_rc.apply_layer(l0, h_raw[4:9]),
                hk_rc.apply_layer(l0, h_raw[9:]),
            ],
            axis=0,
        )
        self.assertLessEqual(float(np.max(np.abs(out_rf - out_rc))), 1e-5)

        # Spike immunity in raw mode: 20x rms outlier on quiet background stays exact 0.0 delta
        h_quiet = np.broadcast_to(lp.mu_bg[None, :], (10, 32)).copy().astype(np.float32)
        h_spike = h_quiet.copy()
        h_spike[3] = lp.mu_bg + (20.0 * lp.rms) * lp.U_steer[0]
        hk_sp = BookActivatorSlot2Hook(bank)
        hk_sp.reset_turn(isolation=None, token_ids=[50 + i for i in range(10)])
        out_sp = hk_sp.apply_layer(l0, h_spike)
        np.testing.assert_allclose(out_sp, h_spike, atol=0.0)

    def test_numpy_torch_mlx_parity_and_both_score_modes(self) -> None:
        import torch

        has_mlx = _mlx_available()
        if has_mlx:
            import mlx.core as mx

        for score_mode in ("subspace_energy", "subspace_purity"):
            # Isotropic noise in R^32 has purity ~sqrt(4/32)=0.354; pick tau_c above noise floor & below signal (~0.99)
            tau_c = 1.0 if score_mode == "subspace_energy" else 0.55
            sat_c = 4.0 if score_mode == "subspace_energy" else 0.95
            bank = _make_synthetic_bank(
                score_mode=score_mode,
                tau_chat=tau_c,
                sat_chat=sat_c,
                tau_raw=tau_c,
                sat_raw=sat_c,
                gate_warmup_tokens=2,
            )
            l0 = 22
            iso = TurnProbeIsolationSpec(
                user_probe_span=(2, 9),
                splice_span=(10, 14),
                expected_prefill_tokens=16,
                gearbox_tokens=4,
            )
            # 3D batch of 2 (item 0 active, item 1 dormant)
            h_act = self._build_chat_signal(bank, l0, 16, active=True, seed=55)
            h_drm = self._build_chat_signal(bank, l0, 16, active=False, seed=56)
            h_batch = np.stack([h_act, h_drm], axis=0).astype(np.float32)

            # Chat mode parity
            hk_np = BookActivatorSlot2Hook(bank)
            hk_np.reset_turn(isolation=iso)
            out_np = hk_np.apply_layer(l0, h_batch)
            self.assertGreater(float(np.linalg.norm(out_np[0, 15] - h_batch[0, 15])), 1e-4)
            np.testing.assert_allclose(out_np[:, :14], h_batch[:, :14], atol=0.0)
            np.testing.assert_allclose(out_np[1], h_batch[1], atol=0.0)

            hk_pt = BookActivatorSlot2Hook(bank)
            hk_pt.reset_turn(isolation=iso)
            out_pt = hk_pt.apply_layer(l0, torch.from_numpy(h_batch)).numpy()
            self.assertLess(float(np.max(np.abs(out_np - out_pt))), 1e-5, msg=f"torch chat {score_mode}")

            if has_mlx:
                hk_mx = BookActivatorSlot2Hook(bank)
                hk_mx.reset_turn(isolation=iso)
                out_mx_arr = hk_mx.apply_layer(l0, mx.array(h_batch, dtype=mx.float32))
                mx.eval(out_mx_arr)
                out_mx = np.asarray(out_mx_arr, dtype=np.float32)
                self.assertLess(float(np.max(np.abs(out_np - out_mx))), 1e-5, msg=f"mlx chat {score_mode}")

            # Raw mode parity (2D input)
            hk_r_np = BookActivatorSlot2Hook(bank)
            hk_r_np.reset_turn(isolation=None, token_ids=[10 + i for i in range(16)])
            out_r_np = hk_r_np.apply_layer(l0, h_act)

            hk_r_pt = BookActivatorSlot2Hook(bank)
            hk_r_pt.reset_turn(isolation=None, token_ids=[10 + i for i in range(16)])
            out_r_pt = hk_r_pt.apply_layer(l0, torch.from_numpy(h_act)).numpy()
            self.assertLess(float(np.max(np.abs(out_r_np - out_r_pt))), 1e-5, msg=f"torch raw {score_mode}")

            if has_mlx:
                hk_r_mx = BookActivatorSlot2Hook(bank)
                hk_r_mx.reset_turn(isolation=None, token_ids=[10 + i for i in range(16)])
                out_r_mx_arr = hk_r_mx.apply_layer(l0, mx.array(h_act, dtype=mx.float32))
                mx.eval(out_r_mx_arr)
                out_r_mx = np.asarray(out_r_mx_arr, dtype=np.float32)
                self.assertLess(float(np.max(np.abs(out_r_np - out_r_mx))), 1e-5, msg=f"mlx raw {score_mode}")

    # ------------------------------------------------------------------
    # 7. End-to-End Synthetic Whole-Book Mining Pipeline
    # ------------------------------------------------------------------
    def test_mine_book_activator_slot2_bank_end_to_end(self) -> None:
        tok = _ToyCharTokenizer(bos_token_id=1)
        backend = _ToyIDBackend(d_model=24)

        book_text = (
            "第一章 启程与星辰\n\n"
            "小王子离开了他的星球，他觉得大人们总是忙着计算毫无意义的数字。\n\n"
            "第二章 狐狸与驯养\n\n"
            "狐狸告诉小王子，如果你驯养了我，我的生活就会像充满了阳光一样。\n\n"
            "第三章 玫瑰与责任\n\n"
            "你在你的玫瑰花身上耗费的时间，使得你的玫瑰花变得如此重要。\n\n"
            "第四章 沙漠里的水井\n\n"
            "真正的东西用眼睛是看不见的，只有用心才能看清楚其中的温暖。"
        )
        pairs = build_proper_noun_substitution_pairs(
            extract_unlabeled_book_passages(book_text, min_chars=16, max_chars=260),
            entity_terms=["小王子", "狐狸", "玫瑰花"],
        )
        self.assertGreaterEqual(len(pairs), 2)

        # 4-bit precision must be strictly rejected
        with self.assertRaises(ValueError):
            mine_book_activator_slot2_bank(
                backend,
                None,
                tok,
                book_text=book_text,
                book_id="lp_tiny",
                precision="4bit",
            )

        bank, report = mine_book_activator_slot2_bank(
            backend,
            None,
            tok,
            book_text=book_text,
            book_id="lp_tiny",
            layers=(18, 20, 22),
            k=4,
            d_c=6,
            pca_dim=12,
            cog_keep_ratio=0.55,
            window_tokens=128,
            min_left_tokens=32,
            fit_l2_normalize=True,
            entity_terms=["小王子", "狐狸", "玫瑰花"],
            min_chars=16,
            n_iters_bipolar=20,
            seed=42,
        )
        self.assertIsInstance(bank, BookActivatorSlot2Bank)
        self.assertEqual(bank.persona_id, "lp_tiny")
        self.assertEqual(bank.layers, (18, 20, 22))
        self.assertEqual(bank.max_delta_ratio, DEFAULT_BOOK_ACTIVATOR_MAX_DELTA_RATIO)
        self.assertTrue(report["dual_center_zeroing"])
        self.assertTrue(report["zero_summary_whole_book"])
        self.assertTrue(report["tier_a_modern_lit_excluded_from_tau"])
        self.assertTrue(report["eval_disjoint_verified"])
        self.assertGreaterEqual(report["pn_substitution_pairs"], 2)
        self.assertIn("plot_or_local_facets", bank.pruning_audit)

        # Verify strict V_lit orthogonality across all mined layers
        for l_i in bank.layers:
            lp = bank.layer_params[l_i]
            self.assertLess(float(np.max(np.abs(lp.U_steer @ lp.V_lit))), 1e-6)
            self.assertLess(float(np.max(np.abs(lp.W_ccs.T @ lp.V_lit))), 1e-6)

        # Save, reload, and execute hook seamlessly
        with tempfile.TemporaryDirectory() as tmp:
            st_p, _ = bank.save_safetensors(os.path.join(tmp, "lp_tiny.safetensors"))
            reloaded = BookActivatorSlot2Bank.load_safetensors(st_p)
            hk = BookActivatorSlot2Hook(reloaded)
            mods = hk.make_modifiers()
            self.assertEqual(sorted(mods.keys()), [18, 20, 22])
            h_in = np.zeros((10, 24), dtype=np.float32)
            out = mods[18](h_in)
            self.assertEqual(out.shape, (10, 24))


if __name__ == "__main__":
    unittest.main()
