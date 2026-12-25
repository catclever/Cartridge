"""
Comprehensive Unit, Scale (2k & 5k Capsules), Compiler, Bundle IO & Dual-Backend Parity Tests
for Slot 4 Concepts v2 (`concept_atlas_v2_4`, Task #035).

Covers:
  1. Packed-CSR serialization round-trip, upstream `invoker` per-entry layout reload,
     manifest export schema, tamper rejection (`exclude_aliases`, fourth-wall phrases,
     `apply_b_dec_to_input=True`, forbidden NLL veto mode), and multi-pack merge.
  2. All 3 `#022` real-device tuning fixes:
     - Fix #1: Strict joint `K <= 3` / `<= 240 tokens` hard budget across Primary + 1-Hop.
     - Fix #2: Converged `character_private` global weight + exact canonical `title` hit boost.
     - Fix #3: Automatic same-`perspective_topic_key` Co-Pull of stage-eligible `subjective:*`.
  3. Three-stage absorption (`community_addon` 0.50 vs `world_base` 0.78, overview vs named
     detail, single-topic anti-noise-padding), `< 0.1ms` 1-hop (`max_depth=1`, user-term skip),
     3-slot focus carryover + `0.35` anaphora relaxation + 1-turn tech/topic flush.
  4. High-scale benchmarks at 2,000 capsules and 5,000 capsules (`< 10 ms/turn`).
  5. Compiler (`compile_concept_atlas_v2`), Bundle IO (`write_cartridge_bundle_files` /
     `load_cartridge_bundle` / `compose_cartridges`), `TurnProbeIsolationSpec`, zero `self_attn`
     fade hooks when `fade_start_step=None`, and Dual-Backend (`TorchBackend` & `MLXBackend`)
     numerical parity (`< 1e-5`).
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pipeline.miners.capsules.schema import (
    AtomicCapsuleSpec,
    ConceptCapsulePack,
    save_capsule_pack,
)
from pipeline.runtime.gearbox import (
    GearboxDialSlice,
    GearboxFadeSchedule,
    GearboxGearEntry,
    GearboxRuntimeConfig,
    GearboxTrackConfig,
    build_turn_probe_isolation_for_routes,
)

from pipeline.backends.mlx_backend import MLXBackend
from pipeline.backends.torch_backend import TorchBackend
from pipeline.miners.capsules.atlas_assembler import compile_concept_atlas_v2
from pipeline.runtime.bundle_io import (
    CartridgeRuntimeConfig,
    build_concepts_manifest_section,
    compose_cartridges,
    load_cartridge_bundle,
    write_cartridge_bundle_files,
)
from pipeline.runtime.concept_atlas_v2 import (
    CONCEPT_ATLAS_V2_FORMAT_ID,
    AutoTermIndex,
    CompiledCapsuleMeta,
    ConceptAtlasV2Config,
    ConceptAtlasV2Router,
    DynamicAbsorptionPolicy,
    DynamicCapsuleAbsorber,
    MoodCalibrationBank,
    MultiSlotFocusPolicy,
    MultiSlotFocusStateMachine,
    OneHopEntityFollower,
    OneHopFollowPolicy,
    ScoredCapsuleCandidate,
    _AhoCorasickMatcher,
    _unit_norm,
    export_concept_atlas_v2_manifest_section,
    format_multicapsule_text,
    load_concept_atlas_v2_safetensors,
    merge_concept_atlas_v2_configs,
    save_concept_atlas_v2_safetensors,
)


# ---------------------------------------------------------------------------
# Deterministic Synthetic Atlas & Toy Model Builders
# ---------------------------------------------------------------------------


def _make_orth_basis(d: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((d, d)).astype(np.float64)
    q, _ = np.linalg.qr(mat)
    return q.astype(np.float32)


def _make_synthetic_atlas(
    capsules: Sequence[AtomicCapsuleSpec],
    *,
    d_model: int = 32,
    probe_layers: Tuple[int, ...] = (12, 18, 22, 24),
    fusion_layers: Tuple[int, ...] = (18, 22),
    chunk_vecs_by_id: Optional[Dict[str, np.ndarray]] = None,
    token_counts_by_id: Optional[Dict[str, int]] = None,
    world_dir_vec: Optional[np.ndarray] = None,
    world_bias: float = 0.25,
    world_scale: float = 0.20,
    sim_deadzone: float = 0.25,
    world_id: str = "test_world_v2",
    absorption_policy: Optional[DynamicAbsorptionPolicy] = None,
    one_hop_policy: Optional[OneHopFollowPolicy] = None,
    focus_policy: Optional[MultiSlotFocusPolicy] = None,
    metadata: Optional[Dict[str, Any]] = None,
    seed: int = 7,
) -> ConceptAtlasV2Config:
    rng = np.random.default_rng(seed)
    n = len(capsules)
    q_basis = _make_orth_basis(d_model, seed=seed)
    w_dir = _unit_norm(world_dir_vec) if world_dir_vec is not None else q_basis[0].copy()

    # Zero-mean mood bank with orthogonal mood basis along last 3 dims of the same basis
    mu_decl = {l: np.zeros((d_model,), dtype=np.float32) for l in probe_layers}
    mu_interrog = {l: np.zeros((d_model,), dtype=np.float32) for l in probe_layers}
    mu_all = {l: np.zeros((d_model,), dtype=np.float32) for l in probe_layers}
    if world_dir_vec is not None:
        # Build orthonormal mood basis strictly orthogonal to world_dir_vec & test vectors
        mood_basis = {l: np.zeros((3, d_model), dtype=np.float32) for l in probe_layers}
    else:
        mood_basis = {l: q_basis[-3:].copy() for l in probe_layers}
    mood_bank = MoodCalibrationBank(
        layers=probe_layers,
        mu_decl=mu_decl,
        mu_interrog=mu_interrog,
        mu_all=mu_all,
        mood_basis=mood_basis,
    )

    proto_list: List[np.ndarray] = []
    raw_list: List[np.ndarray] = []
    dual_list: List[np.ndarray] = []
    view_list: List[np.ndarray] = []
    offsets: List[int] = [0]
    entries: List[CompiledCapsuleMeta] = []

    for i, cap in enumerate(capsules):
        if chunk_vecs_by_id and cap.capsule_id in chunk_vecs_by_id:
            v = np.asarray(chunk_vecs_by_id[cap.capsule_id], dtype=np.float32)
            if v.ndim == 1:
                v = _unit_norm(v)[None, :]
            else:
                v = np.stack([_unit_norm(r) for r in v], axis=0)
        else:
            # Put direction in subspace orthogonal to last 3 mood dims
            raw_v = rng.standard_normal((d_model - 3,)).astype(np.float32)
            full_v = np.concatenate([raw_v, np.zeros((3,), dtype=np.float32)], axis=0)
            v = _unit_norm(full_v)[None, :]
        proto_list.append(_unit_norm(np.mean(v, axis=0)))
        raw_list.append(v)
        dual_list.append(v)
        view_list.append(v)
        offsets.append(offsets[-1] + int(v.shape[0]))
        tok_c = (
            int(token_counts_by_id[cap.capsule_id])
            if (token_counts_by_id and cap.capsule_id in token_counts_by_id)
            else 40
        )
        entries.append(
            CompiledCapsuleMeta(
                capsule=cap,
                token_count=tok_c,
                resolved_granularity="detail" if cap.granularity == "auto" else cap.granularity,
                subsumed_child_ids=(),
            )
        )

    all_chunks = (
        np.concatenate(raw_list, axis=0).astype(np.float32)
        if raw_list
        else np.zeros((0, d_model), dtype=np.float32)
    )
    proto_mat = (
        np.stack(proto_list, axis=0).astype(np.float32)
        if proto_list
        else np.zeros((0, d_model), dtype=np.float32)
    )
    offs_arr = np.asarray(offsets, dtype=np.int32)

    return ConceptAtlasV2Config(
        world_id=world_id,
        model_repo="Qwen/Qwen3-8B",
        d_model=d_model,
        probe_layers=probe_layers,
        default_fusion_layers=fusion_layers,
        default_router_mode="dual_mood_centered",
        slot_format="structured_slot_lines",
        apply_b_dec_to_input=False,
        mood_bank=mood_bank,
        world_dir_raw={l: w_dir.copy() for l in probe_layers},
        world_bias_raw={l: float(world_bias) for l in probe_layers},
        world_scale_raw={l: float(world_scale) for l in probe_layers},
        sim_deadzone_raw={l: float(sim_deadzone) for l in probe_layers},
        world_dir_dual={l: w_dir.copy() for l in probe_layers},
        world_bias_dual={l: float(world_bias) for l in probe_layers},
        world_scale_dual={l: float(world_scale) for l in probe_layers},
        sim_deadzone_dual={l: float(sim_deadzone) for l in probe_layers},
        entries=entries,
        proto_vecs=proto_mat,
        raw_chunks_by_layer={l: all_chunks.copy() for l in probe_layers},
        raw_offsets=offs_arr.copy(),
        dual_chunks_by_layer={l: all_chunks.copy() for l in probe_layers},
        dual_offsets=offs_arr.copy(),
        view_chunks_by_layer={l: all_chunks.copy() for l in probe_layers},
        view_offsets=offs_arr.copy(),
        absorption_policy=absorption_policy or DynamicAbsorptionPolicy(),
        one_hop_policy=one_hop_policy or OneHopFollowPolicy(),
        focus_policy=focus_policy or MultiSlotFocusPolicy(),
        metadata=dict(metadata or {}),
    )


class _ToyChatTokenizer:
    """Deterministic character/marker tokenizer supporting ChatML `<|im_start|>` / `<|im_end|>`."""

    IM_START_ID = 1001
    IM_END_ID = 1002
    USER_ID = 1003
    ASSISTANT_ID = 1004
    PAD_ID = 0
    EOS_ID = 1002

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
        self._next_id = 10

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, self.unk_token_id)

    def _char_id(self, ch: str) -> int:
        cid = self._char_to_id.get(ch)
        if cid is None:
            cid = 10 + (ord(ch) % 450)
            self._char_to_id[ch] = cid
            self._id_to_char.setdefault(cid, ch)
        return cid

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
                parts.append(self._id_to_char.get(t, ""))
        return "".join(parts)


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------


class TestConceptAtlasV2SerializationAndCharter(unittest.TestCase):
    """Test 1: Packed-CSR round-trip, upstream invoker reload, tamper guards & multi-pack merge."""

    def test_packed_csr_roundtrip_and_manifest_export(self) -> None:
        caps = [
            AtomicCapsuleSpec(
                capsule_id="rose_b612",
                title="B612玫瑰",
                text="小王子在B612星球精心照料着一朵骄傲的玫瑰，为她浇水并罩上玻璃罩。",
                source_pack="world_base",
                granularity="detail",
                perspective="objective",
                perspective_topic_key="rose_care",
                afterglow_impulse={"warmth": 0.4},
            ),
            AtomicCapsuleSpec(
                capsule_id="fox_tame",
                title="狐狸驯养",
                text="狐狸告诉小王子驯养意味着建立羁绊，从此麦田的颜色会让他想起金黄的头发。",
                source_pack="world_base",
                granularity="detail",
                perspective="objective",
            ),
        ]
        atlas = _make_synthetic_atlas(caps, d_model=24, probe_layers=(12, 18, 22, 24))
        with tempfile.TemporaryDirectory() as tmp:
            st_path, cfg_path = save_concept_atlas_v2_safetensors(
                Path(tmp) / "concept_atlas_v2.safetensors", atlas
            )
            self.assertTrue(st_path.is_file())
            self.assertTrue(cfg_path.is_file())

            # Verify O(layers) packed CSR tensor keys (no per-capsule key explosion)
            from safetensors.numpy import load_file

            raw_tensors = load_file(str(st_path))
            self.assertIn("proto_vecs", raw_tensors)
            self.assertIn("raw_offsets", raw_tensors)
            self.assertIn("raw_chunks_L18", raw_tensors)
            self.assertNotIn("cap_000_raw_L18", raw_tensors)

            reloaded = load_concept_atlas_v2_safetensors(st_path)
            self.assertEqual(reloaded.num_capsules, 2)
            self.assertEqual(reloaded.probe_layers, atlas.probe_layers)
            np.testing.assert_allclose(reloaded.proto_vecs, atlas.proto_vecs, atol=1e-6)
            np.testing.assert_allclose(
                reloaded.dual_chunks_by_layer[18], atlas.dual_chunks_by_layer[18], atol=1e-6
            )

            # Verify manifest section matches `cartridge_v2_4_manifest_concepts.json` contract
            sec = export_concept_atlas_v2_manifest_section(reloaded)
            self.assertEqual(sec["slot"], 4)
            self.assertEqual(sec["format"], CONCEPT_ATLAS_V2_FORMAT_ID)
            self.assertEqual(sec["type"], CONCEPT_ATLAS_V2_FORMAT_ID)
            self.assertFalse(sec["apply_b_dec_to_input"])
            self.assertIsNone(sec["splice_contract"]["fade_start_step"])
            self.assertFalse(sec["splice_contract"]["fade_capsule"])
            self.assertEqual(sec["num_capsules"], 2)

    def test_upstream_invoker_per_entry_layout_reload(self) -> None:
        from safetensors.numpy import save_file

        caps = [
            AtomicCapsuleSpec(
                capsule_id="cap_a",
                title="狐狸秘密",
                text="狐狸对小王子说出秘密：真正重要的东西用眼睛是看不见的。",
                source_pack="world_base",
            ),
            AtomicCapsuleSpec(
                capsule_id="cap_b",
                title="羊嘴套皮带",
                text="飞行员画了羊嘴套却忘了添上皮带，导致羊嘴套无法固定。",
                source_pack="world_base",
            ),
        ]
        atlas = _make_synthetic_atlas(caps, d_model=16, probe_layers=(18, 22), fusion_layers=(18, 22))
        with tempfile.TemporaryDirectory() as tmp:
            st_path = Path(tmp) / "upstream_atlas.safetensors"
            cfg_path = Path(tmp) / "upstream_atlas_config.json"

            # Emit upstream `orrery/concepts_v2.py` per-entry keys (`cap_{idx:03d}_*`)
            up_tensors: Dict[str, np.ndarray] = {}
            for lyr in atlas.probe_layers:
                up_tensors[f"mood_mu_decl_L{lyr}"] = atlas.mood_bank.mu_decl[lyr]
                up_tensors[f"mood_mu_interrog_L{lyr}"] = atlas.mood_bank.mu_interrog[lyr]
                up_tensors[f"mood_mu_all_L{lyr}"] = atlas.mood_bank.mu_all[lyr]
                up_tensors[f"mood_basis_L{lyr}"] = atlas.mood_bank.mood_basis[lyr]
                up_tensors[f"world_dir_raw_L{lyr}"] = atlas.world_dir_raw[lyr]
                up_tensors[f"world_dir_dual_L{lyr}"] = atlas.world_dir_dual[lyr]
            for idx in range(atlas.num_capsules):
                up_tensors[f"cap_{idx:03d}_proto"] = atlas.proto_vecs[idx]
                rs, re_ = int(atlas.raw_offsets[idx]), int(atlas.raw_offsets[idx + 1])
                ds, de = int(atlas.dual_offsets[idx]), int(atlas.dual_offsets[idx + 1])
                vs, ve = int(atlas.view_offsets[idx]), int(atlas.view_offsets[idx + 1])
                for lyr in atlas.probe_layers:
                    up_tensors[f"cap_{idx:03d}_raw_L{lyr}"] = atlas.raw_chunks_by_layer[lyr][rs:re_]
                    up_tensors[f"cap_{idx:03d}_dual_L{lyr}"] = atlas.dual_chunks_by_layer[lyr][ds:de]
                    up_tensors[f"cap_{idx:03d}_view_L{lyr}"] = atlas.view_chunks_by_layer[lyr][vs:ve]
            save_file(up_tensors, str(st_path))

            cfg_dict = atlas.to_config_dict()
            cfg_dict.pop("tensor_layout", None)
            cfg_dict["absorption_policy"]["mode"] = "naive_topk_concat"  # upstream alias test
            cfg_dict["gray_zone_policy"] = {
                "curve_mode": "hard_gate",
                "gray_zone_min": 0.35,
                "full_zone_min": 0.50,
                "length_norm_eta": 0.0,
            }
            cfg_dict["focus_policy"]["gray_zone_isolation_mode"] = "strict_no_write"
            cfg_path.write_text(json.dumps(cfg_dict, ensure_ascii=False, indent=2), encoding="utf-8")

            reloaded = load_concept_atlas_v2_safetensors(st_path)
            self.assertEqual(reloaded.num_capsules, 2)
            self.assertEqual(reloaded.absorption_policy.mode, "none")
            self.assertEqual(reloaded.gray_zone_policy.get("curve_mode"), "hard_gate")
            self.assertEqual(reloaded.gray_zone_policy.get("length_norm_eta"), 0.0)
            self.assertEqual(reloaded.focus_policy.gray_zone_isolation_mode, "strict_no_write")
            sec_up = export_concept_atlas_v2_manifest_section(reloaded)
            self.assertEqual(sec_up["gray_zone_policy"]["curve_mode"], "hard_gate")
            self.assertEqual(sec_up["focus_policy"]["gray_zone_isolation_mode"], "strict_no_write")

            # Legacy v2.4 config lacking `#054` optional fields falls back cleanly to safe defaults
            cfg_dict.pop("gray_zone_policy", None)
            cfg_dict["focus_policy"].pop("gray_zone_isolation_mode", None)
            cfg_path.write_text(json.dumps(cfg_dict, ensure_ascii=False, indent=2), encoding="utf-8")
            reloaded_legacy = load_concept_atlas_v2_safetensors(st_path)
            self.assertEqual(reloaded_legacy.gray_zone_policy.get("curve_mode"), "hard_gate")
            self.assertEqual(reloaded_legacy.gray_zone_policy.get("length_norm_eta"), 0.0)
            self.assertEqual(reloaded_legacy.focus_policy.gray_zone_isolation_mode, "strict_no_write")

            np.testing.assert_allclose(reloaded.proto_vecs, atlas.proto_vecs, atol=1e-6)
            np.testing.assert_allclose(
                reloaded.dual_chunks_by_layer[18], atlas.dual_chunks_by_layer[18], atol=1e-6
            )

    def test_tamper_rejection_charter_guards(self) -> None:
        # 1. Non-empty exclude_aliases
        with self.assertRaises(ValueError):
            AtomicCapsuleSpec(
                capsule_id="bad_excl",
                title="狐狸",
                text="狐狸住在沙漠里。",
                exclude_aliases=("fox_news",),
            )

        # 2. Fourth-wall spoiler phrase
        with self.assertRaises(ValueError):
            AtomicCapsuleSpec(
                capsule_id="bad_spoiler",
                title="玫瑰",
                text="请勿剧透后续剧情。",
            )

        # 3. Forbidden conditional-NLL 1-hop mode & max_depth != 1
        with self.assertRaises(ValueError):
            OneHopFollowPolicy(mode="prior_aware_adaptive_1hop")
        with self.assertRaises(ValueError):
            OneHopFollowPolicy(mode="semantic_gated_1hop", max_depth=2)

        # 4. apply_b_dec_to_input=True rejected on construction AND on tampered reload
        cap = AtomicCapsuleSpec(capsule_id="ok", title="狐狸", text="狐狸喜欢在草丛边等待。")
        atlas = _make_synthetic_atlas([cap], d_model=16, probe_layers=(18, 22), fusion_layers=(18, 22))
        with self.assertRaises(ValueError):
            ConceptAtlasV2Config(
                world_id=atlas.world_id,
                model_repo=atlas.model_repo,
                d_model=atlas.d_model,
                probe_layers=atlas.probe_layers,
                default_fusion_layers=atlas.default_fusion_layers,
                mood_bank=atlas.mood_bank,
                world_dir_raw=atlas.world_dir_raw,
                world_bias_raw=atlas.world_bias_raw,
                world_scale_raw=atlas.world_scale_raw,
                sim_deadzone_raw=atlas.sim_deadzone_raw,
                world_dir_dual=atlas.world_dir_dual,
                world_bias_dual=atlas.world_bias_dual,
                world_scale_dual=atlas.world_scale_dual,
                sim_deadzone_dual=atlas.sim_deadzone_dual,
                entries=atlas.entries,
                proto_vecs=atlas.proto_vecs,
                raw_chunks_by_layer=atlas.raw_chunks_by_layer,
                raw_offsets=atlas.raw_offsets,
                dual_chunks_by_layer=atlas.dual_chunks_by_layer,
                dual_offsets=atlas.dual_offsets,
                view_chunks_by_layer=atlas.view_chunks_by_layer,
                view_offsets=atlas.view_offsets,
                apply_b_dec_to_input=True,
            )

        with tempfile.TemporaryDirectory() as tmp:
            st_path, cfg_path = save_concept_atlas_v2_safetensors(
                Path(tmp) / "atlas.safetensors", atlas
            )
            tampered = json.loads(cfg_path.read_text(encoding="utf-8"))
            tampered["apply_b_dec_to_input"] = True
            cfg_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_concept_atlas_v2_safetensors(st_path)

    def test_merge_concept_atlas_v2_configs_precedence_and_backfill(self) -> None:
        base_cap = AtomicCapsuleSpec(
            capsule_id="rose_story",
            title="玫瑰花园",
            text="地球上的玫瑰园里有五千朵盛开的玫瑰，令小王子一度伤心。",
            source_pack="world_base",
            perspective="objective",
        )
        priv_cap = AtomicCapsuleSpec(
            capsule_id="rose_story",
            title="小王子眼中的玫瑰花园",
            text="小王子坚信B612上的玫瑰是宇宙中独一无二的一朵花。",
            source_pack="character_private",
            perspective="subjective:little_prince",
            perspective_topic_key="rose_unique",
        )
        comm_cap = AtomicCapsuleSpec(
            capsule_id="rose_story",
            title="社区补充：玫瑰花园",
            text="同人补录：地球上的玫瑰园有五千朵盛开玫瑰。",
            source_pack="community_addon",
            perspective="objective",
        )

        a_base = _make_synthetic_atlas([base_cap], d_model=16, probe_layers=(18, 22), fusion_layers=(18, 22))
        a_priv = _make_synthetic_atlas(
            [priv_cap],
            d_model=16,
            probe_layers=(18, 22),
            fusion_layers=(18, 22),
            metadata={"target_topic_links": {"rose_story": "rose_unique"}},
        )
        a_comm = _make_synthetic_atlas([comm_cap], d_model=16, probe_layers=(18, 22), fusion_layers=(18, 22))

        merged = merge_concept_atlas_v2_configs([a_base, a_priv, a_comm])
        self.assertEqual(merged.num_capsules, 3)
        # character_private wins bare ID `rose_story`
        self.assertEqual(merged.get_entry("rose_story").capsule.source_pack, "character_private")
        self.assertIsNotNone(merged.get_entry("rose_story__world_base"))
        self.assertIsNotNone(merged.get_entry("rose_story__community_addon"))
        # target_topic_links backfilled onto the objective world_base copy
        self.assertEqual(
            merged.get_entry("rose_story__world_base").capsule.perspective_topic_key,
            "rose_unique",
        )

        # Mismatched d_model must raise ValueError
        a_bad = _make_synthetic_atlas([base_cap], d_model=24, probe_layers=(18, 22), fusion_layers=(18, 22))
        with self.assertRaises(ValueError):
            merge_concept_atlas_v2_configs([a_base, a_bad])


class TestConceptAtlasV2RealDeviceTuningFixes(unittest.TestCase):
    """Test 2: All 3 `#022` real-device tuning fixes (Fix #1, Fix #2a/2b, Fix #3)."""

    def test_fix1_strict_joint_budget_cap_primary_plus_1hop(self) -> None:
        basis = _make_orth_basis(24, seed=11)
        w_dir = basis[0]
        # Primary capsules (mentioning two 1-hop targets `星图望远镜` and `古铜罗盘`)
        c_p1 = AtomicCapsuleSpec(
            capsule_id="p1",
            title="沙漠星夜",
            text="沙漠星夜里飞行员用星图望远镜观测星光，并核对古铜罗盘的刻度。",
            source_pack="world_base",
        )
        c_p2 = AtomicCapsuleSpec(
            capsule_id="p2",
            title="古井泉水",
            text="古井泉水清冽甘甜，在沙漠星夜下闪着微光。",
            source_pack="world_base",
        )
        c_h1 = AtomicCapsuleSpec(
            capsule_id="h1",
            title="星图望远镜",
            text="星图望远镜是一具黄铜折叠镜筒，用来辨认微弱的小行星轨道。",
            source_pack="world_base",
        )
        c_h2 = AtomicCapsuleSpec(
            capsule_id="h2",
            title="古铜罗盘",
            text="古铜罗盘在磁暴中指针会偏转，只有正午才能校准方向。",
            source_pack="world_base",
        )

        # Construct distinct orthogonal component + strong world_dir alignment so all pass semantic gate
        v_p1 = _unit_norm(0.70 * w_dir + 0.70 * basis[1])
        v_p2 = _unit_norm(0.70 * w_dir + 0.70 * basis[2])
        v_h1 = _unit_norm(0.70 * w_dir + 0.70 * basis[3])
        v_h2 = _unit_norm(0.70 * w_dir + 0.70 * basis[4])
        q_vec = _unit_norm(0.72 * w_dir + 0.45 * basis[1] + 0.45 * basis[2] + 0.25 * basis[3] + 0.25 * basis[4])

        # Case A: Primary uses 2 capsules (150 tok); h1=60 tok fits (total 210 <= 240), h2=70 tok clipped!
        atlas = _make_synthetic_atlas(
            [c_p1, c_p2, c_h1, c_h2],
            d_model=24,
            probe_layers=(18, 22),
            fusion_layers=(18, 22),
            chunk_vecs_by_id={"p1": v_p1, "p2": v_p2, "h1": v_h1, "h2": v_h2},
            token_counts_by_id={"p1": 75, "p2": 75, "h1": 60, "h2": 70},
            world_dir_vec=w_dir,
            world_bias=0.20,
            sim_deadzone=0.20,
        )
        router = ConceptAtlasV2Router(atlas)
        win = {18: np.stack([q_vec, q_vec], axis=0), 22: np.stack([q_vec, q_vec], axis=0)}
        res = router.route_turn("沙漠星夜和古井泉水是怎么回事？", win, update_state=False)

        self.assertEqual(set(res["selected_primary_ids"]), {"p1", "p2"})
        self.assertLessEqual(len(res["final_capsule_ids"]), 3)
        total_tok = sum(atlas.get_entry(cid).token_count for cid in res["final_capsule_ids"])
        self.assertLessEqual(total_tok, 240)
        self.assertEqual(len(res["followed_1hop_ids"]), 1)
        self.assertEqual(res["followed_1hop_ids"], ["h1"])
        self.assertTrue(res["one_hop_audit"]["budget_clipped"])

        # Case B: Primary uses 2 capsules (200 tok) -> remaining_tokens=40 < h1(60) & h2(70) -> 0 1-hop mounted!
        atlas_tight = _make_synthetic_atlas(
            [c_p1, c_p2, c_h1, c_h2],
            d_model=24,
            probe_layers=(18, 22),
            fusion_layers=(18, 22),
            chunk_vecs_by_id={"p1": v_p1, "p2": v_p2, "h1": v_h1, "h2": v_h2},
            token_counts_by_id={"p1": 100, "p2": 100, "h1": 60, "h2": 70},
            world_dir_vec=w_dir,
            world_bias=0.20,
            sim_deadzone=0.20,
        )
        router_tight = ConceptAtlasV2Router(atlas_tight)
        res_tight = router_tight.route_turn("沙漠星夜和古井泉水是怎么回事？", win, update_state=False)
        self.assertEqual(set(res_tight["selected_primary_ids"]), {"p1", "p2"})
        self.assertEqual(res_tight["followed_1hop_ids"], [])
        self.assertLessEqual(len(res_tight["final_capsule_ids"]), 3)
        self.assertLessEqual(
            sum(atlas_tight.get_entry(cid).token_count for cid in res_tight["final_capsule_ids"]),
            240,
        )

    def test_fix2_converged_private_weight_and_exact_title_priority(self) -> None:
        basis = _make_orth_basis(24, seed=22)
        w_dir = basis[0]

        # Fix #2a: Unrelated `character_private` B612 card must NOT outrank higher-scoring `world_base` fox card
        c_fox = AtomicCapsuleSpec(
            capsule_id="fox_secret",
            title="狐狸的秘密",
            text="狐狸告诉小王子，只有用心才能看清真正重要的东西。",
            source_pack="world_base",
            perspective="objective",
        )
        c_b612_priv = AtomicCapsuleSpec(
            capsule_id="b612_volcano",
            title="B612火山清理",
            text="小王子每天清扫B612星球上的三座火山，连死火山也认真疏通，防止狐狸般的野草蔓延。",
            source_pack="character_private",
            perspective="subjective:little_prince",
        )
        v_fox = _unit_norm(0.75 * w_dir + 0.66 * basis[1])
        v_priv = _unit_norm(0.70 * w_dir + 0.50 * basis[1] + 0.50 * basis[2])
        q_fox = _unit_norm(0.75 * w_dir + 0.66 * basis[1])

        atlas_2a = _make_synthetic_atlas(
            [c_fox, c_b612_priv],
            d_model=24,
            probe_layers=(18, 22),
            fusion_layers=(18, 22),
            chunk_vecs_by_id={"fox_secret": v_fox, "b612_volcano": v_priv},
            world_dir_vec=w_dir,
            world_bias=0.20,
            sim_deadzone=0.20,
        )
        router_2a = ConceptAtlasV2Router(atlas_2a)
        win_fox = {18: np.stack([q_fox, q_fox], axis=0), 22: np.stack([q_fox, q_fox], axis=0)}
        res_2a = router_2a.route_turn(
            "狐狸说了什么秘密？", win_fox, active_persona="little_prince", update_state=False
        )
        self.assertEqual(res_2a["selected_primary_ids"][0], "fox_secret")

        # Fix #2b: Exact canonical `title` hit (`羊嘴套皮带`, len=5 -> +0.12) outranks generic `小羊箱子`
        c_box = AtomicCapsuleSpec(
            capsule_id="sheep_box",
            title="小羊箱子",
            text="飞行员画了一个带气孔的箱子，告诉小王子他要的小羊就在里面，后来还画了羊嘴套皮带。",
            source_pack="world_base",
        )
        c_strap = AtomicCapsuleSpec(
            capsule_id="muzzle_strap",
            title="羊嘴套皮带",
            text="飞行员画羊嘴套时忘了添上皮带，因此小王子没法把羊嘴套系在小羊头上。",
            source_pack="world_base",
        )
        # Give `sheep_box` slightly higher raw cosine (0.86 vs 0.80), so WITHOUT +0.12 exact-title boost it would win!
        v_box = _unit_norm(0.75 * w_dir + 0.65 * basis[1])
        v_strap = _unit_norm(0.75 * w_dir + 0.50 * basis[1] + 0.43 * basis[2])
        q_strap = _unit_norm(0.75 * w_dir + 0.65 * basis[1])

        atlas_2b = _make_synthetic_atlas(
            [c_box, c_strap],
            d_model=24,
            probe_layers=(18, 22),
            fusion_layers=(18, 22),
            chunk_vecs_by_id={"sheep_box": v_box, "muzzle_strap": v_strap},
            world_dir_vec=w_dir,
            world_bias=0.20,
            sim_deadzone=0.20,
        )
        router_2b = ConceptAtlasV2Router(atlas_2b)
        win_strap = {18: np.stack([q_strap, q_strap], axis=0), 22: np.stack([q_strap, q_strap], axis=0)}
        res_2b = router_2b.route_turn(
            "飞行员画羊嘴套皮带时出了什么岔子？", win_strap, update_state=False
        )
        self.assertIn("muzzle_strap", res_2b["title_exact_boosted_ids"])
        self.assertEqual(res_2b["selected_primary_ids"][0], "muzzle_strap")

        # Verify Fix #2b NEVER bypasses Fisher world gate on secular/off-world hidden state!
        q_secular = _unit_norm(-0.90 * w_dir + 0.40 * basis[5])
        win_sec = {18: np.stack([q_secular, q_secular], axis=0), 22: np.stack([q_secular, q_secular], axis=0)}
        res_sec = router_2b.route_turn("羊嘴套皮带怎么买？", win_sec, update_state=False)
        self.assertFalse(res_sec["active"])
        self.assertEqual(res_sec["short_circuit_reason"], "world_fisher_secular_reject")

    def test_fix3_perspective_topic_key_copull_and_stage1_override(self) -> None:
        basis = _make_orth_basis(24, seed=33)
        w_dir = basis[0]

        # Objective capsule contains the lexical keyword `玻璃罩`
        c_obj = AtomicCapsuleSpec(
            capsule_id="rose_obj",
            title="玫瑰玻璃罩",
            text="实际上地球上有五千朵同样的玫瑰，B612上的玫瑰只是靠玻璃罩挡风的普通花朵。",
            source_pack="world_base",
            perspective="objective",
            perspective_topic_key="rose_truth",
            min_stage=0,
            max_stage=2,
        )
        # Subjective twin does NOT mention `玻璃罩`, so lexical lookup alone would miss it!
        c_subj = AtomicCapsuleSpec(
            capsule_id="rose_subj_lp",
            title="小王子心中的那朵花",
            text="小王子坚信自己浇水照料的那朵花在全宇宙中独一无二。",
            source_pack="character_private",
            perspective="subjective:little_prince",
            perspective_topic_key="rose_truth",
            min_stage=0,
            max_stage=1,
        )
        v_obj = _unit_norm(0.80 * w_dir + 0.60 * basis[1])
        v_subj = _unit_norm(0.75 * w_dir + 0.40 * basis[1] + 0.50 * basis[2])
        q_vec = _unit_norm(0.80 * w_dir + 0.60 * basis[1])

        atlas = _make_synthetic_atlas(
            [c_obj, c_subj],
            d_model=24,
            probe_layers=(18, 22),
            fusion_layers=(18, 22),
            chunk_vecs_by_id={"rose_obj": v_obj, "rose_subj_lp": v_subj},
            world_dir_vec=w_dir,
            world_bias=0.20,
            sim_deadzone=0.20,
        )
        router = ConceptAtlasV2Router(atlas)
        win = {18: np.stack([q_vec, q_vec], axis=0), 22: np.stack([q_vec, q_vec], axis=0)}

        # Stage 1 with `little_prince` persona -> Fix #3 co-pulls `rose_subj_lp` & Stage 1 overrides `rose_obj`!
        res_s1 = router.route_turn(
            "玫瑰玻璃罩是怎么回事？",
            win,
            active_persona="little_prince",
            current_stage=1,
            update_state=False,
        )
        self.assertEqual(res_s1["co_pulled_ids"], ["rose_subj_lp"])
        self.assertEqual(res_s1["final_capsule_ids"], ["rose_subj_lp"])
        self.assertIn("rose_obj", res_s1["absorption_audit"]["overridden_objective_ids"])

        # Stage 2 (past subjective max_stage=1) -> subjective twin is retired, NOT co-pulled!
        res_s2 = router.route_turn(
            "玫瑰玻璃罩是怎么回事？",
            win,
            active_persona="little_prince",
            current_stage=2,
            update_state=False,
        )
        self.assertEqual(res_s2["co_pulled_ids"], [])
        self.assertEqual(res_s2["final_capsule_ids"], ["rose_obj"])


class TestConceptAtlasV2AbsorptionAndFocus(unittest.TestCase):
    """Test 3: Three-stage absorption, 1-hop gating, focus carryover/flush, slot formatting."""

    def test_three_stage_absorption_community_vs_world_and_granularity(self) -> None:
        basis = _make_orth_basis(24, seed=44)
        absorber = DynamicCapsuleAbsorber(DynamicAbsorptionPolicy())

        # Community addon (0.50 threshold) absorbed by world_base, while world_base sibling (0.62) survives!
        c_wb1 = AtomicCapsuleSpec(
            capsule_id="wb_fox",
            title="狐狸与麦田",
            text="狐狸和金黄麦田让小王子明白了驯养的真正含义。",
            source_pack="world_base",
        )
        c_comm = AtomicCapsuleSpec(
            capsule_id="comm_fox",
            title="社区补充：狐狸麦田",
            text="社区补充：狐狸和金黄麦田让小王子理解驯养含义。",
            source_pack="community_addon",
        )
        c_wb2 = AtomicCapsuleSpec(
            capsule_id="wb_snake",
            title="沙漠金蛇",
            text="沙漠里的金色小蛇声称自己能把人送回他来的地方。",
            source_pack="world_base",
        )
        v1 = basis[0]
        v_comm = _unit_norm(0.85 * basis[0] + 0.52 * basis[1])
        v2 = _unit_norm(0.62 * basis[0] + 0.78 * basis[2])  # cos=0.62, low n-gram overlap -> < 0.78!

        cands = [
            ScoredCapsuleCandidate(c_wb1, 0.90, v1, 30, "detail", (), frozenset({"狐狸", "麦田", "驯养"}), frozenset({"狐狸", "麦田"})),
            ScoredCapsuleCandidate(c_comm, 0.88, v_comm, 30, "detail", (), frozenset({"狐狸", "麦田", "驯养"}), frozenset({"狐狸", "麦田"})),
            ScoredCapsuleCandidate(c_wb2, 0.86, v2, 30, "detail", (), frozenset({"沙漠", "金蛇", "地方"}), frozenset({"沙漠", "金蛇"})),
        ]
        sel = absorber.select(cands, user_text="狐狸和沙漠金蛇分别说了什么？")
        self.assertIn("wb_fox", sel["selected_ids"])
        self.assertIn("wb_snake", sel["selected_ids"])
        self.assertIn("comm_fox", sel["absorbed_duplicate_ids"])
        self.assertNotIn("comm_fox", sel["selected_ids"])

        # Stage 2: Unmentioned parent overview NEVER swallows explicitly named child detail
        c_ov = AtomicCapsuleSpec(
            capsule_id="ov_planets",
            title="小行星旅程总览",
            text="小王子访问了国王、爱虚荣的人、点灯人等六颗小行星。",
            granularity="overview",
        )
        c_ch = AtomicCapsuleSpec(
            capsule_id="ch_lamplighter",
            title="点灯人星球",
            text="点灯人的星球每分钟自转一圈，他忠实遵守命令不停点亮和熄灭路灯。",
            granularity="detail",
        )
        sel_detail = absorber.select(
            [
                ScoredCapsuleCandidate(c_ov, 0.85, basis[0], 40, "overview", ("ch_lamplighter",), frozenset({"行星", "点灯"}), frozenset({"小行星", "旅程"})),
                ScoredCapsuleCandidate(c_ch, 0.84, basis[1], 40, "detail", (), frozenset({"点灯", "路灯"}), frozenset({"点灯人", "路灯"})),
            ],
            user_text="点灯人为什么一直点亮路灯？",
        )
        self.assertEqual(sel_detail["selected_ids"], ["ch_lamplighter"])
        self.assertIn("ov_planets", sel_detail["suppressed_overview_ids"])

        # Broad query lets overview absorb child
        sel_broad = absorber.select(
            [
                ScoredCapsuleCandidate(c_ov, 0.88, basis[0], 40, "overview", ("ch_lamplighter",), frozenset({"行星", "点灯"}), frozenset({"小行星", "旅程"})),
                ScoredCapsuleCandidate(c_ch, 0.80, basis[1], 40, "detail", (), frozenset({"点灯", "路灯"}), frozenset({"点灯人", "路灯"})),
            ],
            user_text="小行星旅程总览讲了什么？",
        )
        self.assertEqual(sel_broad["selected_ids"], ["ov_planets"])
        self.assertIn("ch_lamplighter", sel_broad["absorbed_child_ids"])

    def test_focus_carryover_anaphora_relaxation_and_1turn_flush(self) -> None:
        basis = _make_orth_basis(24, seed=55)
        w_dir = basis[0]
        c_fox = AtomicCapsuleSpec(
            capsule_id="fox_core",
            title="沙漠狐狸",
            text="沙漠狐狸请小王子在每天同一时间来看他，这样他就会从三点钟开始感到幸福。",
            afterglow_impulse={"tenderness": 0.65},
        )
        v_fox = _unit_norm(0.80 * w_dir + 0.60 * basis[1])
        atlas = _make_synthetic_atlas(
            [c_fox],
            d_model=24,
            probe_layers=(18, 22),
            fusion_layers=(18, 22),
            chunk_vecs_by_id={"fox_core": v_fox},
            world_dir_vec=w_dir,
            world_bias=0.35,
            world_scale=0.20,
            sim_deadzone=0.25,
        )
        router = ConceptAtlasV2Router(atlas)

        # Turn 1: Direct hit populates focus slot & emits afterglow impulse + structured_slot_lines
        q_high = _unit_norm(0.80 * w_dir + 0.60 * basis[1])
        win_high = {18: np.stack([q_high, q_high]), 22: np.stack([q_high, q_high])}
        r1 = router.route_turn("沙漠狐狸为什么约定时间？", win_high, update_state=True)
        self.assertEqual(r1["final_capsule_ids"], ["fox_core"])
        self.assertEqual(r1["afterglow_impulses"], {"tenderness": 0.65})
        self.assertTrue(r1["capsule_text"].startswith("【当前场景档案】\n【沙漠狐狸】"))
        self.assertNotIn("- ", r1["capsule_text"])

        # Turn 2: Anaphora follow-up with moderate world_prob in [0.35, 0.50) relaxes gate & carries over!
        # world_z = (dot - 0.35)/0.20; want world_prob ~ 0.42 -> z ~ -0.10 -> dot ~ 0.33
        q_mid = _unit_norm(0.33 * w_dir + 0.94 * basis[1])
        win_mid = {18: np.stack([q_mid, q_mid]), 22: np.stack([q_mid, q_mid])}
        r2 = router.route_turn("沙漠狐狸后来他怎么说的？", win_mid, update_state=True)
        self.assertGreaterEqual(r2["world_prob"], 0.35)
        self.assertLess(r2["world_prob"], 0.50)
        self.assertEqual(r2["final_capsule_ids"], ["fox_core"])

        # Turn 3: Pure anaphora without lexical term -> focus carryover!
        r3 = router.route_turn("后来他怎么样了？", win_mid, update_state=True)
        self.assertEqual(r3["focus_audit"]["action"], "anaphora_carryover")
        self.assertEqual(r3["final_capsule_ids"], ["fox_core"])

        # Turn 4: Tech veto flushes focus in 1 turn!
        r4 = router.route_turn("Python asyncio semaphore 怎么写？", {}, update_state=True)
        self.assertFalse(r4["active"])
        self.assertEqual(r4["focus_audit"]["action"], "flushed_veto")
        self.assertEqual(router.focus_sm.slots, {})


class TestConceptAtlasV2ScaleBenchmark(unittest.TestCase):
    """Test 4: 2,000-capsule & 5,000-capsule scale benchmark asserting `< 10 ms/turn`."""

    def _run_scale_check(self, n_capsules: int, d_model: int = 128) -> float:
        rng = np.random.default_rng(100 + n_capsules)
        caps: List[AtomicCapsuleSpec] = []
        for i in range(n_capsules):
            next_ref = f"星域遗物{i + 1:04d}" if i < n_capsules - 1 else "星域遗物0000"
            caps.append(
                AtomicCapsuleSpec(
                    capsule_id=f"cap_{i:04d}",
                    title=f"星域遗物{i:04d}",
                    text=f"星域遗物{i:04d}保存在第{i % 17}号天文馆内，曾与{next_ref}一同被发掘。",
                    source_pack="world_base",
                )
            )

        w_dir = _unit_norm(rng.standard_normal((d_model,)).astype(np.float32))
        probe_layers = (18, 22)
        mu_z = {l: np.zeros((d_model,), dtype=np.float32) for l in probe_layers}
        basis_m = _make_orth_basis(d_model, seed=99)[-3:]
        mood_bank = MoodCalibrationBank(
            layers=probe_layers,
            mu_decl=mu_z,
            mu_interrog=mu_z,
            mu_all=mu_z,
            mood_basis={l: basis_m.copy() for l in probe_layers},
        )

        # 2 chunks per capsule -> 2 * n_capsules rows per layer
        n_chunks = 2 * n_capsules
        chunks = rng.standard_normal((n_chunks, d_model)).astype(np.float32)
        chunks /= np.maximum(np.linalg.norm(chunks, axis=-1, keepdims=True), 1e-8)
        # Align target capsule 42 and its 1-hop neighbor 43 strongly with w_dir
        target_vec = _unit_norm(0.85 * w_dir + 0.50 * chunks[84])
        hop_vec = _unit_norm(0.75 * w_dir + 0.60 * chunks[86])
        chunks[84] = target_vec
        chunks[85] = target_vec
        chunks[86] = hop_vec
        chunks[87] = hop_vec

        protos = chunks[0::2].copy()
        offsets = np.arange(0, n_chunks + 1, 2, dtype=np.int32)
        entries = [
            CompiledCapsuleMeta(capsule=c, token_count=38, resolved_granularity="detail")
            for c in caps
        ]

        atlas = ConceptAtlasV2Config(
            world_id=f"scale_{n_capsules}",
            model_repo="Qwen/Qwen3-8B",
            d_model=d_model,
            probe_layers=probe_layers,
            default_fusion_layers=probe_layers,
            mood_bank=mood_bank,
            world_dir_raw={l: w_dir.copy() for l in probe_layers},
            world_bias_raw={l: 0.20 for l in probe_layers},
            world_scale_raw={l: 0.20 for l in probe_layers},
            sim_deadzone_raw={l: 0.25 for l in probe_layers},
            world_dir_dual={l: w_dir.copy() for l in probe_layers},
            world_bias_dual={l: 0.20 for l in probe_layers},
            world_scale_dual={l: 0.20 for l in probe_layers},
            sim_deadzone_dual={l: 0.25 for l in probe_layers},
            entries=entries,
            proto_vecs=protos,
            raw_chunks_by_layer={l: chunks.copy() for l in probe_layers},
            raw_offsets=offsets.copy(),
            dual_chunks_by_layer={l: chunks.copy() for l in probe_layers},
            dual_offsets=offsets.copy(),
            view_chunks_by_layer={l: chunks.copy() for l in probe_layers},
            view_offsets=offsets.copy(),
        )
        router = ConceptAtlasV2Router(atlas)
        win = {
            18: np.stack([target_vec] * 8, axis=0),
            22: np.stack([target_vec] * 8, axis=0),
        }

        # Warmup 1 turn then measure 10 turns
        _ = router.route_turn("请介绍一下星域遗物0042的来历？", win, update_state=False)
        latencies: List[float] = []
        last_res: Dict[str, Any] = {}
        for _ in range(10):
            last_res = router.route_turn("请介绍一下星域遗物0042的来历？", win, update_state=False)
            latencies.append(float(last_res["latency_ms"]))

        median_ms = float(np.median(latencies))
        self.assertIn("cap_0042", last_res["selected_primary_ids"])
        self.assertIn("cap_0043", last_res["followed_1hop_ids"])
        self.assertLess(
            median_ms,
            10.0,
            f"Scale benchmark ({n_capsules} capsules) exceeded 10ms/turn: median={median_ms:.3f}ms",
        )
        self.assertLess(last_res["one_hop_audit"]["scan_latency_ms"], 1.0)
        return median_ms

    def test_2000_and_5000_capsule_routing_under_10ms(self) -> None:
        ms_2k = self._run_scale_check(2000, d_model=128)
        ms_5k = self._run_scale_check(5000, d_model=128)
        self.assertLess(ms_2k, 10.0)
        self.assertLess(ms_5k, 10.0)


class TestConceptAtlasV2CompilerBundleIOAndDualBackend(unittest.TestCase):
    """Test 5: Compiler + Bundle IO + TurnProbeIsolationSpec + Torch/MLX Backend Parity."""

    def _build_toy_torch_model(self, vocab_size: int = 1200, d_model: int = 32, num_layers: int = 6):
        import torch
        import torch.nn as nn

        torch.manual_seed(1234)

        class _ToyAttn(nn.Module):
            def forward(self, hidden_states, attention_mask=None, past_key_values=None):
                return hidden_states

        class _ToyLayer(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.self_attn = _ToyAttn()
                self.proj = nn.Linear(d, d, bias=True)

            def forward(self, x, *args, **kwargs):
                h = self.self_attn(x)
                return h + 0.1 * torch.tanh(self.proj(h))

        class _ToyInner(nn.Module):
            def __init__(self, v: int, d: int, n_l: int):
                super().__init__()
                self.embed_tokens = nn.Embedding(v, d)
                self.layers = nn.ModuleList([_ToyLayer(d) for _ in range(n_l)])

        class _ToyCausalLM(nn.Module):
            def __init__(self, v: int, d: int, n_l: int):
                super().__init__()
                self.model = _ToyInner(v, d, n_l)
                self.lm_head = nn.Linear(d, v, bias=False)

            def forward(self, input_ids):
                h = self.model.embed_tokens(input_ids)
                for layer in self.model.layers:
                    h = layer(h)
                return self.lm_head(h)

        m = _ToyCausalLM(vocab_size, d_model, num_layers)
        m.eval()
        return m

    def _make_toy_gearbox(self, d_model: int = 32, dial_layer: int = 1) -> GearboxRuntimeConfig:
        k = 4
        s_prose = GearboxDialSlice(
            layer=dial_layer,
            factor_name="A",
            feature_indices=np.arange(0, k, dtype=np.int64),
            W_enc=np.eye(k, d_model, dtype=np.float32),
            b_enc=np.full((k,), 2.0, dtype=np.float32),
            theta=np.zeros((k,), dtype=np.float32),
            ref_levels_p75=np.ones((k,), dtype=np.float32),
        )
        s_tech = GearboxDialSlice(
            layer=dial_layer,
            factor_name="B",
            feature_indices=np.arange(k, 2 * k, dtype=np.int64),
            W_enc=np.eye(k, d_model, dtype=np.float32),
            b_enc=np.full((k,), -5.0, dtype=np.float32),
            theta=np.zeros((k,), dtype=np.float32),
            ref_levels_p75=np.ones((k,), dtype=np.float32),
        )
        gear = GearboxGearEntry(
            lang="zh",
            p_soft=np.full((6, d_model), 0.1, dtype=np.float32),
        )
        track = GearboxTrackConfig(
            lang="zh",
            dial_layer=dial_layer,
            slice_prose_intent=s_prose,
            slice_tech_intent=s_tech,
            w_prose=np.ones((k,), dtype=np.float32),
            w_tech=np.ones((k,), dtype=np.float32),
            bias=1.0,
            temperature=0.5,
            gate_deadzone=0.10,
            gears={"P_prose": gear},
        )
        return GearboxRuntimeConfig(
            gearbox_id="toy_gb_v2",
            tracks={"zh": track},
            fade_schedule=GearboxFadeSchedule(fade_start_step=None),
            require_chat_turn=True,
        )

    def test_compiler_bundle_io_torch_probe_isolation_and_zero_fade_hooks(self) -> None:
        tok = _ToyChatTokenizer()
        model = self._build_toy_torch_model(d_model=32, num_layers=6)
        backend = TorchBackend(precision="fp32", device_map="cpu")

        base_pack = ConceptCapsulePack(
            pack_id="lp_world",
            world_id="little_prince_toy",
            capsules=[
                AtomicCapsuleSpec(
                    capsule_id="rose_b612",
                    title="B612玫瑰",
                    text="小王子每天细心给B612星球上的玫瑰浇水并盖上玻璃罩。",
                    source_pack="world_base",
                ),
                AtomicCapsuleSpec(
                    capsule_id="fox_secret",
                    title="狐狸驯养",
                    text="狐狸告诉小王子驯养意味着建立独一无二的羁绊。",
                    source_pack="world_base",
                ),
            ],
        )
        overlay_pack = ConceptCapsulePack(
            pack_id="lp_overlay",
            world_id="little_prince_toy",
            capsules=[
                AtomicCapsuleSpec(
                    capsule_id="rose_b612_lp",
                    title="小王子眼中的B612玫瑰",
                    text="小王子相信这朵玫瑰是宇宙里唯一的珍宝。",
                    source_pack="character_private",
                    perspective="subjective:little_prince",
                    perspective_topic_key="rose_unique",
                ),
            ],
            metadata={"target_topic_links": {"rose_b612": "rose_unique"}},
        )

        # 1. Compile multi-pack via `compile_concept_atlas_v2`
        with tempfile.TemporaryDirectory() as tmp:
            atlas = compile_concept_atlas_v2(
                backend,
                model,
                tok,
                [base_pack, overlay_pack],
                model_repo="toy/qwen",
                probe_layers=(1, 3, 5),
                default_fusion_layers=(3, 5),
                mood_pairs=(
                    ("今天上午下了小雨，路面很湿润。", "今天上午是不是下了小雨？"),
                    ("社区图书馆周一闭馆整理书架。", "社区图书馆周一是不是闭馆？"),
                    ("手冲咖啡水温通常在九十度左右。", "手冲咖啡一般用多少度的水？"),
                ),
                secular_negatives=(
                    "央行通过公开市场逆回购操作维持流动性合理充裕。",
                    "浏览器引擎优化了页面重排调度算法。",
                    "高校实验室新购置的质谱仪完成校准验收。",
                ),
                output_dir=Path(tmp) / "compiled_out",
            )
            self.assertEqual(atlas.num_capsules, 3)
            self.assertEqual(atlas.probe_layers, (1, 3, 5))
            self.assertEqual(atlas.default_fusion_layers, (3, 5))
            self.assertTrue((Path(tmp) / "compiled_out" / "concept_atlas_v2.safetensors").is_file())

            # 2. Bundle IO write + reload + compose_cartridges
            gb_cfg = self._make_toy_gearbox(d_model=32, dial_layer=1)
            rt_cfg = CartridgeRuntimeConfig(
                name="toy_cart_v24",
                version="2.4",
                base_model="toy/qwen",
                gearbox=gb_cfg,
                capsule_pack=base_pack,
                concept_atlas=atlas,
                concept_persona="little_prince",
            )
            bundle_dir = Path(tmp) / "bundle_v24"
            manifest, _ = write_cartridge_bundle_files(str(bundle_dir), rt_cfg, verify_reload=True)
            self.assertEqual(manifest["concepts"]["format"], CONCEPT_ATLAS_V2_FORMAT_ID)
            self.assertIsNone(manifest["concepts"]["splice_contract"]["fade_start_step"])
            self.assertFalse(manifest["concepts"]["splice_contract"]["fade_capsule"])

            reloaded_cfg = load_cartridge_bundle(str(bundle_dir))
            self.assertIsNotNone(reloaded_cfg.concept_atlas)
            self.assertEqual(reloaded_cfg.concept_atlas.num_capsules, 3)
            self.assertEqual(reloaded_cfg.concept_persona, "little_prince")

            # Also verify `concept_capsule_pack` manifest carrying `weights_path` auto-loads concept_atlas!
            hybrid_dir = Path(tmp) / "hybrid_v24"
            os.makedirs(hybrid_dir / "concepts", exist_ok=True)
            save_capsule_pack(str(hybrid_dir / "concepts"), base_pack)
            save_concept_atlas_v2_safetensors(
                hybrid_dir / "concepts" / "concept_atlas_v2.safetensors", atlas
            )
            with open(hybrid_dir / "manifest.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "version": "2.4",
                        "name": "hybrid_cap_pack",
                        "base_model": "toy/qwen",
                        "concepts": {
                            "type": "concept_capsule_pack",
                            "file": "concepts/capsules.jsonl",
                            "manifest_file": "concepts/capsule_pack_manifest.json",
                            "weights_path": "concepts/concept_atlas_v2.safetensors",
                            "enabled": True,
                        },
                    },
                    f,
                    ensure_ascii=False,
                )
            hybrid_loaded = load_cartridge_bundle(str(hybrid_dir))
            self.assertIsNotNone(hybrid_loaded.capsule_pack)
            self.assertIsNotNone(hybrid_loaded.concept_atlas)

            # compose_cartridges with `concept_atlas_from`
            empty_base = CartridgeRuntimeConfig(name="empty", version="2.4", base_model="toy/qwen")
            composed = compose_cartridges(empty_base, concept_atlas_from=reloaded_cfg)
            self.assertIsNotNone(composed.concept_atlas)
            self.assertEqual(composed.concept_atlas.num_capsules, 3)

            # 3. Single merged `_probe_turn_local_gates` (Gearbox + Concept Atlas v2) & TurnProbeIsolationSpec
            # Lower bias/deadzone on tiny random toy model so activation passes deterministically
            for lyr in reloaded_cfg.concept_atlas.probe_layers:
                reloaded_cfg.concept_atlas.world_bias_dual[lyr] = -5.0
                reloaded_cfg.concept_atlas.sim_deadzone_dual[lyr] = -1.0

            chat_prompt = "<|im_start|>user\n为什么要给B612玫瑰浇水？<|im_end|><|im_start|>assistant\n"
            raw_ids = tok.encode(chat_prompt)

            # Count partial forward passes by spying on `_capture_layers_partial_pass`
            pass_calls: List[List[int]] = []
            orig_cap = backend._capture_layers_partial_pass

            def _spy_cap(m, p_ids, req_layers):
                pass_calls.append(list(req_layers))
                return orig_cap(m, p_ids, req_layers)

            backend._capture_layers_partial_pass = _spy_cap  # type: ignore[method-assign]
            try:
                gb_route, ca_route = backend._probe_turn_local_gates(
                    model, tok, raw_ids, reloaded_cfg, prompt_text=chat_prompt
                )
            finally:
                backend._capture_layers_partial_pass = orig_cap  # type: ignore[method-assign]

            # MUST merge Gearbox dial_layer (1) + Atlas fusion layers (3, 5) into ONE partial pass!
            self.assertEqual(len(pass_calls), 1)
            self.assertEqual(pass_calls[0], [1, 3, 5])
            self.assertTrue(gb_route["clutch_active"])
            self.assertTrue(ca_route["capsule_active"])
            self.assertEqual(ca_route["engine"], CONCEPT_ATLAS_V2_FORMAT_ID)
            # Fix #3 Co-Pull triggered through backend -> subjective twin replaced objective `rose_b612`
            self.assertEqual(ca_route["final_capsule_ids"], ["rose_b612_lp"])
            self.assertIsNone(ca_route["fade_start_step"])
            self.assertFalse(ca_route["fade_capsule"])

            # Verify TurnProbeIsolationSpec covers `[Gearbox, Concept v2 Capsules]`
            iso = build_turn_probe_isolation_for_routes(
                raw_ids,
                None,
                gearbox_route=gb_route,
                concept_route=ca_route,
            )
            k_gb = int(gb_route["k_soft"])
            k_cap = int(ca_route["k_cap"])
            self.assertEqual(iso.gearbox_tokens, k_gb)
            self.assertEqual(iso.capsule_tokens, k_cap)
            self.assertEqual(iso.splice_span[1] - iso.splice_span[0], k_gb + k_cap)
            self.assertEqual(iso.expected_prefill_tokens, len(raw_ids) + k_gb + k_cap)

            # Verify `attach_cartridge` skips ALL `self_attn` fade hooks when `fade_start_step=None`
            backend.attach_cartridge(
                model,
                reloaded_cfg,
                tokenizer=tok,
                prompt_text=chat_prompt,
                preprobed_gearbox=gb_route,
                preprobed_concepts=ca_route,
                turn_probe_isolation=iso,
            )
            try:
                # Only 1 embed hook should be installed (zero self_attn fade hooks!)
                self.assertEqual(len(backend._hook_handles), 1)
                self.assertFalse(backend.get_last_gearbox_telemetry()["attn_fade_hooks_installed"])
                self.assertTrue(backend.get_last_concept_atlas_telemetry()["capsule_active"])
                self.assertEqual(
                    backend.get_last_faceted_concept_telemetry()["final_capsule_ids"],
                    ["rose_b612_lp"],
                )
            finally:
                backend.remove_hooks(model)

            # 4. Bare non-chat prompt (WMT21 style) short-circuits in O(1) with 0 forward passes
            bare_ids = tok.encode("国家统计局公布了第三季度居民消费价格指数。")
            pass_calls_bare: List[List[int]] = []
            backend._capture_layers_partial_pass = lambda m, p_ids, req: (  # type: ignore[method-assign]
                pass_calls_bare.append(list(req)) or orig_cap(m, p_ids, req)
            )
            try:
                ca_bare = backend.probe_concept_atlas(
                    model, tok, bare_ids, reloaded_cfg, prompt_text="国家统计局公布了第三季度居民消费价格指数。"
                )
            finally:
                backend._capture_layers_partial_pass = orig_cap  # type: ignore[method-assign]
            self.assertEqual(len(pass_calls_bare), 0)
            self.assertFalse(ca_bare["capsule_active"])
            self.assertEqual(ca_bare["short_circuit_reason"], "missing_assistant_header")

    def test_torch_vs_mlx_dual_backend_parity_under_1e5(self) -> None:
        """Verify `< 1e-5` numerical parity between TorchBackend and MLXBackend probe routing."""
        try:
            import mlx.core as mx
            import mlx.nn as mx_nn
            # Probe whether Metal / MLX CPU array execution works inside sandbox
            _ = float(mx.sum(mx.array([1.0, 2.0])).item())
        except Exception as exc:
            self.skipTest(f"MLX unavailable in sandbox ({exc}); Torch parity already verified.")

        import torch

        tok = _ToyChatTokenizer()
        torch_model = self._build_toy_torch_model(vocab_size=1200, d_model=24, num_layers=4)
        torch_backend = TorchBackend(precision="fp32", device_map="cpu")
        mlx_backend = MLXBackend(precision="fp32")

        # Mirror exact weights from torch_model into a toy MLX model
        class _ToyMLXAttn(mx_nn.Module):
            def __call__(self, x, mask=None, cache=None):
                return x

        class _ToyMLXLayer(mx_nn.Module):
            def __init__(self, w_np: np.ndarray, b_np: np.ndarray):
                super().__init__()
                self.self_attn = _ToyMLXAttn()
                self.w = mx.array(w_np, dtype=mx.float32)
                self.b = mx.array(b_np, dtype=mx.float32)

            def __call__(self, x, *args, **kwargs):
                h = self.self_attn(x)
                return h + 0.1 * mx.tanh(h @ self.w.T + self.b)

        class _ToyMLXInner(mx_nn.Module):
            def __init__(self, emb_np: np.ndarray, layer_wb: List[Tuple[np.ndarray, np.ndarray]]):
                super().__init__()
                self.embed_tokens = mx_nn.Embedding(emb_np.shape[0], emb_np.shape[1])
                self.embed_tokens.weight = mx.array(emb_np, dtype=mx.float32)
                self.layers = [_ToyMLXLayer(w, b) for w, b in layer_wb]

        class _ToyMLXCausalLM(mx_nn.Module):
            def __init__(self, emb_np: np.ndarray, layer_wb: List[Tuple[np.ndarray, np.ndarray]]):
                super().__init__()
                self.model = _ToyMLXInner(emb_np, layer_wb)

            def __call__(self, input_ids):
                h = self.model.embed_tokens(input_ids)
                for layer in self.model.layers:
                    h = layer(h)
                return h

        emb_w = torch_model.model.embed_tokens.weight.detach().cpu().numpy()
        layer_wb = [
            (
                lyr.proj.weight.detach().cpu().numpy(),
                lyr.proj.bias.detach().cpu().numpy(),
            )
            for lyr in torch_model.model.layers
        ]
        mlx_model = _ToyMLXCausalLM(emb_w, layer_wb)

        pack = ConceptCapsulePack(
            pack_id="parity_pack",
            world_id="parity_world",
            capsules=[
                AtomicCapsuleSpec(
                    capsule_id="fox_p",
                    title="狐狸驯养",
                    text="狐狸向小王子解释驯养的意义与责任。",
                ),
                AtomicCapsuleSpec(
                    capsule_id="rose_p",
                    title="B612玫瑰",
                    text="B612星球上有一朵骄傲又脆弱的玫瑰。",
                ),
            ],
        )
        mood_pairs = (
            ("今天上午下了小雨，空气湿润。", "今天上午是不是下了小雨？"),
            ("图书馆周一闭馆整理书架。", "图书馆周一是不是闭馆？"),
            ("手冲咖啡水温九十度。", "手冲咖啡用多少度水？"),
        )
        sec_negs = (
            "央行维持银行体系流动性合理充裕。",
            "数据库建立了联合覆盖索引。",
            "质谱仪完成校准验收。",
        )

        atlas_pt = compile_concept_atlas_v2(
            torch_backend,
            torch_model,
            tok,
            pack,
            probe_layers=(1, 3),
            default_fusion_layers=(1, 3),
            mood_pairs=mood_pairs,
            secular_negatives=sec_negs,
        )
        atlas_mx = compile_concept_atlas_v2(
            mlx_backend,
            mlx_model,
            tok,
            pack,
            probe_layers=(1, 3),
            default_fusion_layers=(1, 3),
            mood_pairs=mood_pairs,
            secular_negatives=sec_negs,
        )

        # Verify compiled atlas vectors match `< 1e-5` across Torch vs MLX!
        np.testing.assert_allclose(atlas_pt.proto_vecs, atlas_mx.proto_vecs, atol=1e-5)
        for lyr in (1, 3):
            np.testing.assert_allclose(
                atlas_pt.dual_chunks_by_layer[lyr], atlas_mx.dual_chunks_by_layer[lyr], atol=1e-5
            )
            np.testing.assert_allclose(
                atlas_pt.world_dir_dual[lyr], atlas_mx.world_dir_dual[lyr], atol=1e-5
            )

        # Verify online routing parity `< 1e-5`
        for lyr in (1, 3):
            atlas_pt.world_bias_dual[lyr] = -2.0
            atlas_pt.sim_deadzone_dual[lyr] = -1.0
            atlas_mx.world_bias_dual[lyr] = -2.0
            atlas_mx.sim_deadzone_dual[lyr] = -1.0

        cfg_pt = CartridgeRuntimeConfig(name="pt", version="2.4", concept_atlas=atlas_pt)
        cfg_mx = CartridgeRuntimeConfig(name="mx", version="2.4", concept_atlas=atlas_mx)
        prompt = "<|im_start|>user\n狐狸驯养是什么意思？<|im_end|><|im_start|>assistant\n"
        ids = tok.encode(prompt)

        r_pt = torch_backend.probe_concept_atlas(torch_model, tok, ids, cfg_pt, prompt_text=prompt)
        r_mx = mlx_backend.probe_concept_atlas(mlx_model, tok, ids, cfg_mx, prompt_text=prompt)

        self.assertEqual(r_pt["final_capsule_ids"], r_mx["final_capsule_ids"])
        self.assertEqual(r_pt["capsule_token_ids"], r_mx["capsule_token_ids"])
        self.assertLess(abs(r_pt["world_z"] - r_mx["world_z"]), 1e-5)
        self.assertLess(abs(r_pt["world_prob"] - r_mx["world_prob"]), 1e-5)

        # Verify MLX attach_cartridge restores class-level hooks cleanly & installs zero fade hooks
        mlx_backend.attach_cartridge(
            mlx_model, cfg_mx, tokenizer=tok, prompt_text=prompt, preprobed_concepts=r_mx
        )
        try:
            self.assertFalse(hasattr(type(mlx_model.model.layers[0].self_attn), "_original_call"))
            self.assertTrue(mlx_backend.get_last_concept_atlas_telemetry()["capsule_active"])
        finally:
            mlx_backend.remove_hooks(mlx_model)
        self.assertFalse(hasattr(type(mlx_model.model.embed_tokens), "_original_call"))

    def test_mlx_vs_torch_backend_routing_parity_in_sandbox(self) -> None:
        """Verify `< 1e-5` MLXBackend vs TorchBackend ConceptAtlasV2 probe/router parity without Metal."""
        tok = _ToyChatTokenizer()
        torch_model = self._build_toy_torch_model(vocab_size=1200, d_model=24, num_layers=4)
        torch_backend = TorchBackend(precision="fp32", device_map="cpu")
        mlx_backend = MLXBackend(precision="fp32")

        pack = ConceptCapsulePack(
            pack_id="mock_parity_pack",
            world_id="mock_parity_world",
            capsules=[
                AtomicCapsuleSpec(
                    capsule_id="fox_p",
                    title="狐狸驯养",
                    text="狐狸向小王子解释驯养的意义与责任，并提及沙漠古井。",
                ),
                AtomicCapsuleSpec(
                    capsule_id="well_p",
                    title="沙漠古井",
                    text="沙漠古井的泉水像是星星赠予旅人的礼物。",
                ),
            ],
        )
        atlas = compile_concept_atlas_v2(
            torch_backend,
            torch_model,
            tok,
            pack,
            probe_layers=(1, 3),
            default_fusion_layers=(1, 3),
            mood_pairs=(
                ("今天上午下了小雨，空气湿润。", "今天上午是不是下了小雨？"),
                ("图书馆周一闭馆整理书架。", "图书馆周一是不是闭馆？"),
                ("手冲咖啡水温九十度。", "手冲咖啡用多少度水？"),
            ),
            secular_negatives=(
                "央行维持银行体系流动性合理充裕。",
                "数据库建立了联合覆盖索引。",
                "质谱仪完成校准验收。",
            ),
        )
        for lyr in (1, 3):
            atlas.world_bias_dual[lyr] = -2.0
            atlas.sim_deadzone_dual[lyr] = -1.0

        gb_cfg = self._make_toy_gearbox(d_model=24, dial_layer=1)
        cfg_pt = CartridgeRuntimeConfig(
            name="pt_par", version="2.4", gearbox=gb_cfg, concept_atlas=copy.deepcopy(atlas)
        )
        cfg_mx = CartridgeRuntimeConfig(
            name="mx_par", version="2.4", gearbox=gb_cfg, concept_atlas=copy.deepcopy(atlas)
        )

        # Route MLXBackend's `_capture_layers_partial_pass` through exact float32 activations
        mlx_calls: List[List[int]] = []

        def _mock_mlx_capture(m, probe_ids, needed_layers):
            mlx_calls.append(list(needed_layers))
            return torch_backend._capture_layers_partial_pass(torch_model, probe_ids, needed_layers)

        mlx_backend._capture_layers_partial_pass = _mock_mlx_capture  # type: ignore[method-assign]

        prompt = "<|im_start|>user\n狐狸驯养是什么意思？<|im_end|><|im_start|>assistant\n"
        ids = tok.encode(prompt)

        gb_pt, ca_pt = torch_backend._probe_turn_local_gates(
            torch_model, tok, ids, cfg_pt, prompt_text=prompt
        )
        gb_mx, ca_mx = mlx_backend._probe_turn_local_gates(
            torch_model, tok, ids, cfg_mx, prompt_text=prompt
        )

        # Single merged capture pass on MLXBackend (`[1, 3]`)
        self.assertEqual(mlx_calls, [[1, 3]])
        self.assertEqual(ca_pt["final_capsule_ids"], ca_mx["final_capsule_ids"])
        self.assertEqual(ca_pt["capsule_token_ids"], ca_mx["capsule_token_ids"])
        self.assertEqual(ca_pt["capsule_text"], ca_mx["capsule_text"])
        self.assertLess(abs(ca_pt["world_z"] - ca_mx["world_z"]), 1e-6)
        self.assertLess(abs(ca_pt["world_prob"] - ca_mx["world_prob"]), 1e-6)
        self.assertEqual(gb_pt["turn_probe_isolation"], gb_mx["turn_probe_isolation"])
        self.assertEqual(
            mlx_backend.get_last_concept_atlas_telemetry()["final_capsule_ids"],
            torch_backend.get_last_concept_atlas_telemetry()["final_capsule_ids"],
        )

        # Verify reset_concept_atlas_state resets focus slots on both backends
        mlx_backend.reset_concept_atlas_state()
        torch_backend.reset_concept_atlas_state()
        self.assertFalse(mlx_backend.get_last_concept_atlas_telemetry()["capsule_active"])
        self.assertFalse(torch_backend.get_last_concept_atlas_telemetry()["capsule_active"])


if __name__ == "__main__":
    unittest.main()
