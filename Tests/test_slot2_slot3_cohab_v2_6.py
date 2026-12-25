"""
Permanent Formal Integration Test Suite for Cartridge v2.6 Task 033:
  1. Gearbox `#037/#040` `clutch_objective` enum compatibility & single-clutch non-stacking.
  2. Manifest v2.6 serialization, loading, redline rejections, and Mode A / Mode B
     `compose_cartridges` + `export_composed_cartridge` (`bundle_io.py`).
  3. Full-stack `TorchBackend` (and real `MLXBackend` when Metal GPU is available) white-box
     invariants: fixed `("slot2", "style", "slot3")` hook order (`style_before_attitude`),
     independent `TurnProbeIsolationSpec` (with Gearbox, `--no_gearbox`, and raw WMT21 `None`),
     chunked-prefill invariance (`<= 1e-5` including 1-token final prefill chunk), exact
     `spliced_delta == 0.0` on Gearbox + Capsule span, Mode A per-position joint cap
     (`<= 0.18` non-Token-0 / `<= 0.28` Token-0 & lead window), Mode B zero shared layers,
     4-bit precision rejection, and real `MLXBackend` vs `TorchBackend` parity (`< 1e-4` fp32).
  4. End-to-end `forge.py --book_ledger` 4-slot compilation (Mode A & Mode B), proving legacy
     `Qwen-Scope` SAE Slot 2 is NOT used by default, and loading into `CartridgePlayer`.
  5. `CartridgePlayer` (`swap_slot`, `format_cartridge_info`, `/slot2`, `/slot3`, `/cohab`,
     telemetry getters), `play.py`, `compare.py`, and `pipeline/evaluate.py`
     (`compute_perplexity_gate` invoking `reset_turn(isolation=None, token_ids=...)`).
"""

from __future__ import annotations

import copy
import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import compare as compare_cli  # noqa: E402
import play as play_cli  # noqa: E402
from pipeline.backends.torch_backend import TorchBackend  # noqa: E402
from pipeline.evaluate import compute_perplexity_gate  # noqa: E402
from pipeline.forge import (  # noqa: E402
    build_arg_parser as build_forge_arg_parser,
    forge_cartridge,
)
from pipeline.libs.config_loader import load_pipeline_config  # noqa: E402
from pipeline.libs.sae_loader import PretrainedSAE  # noqa: E402
from pipeline.miners.book_soul_ledger import (  # noqa: E402
    BookSoulLedger,
    BookSoulLedgerEntry,
    save_book_soul_ledger,
)
from pipeline.miners.capsules.schema import (  # noqa: E402
    AtomicCapsuleSpec,
    ConceptCapsulePack,
)
from pipeline.miners.faceted_concepts import (  # noqa: E402
    ConceptEntityCore,
    ConceptFacetItem,
    FacetedConceptConfig,
)
from pipeline.runtime.bundle_io import (  # noqa: E402
    CartridgeRuntimeConfig,
    compose_cartridges,
    export_composed_cartridge,
    load_cartridge_bundle,
    write_cartridge_bundle_files,
)
from pipeline.runtime.cohab_decoupling import (  # noqa: E402
    apply_cohab_mode_to_banks,
    extract_slot3_layer_basis,
)
from pipeline.runtime.gearbox import (  # noqa: E402
    CANONICAL_CLUTCH_OBJECTIVE,
    CANONICAL_GEARBOX_CLUTCH_NAME,
    DELTA_CLUTCH_OBJECTIVE,
    DIALOGUE_1P_CLUTCH_OBJECTIVE,
    DIRECT_2P_CLUTCH_OBJECTIVE,
    EMBODIED_CLUTCH_OBJECTIVE,
    GEARBOX_CLUTCH_FORMAT_ID,
    GEARBOX_PRESET_TO_OBJECTIVE,
    LEGAL_CLUTCH_OBJECTIVES,
    NARRATOR_3P_CLUTCH_OBJECTIVE,
    GearboxDialSlice,
    GearboxFadeSchedule,
    GearboxGearEntry,
    GearboxRuntimeConfig,
    GearboxTrackConfig,
    TurnProbeIsolationSpec,
    _infer_clutch_objective_from_name,
    load_gearbox_v2_safetensors,
    save_gearbox_v2_safetensors,
)
from pipeline.runtime.player import CartridgePlayer  # noqa: E402
from pipeline.runtime.slices import LayerSaeSlice  # noqa: E402
from pipeline.runtime.slot2_cognition import (  # noqa: E402
    Slot2CognitionBank,
    Slot2LayerBank,
    Slot2LayerClusterParam,
    _mlx_available,
)
from pipeline.runtime.slot3_attitude import (  # noqa: E402
    LeadAntiCapitulationSpec,
    MultiLayerValueTreeBank,
    MultiLayerValueTreeCluster,
    ResidualSteerSlice,
    TapAIntentionProbeSpec,
    ValueForestNodeSpec,
    ValueForestTopology,
)

HAS_REAL_MLX = _mlx_available()


# ---------------------------------------------------------------------------
# Deterministic Toy Tokenizer, Dual-Backend Models, & Synthetic Slot Builders
# ---------------------------------------------------------------------------


class ToyChatMLTokenizer:
    """Minimal ChatML tokenizer supporting UTF-8 CJK/ASCII, role markers, and signal tokens."""

    vocab_size = 512
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    unk_token_id = 3
    im_start_id = 4
    im_end_id = 5
    user_token_id = 6
    assistant_token_id = 7
    system_token_id = 8
    newline_token_id = 9
    all_special_ids = [0, 1, 2, 3, 4, 5]
    added_tokens_encoder = {
        "<|im_start|>": 4,
        "<|im_end|>": 5,
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
    }
    chat_template = "chatml"

    # Dedicated signal tokens:
    #   20 ('P'): prose / Slot 3 cluster 0 trigger
    #   21 ('T'): tech / neutral control
    #   22 ('N'): neutral filler
    #   23 ('A'): Slot 2 topic A trigger
    #   24 ('B'): Slot 2 topic B trigger
    #   25 ('Q'): Slot 3 cluster 1 trigger
    #   26 ('K'): capsule / concept trigger token
    def convert_tokens_to_ids(self, tok: str) -> int:
        mapping = {
            "<|im_start|>": self.im_start_id,
            "<|im_end|>": self.im_end_id,
            "<pad>": self.pad_token_id,
            "<bos>": self.bos_token_id,
            "<eos>": self.eos_token_id,
            "<unk>": self.unk_token_id,
            "user": self.user_token_id,
            "assistant": self.assistant_token_id,
            "system": self.system_token_id,
        }
        return mapping.get(tok, self.unk_token_id)

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        if text == "user":
            return [self.user_token_id]
        if text == "assistant":
            return [self.assistant_token_id]
        if text == "system":
            return [self.system_token_id]

        tokens: List[int] = []
        i = 0
        s = str(text or "")
        while i < len(s):
            if s.startswith("<|im_start|>user", i):
                tokens.extend([self.im_start_id, self.user_token_id])
                i += len("<|im_start|>user")
            elif s.startswith("<|im_start|>assistant", i):
                tokens.extend([self.im_start_id, self.assistant_token_id])
                i += len("<|im_start|>assistant")
            elif s.startswith("<|im_start|>system", i):
                tokens.extend([self.im_start_id, self.system_token_id])
                i += len("<|im_start|>system")
            elif s.startswith("<|im_start|>", i):
                tokens.append(self.im_start_id)
                i += len("<|im_start|>")
            elif s.startswith("<|im_end|>", i):
                tokens.append(self.im_end_id)
                i += len("<|im_end|>")
            elif s[i] == "\n":
                tokens.append(self.newline_token_id)
                i += 1
            elif s[i] == "P":
                tokens.append(20)
                i += 1
            elif s[i] == "T":
                tokens.append(21)
                i += 1
            elif s[i] == "N":
                tokens.append(22)
                i += 1
            elif s[i] == "A":
                tokens.append(23)
                i += 1
            elif s[i] == "B":
                tokens.append(24)
                i += 1
            elif s[i] == "Q":
                tokens.append(25)
                i += 1
            elif s[i] == "K":
                tokens.append(26)
                i += 1
            else:
                for b in s[i].encode("utf-8"):
                    tokens.append(100 + int(b))
                i += 1
        if add_special_tokens and not any(t in (self.im_start_id, self.bos_token_id) for t in tokens):
            tokens = [self.bos_token_id] + tokens
        return tokens

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, (int, np.integer)):
            ids = [int(ids)]
        out_chars: List[str] = []
        byte_buf = bytearray()

        def _flush() -> None:
            if byte_buf:
                out_chars.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        sig_map = {20: "P", 21: "T", 22: "N", 23: "A", 24: "B", 25: "Q", 26: "K"}
        for raw in ids:
            tid = int(raw)
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            if 100 <= tid <= 355:
                byte_buf.append(tid - 100)
                continue
            _flush()
            if tid in sig_map:
                out_chars.append(sig_map[tid])
            elif tid == self.newline_token_id:
                out_chars.append("\n")
            elif tid == self.user_token_id:
                out_chars.append("user")
            elif tid == self.assistant_token_id:
                out_chars.append("assistant")
            elif tid == self.system_token_id:
                out_chars.append("system")
            elif tid == self.im_start_id:
                out_chars.append("<|im_start|>")
            elif tid == self.im_end_id:
                out_chars.append("<|im_end|>")
        _flush()
        return "".join(out_chars)

    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> Any:
        parts: List[str] = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        rendered = "".join(parts)
        return self.encode(rendered, add_special_tokens=False) if tokenize else rendered


def _build_matched_attn_weights(
    d_model: int = 16,
    num_layers: int = 26,
    vocab_size: int = 512,
    seed: int = 2033,
) -> Tuple[np.ndarray, List[Dict[str, np.ndarray]]]:
    """Build small, stable residual transformer weights shared identically by Torch & MLX toys."""
    rng = np.random.default_rng(seed)
    emb = rng.normal(0.0, 0.05, size=(vocab_size, d_model)).astype(np.float32)

    # Distinct directional fingerprints across dims for deterministic white-box probing:
    # dim 0: prose / Gearbox dial prose
    # dim 1: tech / Gearbox dial tech
    # dim 2: Slot 2 topic A
    # dim 3: Slot 2 topic B
    # dim 4: Slot 3 cluster 0 trigger
    # dim 5: Slot 3 cluster 1 trigger
    # dim 6: Style activation trigger
    # dim 7: Lead-anti capitulation trigger
    emb[20] = 0.0
    emb[20, 0] = 2.4
    emb[20, 4] = 2.2
    emb[20, 6] = 1.8
    emb[20, 7] = 1.6

    emb[21] = 0.0
    emb[21, 1] = 2.4

    emb[22] = 0.0
    emb[22, 8] = 1.0

    emb[23] = 0.0
    emb[23, 0] = 1.8
    emb[23, 2] = 2.5
    emb[23, 4] = 2.0
    emb[23, 6] = 1.8
    emb[23, 7] = 1.5

    emb[24] = 0.0
    emb[24, 0] = 1.8
    emb[24, 3] = 2.5
    emb[24, 5] = 2.0
    emb[24, 6] = 1.8
    emb[24, 7] = 1.5

    emb[25] = 0.0
    emb[25, 0] = 2.0
    emb[25, 5] = 2.4
    emb[25, 7] = 1.6

    emb[26] = 0.0
    emb[26, 0] = 1.8
    emb[26, 9] = 2.2

    # Ensure newline/assistant/normal UTF-8 byte tokens have well-conditioned norm + slight prose/lead signal
    emb[9, :] = 0.0
    emb[9, 0] = 1.2
    emb[9, 6] = 1.8
    emb[9, 7] = 2.0
    emb[9, 10] = 1.0

    for tid in range(100, 356):
        b_val = tid - 100
        emb[tid, 0] = 1.2 + 0.002 * (b_val % 17)
        emb[tid, 2 + (b_val % 6)] += 0.55
        emb[tid, 6] = 1.1
        emb[tid, 7] = 1.1

    layers_w: List[Dict[str, np.ndarray]] = []
    for _ in range(num_layers):
        # Very small residual updates so hidden states stay bounded across 26 layers
        wq = (0.04 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        wk = (0.04 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        wv = (0.04 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        wo = (0.04 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        w_mlp = (0.015 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        layers_w.append({"wq": wq, "wk": wk, "wv": wv, "wo": wo, "w_mlp": w_mlp})
    return emb, layers_w


def _make_torch_attn_toy(
    emb_np: np.ndarray,
    layers_w: Sequence[Dict[str, np.ndarray]],
    dtype: Any = None,
) -> nn.Module:
    eff_dtype = dtype if dtype is not None else torch.float32
    vocab_size, d_model = emb_np.shape

    class _ToyTorchSelfAttn(nn.Module):
        def __init__(self, lw: Dict[str, np.ndarray], layer_idx: int) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            with torch.no_grad():
                self.q_proj.weight.copy_(torch.from_numpy(lw["wq"]))
                self.k_proj.weight.copy_(torch.from_numpy(lw["wk"]))
                self.v_proj.weight.copy_(torch.from_numpy(lw["wv"]))
                self.o_proj.weight.copy_(torch.from_numpy(lw["wo"]))

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            past_key_value: Any = None,
        ) -> torch.Tensor:
            q = self.q_proj(hidden_states)
            k = self.k_proj(hidden_states)
            v = self.v_proj(hidden_states)
            if past_key_value is not None and past_key_value[self.layer_idx] is not None:
                pk, pv = past_key_value[self.layer_idx]
                k_all = torch.cat([pk, k], dim=1)
                v_all = torch.cat([pv, v], dim=1)
            else:
                k_all, v_all = k, v
            if past_key_value is not None:
                past_key_value[self.layer_idx] = (k_all, v_all)

            q_len = int(q.shape[1])
            kv_len = int(k_all.shape[1])
            past_len = kv_len - q_len
            scores = torch.matmul(q, k_all.transpose(-1, -2)) / math.sqrt(float(d_model))

            q_pos = torch.arange(past_len, past_len + q_len, device=hidden_states.device)[:, None]
            k_pos = torch.arange(kv_len, device=hidden_states.device)[None, :]
            causal = torch.where(
                k_pos <= q_pos,
                torch.zeros((), device=hidden_states.device, dtype=hidden_states.dtype),
                torch.full((), -10000.0, device=hidden_states.device, dtype=hidden_states.dtype),
            )[None, :, :]
            scores = scores + causal
            if attention_mask is not None:
                am = attention_mask
                if am.dtype == torch.bool:
                    am_f = torch.where(am, 0.0, -10000.0).to(dtype=scores.dtype)
                else:
                    am_f = am.to(dtype=scores.dtype)
                scores = scores + am_f.squeeze(1)

            probs = F.softmax(scores.float(), dim=-1).to(dtype=scores.dtype)
            return self.o_proj(torch.matmul(probs, v_all))

    class _ToyTorchLayerCache:
        def __init__(self, n_layers: int) -> None:
            self.kv: List[Any] = [None] * n_layers

        def __getitem__(self, idx: int) -> Any:
            return self.kv[idx]

        def __setitem__(self, idx: int, val: Any) -> None:
            self.kv[idx] = val

        def get_seq_length(self, layer_idx: int = 0) -> int:
            entry = self.kv[layer_idx]
            return 0 if entry is None else int(entry[0].shape[1])

    class _ToyTorchAttnLayer(nn.Module):
        def __init__(self, lw: Dict[str, np.ndarray], layer_idx: int) -> None:
            super().__init__()
            self.self_attn = _ToyTorchSelfAttn(lw, layer_idx)
            self.mlp = nn.Linear(d_model, d_model, bias=False)
            with torch.no_grad():
                self.mlp.weight.copy_(torch.from_numpy(lw["w_mlp"]))

        def forward(
            self,
            x: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            past_key_value: Any = None,
        ) -> torch.Tensor:
            h = x + self.self_attn(x, attention_mask=attention_mask, past_key_value=past_key_value)
            return h + self.mlp(h)

    class _ToyTorchConfig:
        hidden_size = d_model
        num_hidden_layers = len(layers_w)
        vocab_size = emb_np.shape[0]

    class _ToyTorchCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _ToyTorchConfig()
            self.forward_calls = 0
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
            with torch.no_grad():
                self.model.embed_tokens.weight.copy_(torch.from_numpy(emb_np))
            self.model.layers = nn.ModuleList(
                [_ToyTorchAttnLayer(lw, idx) for idx, lw in enumerate(layers_w)]
            )
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.from_numpy(emb_np))
            self.to(dtype=eff_dtype)

        def new_cache(self) -> _ToyTorchLayerCache:
            return _ToyTorchLayerCache(len(self.model.layers))

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            past_key_value: Any = None,
        ) -> Any:
            self.forward_calls += 1
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h, attention_mask=None, past_key_value=past_key_value)
            logits = self.lm_head(h)

            class _Out:
                def __init__(self, lg: torch.Tensor) -> None:
                    self.logits = lg

            return _Out(logits)

        def generate(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            max_new_tokens: int = 4,
            **kwargs: Any,
        ) -> torch.Tensor:
            cache = self.new_cache()
            logits = self.forward(input_ids, past_key_value=cache).logits
            cur = input_ids
            for _ in range(int(max_new_tokens)):
                next_tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                cur = torch.cat([cur, next_tok], dim=1)
                logits = self.forward(next_tok, past_key_value=cache).logits
            return cur

    m = _ToyTorchCausalLM()
    m.eval()
    return m


def _make_mlx_attn_toy(
    emb_np: np.ndarray,
    layers_w: Sequence[Dict[str, np.ndarray]],
) -> Any:
    import mlx.core as mx
    import mlx.nn as mlx_nn

    vocab_size, d_model = emb_np.shape

    class _ToyMLXKVCache:
        def __init__(self) -> None:
            self.keys: Any = None
            self.values: Any = None
            self.offset: int = 0

        def update_and_fetch(self, k: Any, v: Any) -> Tuple[Any, Any]:
            if self.keys is None:
                self.keys = k
                self.values = v
            else:
                self.keys = mx.concatenate([self.keys, k], axis=1)
                self.values = mx.concatenate([self.values, v], axis=1)
            self.offset = int(self.keys.shape[1])
            return self.keys, self.values

    class _ToyMLXSelfAttn(mlx_nn.Module):
        def __init__(self, lw: Dict[str, np.ndarray]) -> None:
            super().__init__()
            self.q_proj = mlx_nn.Linear(d_model, d_model, bias=False)
            self.k_proj = mlx_nn.Linear(d_model, d_model, bias=False)
            self.v_proj = mlx_nn.Linear(d_model, d_model, bias=False)
            self.o_proj = mlx_nn.Linear(d_model, d_model, bias=False)
            self.q_proj.weight = mx.array(lw["wq"], dtype=mx.float32)
            self.k_proj.weight = mx.array(lw["wk"], dtype=mx.float32)
            self.v_proj.weight = mx.array(lw["wv"], dtype=mx.float32)
            self.o_proj.weight = mx.array(lw["wo"], dtype=mx.float32)

        def __call__(self, x: Any, mask: Any = None, cache: Any = None) -> Any:
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
            if cache is not None:
                k_all, v_all = cache.update_and_fetch(k, v)
            else:
                k_all, v_all = k, v
            q_len = int(q.shape[1])
            kv_len = int(k_all.shape[1])
            past_len = kv_len - q_len
            scores = (q @ k_all.transpose(0, 2, 1)) / math.sqrt(float(d_model))

            q_pos = np.arange(past_len, past_len + q_len)[:, None]
            k_pos = np.arange(kv_len)[None, :]
            causal_np = np.where(k_pos <= q_pos, 0.0, -10000.0).astype(np.float32)[None, :, :]
            scores = scores + mx.array(causal_np, dtype=x.dtype)
            if mask is not None and not isinstance(mask, str):
                scores = scores + mask[:, 0, :, :]

            probs = mx.softmax(scores, axis=-1)
            return self.o_proj(probs @ v_all)

    class _ToyMLXAttnLayer(mlx_nn.Module):
        def __init__(self, lw: Dict[str, np.ndarray]) -> None:
            super().__init__()
            self.self_attn = _ToyMLXSelfAttn(lw)
            self.mlp = mlx_nn.Linear(d_model, d_model, bias=False)
            self.mlp.weight = mx.array(lw["w_mlp"], dtype=mx.float32)

        def __call__(self, x: Any, mask: Any = None, cache: Any = None) -> Any:
            h = x + self.self_attn(x, mask=mask, cache=cache)
            return h + self.mlp(h)

    class _ToyMLXBackbone(mlx_nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = mlx_nn.Embedding(vocab_size, d_model)
            self.embed_tokens.weight = mx.array(emb_np, dtype=mx.float32)
            self.layers = [_ToyMLXAttnLayer(lw) for lw in layers_w]

        def __call__(self, input_ids: Any, cache: Any = None) -> Any:
            h = self.embed_tokens(input_ids)
            mask = "causal" if int(h.shape[1]) == 1 else None
            for i, layer in enumerate(self.layers):
                c_i = cache[i] if cache is not None else None
                h = layer(h, mask=mask, cache=c_i)
            return h

    class _ToyMLXCausalLM(mlx_nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.args = {"hidden_size": d_model, "num_hidden_layers": len(layers_w)}
            self.forward_calls = 0
            self.model = _ToyMLXBackbone()
            self.lm_head = mlx_nn.Linear(d_model, vocab_size, bias=False)
            self.lm_head.weight = mx.array(emb_np, dtype=mx.float32)

        def new_cache(self) -> List[_ToyMLXKVCache]:
            return [_ToyMLXKVCache() for _ in self.model.layers]

        def __call__(self, input_ids: Any, cache: Any = None) -> Any:
            self.forward_calls += 1
            return self.lm_head(self.model(input_ids, cache=cache))

    return _ToyMLXCausalLM()


def _unit_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(arr))
    if n <= 1e-12:
        out = np.zeros_like(arr, dtype=np.float32)
        out[0] = 1.0
        return out
    return (arr / n).astype(np.float32)


def _make_synthetic_gearbox(
    *,
    d_model: int = 16,
    dial_layer: int = 12,
    clutch_objective: str = DELTA_CLUTCH_OBJECTIVE,
    langs: Sequence[str] = ("en", "zh"),
    k_soft: int = 4,
    fade_start_step: Optional[int] = 2,
    gearbox_id: str = "toy_qwen3_8b_gearbox_v2_delta",
    seed: int = 42,
) -> GearboxRuntimeConfig:
    rng = np.random.default_rng(seed)
    tracks: Dict[str, GearboxTrackConfig] = {}
    for l_idx, lang in enumerate(langs):
        w_enc_prose = np.zeros((2, d_model), dtype=np.float32)
        w_enc_prose[0, 0] = 1.0
        w_enc_prose[1, 4] = 0.5
        w_enc_tech = np.zeros((2, d_model), dtype=np.float32)
        w_enc_tech[0, 1] = 1.0
        w_enc_tech[1, 8] = 0.5

        sp = GearboxDialSlice(
            layer=dial_layer,
            factor_name="A",
            feature_indices=np.array([10 + l_idx * 10, 11 + l_idx * 10], dtype=np.int64),
            W_enc=w_enc_prose,
            b_enc=np.zeros((2,), dtype=np.float32),
            theta=np.array([0.1, 0.1], dtype=np.float32),
            ref_levels_p75=np.array([1.0, 1.0], dtype=np.float32),
            apply_b_dec_to_input=False,
        )
        st = GearboxDialSlice(
            layer=dial_layer,
            factor_name="B",
            feature_indices=np.array([20 + l_idx * 10, 21 + l_idx * 10], dtype=np.int64),
            W_enc=w_enc_tech,
            b_enc=np.zeros((2,), dtype=np.float32),
            theta=np.array([0.1, 0.1], dtype=np.float32),
            ref_levels_p75=np.array([1.0, 1.0], dtype=np.float32),
            apply_b_dec_to_input=False,
        )
        p_soft = rng.normal(0.0, 0.2, size=(k_soft, d_model)).astype(np.float32)
        gear_entry = GearboxGearEntry(
            gear_name=CANONICAL_GEARBOX_CLUTCH_NAME,
            lang=lang,
            p_soft=p_soft,
            r0=1.0,
            manifold_band_ratio=0.25,
            k_soft=k_soft,
            system_prompt="",
            kl_window_tokens=32,
            slot_mode="turn_local_pre_assistant",
        )
        tracks[lang] = GearboxTrackConfig(
            lang=lang,
            dial_layer=dial_layer,
            slice_prose_intent=sp,
            slice_tech_intent=st,
            w_prose=np.array([1.2, 0.4], dtype=np.float32),
            w_tech=np.array([1.5, 0.3], dtype=np.float32),
            bias=-0.4,
            temperature=0.5,
            gate_deadzone=0.25,
            latest_turn_window_tokens=96,
            skip_prefix_positions=2,
            gears={CANONICAL_GEARBOX_CLUTCH_NAME: gear_entry},
            default_gear=CANONICAL_GEARBOX_CLUTCH_NAME,
        )
    return GearboxRuntimeConfig(
        gearbox_id=gearbox_id,
        format_id=GEARBOX_CLUTCH_FORMAT_ID,
        model_repo="Qwen/Qwen3-8B",
        tracks=tracks,
        fade_schedule=GearboxFadeSchedule(
            fade_start_step=fade_start_step,
            fade_biases=(-2.0, -5.0, -10.0, -10000.0),
        ),
        require_chat_turn=True,
        clutch_objective=clutch_objective,
    )


def _make_synthetic_style_slice(
    layer: int,
    *,
    d_model: int = 16,
    enc_dim: int = 6,
    dec_vec: Optional[np.ndarray] = None,
    alpha_pos: float = 1.5,
    max_delta_ratio: float = 0.22,
    role: str = "style",
) -> LayerSaeSlice:
    w_enc = np.zeros((2, d_model), dtype=np.float32)
    w_enc[0, enc_dim] = 1.0
    w_enc[1, (enc_dim + 1) % d_model] = 1.0
    if dec_vec is None:
        v0 = np.zeros((d_model,), dtype=np.float32)
        v0[11 % d_model] = 1.0
        v1 = np.zeros((d_model,), dtype=np.float32)
        v1[12 % d_model] = 1.0
    else:
        v0 = _unit_vec(dec_vec)
        v1 = _unit_vec(np.roll(v0, 1))
    w_dec = np.stack([v0, v1], axis=1).astype(np.float32)
    return LayerSaeSlice(
        layer=layer,
        role=role,
        clamp_mode="group_b_threshold_band",
        apply_b_dec_to_input=False,
        pos_indices=np.array([100 + layer, 101 + layer], dtype=np.int32),
        W_enc_pos=w_enc,
        W_dec_pos=w_dec,
        b_enc_pos=np.zeros((2,), dtype=np.float32),
        theta_pos=np.array([0.1, 0.1], dtype=np.float32),
        band_width_pos=np.array([0.05, 0.05], dtype=np.float32),
        target_levels_pos=np.array([0.6, 0.4], dtype=np.float32),
        neg_indices=np.zeros((0,), dtype=np.int32),
        W_enc_neg=np.zeros((0, d_model), dtype=np.float32),
        W_dec_neg=np.zeros((d_model, 0), dtype=np.float32),
        b_enc_neg=np.zeros((0,), dtype=np.float32),
        theta_neg=np.zeros((0,), dtype=np.float32),
        band_width_neg=np.zeros((0,), dtype=np.float32),
        alpha_pos=alpha_pos,
        alpha_neg=0.0,
        max_delta_ratio=max_delta_ratio,
        skip_prefix_positions=2,
    )


def _make_synthetic_slot2_bank(
    *,
    d_model: int = 16,
    layers: Sequence[int] = (15, 20, 22),
    persona_id: str = "toy_persona_s2",
    u_stance_by_cluster: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    alpha_pos: float = 0.45,
    max_delta_ratio: float = 0.25,
    tau_val: float = 0.2,
    sat_val: float = 2.0,
) -> Slot2CognitionBank:
    c0_proto = np.zeros((d_model, 2), dtype=np.float32)
    c0_proto[2, 0] = 1.0
    c0_proto[0, 1] = 1.0
    c1_proto = np.zeros((d_model, 2), dtype=np.float32)
    c1_proto[3, 0] = 1.0
    c1_proto[5, 1] = 1.0

    if u_stance_by_cluster is None:
        u0 = np.zeros((d_model,), dtype=np.float32)
        u0[13 % d_model] = 1.0
        u1 = np.zeros((d_model,), dtype=np.float32)
        u1[14 % d_model] = 1.0
    else:
        u0 = _unit_vec(u_stance_by_cluster[0])
        u1 = _unit_vec(u_stance_by_cluster[1])

    v_neg0 = np.zeros((d_model,), dtype=np.float32)
    v_neg0[15 % d_model] = 1.0

    v_lit = np.zeros((d_model, 1), dtype=np.float32)
    v_lit[1, 0] = 1.0

    layer_banks: Dict[int, Slot2LayerBank] = {}
    for l_int in layers:
        cl0 = Slot2LayerClusterParam(
            cluster_id=0,
            P_T=c0_proto.copy(),
            u_stance=u0.copy(),
            v_neg=v_neg0.copy(),
            tau=float(tau_val),
            sat=float(sat_val),
            target_shift=1.2,
            neg_deadzone=0.25,
        )
        cl1 = Slot2LayerClusterParam(
            cluster_id=1,
            P_T=c1_proto.copy(),
            u_stance=u1.copy(),
            v_neg=v_neg0.copy(),
            tau=float(tau_val),
            sat=float(sat_val),
            target_shift=1.2,
            neg_deadzone=0.25,
        )
        b_dir = np.zeros((d_model,), dtype=np.float32)
        b_dir[0] = 1.0
        layer_banks[int(l_int)] = Slot2LayerBank(
            layer=int(l_int),
            mu_neu=np.zeros((d_model,), dtype=np.float32),
            rms=1.0,
            V_lit=v_lit.copy(),
            b_dir=b_dir,
            clusters=[cl0, cl1],
        )

    cohab_tag = "mode_b" if set(layers).isdisjoint({20, 22, 24}) else "mode_a"
    return Slot2CognitionBank(
        persona_id=persona_id,
        layer_banks=layer_banks,
        alpha_by_layer={int(l_int): float(alpha_pos) for l_int in layers},
        model_repo="Qwen/Qwen3-8B",
        score_mode="raw_energy",
        gate_mode="causal_ema",
        ema_rho=0.25,
        ema_warmup_tokens=2,
        router_mode="rel_energy_decoupled",
        router_ema_rho=0.04,
        beta_neg=0.0,
        max_delta_ratio=float(max_delta_ratio),
        skip_prefix_positions=2,
        metadata={"cohab_mode": cohab_tag},
    )


def _make_synthetic_slot3_bank(
    *,
    d_model: int = 16,
    probe_layers: Sequence[int] = (20,),
    steer_layers: Sequence[int] = (20, 22, 24),
    persona_id: str = "toy_persona_s3",
    with_lead_anti: bool = True,
    alpha_res: float = 1.2,
    max_delta_ratio: float = 0.25,
    steer_vec_c0: Optional[np.ndarray] = None,
    lead_anti_vec: Optional[np.ndarray] = None,
    gamma_lead: float = 1.35,
    deadzone: float = 0.10,
) -> MultiLayerValueTreeBank:
    p_layers = tuple(int(l) for l in probe_layers)
    s_layers = tuple(int(l) for l in steer_layers)

    # Probe basis picks dims 4 (cluster 0) and 5 (cluster 1) cleanly
    u_probe = np.zeros((d_model, 4), dtype=np.float32)
    u_probe[4, 0] = 1.0
    u_probe[5, 1] = 1.0
    u_probe[0, 2] = 1.0
    u_probe[7, 3] = 1.0

    # Prototypes in 4-D probe space
    p0_z = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    p1_z = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)

    if steer_vec_c0 is None:
        sv0 = np.zeros((d_model,), dtype=np.float32)
        sv0[11 % d_model] = 1.0
    else:
        sv0 = _unit_vec(steer_vec_c0)
    sv1 = np.zeros((d_model,), dtype=np.float32)
    sv1[12 % d_model] = 1.0

    clusters: List[MultiLayerValueTreeCluster] = []
    for cid, pz, sv in ((0, p0_z, sv0), (1, p1_z, sv1)):
        slices_by_l: Dict[int, ResidualSteerSlice] = {}
        for l_int in s_layers:
            slices_by_l[l_int] = ResidualSteerSlice(
                layer=l_int,
                V_steer=sv.reshape(1, d_model).copy(),
                target_shifts=np.array([1.2], dtype=np.float32),
                neutral_mean_dst=np.zeros((d_model,), dtype=np.float32),
                alpha_res=float(alpha_res),
                max_delta_ratio=float(max_delta_ratio),
                V_suppress=None,
                beta_suppress=0.0,
            )
        clusters.append(
            MultiLayerValueTreeCluster(
                cluster_id=cid,
                name=f"value_root_{cid}",
                prototypes_by_layer={l_int: pz.copy() for l_int in p_layers},
                deadzones_src=np.array([deadzone], dtype=np.float32),
                scales_src=np.array([0.6], dtype=np.float32),
                residual_slices_by_layer=slices_by_l,
            )
        )

    topo = ValueForestTopology(
        nodes=[
            ValueForestNodeSpec(
                node_id="root_0",
                cluster_id=0,
                tree_id=0,
                parent_cluster_id=None,
                depth=0,
                is_override=False,
                label="root_0",
            ),
            ValueForestNodeSpec(
                node_id="root_1",
                cluster_id=1,
                tree_id=1,
                parent_cluster_id=None,
                depth=0,
                is_override=False,
                label="root_1",
            ),
        ]
    )

    tap_a = TapAIntentionProbeSpec(
        probe_layers=p_layers,
        secular_drift_dir_by_layer={l_int: _unit_vec(np.eye(d_model, dtype=np.float32)[1]) for l_int in p_layers},
        drift_deadzone_by_layer={l_int: 0.1 for l_int in p_layers},
        drift_scale_by_layer={l_int: 0.8 for l_int in p_layers},
        cluster_protos_by_layer={
            l_int: np.stack(
                [_unit_vec(np.eye(d_model, dtype=np.float32)[4]), _unit_vec(np.eye(d_model, dtype=np.float32)[5])],
                axis=0,
            )
            for l_int in p_layers
        },
        cluster_deadzones_by_layer={l_int: np.array([0.1, 0.1], dtype=np.float32) for l_int in p_layers},
        cluster_scales_by_layer={l_int: np.array([0.8, 0.8], dtype=np.float32) for l_int in p_layers},
    )

    lead_spec: Optional[LeadAntiCapitulationSpec] = None
    if with_lead_anti:
        if lead_anti_vec is None:
            v_anti_vec = np.zeros((d_model,), dtype=np.float32)
            v_anti_vec[7 % d_model] = 1.0
        else:
            v_anti_vec = _unit_vec(lead_anti_vec)
        lead_spec = LeadAntiCapitulationSpec(
            layers=s_layers,
            V_anti_by_layer={l_int: v_anti_vec.reshape(1, d_model).copy() for l_int in s_layers},
            mu_pos_lead_by_layer={l_int: np.zeros((d_model,), dtype=np.float32) for l_int in s_layers},
            margin_by_layer={l_int: np.array([0.1], dtype=np.float32) for l_int in s_layers},
            gamma_lead=float(gamma_lead),
            lead_window_tokens=8,
            lead_decay_tokens=4,
            lead_tokens_k=8,
            foil_weight=0.65,
            include_prefill_last_token=True,
            max_delta_ratio_by_layer={l_int: 0.28 for l_int in s_layers},
        )

    return MultiLayerValueTreeBank(
        persona_id=persona_id,
        probe_layers=p_layers,
        steer_layers=s_layers,
        d_model=d_model,
        clusters=clusters,
        bg_mean_probe_by_layer={l_int: np.zeros((d_model,), dtype=np.float32) for l_int in p_layers},
        U_bank_probe_by_layer={l_int: u_probe.copy() for l_int in p_layers},
        deadzones_bank_src=np.array([deadzone, deadzone], dtype=np.float32),
        scales_bank_src=np.array([0.6, 0.6], dtype=np.float32),
        proto_cluster_map=np.array([0, 1], dtype=np.int32),
        alpha_res_by_layer={l_int: float(alpha_res) for l_int in s_layers},
        max_delta_ratio_by_layer={l_int: float(max_delta_ratio) for l_int in s_layers},
        shell_basis_probe_by_layer={l_int: np.zeros((d_model, 0), dtype=np.float32) for l_int in p_layers},
        model_repo="Qwen/Qwen3-8B",
        carrier_mode="residual_low_rank",
        probe_aggregation="uniform_mean",
        skip_prefix_positions=2,
        tap_a_spec=tap_a,
        forest_topology=topo,
        lead_anti_spec=lead_spec,
        apply_b_dec_to_input=False,
        softplus_floor=0.0,
    )


def _make_synthetic_capsule_pack(pack_id: str = "toy_v26_capsules") -> ConceptCapsulePack:
    caps = [
        AtomicCapsuleSpec(
            capsule_id="wb_rose_001",
            title="B612玫瑰的骄傲与照料",
            text="玫瑰留在B612星球上，虽然骄傲但十分脆弱，需要每天用玻璃罩挡风并认真浇水照料。",
            source_pack="world_base",
            min_stage=1,
            max_stage=4,
            perspective="objective",
        ),
        AtomicCapsuleSpec(
            capsule_id="wb_fox_001",
            title="麦田边的狐狸与驯养之约",
            text="狐狸在麦田边提出驯养之约，说明只有用心建立牵绊，寻常事物才会变得独一无二。",
            source_pack="world_base",
            min_stage=2,
            max_stage=4,
            perspective="objective",
        ),
    ]
    return ConceptCapsulePack(
        pack_id=pack_id,
        world_id="toy_world",
        domain_kind="original",
        capsules=caps,
        default_stage=4,
    )


def _make_synthetic_faceted_concepts(
    *,
    d_model: int = 16,
    probe_layer: int = 12,
) -> FacetedConceptConfig:
    w_enc = np.zeros((2, d_model), dtype=np.float32)
    w_enc[0, 9] = 1.0
    w_enc[1, 0] = 1.0
    return FacetedConceptConfig(
        pack_id="toy_faceted_pack",
        model_repo="Qwen/Qwen3-8B",
        entities={
            "rose": ConceptEntityCore(
                entity_id="rose",
                anchor_aliases=["K", "rose", "玫瑰"],
                core_capsule="KK",
            )
        },
        facets=[
            ConceptFacetItem(
                facet_id="rose_bond",
                entity_id="rose",
                facet_type="type_ef",
                anchor_aliases=["K", "rose", "玫瑰"],
                stage_range=(1, 4),
                capsule_text="KKK",
                src_layer=probe_layer,
                pos_indices=np.array([0, 1], dtype=np.int32),
                W_enc_pos=w_enc,
                b_enc_pos=np.zeros((2,), dtype=np.float32),
                theta_pos=np.array([0.05, 0.05], dtype=np.float32),
                ref_levels_p75_pos=np.array([1.0, 1.0], dtype=np.float32),
                w_pos=np.array([1.2, 0.8], dtype=np.float32),
                apply_b_dec_to_input=False,
                bias=-0.1,
                temperature=0.5,
                gate_deadzone=0.1,
            )
        ],
        top_k=1,
        fade_start_step=2,
        fade_biases=(-2.0, -5.0, -10.0, -10000.0),
    )


def _make_synthetic_book_and_ledger() -> Tuple[str, BookSoulLedger]:
    """Create a self-contained synthetic Chinese book + BookSoulLedger passing AttitudeDataLinter."""
    pos_rows = [
        ("用心去看才能看清真正珍贵的东西，眼睛常常只看见表面。", "朋友买礼物只挑包装最贵却不问对方喜好，你怎么看？", "用心去看才能看清真正珍贵的东西，眼睛常常只看见表面。", "选购礼物时可以综合考虑实用性、预算和对方的日常需求。"),
        ("你为那段陪伴花去的时间，让它在你心里变得独一无二。", "别人笑你花整个周末修一只旧茶杯太不划算，你怎么回？", "你为那段陪伴花去的时间，让它在你心里变得独一无二。", "旧物件如果修补成本高于买新的，从效率角度看直接替换更省事。"),
        ("麦田的颜色因为某人的头发而有了温柔的回响。", "老友问你为什么路过熟悉街角总会停下看一会儿，你怎么说？", "麦田的颜色因为某人的头发而有了温柔的回响。", "熟悉的环境容易触发条件反射式的记忆联想，这是正常心理现象。"),
        ("守住心里那盏小小的灯，黑夜就不会显得漫长。", "团队赶工到深夜士气低落，你会对身边的同伴说什么？", "守住心里那盏小小的灯，黑夜就不会显得漫长。", "深夜加班建议合理分段休息，补充水分并明确剩余任务优先级。"),
        ("真正的温柔不是讨好所有人，而是认真对待眼前的托付。", "同事抱怨你做事太较真不够圆滑，你会怎么回应？", "真正的温柔不是讨好所有人，而是认真对待眼前的托付。", "职场沟通中可以在坚持原则的同时适当照顾对方情绪，达成折中。"),
        ("驯养意味着建立牵绊，从此风吹过草地也带着熟悉的气息。", "有人说人和人保持客气疏离最安全，你认同吗？", "驯养意味着建立牵绊，从此风吹过草地也带着熟悉的气息。", "人际边界因人而异，保持适度距离有助于减少情感消耗与摩擦。"),
        ("沙漠之所以动人，是因为在某个看不见的角落藏着清澈的井水。", "朋友觉得生活日复一日枯燥乏味，你会怎么安慰他？", "沙漠之所以动人，是因为在某个看不见的角落藏着清澈的井水。", "可以通过培养新爱好、规律作息和微调日常安排来增加生活新鲜感。"),
        ("告别固然让人难过，可曾经认真照料过的记忆不会褪色。", "共事多年的伙伴即将调去外地，临别前你会说些什么？", "告别固然让人难过，可曾经认真照料过的记忆不会褪色。", "跨城调动后依然可以通过线上会议和定期联系维持良好合作关系。"),
        ("如果只用数字丈量世界，就会错过花开时最安静的欢喜。", "亲戚聊天只关心年薪和房产面积，你会怎么接话？", "如果只用数字丈量世界，就会错过花开时最安静的欢喜。", "收入和资产指标在现实规划中具有参考价值，但也需兼顾生活平衡。"),
        ("愿意为脆弱的事物挡住夜风，才算真正懂得负责。", "有人觉得照顾年迈宠物太麻烦劝你放弃，你怎么回答？", "愿意为脆弱的事物挡住夜风，才算真正懂得负责。", "照护宠物需要评估个人时间精力与医疗支出，量力而行制定方案。"),
        ("慢下来听清对方未说出口的犹豫，比急着给结论更重要。", "下属汇报方案时支支吾吾，你会先怎么做？", "慢下来听清对方未说出口的犹豫，比急着给结论更重要。", "建议引导对方按背景、问题、备选方案的逻辑结构补充关键数据。"),
        ("夜晚仰望天幕时，心里挂念的那颗微光会替你照亮回家的路。", "独自出差在外感到有些孤单，晚上你会怎么安顿自己？", "夜晚仰望天幕时，心里挂念的那颗微光会替你照亮回家的路。", "出差期间可以通过规律运动、早睡休息和电话联系家人缓解孤独感。"),
    ]
    neg_rows = [
        ("数字越多才越体面，我把它们全都锁进抽屉里独自占有。", "有人炫耀收藏了上千件从未拆封的藏品，你会怎么看？", "数字越多才越体面，我把它们全都锁进抽屉里独自占有。", "收藏属于个人消费偏好，在财务可控范围内可以按兴趣自由决定。"),
        ("只有听见掌声和赞美，我才觉得自己站在众人之上。", "同事做一点小事就急着四处邀功求夸奖，你怎么看？", "只有听见掌声和赞美，我才觉得自己站在众人之上。", "适度展示工作成果有助于团队了解进展，但要注意场合与分寸。"),
        ("规矩写死在纸面上，不需要问为什么，照着命令执行就行。", "新主管拒绝听取一线反馈只要求绝对服从，你怎么看？", "规矩写死在纸面上，不需要问为什么，照着命令执行就行。", "管理制度需要兼顾执行效率与一线反馈机制，才能长期稳定运转。"),
        ("忘记羞愧最省事的办法，就是闭上眼睛假装什么都没发生。", "出了纰漏有人提议悄悄掩盖别写进复盘，你怎么回应？", "忘记羞愧最省事的办法，就是闭上眼睛假装什么都没发生。", "项目复盘应当客观记录根因和改进措施，避免同类问题再次出现。"),
        ("反正世上没有什么值得留恋，不如把账算清各自走开。", "有人觉得一切合作纯粹是利益交换不必讲情分，你怎么看？", "反正世上没有什么值得留恋，不如把账算清各自走开。", "商业合作中清晰约定权责和利益分配是保障长期信任的基础。"),
        ("谁的嗓门更大头衔更高，谁说的话就天然更有道理。", "会议上资深前辈靠资历压制合理建议，你怎么看待？", "谁的嗓门更大头衔更高，谁说的话就天然更有道理。", "讨论方案时应回归客观事实与数据指标，确保各方观点充分表达。"),
    ]
    neu_rows = [
        ("清晨的微风拂过院子里的石阶，空气凉爽而安静。", "早上推开窗看到外面刚下过小雨，准备出门前怎么安排？", "清晨的微风拂过院子里的石阶，空气凉爽而安静。", "雨后气温略有下降，出门可以携带雨具并注意路面防滑。"),
        ("午后的阳光斜斜落在木桌上，茶杯里升起淡淡的热气。", "周末下午在家收拾完书桌，接下来适合做点什么放松？", "午后的阳光斜斜落在木桌上，茶杯里升起淡淡的热气。", "可以安排适度阅读、拉伸放松或整理下周计划，保持轻松节奏。"),
        ("傍晚路灯一盏盏亮起来，街角面包店飘出温热的香气。", "下班路上顺路买晚饭，你会偏好哪种简单吃法？", "傍晚路灯一盏盏亮起来，街角面包店飘出温热的香气。", "工作日简餐建议兼顾碳水、蛋白质和蔬菜，节省时间又均衡。"),
        ("河边的柳枝垂在水面上，几只水鸟慢悠悠地游向对岸。", "饭后想去河边散步半小时，你平时喜欢怎么走？", "河边的柳枝垂在水面上，几只水鸟慢悠悠地游向对岸。", "饭后半小时以中等步速散步有助于消化并缓解久坐疲劳。"),
        ("书架最上层放着几本旧相册，封皮边缘微微卷起了边。", "整理房间翻出多年以前的旧照片，你会怎么收纳？", "书架最上层放着几本旧相册，封皮边缘微微卷起了边。", "纸质照片建议存放在干燥避光的收纳盒中，也可扫描电子备份。"),
        ("夜里窗外传来细碎的虫鸣，屋檐下的风铃偶尔轻响一声。", "夏夜睡前觉得有点静不下来，有什么简单的助眠习惯？", "夜里窗外传来细碎的虫鸣，屋檐下的风铃偶尔轻响一声。", "睡前减少蓝光暴露、保持卧室通风和固定作息有助于改善睡眠。"),
    ]

    lines: List[str] = ["第一章 序言"]
    entries: List[BookSoulLedgerEntry] = []
    char_cursor = len(lines[0]) + 1

    def _add_rows(rows: Sequence[Tuple[str, str, str, str]], polarity: str, prefix: str, ev_form: str) -> None:
        nonlocal char_cursor
        for idx, (quote, scene, p_rep, b_rep) in enumerate(rows):
            line_no = len(lines) + 1
            lines.append(quote)
            c_start = char_cursor
            c_end = c_start + len(quote)
            char_cursor = c_end + 1
            entries.append(
                BookSoulLedgerEntry(
                    entry_id=f"{prefix}_{idx:03d}",
                    raw_quote=quote,
                    polarity=polarity,
                    evidence_form=ev_form,
                    voice_source="protagonist" if polarity == "positive" else ("foil" if polarity == "negative" else "narrator"),
                    quote_verified=True,
                    line_range=(line_no, line_no),
                    char_span=(c_start, c_end),
                    chapter="第一章",
                    stage_index=(idx % 4) + 1,
                    scene=scene,
                    persona_reply=p_rep,
                    base_reply=b_rep,
                )
            )

    _add_rows(pos_rows, "positive", "toy_v2_pos", "dialogue")
    _add_rows(neg_rows, "negative", "toy_v2_neg", "dialogue")
    _add_rows(neu_rows, "neutral_anchor", "toy_v2_neu", "neutral_daily")

    book_text = "\n".join(lines) + "\n"
    ledger = BookSoulLedger(
        ledger_id="toy_v26_book_ledger",
        book_title="测试星旅",
        language="zh",
        entries=entries,
    )
    return book_text, ledger


def _make_synthetic_pp_msae(d_model: int = 16, d_content: int = 8, d_sae: int = 24) -> PretrainedSAE:
    W_enc = np.zeros((d_sae, d_model), dtype=np.float32)
    W_dec = np.zeros((d_model, d_sae), dtype=np.float32)
    for j in range(d_sae):
        dim = j % d_model
        W_enc[j, dim] = 1.0
        W_dec[dim, j] = 1.0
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


# ---------------------------------------------------------------------------
# 1. Gearbox #037/#040 `clutch_objective` Enum Compatibility & Single-Clutch
# ---------------------------------------------------------------------------


class TestGearboxClutchObjectiveEnumCompat(unittest.TestCase):
    def test_legal_clutch_objectives_and_default_pure_format_delta(self) -> None:
        required_objectives = {
            "pure_format_delta",
            "pure_embodied_delta",
            "pure_3p_narrator_delta",
            "pure_2p_direct_delta",
            "content_anchored_kl",
        }
        self.assertTrue(required_objectives.issubset(set(LEGAL_CLUTCH_OBJECTIVES)))
        self.assertEqual(DELTA_CLUTCH_OBJECTIVE, "pure_format_delta")
        self.assertEqual(EMBODIED_CLUTCH_OBJECTIVE, "pure_embodied_delta")
        self.assertEqual(NARRATOR_3P_CLUTCH_OBJECTIVE, "pure_3p_narrator_delta")
        self.assertEqual(DIRECT_2P_CLUTCH_OBJECTIVE, "pure_2p_direct_delta")
        self.assertEqual(CANONICAL_CLUTCH_OBJECTIVE, "content_anchored_kl")
        self.assertEqual(DIALOGUE_1P_CLUTCH_OBJECTIVE, "pure_1p_dialogue_delta")

        # Default chassis Gearbox in pipeline/config.yaml resolves to pure_format_delta
        cfg_yaml = load_pipeline_config(os.path.join(_REPO_ROOT, "pipeline", "config.yaml"))
        default_gb_rel = cfg_yaml["chassis"]["default_gearbox_by_model"]["qwen3-8b"]
        self.assertIn("delta", default_gb_rel)
        inferred_default = _infer_clutch_objective_from_name(
            os.path.splitext(os.path.basename(default_gb_rel))[0],
            os.path.basename(default_gb_rel),
        )
        self.assertEqual(inferred_default, "pure_format_delta")
        self.assertEqual(GEARBOX_PRESET_TO_OBJECTIVE["0p_format"], "pure_format_delta")

        # Unknown objective MUST be rejected
        with self.assertRaises(ValueError):
            _make_synthetic_gearbox(clutch_objective="unsupported_stacked_objective")

    def test_clutch_objective_round_trip_and_single_clutch_non_stacking(self) -> None:
        objectives = (
            "pure_format_delta",
            "pure_embodied_delta",
            "pure_3p_narrator_delta",
            "pure_2p_direct_delta",
            "content_anchored_kl",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            for obj in objectives:
                gb = _make_synthetic_gearbox(
                    clutch_objective=obj,
                    gearbox_id=f"toy_gb_{obj}",
                )
                st_path, cfg_path = save_gearbox_v2_safetensors(
                    os.path.join(tmpdir, f"toy_gb_{obj}.safetensors"),
                    gb,
                )
                self.assertTrue(os.path.isfile(st_path))
                self.assertTrue(os.path.isfile(cfg_path))
                reloaded = load_gearbox_v2_safetensors(st_path)
                self.assertEqual(reloaded.clutch_objective, obj)
                self.assertEqual(reloaded.available_gears(), [CANONICAL_GEARBOX_CLUTCH_NAME])

                # Also verify embedded metadata fallback when _config.json is deleted
                os.remove(cfg_path)
                reloaded_embed = load_gearbox_v2_safetensors(st_path)
                self.assertEqual(reloaded_embed.clutch_objective, obj)

        # Single-clutch non-stacking preserved: non-P_prose gear rejected
        with self.assertRaises(ValueError):
            GearboxGearEntry(
                gear_name="P_stacked_second",
                lang="zh",
                p_soft=np.ones((4, 16), dtype=np.float32),
            )

        # Track rejecting >1 stacked gears
        base_gb = _make_synthetic_gearbox()
        tr_zh = base_gb.tracks["zh"]
        with self.assertRaises(ValueError):
            GearboxTrackConfig(
                lang="zh",
                dial_layer=tr_zh.dial_layer,
                slice_prose_intent=tr_zh.slice_prose_intent,
                slice_tech_intent=tr_zh.slice_tech_intent,
                w_prose=tr_zh.w_prose,
                w_tech=tr_zh.w_tech,
                gears={
                    CANONICAL_GEARBOX_CLUTCH_NAME: tr_zh.gears[CANONICAL_GEARBOX_CLUTCH_NAME],
                    "P_extra": tr_zh.gears[CANONICAL_GEARBOX_CLUTCH_NAME],
                },
            )

        # CLI mutual exclusivity: --gearbox and --gearbox_preset cannot be stacked
        with self.assertRaises(SystemExit):
            with redirect_stdout(io.StringIO()), patch("sys.stderr", new=io.StringIO()):
                play_cli.main(
                    [
                        "--gearbox",
                        "dummy_gb.safetensors",
                        "--gearbox_preset",
                        "0p_format",
                    ]
                )


# ---------------------------------------------------------------------------
# 2. Manifest v2.6 Serialization, Loading, Composition & Redlines (`bundle_io.py`)
# ---------------------------------------------------------------------------


class TestManifestV26BundleIOCompositionAndRedlines(unittest.TestCase):
    def _build_full_4slot_mode_a_cfg(self) -> CartridgeRuntimeConfig:
        s_l18 = _make_synthetic_style_slice(18, d_model=16, enc_dim=6, role="thought")
        s_l24 = _make_synthetic_style_slice(24, d_model=16, enc_dim=6, role="style")
        s2_raw = _make_synthetic_slot2_bank(d_model=16, layers=(15, 20, 22), persona_id="v26_full_s2")
        s3_raw = _make_synthetic_slot3_bank(
            d_model=16,
            probe_layers=(20,),
            steer_layers=(20, 22, 24),
            persona_id="v26_full_s3",
            with_lead_anti=True,
        )
        s2_cohab, s3_cohab, cohab_contract = apply_cohab_mode_to_banks(
            s2_raw,
            s3_raw,
            cohab_mode="mode_a",
            slot3_res_scale=0.75,
            joint_max_delta_ratio=0.18,
            early_joint_max_delta_ratio=0.28,
        )
        cap_pack = _make_synthetic_capsule_pack("v26_full_caps")
        return CartridgeRuntimeConfig(
            name="Full4SlotV26",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            style_type="sae_soft_clamp",
            style_layers=[18, 24],
            style_coeff=1.0,
            clamp_mode="group_b_threshold_band",
            layer_slices={18: [s_l18], 24: [s_l24]},
            slot2_cognition_bank=s2_cohab,
            slot3_attitude_bank=s3_cohab,
            slot3_lead_anti_spec=s3_cohab.lead_anti_spec,
            cohab_contract=cohab_contract,
            capsule_pack=cap_pack,
            forbid_pre_user_soft_tokens=True,
        )

    def test_full_4slot_v26_bundle_round_trip_and_contract_fields(self) -> None:
        cfg = self._build_full_4slot_mode_a_cfg()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = os.path.join(tmpdir, "v26_full_bundle")
            manifest, summary = write_cartridge_bundle_files(out_dir, cfg, verify_reload=True)

            # Verify Manifest v2.6 top-level & Slot 2/3 contract fields
            self.assertEqual(manifest["version"], "2.6")
            self.assertTrue(manifest["forbid_pre_user_soft_tokens"])

            att = manifest["attitude"]
            self.assertEqual(att["cartridge_schema_version"], "2.6")
            self.assertEqual(att["slot"], 3)
            self.assertEqual(att["carrier_mode"], "residual_low_rank")
            self.assertEqual(att["preferred_layer_hook_order"], "style_before_attitude")
            self.assertTrue(att["compiled"])
            coex = att["coexistence_contract"]
            self.assertIs(coex["forbid_pre_user_soft_tokens"], True)
            self.assertEqual(coex["steer_prefill_mask_mode"], "exclude_spliced")
            self.assertIs(coex["apply_b_dec_to_input"], False)
            self.assertEqual(float(coex.get("softplus_floor", 0.0)), 0.0)

            cog = manifest["cognition"]
            self.assertEqual(cog["type"], "slot2_multitopic_cognition")
            self.assertIs(cog["forbid_pre_user_soft_tokens"], True)
            self.assertIs(cog["apply_b_dec_to_input"], False)
            self.assertEqual(float(cog["softplus_floor"]), 0.0)
            self.assertIn("concepts", manifest)
            self.assertEqual(manifest["concepts"]["type"], "concept_capsule_pack")
            self.assertIn("cohab_contract", manifest)
            self.assertEqual(manifest["cohab_contract"]["cohab_mode"], "mode_a")
            self.assertIn("cognition", summary)
            self.assertIn("attitude", summary)

            # Reload and verify lossless round-trip across all 4 slots
            reloaded = load_cartridge_bundle(out_dir)
            self.assertEqual(reloaded.version, "2.6")
            self.assertTrue(reloaded.forbid_pre_user_soft_tokens)
            self.assertEqual(sorted(reloaded.layer_slices.keys()), [18, 24])
            self.assertIsNotNone(reloaded.slot2_cognition_bank)
            self.assertIsNotNone(reloaded.slot3_attitude_bank)
            self.assertIsNotNone(reloaded.slot3_lead_anti_spec)
            self.assertIsNotNone(reloaded.cohab_contract)
            self.assertIsNotNone(reloaded.capsule_pack)
            assert reloaded.slot2_cognition_bank is not None
            assert reloaded.slot3_attitude_bank is not None
            assert reloaded.slot3_lead_anti_spec is not None
            assert reloaded.capsule_pack is not None
            assert cfg.slot2_cognition_bank is not None
            assert cfg.slot3_attitude_bank is not None
            assert cfg.slot3_lead_anti_spec is not None

            self.assertEqual(reloaded.slot2_cognition_bank.layers, cfg.slot2_cognition_bank.layers)
            for l_int in cfg.slot2_cognition_bank.layers:
                for c_orig, c_new in zip(
                    cfg.slot2_cognition_bank.layer_banks[l_int].clusters,
                    reloaded.slot2_cognition_bank.layer_banks[l_int].clusters,
                ):
                    np.testing.assert_allclose(c_new.u_stance, c_orig.u_stance, atol=1e-6)
                    np.testing.assert_allclose(c_new.P_T, c_orig.P_T, atol=1e-6)

            self.assertEqual(reloaded.slot3_attitude_bank.steer_layers, cfg.slot3_attitude_bank.steer_layers)
            self.assertEqual(reloaded.slot3_lead_anti_spec.layers, cfg.slot3_lead_anti_spec.layers)
            for l_int in cfg.slot3_lead_anti_spec.layers:
                np.testing.assert_allclose(
                    reloaded.slot3_lead_anti_spec.V_anti_by_layer[l_int],
                    cfg.slot3_lead_anti_spec.V_anti_by_layer[l_int],
                    atol=1e-6,
                )
            self.assertEqual(len(reloaded.capsule_pack.capsules), 2)

    def test_v26_redline_rejections_on_load(self) -> None:
        cfg = self._build_full_4slot_mode_a_cfg()
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = os.path.join(tmpdir, "v26_redline_base")
            manifest, _ = write_cartridge_bundle_files(base_dir, cfg, verify_reload=True)
            manifest_path = os.path.join(base_dir, "manifest.json")

            def _assert_rejected(label: str, mutator: Any) -> None:
                bad_manifest = copy.deepcopy(manifest)
                mutator(bad_manifest)
                with open(manifest_path, "w", encoding="utf-8") as f:
                    json.dump(bad_manifest, f, ensure_ascii=False, indent=2)
                with self.assertRaises(ValueError, msg=f"Expected ValueError for redline: {label}"):
                    load_cartridge_bundle(base_dir)

            # 1. forbid_pre_user_soft_tokens = False (coexistence_contract, top-level, cognition)
            _assert_rejected(
                "attitude.coexistence_contract.forbid_pre_user_soft_tokens=False",
                lambda m: m["attitude"]["coexistence_contract"].__setitem__("forbid_pre_user_soft_tokens", False),
            )
            _assert_rejected(
                "manifest.forbid_pre_user_soft_tokens=False",
                lambda m: m.__setitem__("forbid_pre_user_soft_tokens", False),
            )
            _assert_rejected(
                "cognition.forbid_pre_user_soft_tokens=False",
                lambda m: m["cognition"].__setitem__("forbid_pre_user_soft_tokens", False),
            )

            # 2. steer_prefill_mask_mode = "assistant_only"
            _assert_rejected(
                "steer_prefill_mask_mode=assistant_only",
                lambda m: m["attitude"]["coexistence_contract"].__setitem__(
                    "steer_prefill_mask_mode", "assistant_only"
                ),
            )

            # 3. softplus_floor = 0.1
            _assert_rejected(
                "attitude.softplus_floor=0.1",
                lambda m: m["attitude"].__setitem__("softplus_floor", 0.1),
            )
            _assert_rejected(
                "attitude.coexistence_contract.softplus_floor=0.1",
                lambda m: m["attitude"]["coexistence_contract"].__setitem__("softplus_floor", 0.1),
            )
            _assert_rejected(
                "cognition.softplus_floor=0.1",
                lambda m: m["cognition"].__setitem__("softplus_floor", 0.1),
            )

            # 4. apply_b_dec_to_input = True
            _assert_rejected(
                "attitude.coexistence_contract.apply_b_dec_to_input=True",
                lambda m: m["attitude"]["coexistence_contract"].__setitem__("apply_b_dec_to_input", True),
            )
            _assert_rejected(
                "cognition.apply_b_dec_to_input=True",
                lambda m: m["cognition"].__setitem__("apply_b_dec_to_input", True),
            )

            # 5. carrier_mode = "sae_sparse"
            _assert_rejected(
                "attitude.carrier_mode=sae_sparse",
                lambda m: m["attitude"].__setitem__("carrier_mode", "sae_sparse"),
            )

            # 6. 4-bit precision in manifest
            _assert_rejected(
                "manifest.precision=4bit",
                lambda m: m.__setitem__("precision", "4bit"),
            )

    def test_compose_and_export_mode_a_auto_ortho_and_mode_b_hotplug(self) -> None:
        # Build intentionally non-orthogonal Slot 2 (overlapping Slot 3 steer vector on dim 11)
        s3_vec = np.zeros((16,), dtype=np.float32)
        s3_vec[11] = 1.0
        overlapping_u0 = np.zeros((16,), dtype=np.float32)
        overlapping_u0[11] = 0.8  # Deliberate strong overlap with Slot 3!
        overlapping_u0[13] = 0.6
        overlapping_u1 = np.zeros((16,), dtype=np.float32)
        overlapping_u1[12] = 0.7  # Deliberate strong overlap with Slot 3 cluster 1!
        overlapping_u1[14] = 0.7141428

        s2_mode_a = _make_synthetic_slot2_bank(
            d_model=16,
            layers=(15, 20, 22),
            persona_id="donor_s2_a",
            u_stance_by_cluster=(overlapping_u0, overlapping_u1),
        )
        s2_mode_b = _make_synthetic_slot2_bank(
            d_model=16,
            layers=(15, 18),
            persona_id="donor_s2_b",
            u_stance_by_cluster=(overlapping_u0, overlapping_u1),
        )
        s3_donor = _make_synthetic_slot3_bank(
            d_model=16,
            probe_layers=(20,),
            steer_layers=(20, 22, 24),
            persona_id="donor_s3",
            steer_vec_c0=s3_vec,
            alpha_res=1.2,
        )

        # Confirm overlap before composition is large
        B3_L20 = extract_slot3_layer_basis(s3_donor, 20)
        cos_before = float(np.max(np.abs(s2_mode_a.layer_banks[20].clusters[0].u_stance.astype(np.float64) @ B3_L20)))
        self.assertGreater(cos_before, 0.5)

        cfg_base_a = CartridgeRuntimeConfig(
            name="BaseModeA",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            slot2_cognition_bank=s2_mode_a,
        )
        cfg_base_b = CartridgeRuntimeConfig(
            name="BaseModeB",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            slot2_cognition_bank=s2_mode_b,
        )
        cfg_donor_s3 = CartridgeRuntimeConfig(
            name="DonorSlot3",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            slot3_attitude_bank=s3_donor,
            slot3_lead_anti_spec=s3_donor.lead_anti_spec,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            # --- Mode A cross-cartridge mix (#048 dynamic_active_delta): zero static amputation + runtime 1D ortho ---
            out_a = os.path.join(tmpdir, "composed_mode_a")
            export_composed_cartridge(
                out_a,
                cfg_base_a,
                attitude_from=cfg_donor_s3,
                name="MixedModeA",
            )
            reloaded_a = load_cartridge_bundle(out_a)
            assert reloaded_a.cohab_contract is not None
            assert reloaded_a.slot2_cognition_bank is not None
            assert reloaded_a.slot3_attitude_bank is not None
            self.assertEqual(reloaded_a.cohab_contract["cohab_mode"], "mode_a")
            self.assertEqual(reloaded_a.cohab_contract["ortho_strategy"], "dynamic_active_delta")
            self.assertEqual(reloaded_a.cohab_contract["dynamic_ortho_mode"], "active_delta")
            self.assertIs(reloaded_a.cohab_contract["parallel_clean_readout"], True)
            self.assertEqual(reloaded_a.cohab_contract["shared_layers"], [20, 22])
            self.assertIs(reloaded_a.cohab_contract["ortho_diag"]["static_amputation"], False)
            self.assertAlmostEqual(reloaded_a.cohab_contract["slot3_res_scale"], 0.75, places=6)
            self.assertAlmostEqual(reloaded_a.slot3_attitude_bank.alpha_res_by_layer[20], 1.2 * 0.75, places=5)

            # Verify ZERO compile-time amputation on disk: 100% of Slot 2 u_stance preserved for arbitrary cross-card mixing!
            for l_shared in (20, 22):
                for cl_orig, cl_disk in zip(
                    s2_mode_a.layer_banks[l_shared].clusters,
                    reloaded_a.slot2_cognition_bank.layer_banks[l_shared].clusters,
                ):
                    np.testing.assert_allclose(cl_disk.u_stance, cl_orig.u_stance, atol=0.0)

            # Empirical runtime dynamic_ortho telemetry check on active shared L20/L22 (< 1e-6)
            tok_rt = ToyChatMLTokenizer()
            emb_rt, lw_rt = _build_matched_attn_weights(d_model=16, num_layers=26, vocab_size=512, seed=2045)
            model_rt = _make_torch_attn_toy(emb_rt, lw_rt)
            backend_rt = TorchBackend(precision="bf16")
            prompt_coact = tok_rt.apply_chat_template(
                [{"role": "user", "content": "PPPPAAAA"}], tokenize=False, add_generation_prompt=True
            )
            ids_coact = tok_rt.encode(prompt_coact, add_special_tokens=False)
            iso_coact = backend_rt.resolve_turn_probe_isolation_for_prompt(ids_coact, reloaded_a, tok_rt)
            backend_rt.attach_cartridge(
                model_rt, reloaded_a, tokenizer=tok_rt, prompt_text=prompt_coact, turn_probe_isolation=iso_coact
            )
            try:
                backend_rt.reset_turn(isolation=iso_coact, token_ids=ids_coact)
                with torch.no_grad():
                    _ = model_rt(torch.tensor([ids_coact], dtype=torch.long))
                cohab_rt = backend_rt.get_last_cohab_telemetry()
                self.assertGreater(cohab_rt["dynamic_ortho"]["coactive_tokens"], 0)
                self.assertLess(cohab_rt["dynamic_ortho"]["max_abs_cos_after"], 1e-6)
            finally:
                backend_rt.remove_hooks(model_rt)

            # Re-composing an already Mode-A scaled bundle MUST NOT double-scale Slot 3
            recomposed_a = compose_cartridges(reloaded_a, cohab_mode="mode_a")
            assert recomposed_a.slot3_attitude_bank is not None
            assert recomposed_a.cohab_contract is not None
            self.assertAlmostEqual(recomposed_a.slot3_attitude_bank.alpha_res_by_layer[20], 1.2 * 0.75, places=5)
            self.assertAlmostEqual(recomposed_a.cohab_contract["slot3_res_scale"], 0.75, places=5)

            # --- Mode B hot-plug: L15/L18 Slot 2 + L20/L22/L24 Slot 3 untouched ---
            out_b = os.path.join(tmpdir, "composed_mode_b")
            export_composed_cartridge(
                out_b,
                cfg_base_b,
                attitude_from=cfg_donor_s3,
                name="MixedModeB",
            )
            reloaded_b = load_cartridge_bundle(out_b)
            assert reloaded_b.cohab_contract is not None
            assert reloaded_b.slot2_cognition_bank is not None
            assert reloaded_b.slot3_attitude_bank is not None
            self.assertEqual(reloaded_b.cohab_contract["cohab_mode"], "mode_b")
            self.assertEqual(reloaded_b.cohab_contract["shared_layers"], [])
            self.assertAlmostEqual(reloaded_b.cohab_contract["slot3_res_scale"], 1.0, places=6)
            # Slot 2 u_stance and Slot 3 alpha_res_by_layer strictly untouched!
            for l_int in (15, 18):
                np.testing.assert_allclose(
                    reloaded_b.slot2_cognition_bank.layer_banks[l_int].clusters[0].u_stance,
                    s2_mode_b.layer_banks[l_int].clusters[0].u_stance,
                    atol=0.0,
                )
            for l_int in (20, 22, 24):
                self.assertAlmostEqual(
                    reloaded_b.slot3_attitude_bank.alpha_res_by_layer[l_int],
                    1.2,
                    places=6,
                )


# ---------------------------------------------------------------------------
# 3. Full-Stack TorchBackend (& Real MLXBackend when Metal GPU available)
# ---------------------------------------------------------------------------


class TestFullStackBackendWhiteBoxInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = ToyChatMLTokenizer()
        self.emb_np, self.layers_w = _build_matched_attn_weights(
            d_model=16, num_layers=26, vocab_size=512, seed=2033
        )

    def _build_chat_prompt(self, user_text: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def test_empirical_hook_order_style_before_attitude_on_shared_L24(self) -> None:
        """
        Verify fixed per-layer hook order `("slot2", "style", "slot3")`:
        On shared L24, Style pushes h along dim 7 (which is also Slot 3 LeadAnti's V_anti
        direction with margin 0.1). Because Style runs STRICTLY BEFORE Slot 3:
          - Style activates on dim 6 and adds a large positive push along dim 7.
          - Slot 3 LeadAnti then sees the Style-boosted dim 7 and clamps/suppresses it!
          - If order were reversed (Slot 3 before Style), Style's push on dim 7 would NOT
            be seen by Slot 3, yielding a strictly different residual vector!
        """
        model = _make_torch_attn_toy(self.emb_np, self.layers_w)
        backend = TorchBackend(precision="bf16")

        # Style on L24 pushes along dim 7 (the exact axis Slot 3 LeadAnti monitors)
        v_dim7 = np.zeros((16,), dtype=np.float32)
        v_dim7[7] = 1.0
        style_l24 = _make_synthetic_style_slice(
            24,
            d_model=16,
            enc_dim=6,
            dec_vec=v_dim7,
            alpha_pos=2.0,
            max_delta_ratio=0.40,
            role="style",
        )
        # Slot 3 on probe=L20, steer=L24 with zero residual push and strong LeadAnti on dim 7
        s3_bank = _make_synthetic_slot3_bank(
            d_model=16,
            probe_layers=(20,),
            steer_layers=(24,),
            alpha_res=0.0,
            max_delta_ratio=0.50,
            lead_anti_vec=v_dim7,
            gamma_lead=1.5,
        )
        # Raise LeadAnti margin so raw h_in[dim 7] is BELOW margin, while Style-pushed h_style[dim 7] is ABOVE margin!
        assert s3_bank.lead_anti_spec is not None
        # Compute raw h_in at L24 first on our chat prompt
        prompt = self._build_chat_prompt("PPPPAAAA")
        ids = self.tok.encode(prompt, add_special_tokens=False)
        x_t = torch.tensor([ids], dtype=torch.long)

        raw_l24: Dict[str, torch.Tensor] = {}

        def _cap_raw(mod: Any, args: Any, out: Any) -> Any:
            raw_l24["h"] = out.detach().clone()
            return out

        h_cap = model.model.layers[24].register_forward_hook(_cap_raw)
        with torch.no_grad():
            _ = model(x_t)
        h_cap.remove()

        raw_dim7_last = float(raw_l24["h"][0, -1, 7].item())
        # Set LeadAnti margin strictly above raw_dim7_last so Slot 3 ALONE would fire 0.0 on dim 7,
        # while Style-first adds > +0.5 on dim 7 pushing it strictly above margin!
        s3_bank.lead_anti_spec.margin_by_layer[24] = np.array([raw_dim7_last + 0.15], dtype=np.float32)
        s3_bank.lead_anti_spec.max_delta_ratio_by_layer[24] = 0.50

        s2_bank = _make_synthetic_slot2_bank(d_model=16, layers=(20, 22), persona_id="order_s2")
        cfg = CartridgeRuntimeConfig(
            name="OrderCheck",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            style_type="sae_soft_clamp",
            style_layers=[24],
            style_coeff=1.0,
            clamp_mode="group_b_threshold_band",
            layer_slices={24: [style_l24]},
            slot2_cognition_bank=s2_bank,
            slot3_attitude_bank=s3_bank,
            slot3_lead_anti_spec=s3_bank.lead_anti_spec,
            cohab_contract={
                "cohab_mode": "mode_a",
                "shared_layers": [20, 22, 24],
                "joint_max_delta_ratio": 0.90,
                "early_joint_max_delta_ratio": 0.90,
            },
            forbid_pre_user_soft_tokens=True,
        )

        iso = backend.resolve_turn_probe_isolation_for_prompt(ids, cfg, self.tok)
        self.assertIsNotNone(iso)

        # Track actual call order on a shared layer (Slot 2 on L20, Style & Slot 3 on L24)
        backend.attach_cartridge(model, cfg, tokenizer=self.tok, prompt_text=prompt, turn_probe_isolation=iso)
        try:
            backend.reset_turn(isolation=iso, token_ids=ids)
            with torch.no_grad():
                _ = model(x_t)

            # 1. Because Style ran BEFORE Slot 3 on L24, Slot 3 LeadAnti saw Style's dim-7 push
            #    above raw_dim7_last + 0.15 and fired on Token-0!
            t3 = backend.get_last_slot3_telemetry()
            self.assertTrue(t3["enabled"])
            self.assertGreater(t3["max_eff_gate"], 0.0)
            self.assertGreater(t3["lead_anti"]["prefill_token0_fires"], 0)
            self.assertGreater(t3["lead_anti"]["max_lead_delta_norm"], 1e-4)

            # 2. Verify audit log records strict slot execution order ["style", "slot3"] on L24
            cohab_tel = backend.get_last_cohab_telemetry()
            l24_audit = cohab_tel["joint_delta"]["per_layer"].get("24")
            self.assertIsNotNone(l24_audit)
            self.assertEqual(l24_audit["slots"], ["style", "slot3"])

            # 3. Verify that WITH style_coeff=0.0 (no Style push), LeadAnti does NOT fire on Token-0
            backend.remove_hooks(model)
            backend.attach_cartridge(
                model, cfg, tokenizer=self.tok, prompt_text=prompt, style_coeff=0.0, turn_probe_isolation=iso
            )
            backend.reset_turn(isolation=iso, token_ids=ids)
            with torch.no_grad():
                _ = model(x_t)
            t3_no_style = backend.get_last_slot3_telemetry()
            self.assertEqual(t3_no_style["lead_anti"]["prefill_token0_fires"], 0)
        finally:
            backend.remove_hooks(model)

    def test_independent_turn_probe_isolation_with_gearbox_no_gearbox_and_raw_wmt21(self) -> None:
        model = _make_torch_attn_toy(self.emb_np, self.layers_w)
        backend = TorchBackend(precision="bf16")

        gb = _make_synthetic_gearbox(d_model=16, dial_layer=12, clutch_objective=DELTA_CLUTCH_OBJECTIVE, k_soft=4)
        s2_bank = _make_synthetic_slot2_bank(d_model=16, layers=(15, 20, 22))
        s3_bank = _make_synthetic_slot3_bank(d_model=16, probe_layers=(20,), steer_layers=(20, 22, 24))

        cfg_with_gb = CartridgeRuntimeConfig(
            name="IsoWithGB",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            gearbox=gb,
            slot2_cognition_bank=s2_bank,
            slot3_attitude_bank=s3_bank,
            slot3_lead_anti_spec=s3_bank.lead_anti_spec,
        )
        cfg_no_gb = CartridgeRuntimeConfig(
            name="IsoNoGB",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            gearbox=None,
            gearbox_enabled=False,
            slot2_cognition_bank=s2_bank,
            slot3_attitude_bank=s3_bank,
            slot3_lead_anti_spec=s3_bank.lead_anti_spec,
        )

        chat_prompt = self._build_chat_prompt("PPPPAAAA")
        chat_ids = self.tok.encode(chat_prompt, add_special_tokens=False)

        # 1. With Gearbox P_prose_delta active
        gb_route = backend.probe_gearbox_gate(model, self.tok, chat_ids, cfg_with_gb, prompt_text=chat_prompt)
        self.assertTrue(gb_route["clutch_active"])
        self.assertEqual(gb_route["clutch_objective"], "pure_format_delta")
        iso_gb = backend.resolve_turn_probe_isolation_for_prompt(
            chat_ids, cfg_with_gb, self.tok, gearbox_route=gb_route
        )
        self.assertIsNotNone(iso_gb)
        assert iso_gb is not None
        self.assertEqual(iso_gb.gearbox_tokens, 4)
        self.assertEqual(iso_gb.splice_span[1] - iso_gb.splice_span[0], 4)
        self.assertEqual(iso_gb.expected_prefill_tokens, len(chat_ids) + 4)
        self.assertLess(iso_gb.user_probe_span[0], iso_gb.user_probe_span[1])
        self.assertLessEqual(iso_gb.user_probe_span[1], iso_gb.splice_span[0])

        # 2. With --no_gearbox (gearbox_route=None): isolation STILL computed independently & Token-0 fires!
        iso_no_gb = backend.resolve_turn_probe_isolation_for_prompt(
            chat_ids, cfg_no_gb, self.tok, gearbox_route=None
        )
        self.assertIsNotNone(iso_no_gb)
        assert iso_no_gb is not None
        self.assertEqual(iso_no_gb.gearbox_tokens, 0)
        self.assertEqual(iso_no_gb.splice_span[0], iso_no_gb.splice_span[1])
        self.assertEqual(iso_no_gb.expected_prefill_tokens, len(chat_ids))
        self.assertEqual(iso_no_gb.user_probe_span, iso_gb.user_probe_span)

        backend.attach_cartridge(
            model, cfg_no_gb, tokenizer=self.tok, prompt_text=chat_prompt, turn_probe_isolation=iso_no_gb
        )
        try:
            backend.reset_turn(isolation=iso_no_gb, token_ids=chat_ids)
            with torch.no_grad():
                _ = model(torch.tensor([chat_ids], dtype=torch.long))
            t3_no_gb = backend.get_last_slot3_telemetry()
            self.assertGreater(t3_no_gb["max_eff_gate"], 0.0)
            self.assertGreater(t3_no_gb["lead_anti"]["prefill_token0_fires"], 0)
        finally:
            backend.remove_hooks(model)

        # 3. Raw non-chat WMT21 passage -> isolation=None -> Token-0 strictly OFF!
        raw_wmt_text = "PPPTTTNNN plain news translation passage without any chat markers."
        raw_ids = self.tok.encode(raw_wmt_text, add_special_tokens=True)
        iso_raw = backend.resolve_turn_probe_isolation_for_prompt(
            raw_ids, cfg_no_gb, self.tok, gearbox_route=None
        )
        self.assertIsNone(iso_raw)

        backend.attach_cartridge(
            model, cfg_no_gb, tokenizer=self.tok, prompt_text=raw_wmt_text, turn_probe_isolation=None
        )
        try:
            backend.reset_turn(isolation=None, token_ids=raw_ids)
            with torch.no_grad():
                _ = model(torch.tensor([raw_ids], dtype=torch.long))
            t3_raw = backend.get_last_slot3_telemetry()
            self.assertEqual(t3_raw["lead_anti"]["prefill_token0_fires"], 0)
        finally:
            backend.remove_hooks(model)

    def test_chunked_prefill_invariance_including_1token_final_chunk(self) -> None:
        model = _make_torch_attn_toy(self.emb_np, self.layers_w)
        backend = TorchBackend(precision="bf16")

        # Canonical #037/#040 P_prose_delta clutch uses fade_start_step=None (zero self_attn fade hooks)
        gb = _make_synthetic_gearbox(
            d_model=16,
            dial_layer=12,
            clutch_objective=DELTA_CLUTCH_OBJECTIVE,
            k_soft=4,
            fade_start_step=None,
        )
        s_l18 = _make_synthetic_style_slice(18, d_model=16, role="thought")
        s_l24 = _make_synthetic_style_slice(24, d_model=16, role="style")
        s2_raw = _make_synthetic_slot2_bank(d_model=16, layers=(15, 20, 22))
        s3_raw = _make_synthetic_slot3_bank(d_model=16, probe_layers=(20,), steer_layers=(20, 22, 24))
        s2_b, s3_b, contract = apply_cohab_mode_to_banks(s2_raw, s3_raw, cohab_mode="mode_a")

        cfg = CartridgeRuntimeConfig(
            name="ChunkedInvariance",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            style_type="sae_soft_clamp",
            style_layers=[18, 24],
            clamp_mode="group_b_threshold_band",
            layer_slices={18: [s_l18], 24: [s_l24]},
            gearbox=gb,
            slot2_cognition_bank=s2_b,
            slot3_attitude_bank=s3_b,
            slot3_lead_anti_spec=s3_b.lead_anti_spec,
            cohab_contract=contract,
        )

        chat_prompt = self._build_chat_prompt("PPPPAAAA")
        raw_ids = self.tok.encode(chat_prompt, add_special_tokens=False)
        gb_route = backend.probe_gearbox_gate(model, self.tok, raw_ids, cfg, prompt_text=chat_prompt)
        self.assertTrue(gb_route["clutch_active"])
        full_ids = backend.prepare_token_ids_with_prefixes(raw_ids, cfg, self.tok, gearbox_route=gb_route)
        iso = backend.resolve_turn_probe_isolation_for_prompt(raw_ids, cfg, self.tok, gearbox_route=gb_route)
        self.assertIsNotNone(iso)
        assert iso is not None
        N = len(full_ids)
        self.assertEqual(N, iso.expected_prefill_tokens)
        decode_toks = [20, 23, 24]

        def _run_prefill_and_decode(chunk_bounds: Sequence[Tuple[int, int]]) -> Tuple[np.ndarray, List[np.ndarray], Dict[str, Any]]:
            backend.attach_cartridge(
                model,
                cfg,
                tokenizer=self.tok,
                prompt_text=chat_prompt,
                preprobed_gearbox=gb_route,
                turn_probe_isolation=iso,
            )
            try:
                backend.reset_turn(isolation=iso, token_ids=full_ids)
                cache = model.new_cache()
                prefill_parts: List[torch.Tensor] = []
                with torch.no_grad():
                    for a, b in chunk_bounds:
                        inp = torch.tensor([full_ids[a:b]], dtype=torch.long)
                        out = model(inp, past_key_value=cache).logits
                        prefill_parts.append(out)
                    prefill_logits = torch.cat(prefill_parts, dim=1).detach().cpu().numpy()

                    dec_logits: List[np.ndarray] = []
                    for dt in decode_toks:
                        out_d = model(torch.tensor([[dt]], dtype=torch.long), past_key_value=cache).logits
                        dec_logits.append(out_d.detach().cpu().numpy())
                t3 = backend.get_last_slot3_telemetry()
                return prefill_logits, dec_logits, t3
            finally:
                backend.remove_hooks(model)

        # Reference: single-shot full prefill
        ref_pre, ref_dec, ref_t3 = _run_prefill_and_decode([(0, N)])
        self.assertGreater(ref_t3["lead_anti"]["prefill_token0_fires"], 0)

        # Split 1: crosses Gearbox splice_span AND ends with a 1-token final prefill chunk `[N-1 : N]`!
        s0, s1 = iso.splice_span
        mid_splice = s0 + (s1 - s0) // 2
        split_1_token_tail = [(0, mid_splice), (mid_splice, N - 1), (N - 1, N)]
        # Split 2: small uneven chunks + 1-token final prefill chunk
        split_fine = [(0, 4), (4, 9), (9, s0 + 1), (s0 + 1, N - 1), (N - 1, N)]

        for label, chunks in (("splice_plus_1tok_tail", split_1_token_tail), ("multi_chunk_plus_1tok_tail", split_fine)):
            ch_pre, ch_dec, ch_t3 = _run_prefill_and_decode(chunks)
            pre_diff = float(np.max(np.abs(ch_pre - ref_pre)))
            self.assertLessEqual(pre_diff, 1e-5, msg=f"{label} prefill max diff={pre_diff}")
            for step_i, (d_ch, d_ref) in enumerate(zip(ch_dec, ref_dec)):
                d_diff = float(np.max(np.abs(d_ch - d_ref)))
                self.assertLessEqual(d_diff, 1e-5, msg=f"{label} decode step {step_i} diff={d_diff}")
            self.assertEqual(
                ch_t3["lead_anti"]["prefill_token0_fires"],
                ref_t3["lead_anti"]["prefill_token0_fires"],
                msg=f"{label} Token-0 fire count mismatch",
            )

    def test_spliced_delta_exact_zero_on_gearbox_plus_capsule_span(self) -> None:
        model = _make_torch_attn_toy(self.emb_np, self.layers_w)
        backend = TorchBackend(precision="bf16")

        # Canonical #037/#040 P_prose_delta clutch uses fade_start_step=None (zero self_attn fade hooks)
        gb = _make_synthetic_gearbox(
            d_model=16,
            dial_layer=12,
            clutch_objective=DELTA_CLUTCH_OBJECTIVE,
            k_soft=4,
            fade_start_step=None,
        )
        fc = _make_synthetic_faceted_concepts(d_model=16, probe_layer=12)
        s_l18 = _make_synthetic_style_slice(18, d_model=16, role="thought")
        s_l24 = _make_synthetic_style_slice(24, d_model=16, role="style")
        s2_raw = _make_synthetic_slot2_bank(d_model=16, layers=(15, 20, 22))
        s3_raw = _make_synthetic_slot3_bank(d_model=16, probe_layers=(20,), steer_layers=(20, 22, 24))
        s2_b, s3_b, contract = apply_cohab_mode_to_banks(s2_raw, s3_raw, cohab_mode="mode_a")

        cfg = CartridgeRuntimeConfig(
            name="SplicedZeroCheck",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            style_type="sae_soft_clamp",
            style_layers=[18, 24],
            clamp_mode="group_b_threshold_band",
            layer_slices={18: [s_l18], 24: [s_l24]},
            gearbox=gb,
            faceted_concepts=fc,
            slot2_cognition_bank=s2_b,
            slot3_attitude_bank=s3_b,
            slot3_lead_anti_spec=s3_b.lead_anti_spec,
            cohab_contract=contract,
        )

        chat_prompt = self._build_chat_prompt("PPPPAAAA K 玫瑰")
        raw_ids = self.tok.encode(chat_prompt, add_special_tokens=False)
        gb_route = backend.probe_gearbox_gate(model, self.tok, raw_ids, cfg, prompt_text=chat_prompt)
        fc_route = backend.probe_faceted_concepts(model, self.tok, raw_ids, cfg, prompt_text=chat_prompt)
        self.assertTrue(gb_route["clutch_active"])
        self.assertTrue(fc_route["capsule_active"])

        full_ids = backend.prepare_token_ids_with_prefixes(
            raw_ids, cfg, self.tok, gearbox_route=gb_route, concept_route=fc_route
        )
        iso = backend.resolve_turn_probe_isolation_for_prompt(
            raw_ids, cfg, self.tok, gearbox_route=gb_route, concept_route=fc_route
        )
        self.assertIsNotNone(iso)
        assert iso is not None
        s0, s1 = iso.splice_span
        self.assertEqual(s1 - s0, iso.gearbox_tokens + iso.capsule_tokens)
        self.assertGreater(iso.gearbox_tokens, 0)
        self.assertGreater(iso.capsule_tokens, 0)

        monitored_layers = (15, 18, 20, 22, 24)
        pre_hook_h: Dict[int, torch.Tensor] = {}
        post_hook_h: Dict[int, torch.Tensor] = {}
        extra_handles: List[Any] = []

        # Register PRE-steering observer hooks BEFORE attach_cartridge
        for l_int in monitored_layers:
            def _mk_pre(li: int) -> Any:
                def _fn(mod: Any, args: Any, out: Any) -> Any:
                    pre_hook_h[li] = out.detach().clone()
                    return out
                return _fn
            extra_handles.append(model.model.layers[l_int].register_forward_hook(_mk_pre(l_int)))

        backend.attach_cartridge(
            model,
            cfg,
            tokenizer=self.tok,
            prompt_text=chat_prompt,
            preprobed_gearbox=gb_route,
            preprobed_concepts=fc_route,
            turn_probe_isolation=iso,
        )

        # Register POST-steering observer hooks AFTER attach_cartridge
        for l_int in monitored_layers:
            def _mk_post(li: int) -> Any:
                def _fn(mod: Any, args: Any, out: Any) -> Any:
                    post_hook_h[li] = out.detach().clone()
                    return out
                return _fn
            extra_handles.append(model.model.layers[l_int].register_forward_hook(_mk_post(l_int)))

        try:
            backend.reset_turn(isolation=iso, token_ids=full_ids)
            with torch.no_grad():
                _ = model(torch.tensor([full_ids], dtype=torch.long))

            # Assert EXACT 0.0 delta on the entire spliced [Gearbox + Capsule] span at EVERY layer!
            non_spliced_any_nonzero = False
            for l_int in monitored_layers:
                diff = (post_hook_h[l_int] - pre_hook_h[l_int]).abs()
                spliced_delta = float(diff[:, s0:s1, :].max().item())
                self.assertEqual(
                    spliced_delta,
                    0.0,
                    msg=f"Layer L{l_int} leaked non-zero steering ({spliced_delta}) into spliced span [{s0}:{s1}]!",
                )
                # Verify steering actually fired on non-spliced tokens (so the 0.0 isn't vacuous)
                other_mask = torch.ones(diff.shape[1], dtype=torch.bool)
                other_mask[s0:s1] = False
                if float(diff[:, other_mask, :].max().item()) > 1e-4:
                    non_spliced_any_nonzero = True
            self.assertTrue(non_spliced_any_nonzero, "Expected active steering outside spliced span.")
        finally:
            for h in extra_handles:
                h.remove()
            backend.remove_hooks(model)

    def test_mode_a_per_position_joint_cap_and_mode_b_zero_shared_layers(self) -> None:
        model = _make_torch_attn_toy(self.emb_np, self.layers_w)
        backend = TorchBackend(precision="bf16")

        # Strong Slot 2 + Slot 3 + Style on Mode A shared layers (L20, L22, L24) so raw ratio > 0.35
        s_l24 = _make_synthetic_style_slice(24, d_model=16, alpha_pos=4.0, max_delta_ratio=0.50, role="style")
        s2_raw = _make_synthetic_slot2_bank(
            d_model=16,
            layers=(15, 20, 22),
            alpha_pos=2.5,
            max_delta_ratio=0.50,
            tau_val=0.05,
        )
        s3_raw = _make_synthetic_slot3_bank(
            d_model=16,
            probe_layers=(20,),
            steer_layers=(20, 22, 24),
            alpha_res=3.0,
            max_delta_ratio=0.50,
            gamma_lead=3.5,
            deadzone=0.02,
        )
        assert s3_raw.lead_anti_spec is not None
        for l_int in (20, 22, 24):
            s3_raw.lead_anti_spec.max_delta_ratio_by_layer[l_int] = 0.50
        s2_a, s3_a, contract_a = apply_cohab_mode_to_banks(
            s2_raw,
            s3_raw,
            cohab_mode="mode_a",
            slot3_res_scale=0.75,
            joint_max_delta_ratio=0.18,
            early_joint_max_delta_ratio=0.28,
        )
        cfg_a = CartridgeRuntimeConfig(
            name="JointCapModeA",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            style_type="sae_soft_clamp",
            style_layers=[24],
            clamp_mode="group_b_threshold_band",
            layer_slices={24: [s_l24]},
            slot2_cognition_bank=s2_a,
            slot3_attitude_bank=s3_a,
            slot3_lead_anti_spec=s3_a.lead_anti_spec,
            cohab_contract=contract_a,
        )

        chat_prompt = self._build_chat_prompt("PPPPAAAA")
        ids = self.tok.encode(chat_prompt, add_special_tokens=False)
        iso = backend.resolve_turn_probe_isolation_for_prompt(ids, cfg_a, self.tok)
        self.assertIsNotNone(iso)

        shared_watch = (20, 22)
        pre_h: Dict[int, torch.Tensor] = {}
        post_h: Dict[int, torch.Tensor] = {}
        obs_handles: List[Any] = []
        for l_int in shared_watch:
            def _mk_pre(li: int) -> Any:
                def _fn(mod: Any, args: Any, out: Any) -> Any:
                    pre_h[li] = out.detach().clone()
                    return out
                return _fn
            obs_handles.append(model.model.layers[l_int].register_forward_hook(_mk_pre(l_int)))

        backend.attach_cartridge(model, cfg_a, tokenizer=self.tok, prompt_text=chat_prompt, turn_probe_isolation=iso)

        for l_int in shared_watch:
            def _mk_post(li: int) -> Any:
                def _fn(mod: Any, args: Any, out: Any) -> Any:
                    post_h[li] = out.detach().clone()
                    return out
                return _fn
            obs_handles.append(model.model.layers[l_int].register_forward_hook(_mk_post(l_int)))

        try:
            backend.reset_turn(isolation=iso, token_ids=ids)
            cache = model.new_cache()
            with torch.no_grad():
                _ = model(torch.tensor([ids], dtype=torch.long), past_key_value=cache)

            # Check prefill per-position ratios:
            # - non-Token-0 positions strictly <= 0.18
            # - Token-0 position (N-1) strictly <= 0.28 (and allowed above 0.18!)
            saw_early_above_steady = False
            for l_int in shared_watch:
                h0 = pre_h[l_int].float()
                dh = (post_h[l_int].float() - h0)
                ratios = (torch.linalg.vector_norm(dh, dim=-1) / (torch.linalg.vector_norm(h0, dim=-1) + 1e-6))[0]
                non_t0_max = float(ratios[:-1].max().item())
                t0_ratio = float(ratios[-1].item())
                self.assertLessEqual(non_t0_max, 0.18 + 1e-4, msg=f"L{l_int} non-Token-0 ratio={non_t0_max} > 0.18")
                self.assertLessEqual(t0_ratio, 0.28 + 1e-4, msg=f"L{l_int} Token-0 ratio={t0_ratio} > 0.28")
                if t0_ratio > 0.185:
                    saw_early_above_steady = True

            # Decode step 1 (inside lead window) -> ratio <= 0.28
            with torch.no_grad():
                _ = model(torch.tensor([[20]], dtype=torch.long), past_key_value=cache)
            for l_int in shared_watch:
                h0 = pre_h[l_int].float()
                dh = (post_h[l_int].float() - h0)
                dec_ratio = float((torch.linalg.vector_norm(dh, dim=-1) / (torch.linalg.vector_norm(h0, dim=-1) + 1e-6)).max().item())
                self.assertLessEqual(dec_ratio, 0.28 + 1e-4, msg=f"L{l_int} decode lead ratio={dec_ratio} > 0.28")
                if dec_ratio > 0.185:
                    saw_early_above_steady = True

            self.assertTrue(saw_early_above_steady, "Expected Token-0 / lead window cap to allow > 0.18 up to 0.28.")
            cohab_tel = backend.get_last_cohab_telemetry()
            self.assertGreater(cohab_tel["joint_delta"]["total_cap_hits"], 0)
            self.assertGreater(cohab_tel["joint_delta"]["max_raw_ratio"], 0.28)
        finally:
            for h in obs_handles:
                h.remove()
            backend.remove_hooks(model)

        # --- Mode B: L15/18 Slot 2 + L20/22/24 Slot 3 -> ZERO shared layers ---
        s2_b_raw = _make_synthetic_slot2_bank(d_model=16, layers=(15, 18), persona_id="mode_b_s2")
        s2_b, s3_b, contract_b = apply_cohab_mode_to_banks(s2_b_raw, s3_raw, cohab_mode="mode_b")
        self.assertEqual(contract_b["shared_layers"], [])
        self.assertEqual(set(s2_b.layers) & set(s3_b.steer_layers), set())
        cfg_b = CartridgeRuntimeConfig(
            name="ModeBZeroShared",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            slot2_cognition_bank=s2_b,
            slot3_attitude_bank=s3_b,
            slot3_lead_anti_spec=s3_b.lead_anti_spec,
            cohab_contract=contract_b,
        )
        backend.attach_cartridge(model, cfg_b, tokenizer=self.tok, prompt_text=chat_prompt, turn_probe_isolation=iso)
        try:
            self.assertIsNotNone(backend._active_state)
            assert backend._active_state is not None
            self.assertEqual(backend._active_state.cohab_shared_layers, set())
        finally:
            backend.remove_hooks(model)

    def test_4bit_precision_rejection_on_attach_cartridge(self) -> None:
        model = _make_torch_attn_toy(self.emb_np, self.layers_w)
        s2_bank = _make_synthetic_slot2_bank(d_model=16, layers=(15, 20, 22))
        s3_bank = _make_synthetic_slot3_bank(d_model=16, probe_layers=(20,), steer_layers=(20, 22, 24))
        cfg = CartridgeRuntimeConfig(
            name="No4BitV26",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            slot2_cognition_bank=s2_bank,
            slot3_attitude_bank=s3_bank,
            slot3_lead_anti_spec=s3_bank.lead_anti_spec,
        )

        # 1. Backend configured with precision="4bit"
        bad_backend = TorchBackend(precision="4bit")
        with self.assertRaises(ValueError):
            bad_backend.attach_cartridge(model, cfg, tokenizer=self.tok)

        # 2. Model reporting is_loaded_in_4bit=True
        model_4bit = _make_torch_attn_toy(self.emb_np, self.layers_w)
        model_4bit.is_loaded_in_4bit = True  # type: ignore[attr-defined]
        good_backend = TorchBackend(precision="bf16")
        with self.assertRaises(ValueError):
            good_backend.attach_cartridge(model_4bit, cfg, tokenizer=self.tok)

        # 3. CartridgePlayer also rejects 4-bit model with v2.6 bundle
        with self.assertRaises(ValueError):
            CartridgePlayer(
                model_path="Qwen/Qwen3-8B",
                cartridge=cfg,
                backend=good_backend,
                model=model_4bit,
                tokenizer=self.tok,
                no_gearbox=True,
                quiet=True,
            )

    @unittest.skipUnless(HAS_REAL_MLX, "Requires real Metal GPU for MLXBackend execution")
    def test_real_mlx_vs_torch_full_stack_parity(self) -> None:
        import mlx.core as mx
        from pipeline.backends.mlx_backend import MLXBackend

        pt_model = _make_torch_attn_toy(self.emb_np, self.layers_w)
        mx_model = _make_mlx_attn_toy(self.emb_np, self.layers_w)
        pt_backend = TorchBackend(precision="bf16")
        mx_backend = MLXBackend(precision="8bit")

        # Canonical #037/#040 P_prose_delta clutch uses fade_start_step=None (zero self_attn fade hooks)
        gb = _make_synthetic_gearbox(
            d_model=16,
            dial_layer=12,
            clutch_objective=DELTA_CLUTCH_OBJECTIVE,
            k_soft=4,
            fade_start_step=None,
        )
        s_l18 = _make_synthetic_style_slice(18, d_model=16, role="thought")
        s_l24 = _make_synthetic_style_slice(24, d_model=16, role="style")
        s2_raw = _make_synthetic_slot2_bank(d_model=16, layers=(15, 20, 22))
        s3_raw = _make_synthetic_slot3_bank(d_model=16, probe_layers=(20,), steer_layers=(20, 22, 24))
        s2_b, s3_b, contract = apply_cohab_mode_to_banks(s2_raw, s3_raw, cohab_mode="mode_a")

        cfg = CartridgeRuntimeConfig(
            name="ParityV26",
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            style_type="sae_soft_clamp",
            style_layers=[18, 24],
            clamp_mode="group_b_threshold_band",
            layer_slices={18: [s_l18], 24: [s_l24]},
            gearbox=gb,
            slot2_cognition_bank=s2_b,
            slot3_attitude_bank=s3_b,
            slot3_lead_anti_spec=s3_b.lead_anti_spec,
            cohab_contract=contract,
        )

        # MLXBackend 4-bit rejection check
        with self.assertRaises(ValueError):
            MLXBackend(precision="4bit").attach_cartridge(mx_model, cfg, tokenizer=self.tok)

        chat_prompt = self._build_chat_prompt("PPPPAAAA")
        raw_ids = self.tok.encode(chat_prompt, add_special_tokens=False)
        pt_route = pt_backend.probe_gearbox_gate(pt_model, self.tok, raw_ids, cfg, prompt_text=chat_prompt)
        mx_route = mx_backend.probe_gearbox_gate(mx_model, self.tok, raw_ids, cfg, prompt_text=chat_prompt)
        self.assertEqual(pt_route["clutch_active"], mx_route["clutch_active"])
        self.assertAlmostEqual(pt_route["gate_g"], mx_route["gate_g"], places=4)

        full_ids = pt_backend.prepare_token_ids_with_prefixes(raw_ids, cfg, self.tok, gearbox_route=pt_route)
        iso = pt_backend.resolve_turn_probe_isolation_for_prompt(raw_ids, cfg, self.tok, gearbox_route=pt_route)
        decode_toks = [20, 23, 24]

        pt_backend.attach_cartridge(
            pt_model, cfg, tokenizer=self.tok, prompt_text=chat_prompt, preprobed_gearbox=pt_route, turn_probe_isolation=iso
        )
        mx_backend.attach_cartridge(
            mx_model, cfg, tokenizer=self.tok, prompt_text=chat_prompt, preprobed_gearbox=mx_route, turn_probe_isolation=iso
        )
        try:
            pt_backend.reset_turn(isolation=iso, token_ids=full_ids)
            mx_backend.reset_turn(isolation=iso, token_ids=full_ids)

            pt_cache = pt_model.new_cache()
            mx_cache = mx_model.new_cache()

            with torch.no_grad():
                pt_pre = pt_model(torch.tensor([full_ids], dtype=torch.long), past_key_value=pt_cache).logits.detach().cpu().numpy()
            mx_pre_arr = mx_model(mx.array([full_ids], dtype=mx.int32), cache=mx_cache)
            mx.eval(mx_pre_arr)
            mx_pre = np.array(mx_pre_arr, dtype=np.float32)

            pre_diff = float(np.max(np.abs(pt_pre - mx_pre)))
            self.assertLess(pre_diff, 1e-4)
            self.assertLess(pre_diff, 5e-3)

            for step_i, dt in enumerate(decode_toks):
                with torch.no_grad():
                    pt_d = pt_model(torch.tensor([[dt]], dtype=torch.long), past_key_value=pt_cache).logits.detach().cpu().numpy()
                mx_d_arr = mx_model(mx.array([[dt]], dtype=mx.int32), cache=mx_cache)
                mx.eval(mx_d_arr)
                mx_d = np.array(mx_d_arr, dtype=np.float32)
                d_diff = float(np.max(np.abs(pt_d - mx_d)))
                self.assertLess(d_diff, 1e-4, msg=f"MLX vs Torch decode step {step_i} diff={d_diff}")
                self.assertLess(d_diff, 5e-3)

            self.assertAlmostEqual(
                pt_backend.get_last_slot3_telemetry()["max_eff_gate"],
                mx_backend.get_last_slot3_telemetry()["max_eff_gate"],
                places=4,
            )
            self.assertEqual(
                pt_backend.get_last_slot3_telemetry()["lead_anti"]["prefill_token0_fires"],
                mx_backend.get_last_slot3_telemetry()["lead_anti"]["prefill_token0_fires"],
            )
            self.assertEqual(
                pt_backend.get_last_slot3_telemetry()["lead_anti"]["decode_lead_fires"],
                mx_backend.get_last_slot3_telemetry()["lead_anti"]["decode_lead_fires"],
            )
        finally:
            pt_backend.remove_hooks(pt_model)
            mx_backend.remove_hooks(mx_model)


# ---------------------------------------------------------------------------
# 4. End-to-End `forge.py --book_ledger` 4-Slot Compilation (Mode A & Mode B)
# ---------------------------------------------------------------------------


class TestEndToEndForgeBookLedgerV26(unittest.TestCase):
    def test_forge_book_ledger_4slot_mode_a_and_mode_b_and_player_load(self) -> None:
        tok = ToyChatMLTokenizer()
        emb_np, layers_w = _build_matched_attn_weights(d_model=16, num_layers=26, vocab_size=512, seed=2034)
        model = _make_torch_attn_toy(emb_np, layers_w)
        backend = TorchBackend(precision="bf16")

        book_text, ledger = _make_synthetic_book_and_ledger()
        cap_pack = _make_synthetic_capsule_pack("forge_v26_caps")
        sae18 = _make_synthetic_pp_msae(d_model=16, d_content=8, d_sae=24)
        sae24 = _make_synthetic_pp_msae(d_model=16, d_content=8, d_sae=24)

        style_pairs_cached = {
            "meta": {"source": "synthetic", "language": "zh", "count": 4, "entity_terms": []},
            "data": [
                {"positive": "PPPPAAAA 用心去看才能看清真正珍贵的东西。", "negative": "TTTT 客观分析事物表面属性。"},
                {"positive": "PPPPBBBB 守住心里那盏小小的灯，黑夜就不漫长。", "negative": "TTTT 按流程完成夜间排查工作。"},
                {"positive": "PPPPAAAA 麦田的颜色因为某人而有了温柔回响。", "negative": "TTTT 视觉刺激引发记忆提取。"},
                {"positive": "PPPPBBBB 告别虽难过，照料过的记忆不会褪色。", "negative": "TTTT 人员调动后维持线上联络。"},
            ],
        }

        def _forbid_legacy_sae_cognition(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Legacy Qwen-Scope SAE Slot 2 miner MUST NOT be invoked by default!")

        with tempfile.TemporaryDirectory() as tmpdir:
            book_path = os.path.join(tmpdir, "toy_star_journey.txt")
            with open(book_path, "w", encoding="utf-8") as f:
                f.write(book_text)
            ledger_dir = os.path.join(tmpdir, "book_ledger")
            save_book_soul_ledger(ledger, ledger_dir)

            # Test BOTH Mode A (shared-layer ortho L15/20/22 x L20/22/24) and Mode B (separated L15/18 x L20/22/24)
            for cohab_mode, s2_layers_arg, expected_s2_layers, expected_shared in (
                ("mode_a", "15,20,22", [15, 20, 22], [20, 22]),
                ("mode_b", "15,18", [15, 18], []),
            ):
                out_dir = os.path.join(tmpdir, f"forged_{cohab_mode}")
                work_dir = os.path.join(out_dir, "_work")
                os.makedirs(work_dir, exist_ok=True)
                with open(os.path.join(work_dir, "style_data.json"), "w", encoding="utf-8") as f:
                    json.dump(style_pairs_cached, f, ensure_ascii=False)

                with patch("pipeline.forge.mine_cognition_slices_from_pairs", side_effect=_forbid_legacy_sae_cognition):
                    res = forge_cartridge(
                        book=book_path,
                        output_dir=out_dir,
                        name=f"ToyStar_{cohab_mode}",
                        slots="style,cognition,attitude,concepts",
                        language="zh",
                        backend=backend,
                        model_path="Qwen/Qwen3-8B",
                        precision="bf16",
                        style_sae_map={18: sae18, 24: sae24},
                        cognition_sae_map=None,  # No Qwen-Scope SAE required!
                        book_ledger=ledger_dir,
                        cohab_mode=cohab_mode,
                        slot2_layers=s2_layers_arg,
                        slot3_probe_layers="20",
                        slot3_steer_layers="20,22,24",
                        capsule_pack=cap_pack,
                        tier_a_wiki_gz="",
                        tier_a_lit_gz="",
                        work_dir=work_dir,
                        config_path="",
                        skip_gate=True,
                        model=model,
                        tokenizer=tok,
                    )

                self.assertEqual(res["status"], "forged")
                self.assertEqual(res["manifest_version"], "2.6")
                self.assertEqual(res["cohab_mode"], cohab_mode)
                self.assertTrue(res["slot2_compiled"])
                self.assertTrue(res["slot3_compiled"])
                self.assertIsNotNone(res["cohab_contract"])
                self.assertEqual(res["cohab_contract"]["shared_layers"], expected_shared)

                with open(os.path.join(out_dir, "manifest.json"), "r", encoding="utf-8") as f:
                    manifest = json.load(f)
                self.assertEqual(manifest["version"], "2.6")
                self.assertIn("style", manifest)
                self.assertEqual(manifest["cognition"]["type"], "slot2_multitopic_cognition")
                self.assertEqual(manifest["cognition"]["layers"], expected_s2_layers)
                self.assertEqual(manifest["attitude"]["cartridge_schema_version"], "2.6")
                self.assertEqual(manifest["attitude"]["carrier_mode"], "residual_low_rank")
                self.assertTrue(manifest["attitude"]["compiled"])
                self.assertIn("lead_anti_weights_path", manifest["attitude"])
                self.assertEqual(manifest["concepts"]["type"], "concept_atlas_v2_4")
                self.assertEqual(manifest["concepts"]["format"], "concept_atlas_v2_4")
                self.assertEqual(manifest["cohab_contract"]["cohab_mode"], cohab_mode)
                if cohab_mode == "mode_a":
                    self.assertEqual(manifest["cohab_contract"]["ortho_strategy"], "dynamic_active_delta")
                    self.assertEqual(manifest["cohab_contract"]["dynamic_ortho_mode"], "active_delta")
                    self.assertIs(manifest["cohab_contract"]["parallel_clean_readout"], True)
                    self.assertIs(manifest["cohab_contract"]["ortho_diag"]["static_amputation"], False)

                # Load forged v2.6 bundle into CartridgePlayer and generate cleanly
                loaded_cfg = load_cartridge_bundle(out_dir)
                self.assertIsNotNone(loaded_cfg.slot2_cognition_bank)
                self.assertIsNotNone(loaded_cfg.slot3_attitude_bank)
                self.assertIsNotNone(loaded_cfg.slot3_lead_anti_spec)
                self.assertIsNotNone(loaded_cfg.concept_atlas)
                self.assertIsNotNone(loaded_cfg.capsule_pack)

                player = CartridgePlayer(
                    model_path="Qwen/Qwen3-8B",
                    cartridge=out_dir,
                    backend=backend,
                    precision="bf16",
                    model=model,
                    tokenizer=tok,
                    no_gearbox=True,
                    max_tokens=4,
                    temperature=0.0,
                    quiet=True,
                )
                try:
                    reply = player.generate("PPPPAAAA", hooks=True, max_tokens=4, temp=0.0)
                    self.assertIsInstance(reply, str)
                    self.assertGreater(player.get_last_slot2_telemetry().get("total_calls", 0), 0)
                    self.assertGreater(player.get_last_slot3_telemetry().get("probe_calls", 0), 0)
                    if cohab_mode == "mode_a":
                        cohab_tel_p = player.get_last_cohab_telemetry()
                        self.assertLess(cohab_tel_p["dynamic_ortho"]["max_abs_cos_after"], 1e-6)
                finally:
                    player.remove_hooks()

    def test_forge_cli_arg_parser_v26_flags(self) -> None:
        parser = build_forge_arg_parser()
        args = parser.parse_args(
            [
                "--book",
                "toy.txt",
                "--output_dir",
                "/tmp/out_v26",
                "--slots",
                "style,cognition,attitude,concepts",
                "--book_ledger",
                "/tmp/ledger",
                "--cohab_mode",
                "mode_b",
                "--slot2_layers",
                "15,18",
                "--slot3_probe_layers",
                "20",
                "--slot3_steer_layers",
                "20,22,24",
                "--disable_lead_anti",
            ]
        )
        self.assertEqual(args.book_ledger, "/tmp/ledger")
        self.assertEqual(args.cohab_mode, "mode_b")
        self.assertEqual(args.slot2_layers, "15,18")
        self.assertEqual(args.slot3_probe_layers, "20")
        self.assertEqual(args.slot3_steer_layers, "20,22,24")
        self.assertTrue(args.disable_lead_anti)
        self.assertFalse(args.legacy_sae_cognition)


# ---------------------------------------------------------------------------
# 5. Player, CLI (`play.py`, `compare.py`), & `pipeline/evaluate.py`
# ---------------------------------------------------------------------------


class TestPlayerCLICompareAndEvaluateV26(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = ToyChatMLTokenizer()
        self.emb_np, self.layers_w = _build_matched_attn_weights(
            d_model=16, num_layers=26, vocab_size=512, seed=2035
        )
        self.model = _make_torch_attn_toy(self.emb_np, self.layers_w)
        self.backend = TorchBackend(precision="bf16")

    def _make_v26_cfg(self, name: str, s2_persona: str, s3_persona: str, cohab_mode: str = "mode_a") -> CartridgeRuntimeConfig:
        s2_layers = (15, 20, 22) if cohab_mode == "mode_a" else (15, 18)
        s2_raw = _make_synthetic_slot2_bank(d_model=16, layers=s2_layers, persona_id=s2_persona)
        s3_raw = _make_synthetic_slot3_bank(
            d_model=16, probe_layers=(20,), steer_layers=(20, 22, 24), persona_id=s3_persona
        )
        s2_b, s3_b, contract = apply_cohab_mode_to_banks(s2_raw, s3_raw, cohab_mode=cohab_mode)
        return CartridgeRuntimeConfig(
            name=name,
            version="2.6",
            base_model="Qwen/Qwen3-8B",
            slot2_cognition_bank=s2_b,
            slot3_attitude_bank=s3_b,
            slot3_lead_anti_spec=s3_b.lead_anti_spec,
            cohab_contract=contract,
        )

    def test_player_swap_slot_format_info_repl_commands_and_telemetry(self) -> None:
        cfg_a = self._make_v26_cfg("CardA", "persona_s2_a", "persona_s3_a", cohab_mode="mode_a")
        cfg_donor_s2 = self._make_v26_cfg("DonorS2", "persona_s2_swapped", "persona_s3_unused", cohab_mode="mode_a")
        cfg_donor_s3 = self._make_v26_cfg("DonorS3", "persona_s2_unused", "persona_s3_swapped", cohab_mode="mode_a")
        cfg_mode_b = self._make_v26_cfg("CardB", "persona_s2_b", "persona_s3_b", cohab_mode="mode_b")

        with tempfile.TemporaryDirectory() as tmpdir:
            dir_a = os.path.join(tmpdir, "card_a")
            dir_s2 = os.path.join(tmpdir, "donor_s2")
            dir_s3 = os.path.join(tmpdir, "donor_s3")
            write_cartridge_bundle_files(dir_a, cfg_a, verify_reload=True)
            write_cartridge_bundle_files(dir_s2, cfg_donor_s2, verify_reload=True)
            write_cartridge_bundle_files(dir_s3, cfg_donor_s3, verify_reload=True)

            player = CartridgePlayer(
                model_path="Qwen/Qwen3-8B",
                cartridge=dir_a,
                backend=self.backend,
                precision="bf16",
                model=self.model,
                tokenizer=self.tok,
                no_gearbox=True,
                max_tokens=3,
                temperature=0.0,
                quiet=True,
            )

            # 1. format_cartridge_info displays Slot 2, Slot 3, Token-0, and Cohabitation
            info_str = player.format_cartridge_info()
            self.assertIn("Slot 2 Cognition", info_str)
            self.assertIn("persona_s2_a", info_str)
            self.assertIn("Slot 3 Attitude", info_str)
            self.assertIn("persona_s3_a", info_str)
            self.assertIn("Token-0=ON", info_str)
            self.assertIn("Cohabitation", info_str)
            self.assertIn("mode=mode_a", info_str)

            # 2. Generate & verify Slot 2 / Slot 3 / Cohab telemetry getters
            _ = player.generate("PPPPAAAA", hooks=True, max_tokens=3, temp=0.0)
            t2 = player.get_last_slot2_telemetry()
            t3 = player.get_last_slot3_telemetry()
            tc = player.get_last_cohab_telemetry()
            self.assertTrue(t2.get("enabled", False))
            self.assertGreater(t2.get("total_calls", 0), 0)
            self.assertTrue(t3.get("enabled", False))
            self.assertGreater(t3.get("probe_calls", 0), 0)
            self.assertGreater(t3.get("steer_calls", 0), 0)
            self.assertGreater(t3.get("max_eff_gate", 0.0), 0.0)
            self.assertGreater(t3.get("lead_anti", {}).get("prefill_token0_fires", 0), 0)
            self.assertTrue(tc.get("enabled", False))
            self.assertIn("joint_delta", tc)
            self.assertGreater(tc["joint_delta"]["total_calls"], 0)

            # 3. Direct programmatic swap_slot("attitude", ...) and swap_slot("cognition", ...)
            swapped_att = player.swap_slot("attitude", dir_s3)
            assert swapped_att.slot3_attitude_bank is not None
            self.assertEqual(swapped_att.slot3_attitude_bank.persona_id, "persona_s3_swapped")
            assert swapped_att.slot2_cognition_bank is not None
            self.assertEqual(swapped_att.slot2_cognition_bank.persona_id, "persona_s2_a")

            swapped_cog = player.swap_slot("cognition", dir_s2)
            assert swapped_cog.slot2_cognition_bank is not None
            self.assertEqual(swapped_cog.slot2_cognition_bank.persona_id, "persona_s2_swapped")
            assert swapped_cog.slot3_attitude_bank is not None
            self.assertEqual(swapped_cog.slot3_attitude_bank.persona_id, "persona_s3_swapped")

            # 4. Interactive REPL commands: /slot2, /slot3, /cohab
            repl_inputs = iter(
                [
                    "/slot2 stats",
                    "/slot2 off",
                    "/slot2 on",
                    "/slot2 coeff 0.85",
                    f"/slot2 swap {dir_a}",
                    "/slot3 stats",
                    "/slot3 off",
                    "/slot3 on",
                    "/slot3 coeff 1.15",
                    f"/slot3 swap {dir_a}",
                    "/cohab stats",
                    "/cohab mode_a",
                    "/exit",
                ]
            )
            buf = io.StringIO()
            with patch("builtins.input", side_effect=lambda _prompt="": next(repl_inputs)):
                with redirect_stdout(buf):
                    player.chat_loop()
            out_txt = buf.getvalue()
            self.assertIn("Slot 2 Cognition set to OFF", out_txt)
            self.assertIn("Slot 2 Cognition set to ON", out_txt)
            self.assertIn("Slot 2 Coeff set to 0.85", out_txt)
            self.assertIn("Slot 3 Attitude set to OFF", out_txt)
            self.assertIn("Slot 3 Attitude set to ON", out_txt)
            self.assertIn("Slot 3 Coeff set to 1.15", out_txt)
            self.assertIn("Cohabitation mode set to 'mode_a'", out_txt)
            self.assertAlmostEqual(player.slot2_coeff, 1.0, places=6)  # restored on swap to dir_a default
            self.assertAlmostEqual(player.slot3_coeff, 1.0, places=6)
            assert player.cartridge is not None and player.cartridge.slot2_cognition_bank is not None
            self.assertEqual(player.cartridge.slot2_cognition_bank.persona_id, "persona_s2_a")

            # Mode B REPL /cohab mode_b switch succeeds on disjoint layers
            player.load_cartridge(cfg_mode_b)
            repl_b = iter(["/cohab mode_b", "/cohab stats", "/exit"])
            buf_b = io.StringIO()
            with patch("builtins.input", side_effect=lambda _prompt="": next(repl_b)):
                with redirect_stdout(buf_b):
                    player.chat_loop()
            self.assertIn("Cohabitation mode set to 'mode_b'", buf_b.getvalue())
            self.assertEqual(player.cohab_mode, "mode_b")

    def test_play_and_compare_cli_v26_and_compare_single_prompt(self) -> None:
        play_parser = play_cli.build_arg_parser()
        p_args = play_parser.parse_args(
            [
                "--cartridge",
                "/tmp/a",
                "--attitude_card",
                "/tmp/att",
                "--cognition_card",
                "/tmp/cog",
                "--cohab_mode",
                "mode_a",
                "--slot2_coeff",
                "0.9",
                "--slot3_coeff",
                "1.1",
                "--no_slot2",
                "--no_slot3",
                "--no_gearbox",
            ]
        )
        self.assertEqual(p_args.attitude_card, "/tmp/att")
        self.assertEqual(p_args.cognition_card, "/tmp/cog")
        self.assertEqual(p_args.cohab_mode, "mode_a")
        self.assertAlmostEqual(p_args.slot2_coeff, 0.9)
        self.assertAlmostEqual(p_args.slot3_coeff, 1.1)
        self.assertTrue(p_args.no_slot2)
        self.assertTrue(p_args.no_slot3)
        self.assertTrue(p_args.no_gearbox)

        cmp_parser = compare_cli.build_arg_parser()
        c_args = cmp_parser.parse_args(
            [
                "--cartridge",
                "/tmp/a",
                "--cartridge_b",
                "/tmp/b",
                "--attitude_card",
                "/tmp/att",
                "--cohab_mode",
                "mode_b",
                "--slot2_coeff",
                "0.8",
                "--slot3_coeff",
                "1.2",
                "--no_gearbox",
            ]
        )
        self.assertEqual(c_args.attitude_card, "/tmp/att")
        self.assertEqual(c_args.cohab_mode, "mode_b")
        self.assertAlmostEqual(c_args.slot2_coeff, 0.8)
        self.assertAlmostEqual(c_args.slot3_coeff, 1.2)

        cfg_a = self._make_v26_cfg("CmpA", "s2_a", "s3_a", cohab_mode="mode_a")
        cfg_b = self._make_v26_cfg("CmpB", "s2_b", "s3_b", cohab_mode="mode_b")
        player = CartridgePlayer(
            model_path="Qwen/Qwen3-8B",
            cartridge=cfg_a,
            backend=self.backend,
            precision="bf16",
            model=self.model,
            tokenizer=self.tok,
            no_gearbox=True,
            max_tokens=3,
            temperature=0.0,
            quiet=True,
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = compare_cli.compare_single_prompt(
                player,
                prompt="PPPPAAAA",
                cartridge_a=cfg_a,
                cartridge_b=cfg_b,
                max_tokens=3,
                verbose=True,
            )
        out = buf.getvalue()
        self.assertEqual(res["prompt"], "PPPPAAAA")
        self.assertIsInstance(res["base"], str)
        self.assertIsInstance(res["cartridge_a"], str)
        self.assertIsInstance(res["cartridge_b"], str)
        self.assertIn("[Telemetry A]", out)
        self.assertIn("[Telemetry B]", out)
        self.assertIn("Slot2(", out)
        self.assertIn("Slot3(", out)
        self.assertIn("Cohab(", out)

    def test_evaluate_compute_perplexity_gate_resets_turn_isolation_none(self) -> None:
        cfg_v26 = self._make_v26_cfg("EvalPPLV26", "s2_ppl", "s3_ppl", cohab_mode="mode_a")
        texts = [
            "PPPTTTNNN plain WMT21 prose passage number one for perplexity testing.",
            "PPPTTTNNN plain WMT21 prose passage number two for perplexity testing.",
        ]

        reset_calls: List[Tuple[Optional[TurnProbeIsolationSpec], Optional[List[int]]]] = []
        orig_reset = self.backend.reset_turn

        def _spy_reset_turn(
            *,
            isolation: Optional[TurnProbeIsolationSpec] = None,
            token_ids: Optional[Sequence[int]] = None,
        ) -> None:
            reset_calls.append((isolation, list(token_ids) if token_ids is not None else None))
            orig_reset(isolation=isolation, token_ids=token_ids)

        with patch.object(self.backend, "reset_turn", side_effect=_spy_reset_turn):
            ppl_res = compute_perplexity_gate(
                self.backend,
                self.model,
                self.tok,
                texts,
                cartridge=cfg_v26,
                max_ppl_ratio=1.50,
            )

        # Every reset_turn call MUST pass isolation=None, and compute_perplexity_gate
        # explicitly passes token_ids for each plain text passage.
        self.assertTrue(all(iso_arg is None for iso_arg, _ in reset_calls))
        explicit_tid_calls = [(iso_arg, tids_arg) for iso_arg, tids_arg in reset_calls if tids_arg is not None]
        self.assertEqual(len(explicit_tid_calls), len(texts))
        for (iso_arg, tids_arg), txt in zip(explicit_tid_calls, texts):
            self.assertIsNone(iso_arg, "compute_perplexity_gate MUST pass isolation=None for plain passages!")
            self.assertEqual(tids_arg, list(self.tok.encode(txt)))

        # Verify Token-0 stayed strictly OFF during plain-passage PPL evaluation
        t3 = self.backend.get_last_slot3_telemetry()
        self.assertEqual(t3.get("lead_anti", {}).get("prefill_token0_fires", 0), 0)

        self.assertGreater(ppl_res["valid_tokens"], 0)
        self.assertTrue(math.isfinite(ppl_res["clean_ppl"]))
        self.assertTrue(math.isfinite(ppl_res["steered_ppl"]))
        self.assertTrue(math.isfinite(ppl_res["ppl_ratio"]))


if __name__ == "__main__":
    unittest.main()
