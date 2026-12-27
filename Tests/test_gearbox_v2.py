"""
Unit Tests for Gearbox v2 Turn-Local Ephemeral Clutch Integration (#017 / invoker #021).

Covers:
  1. `GearboxFadeSchedule` / `GearboxGearEntry` / `GearboxTrackConfig` / `GearboxRuntimeConfig`
     validation guardrails (finite fade biases, disjoint dial indices, `apply_b_dec_to_input`
     branching `False` vs `True`, 4-bit rejection on `TorchBackend` & `CartridgePlayer`).
  2. Lossless `.safetensors` + `_config.json` + embedded metadata fallback round-trip for
     `"gearbox_v2_clutch"` (single structure-only `P_prose` clutch, rejecting legacy
     `"gearbox_v2_multigear"` and non-`P_prose` tracks), plus `manifest.json["gearbox"]` &
     `export_composed_cartridge` backward compatibility.
  3. Deterministic `detect_turn_language` (`zh`, `en`, `ja`, `fr`, `unknown`),
     `extract_latest_user_text`, and `find_assistant_header_index`.
  4. Latest-turn isolation (1,300+ prior tech tokens) and O(1) short-circuits (0 forward calls
     for unsupported language, non-chat text, disabled gearbox, and `len <= 1`).
  5. `TorchBackend` vs independent NumPy Attention+KVCache reference (`< 1e-5` parity):
     - Turn-local pre-assistant `[split_idx : split_idx + K_soft]` splice preserves historical
       `[0 : split_idx]` hidden states & `[0, 1]` Attention Sinks.
     - Chunked prefill across `p_soft` boundary matches single-shot prefill.
     - 4-step additive mask fade `(-2.0, -5.0, -10.0, -10000.0)` starting at `fade_start_step`,
       monotonic KV cache length, zero NaN even in `fp16` and with `torch.bool` masks.
     - `gate_g == 0.0` bit-identical passthrough (`max_abs_diff == 0.0`).
     - Coexistence with 4-slot `LayerSaeSlice` + `logic_prompt` + Slot 5 `SynapticBridgeItem`
       (zero hook collision, zero bridge contamination from `p_soft`).
  6. Conditional `MLXBackend` vs `TorchBackend` vs NumPy `< 1e-5` parity test with real MLX
     `self_attn` + `offset` KVCache (skipped cleanly if Metal is unavailable in sandbox).
  7. `play.py` CLI parser, `CartridgePlayer` API, and `/gearbox` REPL commands.
"""

import hashlib
import importlib.util
import io
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipeline.backends import (  # noqa: E402
    CANONICAL_CLUTCH_OBJECTIVE,
    CANONICAL_GEARBOX_CLUTCH_NAME,
    DELTA_CLUTCH_OBJECTIVE,
    DIALOGUE_1P_CLUTCH_OBJECTIVE,
    DIRECT_2P_CLUTCH_OBJECTIVE,
    EMBODIED_CLUTCH_OBJECTIVE,
    GEARBOX_CLUTCH_FORMAT_ID,
    GEARBOX_FORMAT_IDS,
    GEARBOX_PERSON_PRESETS,
    GEARBOX_STAGE1_FORMAT_ID,
    LEGAL_CLUTCH_OBJECTIVES,
    NARRATOR_3P_CLUTCH_OBJECTIVE,
    CartridgeRuntimeConfig,
    GearboxDialSlice,
    GearboxFadeSchedule,
    GearboxGearEntry,
    GearboxRuntimeConfig,
    GearboxTrackConfig,
    LayerSaeSlice,
    SynapticBridgeItem,
    TurnProbeIsolationSpec,
    build_turn_probe_isolation_for_routes,
    compose_cartridges,
    compute_latest_user_probe_isolation,
    create_backend,
    detect_turn_language,
    export_composed_cartridge,
    extract_latest_user_text,
    find_assistant_header_index,
    load_cartridge_bundle,
    load_gearbox_v2_safetensors,
    resolve_chat_role_token_ids,
    save_gearbox_v2_safetensors,
)
from pipeline.libs.config_loader import load_pipeline_config  # noqa: E402
from pipeline.miners.attitude.schema import AttitudeSceneReplyPack  # noqa: E402
from pipeline.runtime.gearbox import _resolve_gearbox_safetensors_path  # noqa: E402
import play as play_cli  # noqa: E402
from play import (  # noqa: E402
    CartridgePlayer,
    _resolve_chassis_gearbox_preset_path,
    build_arg_parser,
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


class ToyMultilingualChatTokenizer:
    """Minimal ChatML tokenizer preserving prose/tech signal tokens and UTF-8 / multi-lang decode."""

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

    # Special content token IDs:
    # 20 ('P'): prose signal, 21 ('T'): tech signal, 22 ('N'): neutral
    # 100..355: raw UTF-8 byte values (100 + byte)
    def convert_tokens_to_ids(self, tok: str):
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

    def encode(self, text: str, add_special_tokens: bool = True):
        if text == "user":
            return [self.user_token_id]
        if text == "assistant":
            return [self.assistant_token_id]
        if text == "system":
            return [self.system_token_id]

        tokens = []
        i = 0
        while i < len(text):
            if text.startswith("<|im_start|>user", i):
                tokens.extend([self.im_start_id, self.user_token_id])
                i += len("<|im_start|>user")
            elif text.startswith("<|im_start|>assistant", i):
                tokens.extend([self.im_start_id, self.assistant_token_id])
                i += len("<|im_start|>assistant")
            elif text.startswith("<|im_start|>system", i):
                tokens.extend([self.im_start_id, self.system_token_id])
                i += len("<|im_start|>system")
            elif text.startswith("<|im_start|>", i):
                tokens.append(self.im_start_id)
                i += len("<|im_start|>")
            elif text.startswith("<|im_end|>", i):
                tokens.append(self.im_end_id)
                i += len("<|im_end|>")
            elif text[i] == "\n":
                tokens.append(self.newline_token_id)
                i += 1
            elif text[i] == "P":
                tokens.append(20)
                i += 1
            elif text[i] == "T":
                tokens.append(21)
                i += 1
            elif text[i] == "N":
                tokens.append(22)
                i += 1
            else:
                for b in text[i].encode("utf-8"):
                    tokens.append(100 + int(b))
                i += 1
        if add_special_tokens and not any(t in (self.im_start_id, self.bos_token_id) for t in tokens):
            tokens = [self.bos_token_id] + tokens
        return tokens

    def decode(self, ids, skip_special_tokens: bool = True):
        out_chars = []
        byte_buf = bytearray()

        def _flush_bytes():
            if byte_buf:
                out_chars.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for idx in ids:
            tid = int(idx)
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            if 100 <= tid <= 355:
                byte_buf.append(tid - 100)
                continue
            _flush_bytes()
            if tid == 20:
                out_chars.append("P")
            elif tid == 21:
                out_chars.append("T")
            elif tid == 22:
                out_chars.append("N")
            elif tid == self.newline_token_id:
                out_chars.append("\n")
            elif tid == self.user_token_id:
                out_chars.append("user")
            elif tid == self.assistant_token_id:
                out_chars.append("assistant")
            elif tid == self.im_start_id:
                out_chars.append("<|im_start|>")
            elif tid == self.im_end_id:
                out_chars.append("<|im_end|>")
        _flush_bytes()
        return "".join(out_chars)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        s = "".join(parts)
        return self.encode(s, add_special_tokens=False) if tokenize else s


def _build_attn_toy_weights(
    d_model: int = 16, num_layers: int = 3, vocab_size: int = 512, seed: int = 101
):
    rng = np.random.default_rng(seed)
    emb = rng.normal(0.0, 0.04, size=(vocab_size, d_model)).astype(np.float32)
    # Prose tokens ('P'=20 and English/Chinese prose chars): strong dim 0
    # Tech tokens ('T'=21): strong dim 1
    emb[20] = 0.0
    emb[20, 0] = 2.0
    emb[21] = 0.0
    emb[21, 1] = 2.0
    emb[22] = 0.0
    emb[22, 2] = 1.0
    # Ensure normal English/Chinese/French/Japanese characters activate prose dim 0 slightly
    for tid in range(100, 356):
        emb[tid, 0] = 1.6
        emb[tid, 1] = 0.0

    layers_w = []
    for _ in range(num_layers):
        wq = (0.15 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        wk = (0.15 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        wv = (0.15 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        wo = (0.15 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        w_mlp = (0.05 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        layers_w.append({"wq": wq, "wk": wk, "wv": wv, "wo": wo, "w_mlp": w_mlp})
    return emb, layers_w


def _numpy_attn_kv_forward(
    emb: np.ndarray,
    layers_w,
    full_ids,
    *,
    p_soft: np.ndarray = None,
    split_idx: int = None,
    decode_tokens=(),
    fade_schedule: GearboxFadeSchedule = None,
    dtype=np.float32,
):
    """Exact NumPy reference for single-head scaled dot-product causal attention + KV cache + Gearbox fade."""
    d_model = emb.shape[1]
    scale = 1.0 / math.sqrt(float(d_model))

    def _run_step(x_in, kv_caches, step_attn_bias=None):
        h = x_in.astype(dtype).astype(np.float32)
        for l_idx, lw in enumerate(layers_w):
            q = h @ lw["wq"].T
            k = h @ lw["wk"].T
            v = h @ lw["wv"].T
            if kv_caches[l_idx] is None:
                k_all, v_all = k, v
            else:
                k_prev, v_prev = kv_caches[l_idx]
                k_all = np.concatenate([k_prev, k], axis=1)
                v_all = np.concatenate([v_prev, v], axis=1)
            kv_caches[l_idx] = (k_all, v_all)

            q_len = q.shape[1]
            kv_len = k_all.shape[1]
            past_len = kv_len - q_len
            scores = (q @ k_all.transpose(0, 2, 1)) * scale
            # Causal mask
            q_pos = np.arange(past_len, past_len + q_len)[:, None]
            k_pos = np.arange(kv_len)[None, :]
            causal_mask = np.where(k_pos <= q_pos, 0.0, -10000.0).astype(np.float32)[None, :, :]
            scores = scores + causal_mask
            if step_attn_bias is not None:
                scores = scores + step_attn_bias[0, 0, :, :]

            scores_max = np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores - scores_max)
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            attn_out = (probs @ v_all) @ lw["wo"].T
            h = (h + attn_out + (h + attn_out) @ lw["w_mlp"].T).astype(dtype).astype(np.float32)
        logits = h @ emb.T
        return logits

    kv_caches = [None] * len(layers_w)
    h_prefill = emb[full_ids].astype(np.float32)[None, :, :]
    if p_soft is not None and split_idx is not None:
        h_prefill[:, split_idx : split_idx + p_soft.shape[0], :] = p_soft[None, :, :]
    prefill_logits = _run_step(h_prefill, kv_caches, step_attn_bias=None)

    dec_logits_list = []
    for step_idx, tok_id in enumerate(decode_tokens):
        kv_len = kv_caches[0][0].shape[1] + 1
        bias_arr = None
        if p_soft is not None and split_idx is not None and fade_schedule is not None:
            b_val = fade_schedule.bias_for_step(step_idx)
            if b_val < 0.0 and (split_idx + p_soft.shape[0]) <= kv_len:
                bias_arr = np.zeros((1, 1, 1, kv_len), dtype=np.float32)
                bias_arr[..., split_idx : split_idx + p_soft.shape[0]] = b_val
        h_dec = emb[[tok_id]].astype(np.float32)[None, :, :]
        dec_logits_list.append(_run_step(h_dec, kv_caches, step_attn_bias=bias_arr))

    return prefill_logits, dec_logits_list, kv_caches


def _make_torch_attn_toy(emb_np: np.ndarray, layers_w, dtype=None, use_bool_mask: bool = False):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    eff_dtype = dtype if dtype is not None else torch.float32
    vocab_size, d_model = emb_np.shape

    class ToyTorchSelfAttn(nn.Module):
        def __init__(self, lw, layer_idx: int):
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

        def forward(self, hidden_states, attention_mask=None, past_key_value=None):
            bsz, q_len, _ = hidden_states.shape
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

            kv_len = k_all.shape[1]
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
            ctx = torch.matmul(probs, v_all)
            return self.o_proj(ctx)

    class ToyLayerCache:
        def __init__(self, n_layers: int):
            self.kv = [None] * n_layers

        def __getitem__(self, idx: int):
            return self.kv[idx]

        def __setitem__(self, idx: int, val):
            self.kv[idx] = val

        def get_seq_length(self, layer_idx: int = 0) -> int:
            entry = self.kv[layer_idx]
            return 0 if entry is None else int(entry[0].shape[1])

    class ToyTorchAttnLayer(nn.Module):
        def __init__(self, lw, layer_idx: int):
            super().__init__()
            self.self_attn = ToyTorchSelfAttn(lw, layer_idx)
            self.mlp = nn.Linear(d_model, d_model, bias=False)
            with torch.no_grad():
                self.mlp.weight.copy_(torch.from_numpy(lw["w_mlp"]))

        def forward(self, x, attention_mask=None, past_key_value=None):
            pkv_layer = past_key_value[self.self_attn.layer_idx] if past_key_value is not None else None
            # Pass layer's cache tuple or full cache object; ToyTorchSelfAttn expects cache object
            # so let's pass `past_key_value` directly!
            a = self.self_attn(x, attention_mask=attention_mask, past_key_value=past_key_value)
            h = x + a
            return h + self.mlp(h)

    class ToyTorchAttnCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.forward_calls = 0
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab_size, d_model)
            with torch.no_grad():
                self.model.embed_tokens.weight.copy_(torch.from_numpy(emb_np))
            self.model.layers = nn.ModuleList(
                [ToyTorchAttnLayer(lw, idx) for idx, lw in enumerate(layers_w)]
            )
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(torch.from_numpy(emb_np))
            self.to(dtype=eff_dtype)

        def new_cache(self):
            return ToyLayerCache(len(self.model.layers))

        def forward(self, input_ids, attention_mask=None, past_key_value=None):
            self.forward_calls += 1
            h = self.model.embed_tokens(input_ids)
            attn_m = None
            if use_bool_mask:
                past_len = past_key_value.get_seq_length(0) if past_key_value is not None else 0
                kv_len = past_len + int(input_ids.shape[1])
                attn_m = torch.ones((input_ids.shape[0], 1, 1, kv_len), dtype=torch.bool, device=h.device)
            for layer in self.model.layers:
                h = layer(h, attention_mask=attn_m, past_key_value=past_key_value)
            return self.lm_head(h)

        def generate(self, input_ids, attention_mask=None, max_new_tokens=3, **kwargs):
            cache = self.new_cache()
            logits = self.forward(input_ids, past_key_value=cache)
            cur = input_ids
            for _ in range(int(max_new_tokens)):
                next_tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                cur = torch.cat([cur, next_tok], dim=1)
                logits = self.forward(next_tok, past_key_value=cache)
            return cur

    m = ToyTorchAttnCausalLM()
    m.eval()
    return m


def _make_mlx_attn_toy(emb_np: np.ndarray, layers_w):
    import mlx.core as mx
    import mlx.nn as nn

    vocab_size, d_model = emb_np.shape

    class ToyMLXKVCache:
        def __init__(self):
            self.keys = None
            self.values = None
            self.offset = 0

        def update_and_fetch(self, k, v):
            if self.keys is None:
                self.keys = k
                self.values = v
            else:
                self.keys = mx.concatenate([self.keys, k], axis=1)
                self.values = mx.concatenate([self.values, v], axis=1)
            self.offset = int(self.keys.shape[1])
            return self.keys, self.values

    class ToyMLXSelfAttn(nn.Module):
        def __init__(self, lw):
            super().__init__()
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.q_proj.weight = mx.array(lw["wq"], dtype=mx.float32)
            self.k_proj.weight = mx.array(lw["wk"], dtype=mx.float32)
            self.v_proj.weight = mx.array(lw["wv"], dtype=mx.float32)
            self.o_proj.weight = mx.array(lw["wo"], dtype=mx.float32)

        def __call__(self, x, mask=None, cache=None):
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

    class ToyMLXAttnLayer(nn.Module):
        def __init__(self, lw):
            super().__init__()
            self.self_attn = ToyMLXSelfAttn(lw)
            self.mlp = nn.Linear(d_model, d_model, bias=False)
            self.mlp.weight = mx.array(lw["w_mlp"], dtype=mx.float32)

        def __call__(self, x, mask=None, cache=None):
            h = x + self.self_attn(x, mask=mask, cache=cache)
            return h + self.mlp(h)

    class ToyMLXAttnBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, d_model)
            self.embed_tokens.weight = mx.array(emb_np, dtype=mx.float32)
            self.layers = [ToyMLXAttnLayer(lw) for lw in layers_w]

        def __call__(self, input_ids, cache=None):
            h = self.embed_tokens(input_ids)
            mask = "causal" if int(h.shape[1]) == 1 else None
            for i, layer in enumerate(self.layers):
                c_i = cache[i] if cache is not None else None
                h = layer(h, mask=mask, cache=c_i)
            return h

    class ToyMLXAttnCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.forward_calls = 0
            self.model = ToyMLXAttnBackbone()
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            self.lm_head.weight = mx.array(emb_np, dtype=mx.float32)

        def new_cache(self):
            return [ToyMLXKVCache() for _ in self.model.layers]

        def __call__(self, input_ids, cache=None):
            self.forward_calls += 1
            return self.lm_head(self.model(input_ids, cache=cache))

    return ToyMLXAttnCausalLM()


def _make_synthetic_gearbox(
    *,
    d_model: int = 16,
    dial_layer: int = 0,
    langs=("en", "zh"),
    gears=(CANONICAL_GEARBOX_CLUTCH_NAME,),
    format_id: str | None = None,
    k_soft: int = 4,
    fade_start_step: int | None = 2,
    fade_biases=(-2.0, -5.0, -10.0, -10000.0),
    apply_b_dec_dial: bool = False,
    seed: int = 42,
) -> GearboxRuntimeConfig:
    rng = np.random.default_rng(seed)
    tracks = {}
    for l_idx, lang in enumerate(langs):
        w_enc_prose = np.zeros((2, d_model), dtype=np.float32)
        w_enc_prose[0, 0] = 1.0
        w_enc_prose[1, 3] = 1.0
        w_enc_tech = np.zeros((2, d_model), dtype=np.float32)
        w_enc_tech[0, 1] = 1.0
        w_enc_tech[1, 4] = 1.0
        b_dec = rng.normal(0.0, 0.05, size=(d_model,)).astype(np.float32) if apply_b_dec_dial else None
        sp = GearboxDialSlice(
            layer=dial_layer,
            factor_name="A",
            feature_indices=np.array([10 + l_idx * 10, 11 + l_idx * 10], dtype=np.int64),
            W_enc=w_enc_prose,
            b_enc=np.zeros((2,), dtype=np.float32),
            theta=np.array([0.2, 0.2], dtype=np.float32),
            ref_levels_p75=np.array([1.0, 1.0], dtype=np.float32),
            apply_b_dec_to_input=apply_b_dec_dial,
            b_dec=b_dec,
        )
        st = GearboxDialSlice(
            layer=dial_layer,
            factor_name="B",
            feature_indices=np.array([100 + l_idx * 10, 101 + l_idx * 10], dtype=np.int64),
            W_enc=w_enc_tech,
            b_enc=np.zeros((2,), dtype=np.float32),
            theta=np.array([0.2, 0.2], dtype=np.float32),
            ref_levels_p75=np.array([1.0, 1.0], dtype=np.float32),
            apply_b_dec_to_input=apply_b_dec_dial,
            b_dec=b_dec,
        )
        gear_dict = {}
        for g_name in gears:
            p_raw = rng.normal(0.0, 1.0, size=(k_soft, d_model)).astype(np.float32)
            p_raw /= np.linalg.norm(p_raw, axis=-1, keepdims=True)
            gear_dict[g_name] = GearboxGearEntry(
                gear_name=g_name,
                lang=lang,
                p_soft=(p_raw * 0.9).astype(np.float32),
                r0=0.9,
                manifold_band_ratio=0.25,
                k_soft=k_soft,
                system_prompt=f"sys:{lang}:{g_name}",
                kl_window_tokens=48,
                slot_mode="turn_local_pre_assistant",
            )
        tracks[lang] = GearboxTrackConfig(
            lang=lang,
            dial_layer=dial_layer,
            slice_prose_intent=sp,
            slice_tech_intent=st,
            w_prose=np.array([2.5, 1.0], dtype=np.float32),
            w_tech=np.array([3.0, 1.0], dtype=np.float32),
            bias=-0.6493061443340549,
            temperature=0.5,
            gate_deadzone=0.25,
            latest_turn_window_tokens=96,
            skip_prefix_positions=2,
            gears=gear_dict,
            default_gear=gears[0],
        )
    fmt = format_id or GEARBOX_CLUTCH_FORMAT_ID
    return GearboxRuntimeConfig(
        gearbox_id="test_gearbox_v2",
        format_id=fmt,
        model_repo="Qwen/Qwen3-8B",
        tracks=tracks,
        fade_schedule=GearboxFadeSchedule(fade_start_step=fade_start_step, fade_biases=fade_biases),
        require_chat_turn=True,
    )


class TestGearboxValidationAndSerialization(unittest.TestCase):
    def test_validation_guardrails(self):
        # 1. GearboxFadeSchedule rejects -inf / NaN / negative step
        with self.assertRaisesRegex(ValueError, "finite"):
            GearboxFadeSchedule(fade_start_step=64, fade_biases=(-2.0, float("-inf")))
        with self.assertRaisesRegex(ValueError, "finite"):
            GearboxFadeSchedule(fade_start_step=64, fade_biases=(float("nan"),))
        with self.assertRaisesRegex(ValueError, "fade_start_step"):
            GearboxFadeSchedule(fade_start_step=-1)

        fs = GearboxFadeSchedule(fade_start_step=64, fade_biases=(-2.0, -5.0, -10.0, -10000.0))
        self.assertEqual(fs.bias_for_step(0), 0.0)
        self.assertEqual(fs.bias_for_step(63), 0.0)
        self.assertEqual(fs.bias_for_step(64), -2.0)
        self.assertEqual(fs.bias_for_step(65), -5.0)
        self.assertEqual(fs.bias_for_step(66), -10.0)
        self.assertEqual(fs.bias_for_step(67), -10000.0)
        self.assertEqual(fs.bias_for_step(100), -10000.0)

        fs_none = GearboxFadeSchedule(fade_start_step=None)
        self.assertEqual(fs_none.bias_for_step(1000), 0.0)

        # 2. GearboxGearEntry validation
        p = np.ones((4, 16), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "lang"):
            GearboxGearEntry(gear_name="P_prose", lang="de", p_soft=p)
        with self.assertRaisesRegex(ValueError, "slot_mode"):
            GearboxGearEntry(gear_name="P_prose", lang="en", p_soft=p, slot_mode="prefix_only")
        with self.assertRaisesRegex(ValueError, "r0"):
            GearboxGearEntry(gear_name="P_prose", lang="en", p_soft=p, r0=0.0)

        # 3. Disjoint dial indices enforced
        cfg = _make_synthetic_gearbox()
        tr_en = cfg.tracks["en"]
        bad_tech = GearboxDialSlice(
            layer=0,
            factor_name="B",
            feature_indices=np.array([int(tr_en.slice_prose_intent.feature_indices[0]), 999], dtype=np.int64),
            W_enc=tr_en.slice_tech_intent.W_enc,
            b_enc=tr_en.slice_tech_intent.b_enc,
            theta=tr_en.slice_tech_intent.theta,
            ref_levels_p75=tr_en.slice_tech_intent.ref_levels_p75,
        )
        with self.assertRaisesRegex(ValueError, "disjoint"):
            GearboxTrackConfig(
                lang="en",
                dial_layer=0,
                slice_prose_intent=tr_en.slice_prose_intent,
                slice_tech_intent=bad_tech,
                w_prose=tr_en.w_prose,
                w_tech=tr_en.w_tech,
                gears=tr_en.gears,
            )

        # 4. apply_b_dec_to_input branching False vs True
        x = np.ones((2, 16), dtype=np.float32) * 0.5
        b_dec = np.full((16,), 0.2, dtype=np.float32)
        sl_f = GearboxDialSlice(
            layer=0,
            factor_name="A",
            feature_indices=np.array([1, 2], dtype=np.int64),
            W_enc=np.eye(2, 16, dtype=np.float32),
            b_enc=np.zeros((2,), dtype=np.float32),
            theta=np.array([0.05, 0.05], dtype=np.float32),
            ref_levels_p75=np.array([1.0, 1.0], dtype=np.float32),
            apply_b_dec_to_input=False,
            b_dec=b_dec,
        )
        sl_t = GearboxDialSlice(
            layer=0,
            factor_name="A",
            feature_indices=np.array([1, 2], dtype=np.int64),
            W_enc=np.eye(2, 16, dtype=np.float32),
            b_enc=np.zeros((2,), dtype=np.float32),
            theta=np.array([0.05, 0.05], dtype=np.float32),
            ref_levels_p75=np.array([1.0, 1.0], dtype=np.float32),
            apply_b_dec_to_input=True,
            b_dec=b_dec,
        )
        np.testing.assert_allclose(sl_f.encode_normalized(x), 0.5, atol=1e-6)
        np.testing.assert_allclose(sl_t.encode_normalized(x), 0.3, atol=1e-6)

    def test_safetensors_and_manifest_round_trip_both_formats(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Stage 1B / canonical clutch round-trip (en/zh, P_prose only)
            gb_s1 = _make_synthetic_gearbox(
                langs=("en", "zh"),
                gears=(CANONICAL_GEARBOX_CLUTCH_NAME,),
                format_id=GEARBOX_STAGE1_FORMAT_ID,
                apply_b_dec_dial=True,
            )
            st1, cfg1 = save_gearbox_v2_safetensors(
                os.path.join(tmpdir, "qwen3_8b_gearbox_v2_stage1b.safetensors"), gb_s1
            )
            with open(cfg1, "r", encoding="utf-8") as f:
                j1 = json.load(f)
            self.assertEqual(j1["format"], GEARBOX_CLUTCH_FORMAT_ID)
            loaded1 = load_gearbox_v2_safetensors(st1)
            self.assertEqual(loaded1.format_id, GEARBOX_CLUTCH_FORMAT_ID)
            self.assertEqual(loaded1.langs, ["en", "zh"])
            self.assertEqual(loaded1.available_gears("zh"), [CANONICAL_GEARBOX_CLUTCH_NAME])
            np.testing.assert_allclose(
                loaded1.resolve_gear("zh").p_soft,
                gb_s1.resolve_gear("zh").p_soft,
                atol=1e-6,
            )

            # 2. Canonical Single-Clutch format ("gearbox_v2_clutch", en/fr/ja/zh, P_prose only)
            gb_full = _make_synthetic_gearbox(
                langs=("en", "fr", "ja", "zh"),
                gears=(CANONICAL_GEARBOX_CLUTCH_NAME,),
                fade_start_step=64,
            )
            st2, cfg2 = save_gearbox_v2_safetensors(
                os.path.join(tmpdir, "qwen3_8b_gearbox_v2.safetensors"), gb_full
            )
            with open(cfg2, "r", encoding="utf-8") as f:
                j2 = json.load(f)
            self.assertEqual(j2["format"], GEARBOX_CLUTCH_FORMAT_ID)

            loaded2 = load_gearbox_v2_safetensors(st2)
            self.assertEqual(loaded2.format_id, GEARBOX_CLUTCH_FORMAT_ID)
            self.assertEqual(loaded2.langs, ["en", "fr", "ja", "zh"])
            self.assertEqual(loaded2.fade_schedule.fade_start_step, 64)
            for lang in ("en", "fr", "ja", "zh"):
                self.assertEqual(loaded2.available_gears(lang), [CANONICAL_GEARBOX_CLUTCH_NAME])
                np.testing.assert_allclose(
                    loaded2.resolve_gear(lang).p_soft,
                    gb_full.resolve_gear(lang).p_soft,
                    atol=1e-6,
                )

            # Reject retired multi-gear format and non-P_prose / multi-clutch tracks
            with self.assertRaises(ValueError):
                GearboxGearEntry(
                    gear_name="P_laconic",
                    lang="zh",
                    p_soft=gb_full.resolve_gear("zh").p_soft,
                    r0=0.9,
                )
            with self.assertRaises(ValueError):
                GearboxTrackConfig(
                    lang="zh",
                    dial_layer=0,
                    slice_prose_intent=gb_full.tracks["zh"].slice_prose_intent,
                    slice_tech_intent=gb_full.tracks["zh"].slice_tech_intent,
                    w_prose=gb_full.tracks["zh"].w_prose,
                    w_tech=gb_full.tracks["zh"].w_tech,
                    bias=gb_full.tracks["zh"].bias,
                    gears={
                        CANONICAL_GEARBOX_CLUTCH_NAME: gb_full.resolve_gear("zh"),
                        "P_extra": gb_full.resolve_gear("zh"),
                    },
                )
            bad_cfg_path = os.path.join(tmpdir, "qwen3_8b_gearbox_v2_bad_config.json")
            bad_st_path = os.path.join(tmpdir, "qwen3_8b_gearbox_v2_bad.safetensors")
            shutil.copyfile(st2, bad_st_path)
            with open(bad_cfg_path, "w", encoding="utf-8") as f:
                j_bad = dict(j2)
                j_bad["format"] = "gearbox_v2_multigear"
                json.dump(j_bad, f)
            with self.assertRaises(ValueError):
                load_gearbox_v2_safetensors(bad_st_path)

            # Embedded metadata fallback when _config.json is deleted
            os.remove(cfg2)
            loaded2_meta = load_gearbox_v2_safetensors(st2)
            self.assertEqual(loaded2_meta.langs, ["en", "fr", "ja", "zh"])
            np.testing.assert_allclose(
                loaded2_meta.tracks["fr"].w_prose, gb_full.tracks["fr"].w_prose, atol=1e-6
            )

            # 3. manifest.json backward compatibility (without gearbox vs with gearbox)
            legacy_dir = os.path.join(tmpdir, "legacy_cart")
            os.makedirs(legacy_dir, exist_ok=True)
            with open(os.path.join(legacy_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"version": "2.0", "name": "Legacy", "base_model": "Qwen/Qwen3-8B"}, f)
            loaded_legacy = load_cartridge_bundle(legacy_dir)
            self.assertIsNone(loaded_legacy.gearbox)

            comp_dir = os.path.join(tmpdir, "composed_with_gearbox")
            base_with_gb = CartridgeRuntimeConfig(
                name="WithGearbox",
                version="2.0",
                base_model="Qwen/Qwen3-8B",
                clamp_mode="group_b_threshold_band",
                gearbox=gb_full,
                gearbox_enabled=True,
                gearbox_lang_override="fr",
            )
            export_composed_cartridge(comp_dir, base_with_gb)
            with open(os.path.join(comp_dir, "manifest.json"), "r", encoding="utf-8") as f:
                comp_manifest = json.load(f)
            self.assertIn("gearbox", comp_manifest)
            reloaded = load_cartridge_bundle(comp_dir)
            self.assertIsNotNone(reloaded.gearbox)
            self.assertEqual(reloaded.gearbox.available_gears(), [CANONICAL_GEARBOX_CLUTCH_NAME])
            self.assertEqual(reloaded.gearbox_lang_override, "fr")
            self.assertEqual(reloaded.gearbox.langs, ["en", "fr", "ja", "zh"])

    def test_language_router_and_turn_boundary_helpers(self):
        self.assertEqual(detect_turn_language("请帮我写一段关于秋天的散文。"), "zh")
        self.assertEqual(detect_turn_language("Please write a short essay about autumn."), "en")
        self.assertEqual(detect_turn_language("秋の夕暮れについて短いエッセイを書いてください。"), "ja")
        self.assertEqual(detect_turn_language("Pourquoi le ciel est-il bleu en été ?"), "fr")
        self.assertEqual(detect_turn_language("Привет мир! Как дела?"), "unknown")
        self.assertEqual(detect_turn_language("12345 !!!"), "unknown")

        # extract_latest_user_text on messages and strings
        msgs = [
            {"role": "user", "content": "def foo(): pass"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "Bonjour, comment allez-vous ?"},
        ]
        self.assertEqual(extract_latest_user_text(msgs), "Bonjour, comment allez-vous ?")
        chatml = (
            "<|im_start|>user\ndef foo(): pass<|im_end|>\n"
            "<|im_start|>assistant\nok<|im_end|>\n"
            "<|im_start|>user\n今天天气真好<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        self.assertEqual(extract_latest_user_text(chatml), "今天天气真好")

        # find_assistant_header_index
        tok = ToyMultilingualChatTokenizer()
        role_ids = resolve_chat_role_token_ids(tok)
        ids = tok.encode(chatml, add_special_tokens=False)
        split_idx = find_assistant_header_index(ids, role_ids)
        self.assertIsNotNone(split_idx)
        self.assertEqual(ids[split_idx], tok.im_start_id)
        self.assertEqual(ids[split_idx + 1], tok.assistant_token_id)

        # Fallback when assistant_ids is empty
        role_no_asst = {"turn_start_ids": {tok.im_start_id}, "assistant_ids": set()}
        self.assertEqual(find_assistant_header_index(ids, role_no_asst), split_idx)
        self.assertIsNone(find_assistant_header_index([1, 20, 20], role_ids))

    def test_real_delta_chassis_asset_null_fade_and_clutch_objective_roundtrip(self):
        delta_st_path = os.path.join(_REPO_ROOT, "chassis", "qwen3_8b_gearbox_v2_delta.safetensors")
        self.assertTrue(os.path.isfile(delta_st_path))

        # 1. Real load of chassis/qwen3_8b_gearbox_v2_delta.safetensors preserves fade_start_step=None
        gb_delta = load_gearbox_v2_safetensors(delta_st_path)
        self.assertIsNone(gb_delta.fade_schedule.fade_start_step)
        self.assertEqual(gb_delta.clutch_objective, DELTA_CLUTCH_OBJECTIVE)
        self.assertEqual(gb_delta.clutch_objective, "pure_format_delta")
        self.assertEqual(gb_delta.langs, ["en", "fr", "ja", "zh"])
        self.assertEqual(gb_delta.d_model, 4096)
        for lang in ("en", "fr", "ja", "zh"):
            self.assertEqual(gb_delta.resolve_gear(lang).k_soft, 16)

        # 2. Directory auto-resolution prefers qwen3_8b_gearbox_v2_delta.safetensors over v2
        chassis_dir = os.path.join(_REPO_ROOT, "chassis")
        resolved_dir_asset = _resolve_gearbox_safetensors_path(chassis_dir)
        self.assertEqual(os.path.basename(resolved_dir_asset), "qwen3_8b_gearbox_v2_delta.safetensors")

        # 3. Embedded metadata fallback WITHOUT _config.json also preserves fade_start_step=None & pure_format_delta
        with tempfile.TemporaryDirectory() as tmpdir:
            copied_delta = os.path.join(tmpdir, "copied_alias.safetensors")
            shutil.copyfile(delta_st_path, copied_delta)
            gb_meta_only = load_gearbox_v2_safetensors(copied_delta)
            self.assertIsNone(gb_meta_only.fade_schedule.fade_start_step)
            self.assertEqual(gb_meta_only.clutch_objective, DELTA_CLUTCH_OBJECTIVE)
            self.assertEqual(gb_meta_only.d_model, 4096)

            # 4. Synthetic round-trip save/load preserves explicit fade_start_step=None & clutch_objective
            syn_delta = _make_synthetic_gearbox(
                langs=("en", "zh"),
                fade_start_step=None,
            )
            syn_delta_custom = GearboxRuntimeConfig(
                gearbox_id="custom_unhinted_id",
                format_id=GEARBOX_CLUTCH_FORMAT_ID,
                model_repo="Qwen/Qwen3-8B",
                tracks=syn_delta.tracks,
                fade_schedule=GearboxFadeSchedule(fade_start_step=None),
                require_chat_turn=True,
                clutch_objective=DELTA_CLUTCH_OBJECTIVE,
            )
            st_out, cfg_out = save_gearbox_v2_safetensors(
                os.path.join(tmpdir, "unhinted_name.safetensors"), syn_delta_custom
            )
            with open(cfg_out, "r", encoding="utf-8") as f:
                saved_json = json.load(f)
            self.assertIsNone(saved_json["fade_schedule"]["fade_start_step"])
            self.assertEqual(saved_json["clutch_objective"], DELTA_CLUTCH_OBJECTIVE)

            reloaded_json = load_gearbox_v2_safetensors(st_out)
            self.assertIsNone(reloaded_json.fade_schedule.fade_start_step)
            self.assertEqual(reloaded_json.clutch_objective, DELTA_CLUTCH_OBJECTIVE)

            os.remove(cfg_out)
            reloaded_meta = load_gearbox_v2_safetensors(st_out)
            self.assertIsNone(reloaded_meta.fade_schedule.fade_start_step)
            self.assertEqual(reloaded_meta.clutch_objective, DELTA_CLUTCH_OBJECTIVE)

            # 5. Legacy gearbox without "delta" defaults to content_anchored_kl, and invalid objective raises
            gb_legacy_loaded = load_gearbox_v2_safetensors(
                os.path.join(chassis_dir, "qwen3_8b_gearbox_v2.safetensors")
            )
            self.assertEqual(gb_legacy_loaded.clutch_objective, CANONICAL_CLUTCH_OBJECTIVE)
            self.assertEqual(gb_legacy_loaded.fade_schedule.fade_start_step, 64)

            with self.assertRaises(ValueError):
                GearboxRuntimeConfig(
                    gearbox_id="bad_obj",
                    tracks=syn_delta.tracks,
                    clutch_objective="unsupported_objective",
                )

    def test_turn_probe_isolation_spec_and_co_splice_guardrails(self):
        # 1. Validation & to_dict/from_dict round-trip
        spec = TurnProbeIsolationSpec(
            user_probe_span=(2, 10),
            splice_span=(12, 52),
            expected_prefill_tokens=55,
            gearbox_tokens=16,
            capsule_tokens=24,
            forbid_pre_user_soft_tokens=True,
        )
        d = spec.to_dict()
        self.assertEqual(TurnProbeIsolationSpec.from_dict(d), spec)
        self.assertEqual(spec.co_splice_order, ("gearbox_p_prose_optional", "concept_v2_capsules"))

        with self.assertRaises(ValueError):
            TurnProbeIsolationSpec(user_probe_span=(2, 5), splice_span=(5, 5), expected_prefill_tokens=5, gearbox_tokens=-1)
        with self.assertRaises(ValueError):
            TurnProbeIsolationSpec(user_probe_span=(2, 5), splice_span=(5, 5), expected_prefill_tokens=5, capsule_tokens=-1)
        with self.assertRaises(ValueError):
            TurnProbeIsolationSpec(user_probe_span=(5, 2), splice_span=(5, 5), expected_prefill_tokens=5)
        with self.assertRaises(ValueError):
            TurnProbeIsolationSpec(user_probe_span=(2, 8), splice_span=(6, 10), expected_prefill_tokens=12)
        with self.assertRaises(ValueError):
            TurnProbeIsolationSpec(user_probe_span=(2, 5), splice_span=(5, 12), expected_prefill_tokens=10)

        tok = ToyMultilingualChatTokenizer()
        role_ids = resolve_chat_role_token_ids(tok)

        # 2. Multi-turn chat isolation: excludes history, <|im_start|>user\n, and <|im_end|>
        msgs = [
            {"role": "user", "content": "Prior tech turn TTTT"},
            {"role": "assistant", "content": "Prior reply AAAA"},
            {"role": "user", "content": "Latest prose turn"},
        ]
        chat_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        raw_ids = tok.encode(chat_str, add_special_tokens=False)
        split_idx = find_assistant_header_index(raw_ids, role_ids)
        self.assertIsNotNone(split_idx)

        gb_route = {"clutch_active": True, "k_soft": 16, "target_split_idx": split_idx}
        cap_route = {
            "capsule_active": True,
            "k_cap": 24,
            "capsule_token_ids": [120] * 24,
            "target_split_idx": split_idx,
        }
        iso_joint = build_turn_probe_isolation_for_routes(
            raw_ids,
            role_ids,
            gearbox_route=gb_route,
            concept_route=cap_route,
            forbid_pre_user_soft_tokens=True,
        )
        u0, u1 = iso_joint.user_probe_span
        s0, s1 = iso_joint.splice_span
        self.assertEqual((s0, s1), (split_idx, split_idx + 40))
        self.assertEqual(iso_joint.gearbox_tokens, 16)
        self.assertEqual(iso_joint.capsule_tokens, 24)
        self.assertEqual(iso_joint.expected_prefill_tokens, len(raw_ids) + 40)
        self.assertTrue(iso_joint.forbid_pre_user_soft_tokens)
        latest_decoded = tok.decode(raw_ids[u0:u1], skip_special_tokens=False)
        self.assertIn("Latest prose turn", latest_decoded)
        self.assertNotIn("Prior tech turn", latest_decoded)
        self.assertNotIn("Prior reply", latest_decoded)
        self.assertNotIn("<|im_start|>", latest_decoded)
        self.assertNotIn("<|im_end|>", latest_decoded)

        # 3. Single-turn attention sink skip [0, 1] & raw non-chat fallback
        single_str = tok.apply_chat_template(
            [{"role": "user", "content": "Hello world"}], tokenize=False, add_generation_prompt=True
        )
        single_ids = tok.encode(single_str, add_special_tokens=False)
        single_split = find_assistant_header_index(single_ids, role_ids)
        iso_single = compute_latest_user_probe_isolation(
            single_ids,
            role_ids,
            split_idx=single_split,
            skip_prefix_positions=2,
        )
        self.assertGreaterEqual(iso_single.user_probe_span[0], 2)
        self.assertLessEqual(iso_single.user_probe_span[1], single_split)
        self.assertNotIn("<|im_end|>", tok.decode(single_ids[iso_single.user_probe_span[0] : iso_single.user_probe_span[1]], skip_special_tokens=False))

        raw_non_chat = [1, 100, 101, 102, 103, 104]
        iso_raw = compute_latest_user_probe_isolation(
            raw_non_chat,
            role_ids,
            split_idx=None,
            skip_prefix_positions=2,
        )
        self.assertEqual(iso_raw.user_probe_span, (2, 6))
        self.assertEqual(iso_raw.splice_span, (6, 6))
        self.assertEqual(iso_raw.expected_prefill_tokens, 6)

        # 4. Pre-user logic_prompt guardrails + legacy shift + compose_cartridges OR preservation
        with self.assertRaises(ValueError):
            build_turn_probe_isolation_for_routes(
                raw_ids,
                role_ids,
                gearbox_route=gb_route,
                num_pre_user_soft_tokens=3,
                forbid_pre_user_soft_tokens=True,
            )

        iso_legacy = build_turn_probe_isolation_for_routes(
            raw_ids,
            role_ids,
            gearbox_route=gb_route,
            concept_route=cap_route,
            num_pre_user_soft_tokens=3,
            forbid_pre_user_soft_tokens=False,
        )
        self.assertEqual(iso_legacy.user_probe_span, (u0 + 3, u1 + 3))
        self.assertEqual(iso_legacy.splice_span, (s0 + 3, s1 + 3))
        self.assertEqual(iso_legacy.expected_prefill_tokens, iso_joint.expected_prefill_tokens + 3)

        base_rt = CartridgeRuntimeConfig(name="Base", version="2.3", forbid_pre_user_soft_tokens=False)
        strict_donor = CartridgeRuntimeConfig(name="Strict", version="2.3", forbid_pre_user_soft_tokens=True)
        composed_strict = compose_cartridges(base_rt, style_from=strict_donor)
        self.assertTrue(composed_strict.forbid_pre_user_soft_tokens)
        self.assertTrue(composed_strict.manifest.get("forbid_pre_user_soft_tokens"))

        backend_abc_host = create_backend("torch" if HAS_TORCH else "mlx")
        logic_arr = np.ones((3, 16), dtype=np.float32)
        rt_forbid = CartridgeRuntimeConfig(
            logic_prompt=logic_arr,
            logic_coeff=1.0,
            forbid_pre_user_soft_tokens=True,
        )
        with self.assertRaises(ValueError):
            backend_abc_host.prepare_token_ids_with_prefixes(raw_ids, rt_forbid, tokenizer=tok)
        with self.assertRaises(ValueError):
            backend_abc_host.compute_turn_probe_isolation(raw_ids, rt_forbid, tokenizer=tok)

        rt_allow = CartridgeRuntimeConfig(
            logic_prompt=logic_arr,
            logic_coeff=1.0,
            forbid_pre_user_soft_tokens=False,
        )
        full_allow = backend_abc_host.prepare_token_ids_with_prefixes(
            raw_ids, rt_allow, tokenizer=tok, gearbox_route=gb_route, concept_route=cap_route
        )
        iso_allow = backend_abc_host.compute_turn_probe_isolation(
            raw_ids, rt_allow, tokenizer=tok, gearbox_route=gb_route, concept_route=cap_route
        )
        self.assertEqual(iso_allow.expected_prefill_tokens, len(full_allow))
        self.assertEqual(iso_allow.splice_span, (split_idx + 3, split_idx + 43))


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestGearboxTorchRuntimeAndParity(unittest.TestCase):
    def test_4bit_rejection(self):
        emb, layers_w = _build_attn_toy_weights()
        model = _make_torch_attn_toy(emb, layers_w)
        tok = ToyMultilingualChatTokenizer()
        gb = _make_synthetic_gearbox()

        backend_4bit = create_backend("torch", precision="4bit", device_map="cpu")
        rt = CartridgeRuntimeConfig(gearbox=gb, gearbox_enabled=True)
        with self.assertRaisesRegex(ValueError, "4-bit"):
            backend_4bit.attach_cartridge(model, rt, tokenizer=tok)

        with self.assertRaisesRegex(ValueError, "4-bit"):
            CartridgePlayer(
                model=model,
                tokenizer=tok,
                backend="torch",
                precision="4bit",
                gearbox_path=gb,
                quiet=True,
            )

    def test_latest_turn_isolation_and_o1_short_circuits(self):
        emb, layers_w = _build_attn_toy_weights()
        model = _make_torch_attn_toy(emb, layers_w)
        tok = ToyMultilingualChatTokenizer()
        gb = _make_synthetic_gearbox(langs=("en", "zh"))
        rt = CartridgeRuntimeConfig(gearbox=gb, gearbox_enabled=True)
        backend = create_backend("torch", precision="fp32", device_map="cpu")

        # 1. Non-chat raw text -> O(1) short-circuit (0 forward passes)
        raw_ids = tok.encode("PPPPPPPPPP", add_special_tokens=True)
        c0 = model.forward_calls
        r_raw = backend.probe_gearbox_gate(model, tok, raw_ids, rt)
        self.assertEqual(model.forward_calls, c0)
        self.assertFalse(r_raw["clutch_active"])
        self.assertTrue(r_raw["short_circuited"])
        self.assertEqual(r_raw["short_circuit_reason"], "missing_assistant_header")

        # 2. Unsupported language ('ja' when only 'en', 'zh' loaded) -> O(1) short-circuit (0 forward passes)
        ja_prompt = tok.apply_chat_template(
            [{"role": "user", "content": "こんにちは、今日はいい天気ですね。"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ja_ids = tok.encode(ja_prompt, add_special_tokens=False)
        c1 = model.forward_calls
        r_ja = backend.probe_gearbox_gate(model, tok, ja_ids, rt, prompt_text=ja_prompt)
        self.assertEqual(model.forward_calls, c1)
        self.assertEqual(r_ja["lang"], "ja")
        self.assertFalse(r_ja["clutch_active"])
        self.assertTrue(r_ja["short_circuited"])
        self.assertIn("unsupported_lang:ja", r_ja["short_circuit_reason"])

        # 3. Disabled gearbox -> O(1) short-circuit
        rt_off = CartridgeRuntimeConfig(gearbox=gb, gearbox_enabled=False)
        c2 = model.forward_calls
        r_off = backend.probe_gearbox_gate(model, tok, ja_ids, rt_off)
        self.assertEqual(model.forward_calls, c2)
        self.assertFalse(r_off["enabled"])
        self.assertTrue(r_off["short_circuited"])

        # 4. Multi-turn latest-turn isolation (1,300+ tech tokens in earlier turn, Chinese prose latest turn)
        msgs = [
            {"role": "user", "content": "T" * 1300},
            {"role": "assistant", "content": "T" * 200},
            {"role": "user", "content": "请写一段秋夜散文。"},
        ]
        zh_prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        zh_ids = tok.encode(zh_prompt, add_special_tokens=False)
        self.assertGreater(len(zh_ids), 1500)
        r_zh = backend.probe_gearbox_gate(model, tok, zh_ids, rt, prompt_text=zh_prompt)
        self.assertEqual(r_zh["lang"], "zh")
        self.assertTrue(r_zh["clutch_active"])
        self.assertGreater(r_zh["gate_g"], 0.5)
        self.assertEqual(r_zh["target_split_idx"], find_assistant_header_index(zh_ids, resolve_chat_role_token_ids(tok)))

    def test_torch_vs_numpy_splice_chunked_fade_fp16_and_passthrough(self):
        import torch

        emb, layers_w = _build_attn_toy_weights(d_model=16, num_layers=3)
        model = _make_torch_attn_toy(emb, layers_w)
        tok = ToyMultilingualChatTokenizer()
        gb = _make_synthetic_gearbox(
            langs=("en", "zh"),
            k_soft=4,
            fade_start_step=2,
            fade_biases=(-2.0, -5.0, -10.0, -10000.0),
        )
        backend = create_backend("torch", precision="fp32", device_map="cpu")

        rt = CartridgeRuntimeConfig(gearbox=gb, gearbox_enabled=True)
        prompt = tok.apply_chat_template(
            [
                {"role": "user", "content": "NNNN"},
                {"role": "assistant", "content": "NN"},
                {"role": "user", "content": "Please write a reflective prose piece."},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        raw_ids = tok.encode(prompt, add_special_tokens=False)
        route = backend.probe_gearbox_gate(model, tok, raw_ids, rt, prompt_text=prompt)
        self.assertTrue(route["clutch_active"])
        self.assertEqual(route["lang"], "en")
        self.assertEqual(route["gear_name"], CANONICAL_GEARBOX_CLUTCH_NAME)
        split_idx = route["target_split_idx"]
        p_soft = gb.resolve_gear("en").p_soft

        # Case A: Single-shot prefill + 6 decode steps (fade starts at step 2 -> biases at steps 2,3,4,5)
        decode_toks = [20, 22, 20, 22, 20, 22]
        try:
            backend.attach_cartridge(model, rt, tokenizer=tok, preprobed_gearbox=route)
            full_ids = backend.prepare_token_ids_with_prefixes(
                raw_ids, rt, tokenizer=tok, gearbox_route=route
            )
            self.assertEqual(len(full_ids), len(raw_ids) + p_soft.shape[0])

            cache = model.new_cache()
            with torch.no_grad():
                logits_prefill_pt = model(
                    torch.tensor([full_ids], dtype=torch.long), past_key_value=cache
                ).numpy()
                dec_logits_pt = []
                kv_lens = [cache.get_seq_length(0)]
                for dt in decode_toks:
                    dec_logits_pt.append(
                        model(torch.tensor([[dt]], dtype=torch.long), past_key_value=cache).numpy()
                    )
                    kv_lens.append(cache.get_seq_length(0))
        finally:
            backend.remove_hooks(model)

        # Verify monotonic KV cache length
        self.assertEqual(kv_lens, [len(full_ids) + i for i in range(len(decode_toks) + 1)])

        # Verify telemetry
        tel = backend.get_last_gearbox_telemetry()
        self.assertTrue(tel["clutch_active"])
        self.assertEqual(tel["clutch_kv_start"], split_idx)
        self.assertEqual(tel["clutch_kv_end"], split_idx + p_soft.shape[0])
        self.assertEqual(tel["fade_start_step"], 2)
        self.assertEqual(tel["decode_step"], 6)
        self.assertEqual(tel["fade_steps_applied"], 4)
        self.assertEqual(tel["last_fade_bias"], -10000.0)

        # Verify < 1e-5 parity against independent NumPy reference
        prefill_np, dec_np, kv_np = _numpy_attn_kv_forward(
            emb,
            layers_w,
            full_ids,
            p_soft=p_soft,
            split_idx=split_idx,
            decode_tokens=decode_toks,
            fade_schedule=gb.fade_schedule,
        )
        np.testing.assert_allclose(logits_prefill_pt, prefill_np, atol=1e-5, rtol=1e-5)
        for pt_d, np_d in zip(dec_logits_pt, dec_np):
            np.testing.assert_allclose(pt_d, np_d, atol=1e-5, rtol=1e-5)

        # Verify historical [0 : split_idx] KV states are bit-identical to un-clutched raw_ids[:split_idx]
        cache_base = model.new_cache()
        with torch.no_grad():
            _ = model(torch.tensor([raw_ids[:split_idx]], dtype=torch.long), past_key_value=cache_base)
        np.testing.assert_allclose(
            kv_np[0][0][:, :split_idx, :],
            cache_base[0][0].numpy(),
            atol=1e-5,
            rtol=1e-5,
        )

        # Case B: Chunked prefill across the p_soft boundary matches single-shot prefill
        chunk_cut = split_idx + 2  # splits right inside p_soft [split_idx : split_idx + 4]
        try:
            backend.attach_cartridge(model, rt, tokenizer=tok, preprobed_gearbox=route)
            cache_ch = model.new_cache()
            with torch.no_grad():
                out_c1 = model(
                    torch.tensor([full_ids[:chunk_cut]], dtype=torch.long), past_key_value=cache_ch
                ).numpy()
                out_c2 = model(
                    torch.tensor([full_ids[chunk_cut:]], dtype=torch.long), past_key_value=cache_ch
                ).numpy()
            self.assertTrue(backend._active_state.gearbox_injected)
            out_chunked = np.concatenate([out_c1, out_c2], axis=1)
            np.testing.assert_allclose(out_chunked, logits_prefill_pt, atol=1e-5, rtol=1e-5)
        finally:
            backend.remove_hooks(model)

        # Case C: fp16 + torch.bool mask -> zero NaN across all fade steps including -10000.0
        model_fp16 = _make_torch_attn_toy(emb, layers_w, dtype=torch.float16, use_bool_mask=True)
        try:
            backend.attach_cartridge(model_fp16, rt, tokenizer=tok, preprobed_gearbox=route)
            cache_16 = model_fp16.new_cache()
            with torch.no_grad():
                out16_p = model_fp16(
                    torch.tensor([full_ids], dtype=torch.long), past_key_value=cache_16
                ).numpy()
                self.assertTrue(np.all(np.isfinite(out16_p)))
                for dt in decode_toks:
                    out16_d = model_fp16(
                        torch.tensor([[dt]], dtype=torch.long), past_key_value=cache_16
                    ).numpy()
                    self.assertTrue(np.all(np.isfinite(out16_d)))
        finally:
            backend.remove_hooks(model_fp16)

        # Case D: gate_g == 0.0 bit-identical passthrough (tech prompt)
        tech_prompt = tok.apply_chat_template(
            [{"role": "user", "content": "TTTTTT"}], tokenize=False, add_generation_prompt=True
        )
        tech_ids = tok.encode(tech_prompt, add_special_tokens=False)
        route_zero = backend.probe_gearbox_gate(
            model,
            tok,
            tech_ids,
            CartridgeRuntimeConfig(gearbox=gb, gearbox_enabled=True, gearbox_lang_override="en"),
        )
        self.assertEqual(route_zero["gate_g"], 0.0)
        self.assertFalse(route_zero["clutch_active"])
        with torch.no_grad():
            base_tech_logits = model(torch.tensor([tech_ids], dtype=torch.long)).numpy()
        try:
            backend.attach_cartridge(model, rt, tokenizer=tok, preprobed_gearbox=route_zero)
            ids_zero = backend.prepare_token_ids_with_prefixes(
                tech_ids, rt, tokenizer=tok, gearbox_route=route_zero
            )
            self.assertEqual(ids_zero, tech_ids)
            with torch.no_grad():
                pt_zero_logits = model(torch.tensor([ids_zero], dtype=torch.long)).numpy()
        finally:
            backend.remove_hooks(model)
        self.assertEqual(float(np.max(np.abs(pt_zero_logits - base_tech_logits))), 0.0)

    def test_coexistence_4slot_logic_bridge_and_gearbox(self):
        import torch

        d_model = 16
        emb, layers_w = _build_attn_toy_weights(d_model=d_model, num_layers=3, seed=202)
        rng = np.random.default_rng(202)
        q, _ = np.linalg.qr(rng.normal(size=(d_model, 6)).astype(np.float64))
        q = q.astype(np.float32)

        model = _make_torch_attn_toy(emb, layers_w)
        tok = ToyMultilingualChatTokenizer()
        gb = _make_synthetic_gearbox(d_model=d_model, dial_layer=0, k_soft=3, fade_start_step=1)
        # Ensure p_soft deliberately aligns with bridge probes to verify p_soft does NOT contaminate bridges
        gb.tracks["en"].gears["P_prose"].p_soft[:] = (q[:, 2] + q[:, 3])[None, :] * 5.0

        style_slice = LayerSaeSlice(
            layer=2,
            role="style",
            clamp_mode="group_b_threshold_band",
            W_enc_pos=np.ascontiguousarray(q[:, :2].T),
            W_dec_pos=np.ascontiguousarray(q[:, :2]),
            b_enc_pos=np.zeros((2,), dtype=np.float32),
            theta_pos=np.array([0.05, 0.05], dtype=np.float32),
            band_width_pos=np.array([0.1, 0.1], dtype=np.float32),
            target_levels_pos=np.array([1.0, 1.0], dtype=np.float32),
            pos_indices=np.array([0, 1], dtype=np.int32),
            alpha_pos=0.4,
        )
        bridge = SynapticBridgeItem(
            bridge_id="b_coex",
            src_layer=0,
            dst_layer=2,
            A_feature_indices=np.array([1], dtype=np.int64),
            A_W_enc=np.ascontiguousarray(q[:, 2:3].T),
            A_b_enc=np.zeros((1,), dtype=np.float32),
            A_theta=np.array([0.5], dtype=np.float32),
            A_ref_levels_p75=np.array([1.0], dtype=np.float32),
            B_feature_indices=np.array([2], dtype=np.int64),
            B_W_enc=np.ascontiguousarray(q[:, 3:4].T),
            B_b_enc=np.zeros((1,), dtype=np.float32),
            B_theta=np.array([0.5], dtype=np.float32),
            B_ref_levels_p75=np.array([1.0], dtype=np.float32),
            C_pos_indices=np.array([3], dtype=np.int64),
            C_W_enc_pos=np.ascontiguousarray(q[:, 4:5].T),
            C_b_enc_pos=np.zeros((1,), dtype=np.float32),
            C_W_dec_pos=np.ascontiguousarray(q[:, 4:5]),
            C_theta_base_pos=np.array([0.1], dtype=np.float32),
            C_q85_neutral_pos=np.array([-0.2], dtype=np.float32),
            C_sensitivity_G_pos=np.array([0.3], dtype=np.float32),
            C_band_width_pos=np.array([0.1], dtype=np.float32),
            C_target_levels_pos=np.array([1.0], dtype=np.float32),
            M_pos=np.array([[2.0]], dtype=np.float32),
        )
        logic_prompt = rng.normal(0.0, 0.1, size=(2, d_model)).astype(np.float32)

        rt = CartridgeRuntimeConfig(
            name="CoexistGearbox",
            version="2.0",
            clamp_mode="group_b_threshold_band",
            layer_slices={2: [style_slice]},
            logic_prompt=logic_prompt,
            logic_coeff=1.0,
            bridges=[bridge],
            bridges_enabled=True,
            gearbox=gb,
            gearbox_enabled=True,
        )
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": "Please write a gentle poem."}],
            tokenize=False,
            add_generation_prompt=True,
        )
        backend = create_backend("torch", precision="fp32", device_map="cpu")
        raw_ids = tok.encode(prompt, add_special_tokens=False)
        route = backend.probe_gearbox_gate(model, tok, raw_ids, rt, prompt_text=prompt)
        self.assertTrue(route["clutch_active"])
        split_idx = route["target_split_idx"]

        try:
            backend.attach_cartridge(model, rt, tokenizer=tok, preprobed_gearbox=route)
            full_ids = backend.prepare_token_ids_with_prefixes(
                raw_ids, rt, tokenizer=tok, gearbox_route=route
            )
            num_logic = logic_prompt.shape[0]
            kv_start = num_logic + split_idx
            kv_end = kv_start + 3
            self.assertEqual(len(full_ids), num_logic + len(raw_ids) + 3)

            cache = model.new_cache()
            with torch.no_grad():
                logits = model(torch.tensor([full_ids], dtype=torch.long), past_key_value=cache).numpy()
            self.assertTrue(np.all(np.isfinite(logits)))

            # Verify both logic prefix [0:2], attention sinks [2:4], AND p_soft [kv_start:kv_end] are zeroed
            c_mask = backend._active_state.current_clamp_mask.numpy()
            b_mask = backend._active_state.current_bridge_probe_mask.numpy()
            np.testing.assert_array_equal(c_mask[0, :4, 0], np.zeros((4,), dtype=np.float32))
            np.testing.assert_array_equal(c_mask[0, kv_start:kv_end, 0], np.zeros((3,), dtype=np.float32))
            np.testing.assert_array_equal(b_mask[0, kv_start:kv_end, 0], np.zeros((3,), dtype=np.float32))

            # Verify p_soft did NOT trigger the bridge
            b_tel = backend.get_last_bridge_telemetry()
            self.assertFalse(b_tel["b_coex"]["triggered"])
        finally:
            backend.remove_hooks(model)

    def test_torch_zero_attn_hook_fastpath_and_forbid_pre_user_guard(self):
        import torch

        emb, layers_w = _build_attn_toy_weights(d_model=16, num_layers=3, seed=404)
        model = _make_torch_attn_toy(emb, layers_w)
        tok = ToyMultilingualChatTokenizer()
        gb_base = _make_synthetic_gearbox(d_model=16, dial_layer=0, k_soft=4, fade_start_step=None)
        gb_delta = GearboxRuntimeConfig(
            gearbox_id="delta_fastpath",
            format_id=GEARBOX_CLUTCH_FORMAT_ID,
            model_repo="Qwen/Qwen3-8B",
            tracks=gb_base.tracks,
            fade_schedule=GearboxFadeSchedule(fade_start_step=None),
            clutch_objective=DELTA_CLUTCH_OBJECTIVE,
        )
        backend = create_backend("torch", precision="fp32", device_map="cpu")

        # 1. forbid_pre_user_soft_tokens=True rejects pre-user logic_prompt in attach_cartridge
        rt_bad = CartridgeRuntimeConfig(
            gearbox=gb_delta,
            gearbox_enabled=True,
            logic_prompt=np.ones((2, 16), dtype=np.float32),
            logic_coeff=1.0,
            forbid_pre_user_soft_tokens=True,
        )
        with self.assertRaisesRegex(ValueError, "forbid_pre_user_soft_tokens"):
            backend.attach_cartridge(model, rt_bad, tokenizer=tok)

        # 2. fade_start_step=None skips ALL self_attn hook registration while keeping splice & non_spec_mask intact
        rt_fast = CartridgeRuntimeConfig(
            gearbox=gb_delta,
            gearbox_enabled=True,
            forbid_pre_user_soft_tokens=True,
        )
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": "Please write a gentle prose reflection."}],
            tokenize=False,
            add_generation_prompt=True,
        )
        raw_ids = tok.encode(prompt, add_special_tokens=False)
        route = backend.probe_gearbox_gate(model, tok, raw_ids, rt_fast, prompt_text=prompt)
        self.assertTrue(route["clutch_active"])
        self.assertEqual(route["clutch_objective"], DELTA_CLUTCH_OBJECTIVE)
        self.assertFalse(route["attn_fade_hooks_installed"])
        self.assertIsNotNone(route["turn_probe_isolation"])
        self.assertEqual(
            route["turn_probe_isolation"]["expected_prefill_tokens"],
            len(raw_ids) + 4,
        )

        decode_toks = [20, 22, 20, 22]
        try:
            backend.attach_cartridge(model, rt_fast, tokenizer=tok, preprobed_gearbox=route)
            for layer in model.model.layers:
                self.assertEqual(len(layer.self_attn._forward_pre_hooks), 0)
                self.assertEqual(len(layer.self_attn._forward_hooks), 0)

            tel_attached = backend.get_last_gearbox_telemetry()
            self.assertFalse(tel_attached["attn_fade_hooks_installed"])
            self.assertEqual(tel_attached["clutch_objective"], DELTA_CLUTCH_OBJECTIVE)

            full_ids = backend.prepare_token_ids_with_prefixes(
                raw_ids, rt_fast, tokenizer=tok, gearbox_route=route
            )
            cache = model.new_cache()
            with torch.no_grad():
                logits_p = model(torch.tensor([full_ids], dtype=torch.long), past_key_value=cache).numpy()
                c_mask = backend._active_state.current_clamp_mask.numpy()
                ns_mask = backend._active_state.current_non_spec_mask.numpy()
                split_idx = route["target_split_idx"]
                np.testing.assert_array_equal(c_mask[0, split_idx : split_idx + 4, 0], np.zeros((4,), dtype=np.float32))
                np.testing.assert_array_equal(ns_mask[0, split_idx : split_idx + 4, 0], np.zeros((4,), dtype=np.float32))
                dec_pt = [
                    model(torch.tensor([[dt]], dtype=torch.long), past_key_value=cache).numpy()
                    for dt in decode_toks
                ]
        finally:
            backend.remove_hooks(model)

        prefill_np, dec_np, _ = _numpy_attn_kv_forward(
            emb,
            layers_w,
            full_ids,
            p_soft=gb_delta.resolve_gear("en").p_soft,
            split_idx=route["target_split_idx"],
            decode_tokens=decode_toks,
            fade_schedule=GearboxFadeSchedule(fade_start_step=None),
        )
        np.testing.assert_allclose(logits_p, prefill_np, atol=1e-5, rtol=1e-5)
        for pt_d, np_d in zip(dec_pt, dec_np):
            np.testing.assert_allclose(pt_d, np_d, atol=1e-5, rtol=1e-5)

        # 3. Overriding with fade_start_step=2 installs self_attn fade hooks as expected
        rt_fade = CartridgeRuntimeConfig(
            gearbox=gb_delta,
            gearbox_enabled=True,
            gearbox_fade_schedule_override=GearboxFadeSchedule(fade_start_step=2),
        )
        try:
            backend.attach_cartridge(model, rt_fade, tokenizer=tok, preprobed_gearbox=route)
            for layer in model.model.layers:
                self.assertEqual(len(layer.self_attn._forward_pre_hooks), 1)
            self.assertEqual(len(model.model.layers[-1].self_attn._forward_hooks), 1)
            self.assertTrue(backend.get_last_gearbox_telemetry()["attn_fade_hooks_installed"])
        finally:
            backend.remove_hooks(model)


@unittest.skipUnless(HAS_MLX_RUNTIME and HAS_TORCH, "MLX Metal + PyTorch required")
class TestGearboxMLXParity(unittest.TestCase):
    def test_mlx_vs_torch_vs_numpy_attn_kv_parity(self):
        import mlx.core as mx
        import torch

        emb, layers_w = _build_attn_toy_weights(d_model=16, num_layers=3, seed=303)
        mlx_model = _make_mlx_attn_toy(emb, layers_w)
        pt_model = _make_torch_attn_toy(emb, layers_w)
        tok = ToyMultilingualChatTokenizer()
        gb = _make_synthetic_gearbox(
            d_model=16,
            dial_layer=0,
            k_soft=4,
            fade_start_step=1,
            fade_biases=(-2.0, -5.0, -10.0, -10000.0),
        )

        mlx_be = create_backend("mlx", precision="8bit")
        pt_be = create_backend("torch", precision="fp32", device_map="cpu")
        rt = CartridgeRuntimeConfig(gearbox=gb, gearbox_enabled=True)

        prompt = tok.apply_chat_template(
            [{"role": "user", "content": "Write a concise prose paragraph."}],
            tokenize=False,
            add_generation_prompt=True,
        )
        raw_ids = tok.encode(prompt, add_special_tokens=False)

        r_mlx = mlx_be.probe_gearbox_gate(mlx_model, tok, raw_ids, rt, prompt_text=prompt)
        r_pt = pt_be.probe_gearbox_gate(pt_model, tok, raw_ids, rt, prompt_text=prompt)
        self.assertAlmostEqual(r_mlx["gate_g"], r_pt["gate_g"], places=5)
        self.assertEqual(r_mlx["lang"], r_pt["lang"])
        self.assertEqual(r_mlx["gear_name"], r_pt["gear_name"])

        full_ids = mlx_be.prepare_token_ids_with_prefixes(raw_ids, rt, tokenizer=tok, gearbox_route=r_mlx)
        p_soft = gb.resolve_gear(r_mlx["lang"]).p_soft
        split_idx = r_mlx["target_split_idx"]
        decode_toks = [20, 22, 20, 22, 20]

        try:
            mlx_be.attach_cartridge(mlx_model, rt, tokenizer=tok, preprobed_gearbox=r_mlx)
            pt_be.attach_cartridge(pt_model, rt, tokenizer=tok, preprobed_gearbox=r_pt)

            mlx_cache = mlx_model.new_cache()
            pt_cache = pt_model.new_cache()

            out_mlx_p = mlx_model(mx.array([full_ids], dtype=mx.int32), cache=mlx_cache)
            mx.eval(out_mlx_p)
            with torch.no_grad():
                out_pt_p = pt_model(
                    torch.tensor([full_ids], dtype=torch.long), past_key_value=pt_cache
                ).numpy()
            np.testing.assert_allclose(np.array(out_mlx_p, dtype=np.float32), out_pt_p, atol=1e-5)

            for dt in decode_toks:
                out_mlx_d = mlx_model(mx.array([[dt]], dtype=mx.int32), cache=mlx_cache)
                mx.eval(out_mlx_d)
                with torch.no_grad():
                    out_pt_d = pt_model(
                        torch.tensor([[dt]], dtype=torch.long), past_key_value=pt_cache
                    ).numpy()
                np.testing.assert_allclose(np.array(out_mlx_d, dtype=np.float32), out_pt_d, atol=1e-5)
        finally:
            mlx_be.remove_hooks(mlx_model)
            pt_be.remove_hooks(pt_model)

    def test_mlx_zero_attn_hook_fastpath_and_fade_override(self):
        import mlx.core as mx
        import torch

        emb, layers_w = _build_attn_toy_weights(d_model=16, num_layers=3, seed=505)
        mlx_model = _make_mlx_attn_toy(emb, layers_w)
        pt_model = _make_torch_attn_toy(emb, layers_w)
        tok = ToyMultilingualChatTokenizer()
        gb_base = _make_synthetic_gearbox(d_model=16, dial_layer=0, k_soft=4, fade_start_step=None)
        gb_delta = GearboxRuntimeConfig(
            gearbox_id="mlx_delta_fastpath",
            format_id=GEARBOX_CLUTCH_FORMAT_ID,
            model_repo="Qwen/Qwen3-8B",
            tracks=gb_base.tracks,
            fade_schedule=GearboxFadeSchedule(fade_start_step=None),
            clutch_objective=DELTA_CLUTCH_OBJECTIVE,
        )

        mlx_be = create_backend("mlx", precision="8bit")
        pt_be = create_backend("torch", precision="fp32", device_map="cpu")

        # 1. forbid_pre_user_soft_tokens=True rejects pre-user logic_prompt on MLX
        rt_bad = CartridgeRuntimeConfig(
            gearbox=gb_delta,
            gearbox_enabled=True,
            logic_prompt=np.ones((2, 16), dtype=np.float32),
            logic_coeff=1.0,
            forbid_pre_user_soft_tokens=True,
        )
        with self.assertRaisesRegex(ValueError, "forbid_pre_user_soft_tokens"):
            mlx_be.attach_cartridge(mlx_model, rt_bad, tokenizer=tok)

        # 2. fade_start_step=None skips ALL self_attn class monkey-patching on MLX
        rt_fast = CartridgeRuntimeConfig(
            gearbox=gb_delta,
            gearbox_enabled=True,
            forbid_pre_user_soft_tokens=True,
        )
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": "Write a calm prose piece."}],
            tokenize=False,
            add_generation_prompt=True,
        )
        raw_ids = tok.encode(prompt, add_special_tokens=False)
        r_mlx = mlx_be.probe_gearbox_gate(mlx_model, tok, raw_ids, rt_fast, prompt_text=prompt)
        r_pt = pt_be.probe_gearbox_gate(pt_model, tok, raw_ids, rt_fast, prompt_text=prompt)
        self.assertTrue(r_mlx["clutch_active"])
        self.assertEqual(r_mlx["clutch_objective"], DELTA_CLUTCH_OBJECTIVE)
        full_ids = mlx_be.prepare_token_ids_with_prefixes(raw_ids, rt_fast, tokenizer=tok, gearbox_route=r_mlx)
        split_idx = r_mlx["target_split_idx"]
        decode_toks = [20, 22, 20]

        try:
            mlx_be.attach_cartridge(mlx_model, rt_fast, tokenizer=tok, preprobed_gearbox=r_mlx)
            pt_be.attach_cartridge(pt_model, rt_fast, tokenizer=tok, preprobed_gearbox=r_pt)

            for layer in mlx_model.model.layers:
                self.assertFalse(hasattr(type(layer.self_attn), "_original_call"))
                self.assertIsNone(getattr(layer.self_attn, "_gearbox_state", None))
            self.assertFalse(mlx_be.get_last_gearbox_telemetry()["attn_fade_hooks_installed"])

            mlx_cache = mlx_model.new_cache()
            pt_cache = pt_model.new_cache()
            out_mlx_p = mlx_model(mx.array([full_ids], dtype=mx.int32), cache=mlx_cache)
            mx.eval(out_mlx_p)
            c_mask = np.array(mlx_be._active_state.current_clamp_mask, dtype=np.float32)
            ns_mask = np.array(mlx_be._active_state.current_non_spec_mask, dtype=np.float32)
            np.testing.assert_array_equal(c_mask[0, split_idx : split_idx + 4, 0], np.zeros((4,), dtype=np.float32))
            np.testing.assert_array_equal(ns_mask[0, split_idx : split_idx + 4, 0], np.zeros((4,), dtype=np.float32))
            with torch.no_grad():
                out_pt_p = pt_model(
                    torch.tensor([full_ids], dtype=torch.long), past_key_value=pt_cache
                ).numpy()
            np.testing.assert_allclose(np.array(out_mlx_p, dtype=np.float32), out_pt_p, atol=1e-5)

            for dt in decode_toks:
                out_mlx_d = mlx_model(mx.array([[dt]], dtype=mx.int32), cache=mlx_cache)
                mx.eval(out_mlx_d)
                with torch.no_grad():
                    out_pt_d = pt_model(
                        torch.tensor([[dt]], dtype=torch.long), past_key_value=pt_cache
                    ).numpy()
                np.testing.assert_allclose(np.array(out_mlx_d, dtype=np.float32), out_pt_d, atol=1e-5)
        finally:
            mlx_be.remove_hooks(mlx_model)
            pt_be.remove_hooks(pt_model)

        # 3. Overriding fade_start_step=2 DOES install self_attn hooks on MLX
        rt_fade = CartridgeRuntimeConfig(
            gearbox=gb_delta,
            gearbox_enabled=True,
            gearbox_fade_schedule_override=GearboxFadeSchedule(fade_start_step=2),
        )
        try:
            mlx_be.attach_cartridge(mlx_model, rt_fade, tokenizer=tok, preprobed_gearbox=r_mlx)
            self.assertTrue(any(hasattr(type(l.self_attn), "_original_call") for l in mlx_model.model.layers))
            self.assertTrue(mlx_be.get_last_gearbox_telemetry()["attn_fade_hooks_installed"])
        finally:
            mlx_be.remove_hooks(mlx_model)


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestGearboxPlayCLIAndREPL(unittest.TestCase):
    def test_player_standalone_cli_and_repl(self):
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--gearbox",
                "/tmp/gearbox_v2.safetensors",
                "--gearbox_lang",
                "fr",
                "--gearbox_fade_start",
                "32",
            ]
        )
        self.assertEqual(args.gearbox, "/tmp/gearbox_v2.safetensors")
        self.assertFalse(hasattr(args, "gear"))
        self.assertEqual(args.gearbox_lang, "fr")
        self.assertEqual(args.gearbox_fade_start, 32)
        self.assertFalse(args.no_gearbox)
        with redirect_stdout(io.StringIO()):
            with patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(["--gear", "P_prose"])

        emb, layers_w = _build_attn_toy_weights(d_model=16, num_layers=3)
        model = _make_torch_attn_toy(emb, layers_w)
        tok = ToyMultilingualChatTokenizer()
        gb = _make_synthetic_gearbox(
            langs=("en", "fr", "ja", "zh"),
            fade_start_step=2,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            st_path, _ = save_gearbox_v2_safetensors(
                os.path.join(tmpdir, "qwen3_8b_gearbox_v2.safetensors"), gb
            )
            player = CartridgePlayer(
                model=model,
                tokenizer=tok,
                backend="torch",
                precision="fp32",
                instruct_mode="true",
                gearbox_path=st_path,
                max_tokens=4,
                temperature=0.0,
                quiet=True,
            )
            self.assertIsNone(player.cartridge)
            self.assertIn("Gearbox v2 Standalone Active", player.format_cartridge_info())

            # Prose French prompt routes to fr/P_prose
            _ = player.generate("Pourquoi le ciel est-il bleu en été ?")
            tel_fr = player.get_last_gearbox_telemetry()
            self.assertTrue(tel_fr["enabled"])
            self.assertEqual(tel_fr["lang"], "fr")
            self.assertEqual(tel_fr["gear_name"], "P_prose")
            self.assertTrue(tel_fr["clutch_active"])
            self.assertGreater(tel_fr["gate_g"], 0.5)

            # Configure fade start programmatically (single canonical P_prose clutch)
            self.assertFalse(hasattr(player, "set_gearbox_gear"))
            player.set_gearbox_fade_start(1)
            _ = player.generate("Please tell me a story about the sea.")
            tel_en = player.get_last_gearbox_telemetry()
            self.assertEqual(tel_en["lang"], "en")
            self.assertEqual(tel_en["gear_name"], CANONICAL_GEARBOX_CLUTCH_NAME)
            self.assertEqual(tel_en["fade_start_step"], 1)
            self.assertGreaterEqual(tel_en["fade_steps_applied"], 1)

            # Non-chat raw prompt short-circuits cleanly
            _ = player.generate("Please tell me a story.", raw_prompt=True)
            tel_raw = player.get_last_gearbox_telemetry()
            self.assertTrue(tel_raw["short_circuited"])
            self.assertFalse(tel_raw["clutch_active"])

            # REPL /gearbox commands smoke test
            buf = io.StringIO()
            with patch(
                "builtins.input",
                side_effect=[
                    "/gearbox stats",
                    "/gearbox lang ja",
                    "/gearbox fade 48",
                    "/gearbox off",
                    "/gearbox on",
                    "/exit",
                ],
            ):
                with redirect_stdout(buf):
                    player.chat_loop()
            out_txt = buf.getvalue()
            self.assertIn("Gearbox v2", out_txt)
            self.assertIn("clutch=['P_prose']", out_txt)
            self.assertIn("lang set to ja", out_txt)
            self.assertIn("fade_start set to 48", out_txt)
            self.assertIn("Gearbox v2 set to OFF", out_txt)
            self.assertIn("Gearbox v2 set to ON", out_txt)

            player.unmount_gearbox()
            self.assertIn("No Cartridge currently loaded", player.format_cartridge_info())

            # Reset REPL overrides before mounting standalone delta gearbox
            player.set_gearbox_lang(None)
            player.reset_gearbox_fade_start()
            gb_delta_base = _make_synthetic_gearbox(langs=("en", "zh"), fade_start_step=None)
            gb_delta = GearboxRuntimeConfig(
                gearbox_id="qwen3_8b_gearbox_v2_delta",
                format_id=GEARBOX_CLUTCH_FORMAT_ID,
                model_repo="Qwen/Qwen3-8B",
                tracks=gb_delta_base.tracks,
                fade_schedule=GearboxFadeSchedule(fade_start_step=None),
                clutch_objective=DELTA_CLUTCH_OBJECTIVE,
            )
            player.mount_gearbox(gb_delta)
            info_str = player.format_cartridge_info()
            self.assertIn("objective=pure_format_delta", info_str)

            # Verify /gearbox stats displays objective=pure_format_delta
            buf_delta = io.StringIO()
            with redirect_stdout(buf_delta):
                player._print_gearbox_status()
            self.assertIn("objective=pure_format_delta", buf_delta.getvalue())

            # Multi-turn generation checks turn_probe_isolation + zero fade hooks
            msgs_delta = [
                {"role": "user", "content": "TTTT"},
                {"role": "assistant", "content": "TTTT"},
                {"role": "user", "content": "Please write a calm prose essay."},
            ]
            rendered_delta = player._format_instruct_messages(msgs_delta)
            raw_delta_ids = tok.encode(rendered_delta, add_special_tokens=False)
            _ = player.generate("Please write a calm prose essay.", messages=msgs_delta)
            tel_delta = player.get_last_gearbox_telemetry()
            self.assertEqual(tel_delta["clutch_objective"], DELTA_CLUTCH_OBJECTIVE)
            self.assertFalse(tel_delta["attn_fade_hooks_installed"])
            self.assertIsNotNone(tel_delta["turn_probe_isolation"])
            iso_tel = TurnProbeIsolationSpec.from_dict(tel_delta["turn_probe_isolation"])
            self.assertEqual(
                iso_tel.expected_prefill_tokens,
                len(raw_delta_ids) + gb_delta.resolve_gear("en").k_soft,
            )
            self.assertEqual(iso_tel.gearbox_tokens, gb_delta.resolve_gear("en").k_soft)
            self.assertIn(
                "Please write a calm prose essay.",
                tok.decode(raw_delta_ids[iso_tel.user_probe_span[0] : iso_tel.user_probe_span[1]], skip_special_tokens=False),
            )

            # Legacy v2.0 logic_prompt + Gearbox shifts turn_probe_isolation expected_prefill_tokens
            logic_rt = CartridgeRuntimeConfig(
                name="LegacyLogicWithGb",
                version="2.0",
                logic_prompt=np.ones((2, 16), dtype=np.float32),
                logic_coeff=1.0,
                forbid_pre_user_soft_tokens=False,
            )
            player.load_cartridge(logic_rt)
            _ = player.generate("Please write a calm prose essay.", messages=msgs_delta)
            tel_logic = player.get_last_gearbox_telemetry()
            iso_logic = TurnProbeIsolationSpec.from_dict(tel_logic["turn_probe_isolation"])
            self.assertEqual(
                iso_logic.expected_prefill_tokens,
                len(raw_delta_ids) + gb_delta.resolve_gear("en").k_soft + 2,
            )


class TestGearboxPersonPresetsRegistry(unittest.TestCase):
    EXPECTED_PRESET_OBJECTIVES = {
        "0p_format": DELTA_CLUTCH_OBJECTIVE,
        "0p_crisp_terse_t84": DELTA_CLUTCH_OBJECTIVE,
        "0p_crisp_balanced_t144": DELTA_CLUTCH_OBJECTIVE,
        "1p_embodied": EMBODIED_CLUTCH_OBJECTIVE,
        "3p_narrator": NARRATOR_3P_CLUTCH_OBJECTIVE,
        "2p_direct": DIRECT_2P_CLUTCH_OBJECTIVE,
    }

    def test_production_presets_manifest_checksums_and_loading(self):
        manifest_path = os.path.join(_REPO_ROOT, "chassis", "presets", "presets_manifest.json")
        self.assertTrue(os.path.isfile(manifest_path))
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.assertEqual(manifest.get("preset_order"), list(GEARBOX_PERSON_PRESETS))
        presets_sec = manifest.get("presets")
        self.assertIsInstance(presets_sec, dict)
        self.assertEqual(set(presets_sec.keys()), set(self.EXPECTED_PRESET_OBJECTIVES.keys()))

        for preset_id, expected_obj in self.EXPECTED_PRESET_OBJECTIVES.items():
            entry = presets_sec[preset_id]
            artifacts = entry["artifacts"]
            st_path = os.path.join(_REPO_ROOT, artifacts["safetensors_path"])
            cfg_path = os.path.join(_REPO_ROOT, artifacts["config_json_path"])
            self.assertTrue(os.path.isfile(st_path), f"Missing preset safetensors: {st_path}")
            self.assertTrue(os.path.isfile(cfg_path), f"Missing preset config: {cfg_path}")

            self.assertEqual(os.path.getsize(st_path), int(artifacts["size_bytes"]))
            h = hashlib.sha256()
            with open(st_path, "rb") as sf:
                for chunk in iter(lambda: sf.read(65536), b""):
                    h.update(chunk)
            self.assertEqual(h.hexdigest(), artifacts["sha256"])

            gb = load_gearbox_v2_safetensors(st_path)
            self.assertEqual(gb.format_id, GEARBOX_CLUTCH_FORMAT_ID)
            self.assertIsNone(gb.fade_schedule.fade_start_step)
            self.assertEqual(gb.langs, ["en", "fr", "ja", "zh"])
            self.assertEqual(gb.d_model, 4096)
            self.assertEqual(gb.clutch_objective, expected_obj)
            for lang in ("en", "fr", "ja", "zh"):
                self.assertEqual(gb.available_gears(lang), [CANONICAL_GEARBOX_CLUTCH_NAME])
                g_entry = gb.resolve_gear(lang)
                self.assertEqual(g_entry.gear_name, CANONICAL_GEARBOX_CLUTCH_NAME)
                self.assertEqual(g_entry.k_soft, 16)
                self.assertEqual(g_entry.d_model, 4096)

    def test_legal_clutch_objectives_roundtrip_and_reject_invalid(self):
        self.assertIn(EMBODIED_CLUTCH_OBJECTIVE, LEGAL_CLUTCH_OBJECTIVES)
        self.assertIn(DIALOGUE_1P_CLUTCH_OBJECTIVE, LEGAL_CLUTCH_OBJECTIVES)
        self.assertIn(NARRATOR_3P_CLUTCH_OBJECTIVE, LEGAL_CLUTCH_OBJECTIVES)
        self.assertIn(DIRECT_2P_CLUTCH_OBJECTIVE, LEGAL_CLUTCH_OBJECTIVES)

        base_gb = _make_synthetic_gearbox(langs=("en", "zh"), fade_start_step=None)
        with self.assertRaises(ValueError):
            GearboxRuntimeConfig(
                gearbox_id="bad_obj",
                format_id=GEARBOX_CLUTCH_FORMAT_ID,
                tracks=base_gb.tracks,
                clutch_objective="unsupported_objective",
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            for obj in (
                EMBODIED_CLUTCH_OBJECTIVE,
                DIALOGUE_1P_CLUTCH_OBJECTIVE,
                NARRATOR_3P_CLUTCH_OBJECTIVE,
                DIRECT_2P_CLUTCH_OBJECTIVE,
            ):
                gb_obj = GearboxRuntimeConfig(
                    gearbox_id=f"gb_{obj}",
                    format_id=GEARBOX_CLUTCH_FORMAT_ID,
                    tracks=base_gb.tracks,
                    fade_schedule=GearboxFadeSchedule(fade_start_step=None),
                    clutch_objective=obj,
                )
                out_st, _ = save_gearbox_v2_safetensors(
                    os.path.join(tmpdir, f"{obj}.safetensors"), gb_obj
                )
                reloaded = load_gearbox_v2_safetensors(out_st)
                self.assertEqual(reloaded.clutch_objective, obj)
                self.assertIsNone(reloaded.fade_schedule.fade_start_step)

    def test_config_yaml_registry_and_resolution_errors(self):
        cfg_path = os.path.join(_REPO_ROOT, "pipeline", "config.yaml")
        cfg = load_pipeline_config(cfg_path)
        chassis = cfg["chassis"]
        self.assertEqual(
            chassis["default_gearbox_by_model"]["qwen3-8b"],
            "chassis/qwen3_8b_gearbox_v2_delta.safetensors",
        )
        presets_qwen = chassis["gearbox_presets_by_model"]["qwen3-8b"]
        self.assertEqual(set(presets_qwen.keys()), set(GEARBOX_PERSON_PRESETS))

        for preset_id in GEARBOX_PERSON_PRESETS:
            for model_hint in ("Qwen/Qwen3-8B", "Qwen/Qwen3-8B-8bit", "qwen3-8b"):
                resolved = _resolve_chassis_gearbox_preset_path(
                    model_hint, preset_id, config_path=cfg_path
                )
                self.assertTrue(os.path.isfile(resolved))
                self.assertTrue(resolved.endswith(f"qwen3_8b_clutch_{preset_id}.safetensors"))

        with self.assertRaisesRegex(ValueError, "Unknown Gearbox preset"):
            _resolve_chassis_gearbox_preset_path("Qwen/Qwen3-8B", "9p_unknown", config_path=cfg_path)
        with self.assertRaisesRegex(ValueError, "No Gearbox person presets registered"):
            _resolve_chassis_gearbox_preset_path("meta-llama/Llama-3-8B", "0p_format", config_path=cfg_path)
        with self.assertRaises(FileNotFoundError):
            _resolve_chassis_gearbox_preset_path(
                "Qwen/Qwen3-8B", "0p_format", config_path="/tmp/nonexistent_cfg_031.yaml"
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_cfg = os.path.join(tmpdir, "bad_presets.yaml")
            with open(bad_cfg, "w", encoding="utf-8") as f:
                f.write(
                    "chassis:\n"
                    "  gearbox_presets_by_model:\n"
                    "    qwen3-8b:\n"
                    f"      0p_format: \"{os.path.join(tmpdir, 'missing.safetensors')}\"\n"
                )
            with self.assertRaises(FileNotFoundError):
                _resolve_chassis_gearbox_preset_path("Qwen/Qwen3-8B", "0p_format", config_path=bad_cfg)


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestGearboxPersonPresetsPlayerAndREPL(unittest.TestCase):
    def _write_synthetic_preset_config(self, tmpdir: str):
        preset_specs = {
            "0p_format": DELTA_CLUTCH_OBJECTIVE,
            "1p_embodied": EMBODIED_CLUTCH_OBJECTIVE,
            "3p_narrator": NARRATOR_3P_CLUTCH_OBJECTIVE,
            "2p_direct": DIRECT_2P_CLUTCH_OBJECTIVE,
        }
        base_gb = _make_synthetic_gearbox(
            d_model=16, langs=("en", "fr", "ja", "zh"), fade_start_step=None
        )
        preset_paths = {}
        for idx, (pid, obj) in enumerate(preset_specs.items()):
            gb_p = GearboxRuntimeConfig(
                gearbox_id=f"toy_preset_{pid}",
                format_id=GEARBOX_CLUTCH_FORMAT_ID,
                model_repo="Qwen/Qwen3-8B",
                tracks=base_gb.tracks,
                fade_schedule=GearboxFadeSchedule(fade_start_step=None),
                clutch_objective=obj,
            )
            # Differentiate p_soft slightly per preset to confirm hot-swap replaces weights
            for lang in gb_p.langs:
                gb_p.tracks[lang].gears[CANONICAL_GEARBOX_CLUTCH_NAME].p_soft = (
                    gb_p.tracks[lang].gears[CANONICAL_GEARBOX_CLUTCH_NAME].p_soft + (idx + 1) * 0.01
                )
            st_path, _ = save_gearbox_v2_safetensors(
                os.path.join(tmpdir, f"qwen3_8b_clutch_{pid}.safetensors"), gb_p
            )
            preset_paths[pid] = st_path

        cfg_path = os.path.join(tmpdir, "config_presets.yaml")
        with open(cfg_path, "w", encoding="utf-8") as f:
            f.write(
                "forge:\n"
                "  default_model: \"Qwen/Qwen3-8B\"\n"
                "chassis:\n"
                "  default_gearbox_by_model:\n"
                f"    qwen3-8b: \"{preset_paths['0p_format']}\"\n"
                "  gearbox_presets_by_model:\n"
                "    qwen3-8b:\n"
                f"      0p_format: \"{preset_paths['0p_format']}\"\n"
                f"      1p_embodied: \"{preset_paths['1p_embodied']}\"\n"
                f"      3p_narrator: \"{preset_paths['3p_narrator']}\"\n"
                f"      2p_direct: \"{preset_paths['2p_direct']}\"\n"
            )
        return cfg_path, preset_paths

    def test_cli_mutual_exclusion_and_standalone_preset_arg(self):
        parser = build_arg_parser()
        args = parser.parse_args(["--gearbox_preset", "1p_embodied"])
        self.assertEqual(args.gearbox_preset, "1p_embodied")

        with redirect_stdout(io.StringIO()):
            with patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(["--gearbox_preset", "invalid_preset"])
                with self.assertRaises(SystemExit):
                    play_cli.main(
                        ["--gearbox", "/tmp/a.safetensors", "--gearbox_preset", "0p_format"]
                    )

        with patch.object(play_cli, "CartridgePlayer") as mock_player_cls:
            mock_player_cls.return_value.chat_loop.return_value = None
            play_cli.main(["--gearbox_preset", "1p_embodied"])
            mock_player_cls.assert_called_once()
            _, call_kwargs = mock_player_cls.call_args
            self.assertEqual(call_kwargs["gearbox_preset"], "1p_embodied")
            self.assertIsNone(call_kwargs["gearbox_path"])

    def test_player_standalone_preset_valuetree_warning_and_repl_hotswap(self):
        emb, layers_w = _build_attn_toy_weights(d_model=16, num_layers=3)
        model = _make_torch_attn_toy(emb, layers_w)
        tok = ToyMultilingualChatTokenizer()

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path, preset_paths = self._write_synthetic_preset_config(tmpdir)

            # Mutual exclusion in CartridgePlayer
            with self.assertRaisesRegex(ValueError, "gearbox_preset"):
                CartridgePlayer(
                    model=model,
                    tokenizer=tok,
                    backend="torch",
                    precision="fp32",
                    gearbox_path=preset_paths["0p_format"],
                    gearbox_preset="1p_embodied",
                    config_path=cfg_path,
                    quiet=True,
                )

            # Standalone CartridgePlayer(..., gearbox_preset="1p_embodied") without model_path or cartridge
            player = CartridgePlayer(
                model=model,
                tokenizer=tok,
                backend="torch",
                precision="fp32",
                instruct_mode="true",
                gearbox_preset="1p_embodied",
                config_path=cfg_path,
                max_tokens=4,
                temperature=0.0,
                quiet=True,
            )
            self.assertEqual(player.gearbox_preset, "1p_embodied")
            self.assertEqual(player._gearbox_cfg.clutch_objective, EMBODIED_CLUTCH_OBJECTIVE)
            self.assertEqual(player.model_path, "Qwen/Qwen3-8B")
            _ = player.generate("Please tell me a story about the sea.")
            tel = player.get_last_gearbox_telemetry()
            self.assertEqual(tel["clutch_objective"], EMBODIED_CLUTCH_OBJECTIVE)
            self.assertEqual(tel["gear_name"], CANONICAL_GEARBOX_CLUTCH_NAME)

            # ValueTree ab7 non-intrusive warning when 1p_* preset coexists with ValueTree ab7 Slot 3
            vt_cart_meta = CartridgeRuntimeConfig(
                name="VTAb7Card",
                version="2.6",
                base_model="Qwen/Qwen3-8B",
                attitude_meta={"enabled": True, "steering_mode": "ValueTree_ab7"},
                manifest={"attitude": {"enabled": True, "steering_mode": "ValueTree_ab7"}},
            )
            buf_warn = io.StringIO()
            with redirect_stdout(buf_warn):
                player_vt = CartridgePlayer(
                    model=model,
                    tokenizer=tok,
                    backend="torch",
                    precision="fp32",
                    instruct_mode="true",
                    cartridge=vt_cart_meta,
                    gearbox_preset="1p_embodied",
                    config_path=cfg_path,
                    max_tokens=4,
                    temperature=0.0,
                    quiet=True,
                )
            warn_txt = buf_warn.getvalue()
            self.assertIn("0p_format", warn_txt)
            self.assertIn("ab7", warn_txt.lower())

            # Switching to 0p_format produces NO ValueTree ab7 warning
            buf_no_warn = io.StringIO()
            with redirect_stdout(buf_no_warn):
                player_vt.select_gearbox_preset("0p_format")
            self.assertEqual(buf_no_warn.getvalue().strip(), "")
            self.assertEqual(player_vt.gearbox_preset, "0p_format")

            # Compiled attitude_pack also triggers warning on select_gearbox_preset("1p_embodied")
            vt_cart_compiled = CartridgeRuntimeConfig(
                name="VTCompiledCard",
                version="2.6",
                base_model="Qwen/Qwen3-8B",
                attitude_pack=AttitudeSceneReplyPack(
                    pack_id="vt_ab7_pack",
                    book_title="TestBook",
                    compiled=True,
                ),
                attitude_pack_enabled=True,
            )
            player_vt.load_cartridge(vt_cart_compiled)
            buf_warn2 = io.StringIO()
            with redirect_stdout(buf_warn2):
                player_vt.select_gearbox_preset("1p_embodied")
            self.assertIn("0p_format", buf_warn2.getvalue())

            # REPL hot-swap via /gearbox preset <name>, /gearbox_preset <name>, /gearbox preset
            reset_calls = []
            orig_reset = player.backend.reset_gearbox_state

            def _tracked_reset():
                reset_calls.append(1)
                return orig_reset()

            buf_repl = io.StringIO()
            with patch.object(player.backend, "reset_gearbox_state", side_effect=_tracked_reset):
                with patch(
                    "builtins.input",
                    side_effect=[
                        "/gearbox preset",
                        "/gearbox preset 3p_narrator",
                        "/gearbox_preset 2p_direct",
                        "/gearbox stats",
                        "/exit",
                    ],
                ):
                    with redirect_stdout(buf_repl):
                        player.chat_loop()

            repl_out = buf_repl.getvalue()
            self.assertIn("Available Gearbox presets", repl_out)
            self.assertIn("Switched Gearbox v2 preset to '3p_narrator'", repl_out)
            self.assertIn("Switched Gearbox v2 preset to '2p_direct'", repl_out)
            self.assertIn("preset=2p_direct", repl_out)
            self.assertEqual(player.gearbox_preset, "2p_direct")
            self.assertEqual(player._gearbox_cfg.clutch_objective, DIRECT_2P_CLUTCH_OBJECTIVE)
            self.assertEqual(player._gearbox_cfg.available_gears(), [CANONICAL_GEARBOX_CLUTCH_NAME])
            self.assertEqual(len(reset_calls), 2)

            # Custom mount_gearbox and unmount_gearbox clear gearbox_preset
            player.mount_gearbox(preset_paths["0p_format"])
            self.assertIsNone(player.gearbox_preset)
            player.select_gearbox_preset("1p_embodied")
            self.assertEqual(player.gearbox_preset, "1p_embodied")
            player.unmount_gearbox()
            self.assertIsNone(player.gearbox_preset)


if __name__ == "__main__":
    unittest.main()
