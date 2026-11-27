"""
Two-Stage Single-Model Top-128 KL Distillation Logic Trainer (`pipeline/logic_trainer.py`).

[ARCHITECTURAL UPGRADE & BUG FIX - Symmetric Dual-Backend In-Manifold KL Distillation]
1. Problem fixed: Legacy `logic_trainer.py` was MLX-only, initialized `soft_prompt` via out-of-manifold
   `N(0, 0.02)` noise (far from the base model's natural lexical embedding norm radius `r_0`), and
   trained via hard Cross-Entropy on short `Premise -> Conclusion` pairs laden with source-book proper
   nouns, causing unstable optimization, norm drift, and proper-noun overfitting. In addition, default
   `AdamW` decoupled `weight_decay` (`0.01` toward origin `0`) and `(T ** 2)`-amplified KL gradients
   allowed individual soft tokens to stretch radially (`~2x r_0`) under aggressive learning rates.
2. Method / logic used:
   - Implements symmetric dual-backend execution (`--backend {auto,mlx,torch}` with adaptive
     `--precision {auto,bf16,fp16,8bit,4bit,fp32}`) and decoupled `--stage {cache,train,all}`.
   - **Stage A (`run_stage_a_teacher_cache`)**: Frozen Teacher answers open-ended everyday dilemmas
     under a proper-noun-free worldview System Prompt `C_worldview`, then executes a single gradient-free
     forward pass per sample to cache shifted answer-token Top-K (`default 128`) `float16` logits and
     `int32` token IDs into a compact cross-platform `.npz` archive (`teacher_topk_cache.npz`).
   - **Stage B (`run_stage_b_student_train`)**: Initializes `soft_prompt` directly on the base model's
     vocabulary L2 sphere (`r_0 = mean(||W_emb[i]||_2)`, supporting quantized MLX embeddings via
     `mx.dequantize`), swaps `embed_tokens` cleanly via `set_embed_tokens` (`PrefixEmbedMLX` with
     `as_linear` tied-weight forwarding + `@mx.compile`, or `PrefixEmbedTorch` with `float32` master
     parameter + dtype casting + optional `gradient_checkpointing`), optimizes temperature-scaled
     Top-K Forward KL + norm manifold anchor regularization (`L = L_KL + lambda_norm * mean((||p_t||_2 - r_0)^2)`)
     with `AdamW(..., weight_decay=0.0)` and spherical-shell trust-region projection (`[(1 - band)*r_0, (1 + band)*r_0]`),
     and exports framework-agnostic `logic_prompt.safetensors` (`float32`) + `manifest.json`.
3. Caveats for subsequent development:
   - Always restore `orig_embed` via `set_embed_tokens(model, orig_embed)` inside `finally` blocks.
   - Keep `weight_decay=0.0` on `AdamW` when optimizing on a non-zero manifold sphere `r_0 > 0`.
   - `teacher_topk_cache.npz` uses pure numeric/UTF-8 byte arrays (`allow_pickle=False`) so caches
     generated on Apple MLX and Google Colab PyTorch/CUDA are 100% interchangeable.
"""

import argparse
import json
import logging
import os
import re
import sys
from functools import partial
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from safetensors.numpy import save_file as save_safetensors_numpy
from tqdm import tqdm

if os.getcwd() not in sys.path:
    sys.path.append(os.getcwd())

from pipeline.backends import (
    CartridgeBackend,
    create_backend,
    get_embed_tokens,
    get_special_token_ids,
    resolve_backend_name,
    set_embed_tokens,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("train_logic")

WORLDVIEW_TEACHER_SYSTEM_TEMPLATE = """You are a thoughtful, empathetic philosophical interlocutor.
Respond naturally in {language} to the user's everyday life question or dilemma through the lens of the core worldview principles below.

Core Worldview Principles:
{worldview_summary}

Strict Guidelines:
1. Internalize these principles as your natural way of seeing relationships, time, responsibility, and inner meaning—do NOT mechanically recite numbered rules.
2. NEVER mention source-book character names, planet codes, fairy-tale props, or book titles (e.g., do NOT say "Little Prince", "小王子", "玫瑰", "狐狸", "B612", "猴面包树").
3. Keep the response warm, grounded in modern everyday human experience, concise (2-5 sentences), and strictly in {language}."""


def build_worldview_summary_from_data(logic_data: Dict[str, Any]) -> str:
    """Extract `worldview_summary` or auto-distill core laws from `logic_data['data']`."""
    explicit = str(logic_data.get("worldview_summary", "")).strip()
    if explicit:
        return explicit

    chains = logic_data.get("data", [])
    bullets: List[str] = []
    if isinstance(chains, list):
        for item in chains[:15]:
            if not isinstance(item, dict):
                continue
            conclusion = str(item.get("conclusion", "")).strip()
            reason = str(item.get("reason", "")).strip()
            if conclusion:
                line = f"- {conclusion}" + (f" ({reason})" if reason else "")
            elif item.get("target"):
                line = f"- {str(item['target']).strip()}"
            else:
                continue
            if line not in bullets:
                bullets.append(line)
    if bullets:
        return "\n".join(bullets)
    return "Focus on invisible inner meaning, sincere relational commitment, patience, and responsibility."


def build_worldview_system_prompt(
    logic_data: Dict[str, Any],
    language: str = "Simplified Chinese",
) -> str:
    """Build `C_worldview` System Prompt instructing de-named philosophical responses in `language`."""
    summary = build_worldview_summary_from_data(logic_data)
    return WORLDVIEW_TEACHER_SYSTEM_TEMPLATE.format(
        language=language,
        worldview_summary=summary,
    )


def extract_questions_from_logic_data(logic_data: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Obtain `{q_k}` items from `logic_data["daily_questions"]`, falling back automatically to
    converting `logic_data["data"]` premises/prompts into open questions for legacy JSON files.
    """
    raw_daily = logic_data.get("daily_questions")
    results: List[Dict[str, str]] = []
    if isinstance(raw_daily, list) and raw_daily:
        for entry in raw_daily:
            if isinstance(entry, str) and entry.strip():
                results.append({"question": entry.strip()})
            elif isinstance(entry, dict) and str(entry.get("question", "")).strip():
                rec: Dict[str, str] = {"question": str(entry["question"]).strip()}
                if str(entry.get("answer", "")).strip():
                    rec["answer"] = str(entry["answer"]).strip()
                if str(entry.get("law_ref", "")).strip():
                    rec["law_ref"] = str(entry["law_ref"]).strip()
                results.append(rec)
        if results:
            return results

    # Fallback: convert legacy `logic_data["data"]` records out of the box
    lang = str(logic_data.get("meta", {}).get("language", "Simplified Chinese"))
    is_zh = "chinese" in lang.lower() or "zh" in lang.lower()
    raw_data = logic_data.get("data", [])
    if isinstance(raw_data, list):
        for item in raw_data:
            if not isinstance(item, dict):
                continue
            if "prompt" in item and str(item["prompt"]).strip():
                q_str = str(item["prompt"]).strip()
                rec = {"question": q_str}
                if str(item.get("target", "")).strip():
                    rec["answer"] = str(item["target"]).strip()
                results.append(rec)
            elif "premise" in item and str(item["premise"]).strip():
                premise = str(item["premise"]).strip()
                conclusion = str(item.get("conclusion", "")).strip()
                reason = str(item.get("reason", "")).strip()
                if is_zh:
                    q_str = f"在日常生活中，当我们面对“{premise}”这样的处境时，应该如何理解真正重要的价值并做出选择？"
                else:
                    q_str = (
                        f"In everyday life, when facing a situation like '{premise}', "
                        f"how should we reflect on what truly matters and respond?"
                    )
                rec = {"question": q_str}
                if conclusion and not raw_daily:
                    rec["law_ref"] = f"{conclusion} {reason}".strip()
                results.append(rec)
    return results


def format_teacher_and_student_prompts(
    tokenizer: Any,
    worldview_system_prompt: str,
    question: str,
) -> Tuple[str, str, bool]:
    """
    Format `(teacher_prompt_with_worldview, student_prompt_without_worldview, used_chat_template)`.
    Uses `tokenizer.apply_chat_template` when available (disabling `<think>` blocks on Qwen3/3.5 if
    supported), falling back cleanly to structured plain chat format for base/toy tokenizers.
    """
    has_template = (
        hasattr(tokenizer, "apply_chat_template")
        and callable(tokenizer.apply_chat_template)
        and bool(getattr(tokenizer, "chat_template", None))
    )
    if has_template:
        teacher_msgs = [
            {"role": "system", "content": worldview_system_prompt},
            {"role": "user", "content": question},
        ]
        student_msgs = [
            {"role": "user", "content": question},
        ]
        try:
            t_str = tokenizer.apply_chat_template(
                teacher_msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            s_str = tokenizer.apply_chat_template(
                student_msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return str(t_str), str(s_str), True
        except TypeError:
            try:
                t_str = tokenizer.apply_chat_template(
                    teacher_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                s_str = tokenizer.apply_chat_template(
                    student_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                return str(t_str), str(s_str), True
            except Exception:
                pass

    t_plain = f"System: {worldview_system_prompt}\nUser: {question}\nAssistant: "
    s_plain = f"User: {question}\nAssistant: "
    return t_plain, s_plain, False


def encode_prompt_and_answer_ids(
    tokenizer: Any,
    prompt_text: str,
    answer_text: str,
    used_chat_template: bool,
) -> Tuple[List[int], List[int]]:
    """
    Encode `prompt_text` and `answer_text` into `(prompt_ids, answer_ids)` without spurious EOS
    between prompt and answer, ensuring both sequences are non-empty.
    """
    bos_id = getattr(tokenizer, "bos_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    fallback_id = pad_id if isinstance(pad_id, int) and pad_id >= 0 else 0

    try:
        p_body = list(tokenizer.encode(prompt_text, add_special_tokens=False))
    except TypeError:
        p_body = list(tokenizer.encode(prompt_text))

    if not used_chat_template and isinstance(bos_id, int) and bos_id >= 0:
        if not p_body or p_body[0] != bos_id:
            p_body = [bos_id] + p_body
    if not p_body:
        p_body = [bos_id if isinstance(bos_id, int) and bos_id >= 0 else fallback_id]

    try:
        a_body = list(tokenizer.encode(answer_text, add_special_tokens=False))
    except TypeError:
        a_body = list(tokenizer.encode(answer_text))

    if isinstance(eos_id, int) and eos_id >= 0:
        if not a_body or a_body[-1] != eos_id:
            a_body = a_body + [eos_id]
    if not a_body:
        a_body = [eos_id if isinstance(eos_id, int) and eos_id >= 0 else fallback_id]

    return [int(x) for x in p_body], [int(x) for x in a_body]


def _extract_logits_from_output(raw_out: Any) -> Any:
    """Extract `[B, L, V]` logits tensor/array from HF `CausalLMOutput`, tuple, or raw tensor."""
    if hasattr(raw_out, "logits") and raw_out.logits is not None:
        return raw_out.logits
    if isinstance(raw_out, tuple):
        return raw_out[0]
    return raw_out


def _infer_torch_device(model: Any) -> Any:
    import torch

    if hasattr(model, "device"):
        return model.device
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _forward_torch_logits(model: Any, input_ids: Any) -> Any:
    """Forward pass helper passing `use_cache=False` when supported to save VRAM."""
    try:
        out = model(input_ids, use_cache=False)
    except TypeError:
        out = model(input_ids)
    return _extract_logits_from_output(out)


def _fallback_autoregressive_generate(
    backend_name: str,
    model: Any,
    tokenizer: Any,
    prompt_ids: Sequence[int],
    max_tokens: int = 32,
    temperature: float = 0.7,
) -> str:
    """
    Lightweight KV-free autoregressive generator fallback for minimal/toy CausalLMs in unit tests
    that do not implement `mlx_lm` prompt caches or HuggingFace `GenerationMixin.generate`.
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)
    cur_ids = list(int(t) for t in prompt_ids)
    gen_ids: List[int] = []
    steps = max(1, int(max_tokens))

    if backend_name == "mlx":
        import mlx.core as mx

        for _ in range(steps):
            inp = mx.array([cur_ids], dtype=mx.int32)
            logits = _extract_logits_from_output(model(inp))
            last_logits = logits[0, -1, :].astype(mx.float32)
            if temperature and temperature > 0.0:
                next_tok = int(mx.random.categorical(last_logits / float(temperature)).item())
            else:
                next_tok = int(mx.argmax(last_logits).item())
            gen_ids.append(next_tok)
            cur_ids.append(next_tok)
            if eos_id is not None and next_tok == int(eos_id):
                break
    else:
        import torch

        dev = _infer_torch_device(model)
        with torch.no_grad():
            for _ in range(steps):
                inp = torch.tensor([cur_ids], dtype=torch.long, device=dev)
                logits = _forward_torch_logits(model, inp)
                last_logits = logits[0, -1, :].to(torch.float32)
                if temperature and temperature > 0.0:
                    probs = torch.softmax(last_logits / float(temperature), dim=-1)
                    next_tok = int(torch.multinomial(probs, num_samples=1).item())
                else:
                    next_tok = int(torch.argmax(last_logits).item())
                gen_ids.append(next_tok)
                cur_ids.append(next_tok)
                if eos_id is not None and next_tok == int(eos_id):
                    break

    if hasattr(tokenizer, "decode") and callable(tokenizer.decode):
        return str(tokenizer.decode(gen_ids, skip_special_tokens=True))
    return " ".join(str(i) for i in gen_ids)


def save_teacher_topk_cache(
    cache_path: str,
    records: Sequence[Dict[str, Any]],
    top_k: int,
    worldview_summary: str = "",
) -> str:
    """
    Pack variable-length sample records into compact cross-platform `teacher_topk_cache.npz`
    using strictly pickle-free typed NumPy arrays (`float16` logits, `int32` indices & offsets).
    """
    if not records:
        raise ValueError("Cannot save empty teacher Top-K cache (`records` is empty).")

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)

    prompt_chunks: List[np.ndarray] = []
    answer_chunks: List[np.ndarray] = []
    logit_chunks: List[np.ndarray] = []
    index_chunks: List[np.ndarray] = []

    prompt_offsets = [0]
    answer_offsets = [0]

    for rec in records:
        p_arr = np.asarray(rec["student_prompt_ids"], dtype=np.int32).reshape(-1)
        a_arr = np.asarray(rec["answer_ids"], dtype=np.int32).reshape(-1)
        tk_val = np.asarray(rec["topk_logits"], dtype=np.float16)
        tk_idx = np.asarray(rec["topk_indices"], dtype=np.int32)

        if tk_val.shape[0] != a_arr.shape[0] or tk_idx.shape[0] != a_arr.shape[0]:
            raise ValueError(
                f"Answer length mismatch: answer_ids={a_arr.shape[0]}, "
                f"topk_logits={tk_val.shape}, topk_indices={tk_idx.shape}"
            )

        prompt_chunks.append(p_arr)
        answer_chunks.append(a_arr)
        logit_chunks.append(tk_val)
        index_chunks.append(tk_idx)

        prompt_offsets.append(prompt_offsets[-1] + int(p_arr.shape[0]))
        answer_offsets.append(answer_offsets[-1] + int(a_arr.shape[0]))

    packed_prompt_ids = np.concatenate(prompt_chunks, axis=0).astype(np.int32)
    packed_answer_ids = np.concatenate(answer_chunks, axis=0).astype(np.int32)
    packed_topk_logits = np.concatenate(logit_chunks, axis=0).astype(np.float16)
    packed_topk_indices = np.concatenate(index_chunks, axis=0).astype(np.int32)
    offsets_arr = np.asarray(answer_offsets, dtype=np.int32)
    prompt_offsets_arr = np.asarray(prompt_offsets, dtype=np.int32)
    summary_bytes = np.frombuffer(worldview_summary.encode("utf-8"), dtype=np.uint8)

    np.savez_compressed(
        cache_path,
        prompt_ids=packed_prompt_ids,
        prompt_offsets=prompt_offsets_arr,
        answer_ids=packed_answer_ids,
        offsets=offsets_arr,
        topk_logits=packed_topk_logits,
        topk_indices=packed_topk_indices,
        top_k=np.asarray(int(packed_topk_logits.shape[1]), dtype=np.int32),
        num_samples=np.asarray(len(records), dtype=np.int32),
        worldview_summary_utf8=summary_bytes,
    )
    return cache_path


def load_teacher_topk_cache(cache_path: str) -> Dict[str, Any]:
    """
    Reload `teacher_topk_cache.npz` (`allow_pickle=False`) on either MLX or PyTorch backend.
    """
    if not os.path.isfile(cache_path):
        raise FileNotFoundError(f"Teacher Top-K cache not found: {cache_path}")

    with np.load(cache_path, allow_pickle=False) as archive:
        prompt_ids = np.asarray(archive["prompt_ids"], dtype=np.int32)
        prompt_offsets = np.asarray(archive["prompt_offsets"], dtype=np.int32)
        answer_ids = np.asarray(archive["answer_ids"], dtype=np.int32)
        offsets = np.asarray(archive["offsets"], dtype=np.int32)
        topk_logits = np.asarray(archive["topk_logits"], dtype=np.float16)
        topk_indices = np.asarray(archive["topk_indices"], dtype=np.int32)
        top_k = int(archive["top_k"]) if "top_k" in archive else int(topk_logits.shape[1])
        worldview_summary = ""
        if "worldview_summary_utf8" in archive:
            raw_bytes = np.asarray(archive["worldview_summary_utf8"], dtype=np.uint8).tobytes()
            worldview_summary = raw_bytes.decode("utf-8", errors="replace")

    num_samples = int(len(offsets) - 1)
    records: List[Dict[str, Any]] = []
    for i in range(num_samples):
        p_start, p_end = int(prompt_offsets[i]), int(prompt_offsets[i + 1])
        a_start, a_end = int(offsets[i]), int(offsets[i + 1])
        records.append(
            {
                "student_prompt_ids": prompt_ids[p_start:p_end].tolist(),
                "answer_ids": answer_ids[a_start:a_end].tolist(),
                "topk_logits": topk_logits[a_start:a_end],
                "topk_indices": topk_indices[a_start:a_end],
            }
        )

    return {
        "records": records,
        "top_k": top_k,
        "worldview_summary": worldview_summary,
        "prompt_ids": prompt_ids,
        "prompt_offsets": prompt_offsets,
        "answer_ids": answer_ids,
        "offsets": offsets,
        "topk_logits": topk_logits,
        "topk_indices": topk_indices,
    }


def run_stage_a_teacher_cache(
    model: Any,
    tokenizer: Any,
    backend: CartridgeBackend,
    logic_data: Dict[str, Any],
    output_dir: str,
    cache_path: Optional[str] = None,
    top_k_logits: int = 128,
    teacher_max_tokens: int = 192,
    teacher_temp: float = 0.7,
    language: Optional[str] = None,
    show_progress: bool = True,
) -> str:
    """
    Stage A · Offline Teacher Soft-Target Caching:
      1. Builds `C_worldview` System Prompt from `logic_data`.
      2. Generates de-named Teacher answers `y_k` (if not pre-populated) for each dilemma `q_k`.
      3. Runs gradient-free Teacher forward pass on `teacher_prompt_ids + answer_ids` and slices
         next-token shifted logits predicting `answer_ids` (`logits[P - 1 : P + A - 1]`).
      4. Extracts Top-`min(top_k_logits, vocab_size)` `float16` logits & `int32` token IDs and
         saves `teacher_topk_cache.npz`.
    """
    os.makedirs(output_dir, exist_ok=True)
    target_cache_path = cache_path or os.path.join(output_dir, "teacher_topk_cache.npz")

    eff_lang = language or str(logic_data.get("meta", {}).get("language", "Simplified Chinese"))
    worldview_summary = build_worldview_summary_from_data(logic_data)
    c_worldview = build_worldview_system_prompt(logic_data, language=eff_lang)
    question_items = extract_questions_from_logic_data(logic_data)

    if not question_items:
        raise ValueError("No questions or logic records found in `logic_data` for Stage A caching.")

    backend_name = resolve_backend_name(backend.name)
    logger.info(
        f"[Stage A] Caching Teacher Top-{top_k_logits} soft targets for {len(question_items)} "
        f"questions on backend='{backend_name}'..."
    )

    records: List[Dict[str, Any]] = []
    effective_k: Optional[int] = None

    iterator = tqdm(question_items, desc="Stage A (Teacher Cache)", disable=not show_progress)
    for item in iterator:
        q_text = item["question"]
        teacher_prompt, student_prompt, used_chat_tpl = format_teacher_and_student_prompts(
            tokenizer=tokenizer,
            worldview_system_prompt=c_worldview,
            question=q_text,
        )

        # Generate answer y_k with frozen Teacher if not pre-supplied
        ans_text = str(item.get("answer", "")).strip()
        if not ans_text:
            bos_id = getattr(tokenizer, "bos_token_id", None)
            try:
                raw_t_ids = list(tokenizer.encode(teacher_prompt, add_special_tokens=False))
            except TypeError:
                raw_t_ids = list(tokenizer.encode(teacher_prompt))
            if not used_chat_tpl and isinstance(bos_id, int) and bos_id >= 0:
                if not raw_t_ids or raw_t_ids[0] != bos_id:
                    raw_t_ids = [bos_id] + raw_t_ids

            try:
                ans_text = backend.generate(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=teacher_prompt,
                    cartridge=None,
                    max_tokens=teacher_max_tokens,
                    temperature=teacher_temp,
                    add_special_tokens=not used_chat_tpl,
                ).strip()
            except (AttributeError, TypeError, ValueError):
                ans_text = _fallback_autoregressive_generate(
                    backend_name=backend_name,
                    model=model,
                    tokenizer=tokenizer,
                    prompt_ids=raw_t_ids,
                    max_tokens=teacher_max_tokens,
                    temperature=teacher_temp,
                ).strip()

        teacher_prompt_ids, answer_ids = encode_prompt_and_answer_ids(
            tokenizer=tokenizer,
            prompt_text=teacher_prompt,
            answer_text=ans_text,
            used_chat_template=used_chat_tpl,
        )
        student_prompt_ids, _ = encode_prompt_and_answer_ids(
            tokenizer=tokenizer,
            prompt_text=student_prompt,
            answer_text=ans_text,
            used_chat_template=used_chat_tpl,
        )

        teacher_full_ids = teacher_prompt_ids + answer_ids
        p_len = len(teacher_prompt_ids)
        a_len = len(answer_ids)

        if backend_name == "mlx":
            import mlx.core as mx

            full_mx = mx.array([teacher_full_ids], dtype=mx.int32)
            logits_mx = mx.stop_gradient(_extract_logits_from_output(model(full_mx)))
            # Standard CausalLM next-token shift: logits[pos - 1] predicts input_ids[pos]
            ans_logits = logits_mx[0, p_len - 1 : p_len + a_len - 1, :].astype(mx.float32)
            vocab_size = int(ans_logits.shape[-1])
            k_eff = min(int(top_k_logits), vocab_size)

            if k_eff < vocab_size:
                part_idx = mx.argpartition(-ans_logits, kth=k_eff - 1, axis=-1)[:, :k_eff]
                part_vals = mx.take_along_axis(ans_logits, part_idx, axis=-1)
                order = mx.argsort(-part_vals, axis=-1)
                topk_idx_mx = mx.take_along_axis(part_idx, order, axis=-1).astype(mx.int32)
                topk_val_mx = mx.take_along_axis(part_vals, order, axis=-1).astype(mx.float16)
            else:
                order = mx.argsort(-ans_logits, axis=-1)
                topk_idx_mx = order.astype(mx.int32)
                topk_val_mx = mx.take_along_axis(ans_logits, order, axis=-1).astype(mx.float16)

            mx.eval(topk_val_mx, topk_idx_mx)
            tk_logits_np = np.array(topk_val_mx, dtype=np.float16)
            tk_indices_np = np.array(topk_idx_mx, dtype=np.int32)
        else:
            import torch

            dev = _infer_torch_device(model)
            with torch.no_grad():
                full_pt = torch.tensor([teacher_full_ids], dtype=torch.long, device=dev)
                logits_pt = _forward_torch_logits(model, full_pt)
                ans_logits = logits_pt[0, p_len - 1 : p_len + a_len - 1, :].to(torch.float32)
                vocab_size = int(ans_logits.size(-1))
                k_eff = min(int(top_k_logits), vocab_size)
                vals_pt, idx_pt = torch.topk(
                    ans_logits, k=k_eff, dim=-1, largest=True, sorted=True
                )
                tk_logits_np = vals_pt.to(dtype=torch.float16).cpu().numpy()
                tk_indices_np = idx_pt.to(dtype=torch.int32).cpu().numpy()

        effective_k = k_eff
        records.append(
            {
                "student_prompt_ids": student_prompt_ids,
                "answer_ids": answer_ids,
                "topk_logits": tk_logits_np,
                "topk_indices": tk_indices_np,
            }
        )

    saved_path = save_teacher_topk_cache(
        cache_path=target_cache_path,
        records=records,
        top_k=effective_k or int(top_k_logits),
        worldview_summary=worldview_summary,
    )
    size_mb = os.path.getsize(saved_path) / (1024 * 1024)
    logger.info(
        f"[Stage A] Saved {len(records)} samples (Top-{effective_k}) to {saved_path} ({size_mb:.2f} MB)."
    )
    return saved_path


def extract_embedding_matrix(model: Any, backend_name: str) -> np.ndarray:
    """
    Extract base model's token embedding matrix `W_emb` (`[vocab_size, d_model]`, `float32`).
    Supports quantized MLX embeddings (`nn.QuantizedEmbedding` / `nn.QuantizedLinear`) via
    `mx.dequantize` as well as standard MLX and PyTorch embedding layers.
    """
    resolved = resolve_backend_name(backend_name)
    orig_embed = get_embed_tokens(model)

    if resolved == "mlx":
        import mlx.core as mx

        if hasattr(orig_embed, "scales") and getattr(orig_embed, "scales") is not None:
            biases = (
                orig_embed.get("biases")
                if hasattr(orig_embed, "get")
                else getattr(orig_embed, "biases", None)
            )
            w_mx = mx.dequantize(
                orig_embed.weight,
                scales=orig_embed.scales,
                biases=biases,
                group_size=getattr(orig_embed, "group_size", 64),
                bits=getattr(orig_embed, "bits", 4),
                mode=getattr(orig_embed, "mode", "affine"),
            ).astype(mx.float32)
        else:
            w_mx = orig_embed.weight.astype(mx.float32)
        mx.eval(w_mx)
        return np.ascontiguousarray(np.array(w_mx, dtype=np.float32), dtype=np.float32)
    else:
        import torch

        with torch.no_grad():
            w = orig_embed.weight
            if w.ndim == 2:
                w_np = w.detach().to(device="cpu", dtype=torch.float32).numpy()
            else:
                vocab_n = int(getattr(orig_embed, "num_embeddings", w.shape[0]))
                idx = torch.arange(vocab_n, device=w.device, dtype=torch.long)
                w_np = orig_embed(idx).detach().to(device="cpu", dtype=torch.float32).numpy()
        return np.ascontiguousarray(w_np, dtype=np.float32)


def initialize_in_manifold_soft_prompt(
    model: Any,
    tokenizer: Any,
    logic_data: Optional[Dict[str, Any]],
    num_soft_tokens: int,
    backend_name: str = "auto",
    fallback_worldview_text: str = "",
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """
    Initialize `[num_soft_tokens, d_model]` soft prompt squarely on the base model's lexical
    embedding sphere of radius `r_0 = mean(||W_emb[i]||_2)`:
      1. Extracts `W_emb` (`float32`) and computes `r_0`.
      2. Tokenizes `worldview_summary` (or concatenated core conclusions/reasons), filters special
         tokens, segments & mean-pools (or cycles with tiny jitter `1e-3 * r_0`) into
         `[num_soft_tokens, d_model]`.
      3. Rescales every soft-token row to exact L2 norm `r_0`.
    """
    W_emb = extract_embedding_matrix(model, backend_name=backend_name)
    vocab_size, d_model = W_emb.shape

    row_norms = np.linalg.norm(W_emb, ord=2, axis=-1)
    r_0 = float(np.mean(row_norms))
    if not np.isfinite(r_0) or r_0 < 1e-8:
        r_0 = 1.0

    init_text = ""
    if logic_data:
        init_text = build_worldview_summary_from_data(logic_data)
    if not init_text and fallback_worldview_text:
        init_text = fallback_worldview_text

    special_ids = get_special_token_ids(tokenizer)
    core_ids: List[int] = []
    if init_text and tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            encoded = list(tokenizer.encode(init_text, add_special_tokens=False))
        except TypeError:
            encoded = list(tokenizer.encode(init_text))
        core_ids = [
            int(tid)
            for tid in encoded
            if 0 <= int(tid) < vocab_size and int(tid) not in special_ids
        ]

    if not core_ids:
        core_ids = [tid for tid in range(vocab_size) if tid not in special_ids][: max(num_soft_tokens, 8)]
    if not core_ids:
        core_ids = list(range(min(vocab_size, max(num_soft_tokens, 1))))

    rng = np.random.default_rng(seed)
    core_embs = W_emb[core_ids]  # [N_core, d_model]
    n_soft = int(num_soft_tokens)

    if len(core_ids) >= n_soft:
        segments = np.array_split(core_embs, n_soft, axis=0)
        pooled = np.stack([np.mean(seg, axis=0) for seg in segments], axis=0)
        raw_soft = pooled + rng.normal(0.0, 1e-3 * r_0, size=(n_soft, d_model))
    else:
        cycled = core_embs[np.arange(n_soft) % len(core_ids)]
        raw_soft = cycled + rng.normal(0.0, 1e-3 * r_0, size=(n_soft, d_model))

    norms = np.linalg.norm(raw_soft, ord=2, axis=-1, keepdims=True)
    degenerate = norms < 1e-8
    if np.any(degenerate):
        raw_soft = np.where(degenerate, rng.normal(0.0, 1.0, size=raw_soft.shape), raw_soft)
        norms = np.linalg.norm(raw_soft, ord=2, axis=-1, keepdims=True)

    init_soft_prompt = np.ascontiguousarray((raw_soft / norms) * r_0, dtype=np.float32)
    return init_soft_prompt, r_0


def _create_prefix_embed_mlx(orig_embed: Any, init_soft_prompt: np.ndarray) -> Any:
    """Create MLX `PrefixEmbedMLX` module wrapping frozen `orig_embed` + tied `as_linear`."""
    import mlx.core as mx
    import mlx.nn as nn

    class PrefixEmbedMLX(nn.Module):
        def __init__(self, base_embed: Any, soft_prompt_np: np.ndarray):
            super().__init__()
            self.orig_embed = base_embed
            self.orig_embed.freeze()
            self.num_soft_tokens = int(soft_prompt_np.shape[0])
            self.soft_prompt = mx.array(
                np.ascontiguousarray(soft_prompt_np, dtype=np.float32), dtype=mx.float32
            )

        def __call__(self, x: Any) -> Any:
            emb = self.orig_embed(x)
            is_1d = x.ndim == 1
            lp = self.soft_prompt.astype(emb.dtype)
            if is_1d:
                if x.shape[0] < self.num_soft_tokens:
                    return emb
                return mx.concatenate([lp, emb[self.num_soft_tokens :, :]], axis=0)
            bsz, seq_len = x.shape
            if seq_len < self.num_soft_tokens:
                return emb
            soft_emb = mx.broadcast_to(lp, (bsz, self.num_soft_tokens, lp.shape[1]))
            return mx.concatenate([soft_emb, emb[:, self.num_soft_tokens :, :]], axis=1)

        def as_linear(self, x: Any) -> Any:
            return self.orig_embed.as_linear(x)

    mod = PrefixEmbedMLX(orig_embed, init_soft_prompt)
    mod.unfreeze(keys=["soft_prompt"], recurse=False)
    return mod


def _create_prefix_embed_torch(orig_embed: Any, init_soft_prompt: np.ndarray) -> Any:
    """Create PyTorch `PrefixEmbedTorch` module with `float32` `soft_prompt` casting to `emb.dtype`."""
    import torch
    import torch.nn as nn

    class PrefixEmbedTorch(nn.Module):
        def __init__(self, base_embed: Any, soft_prompt_np: np.ndarray):
            super().__init__()
            self.orig_embed = base_embed
            for p in self.orig_embed.parameters():
                p.requires_grad_(False)
            self.num_soft_tokens = int(soft_prompt_np.shape[0])

            try:
                dev = base_embed.weight.device
            except AttributeError:
                try:
                    dev = next(base_embed.parameters()).device
                except StopIteration:
                    dev = torch.device("cpu")

            sp_tensor = torch.from_numpy(
                np.ascontiguousarray(soft_prompt_np, dtype=np.float32)
            ).to(device=dev, dtype=torch.float32)
            self.soft_prompt = nn.Parameter(sp_tensor, requires_grad=True)

        @property
        def weight(self) -> Any:
            return self.orig_embed.weight

        def forward(self, x: Any) -> Any:
            emb = self.orig_embed(x)
            is_1d = x.ndim == 1
            lp = self.soft_prompt.to(device=emb.device, dtype=emb.dtype)
            if is_1d:
                if x.shape[0] < self.num_soft_tokens:
                    return emb
                return torch.cat([lp, emb[self.num_soft_tokens :, :]], dim=0)
            bsz, seq_len = x.shape
            if seq_len < self.num_soft_tokens:
                return emb
            soft_emb = lp.unsqueeze(0).expand(bsz, self.num_soft_tokens, lp.shape[1])
            return torch.cat([soft_emb, emb[:, self.num_soft_tokens :, :]], dim=1)

    return PrefixEmbedTorch(orig_embed, init_soft_prompt)


def build_padded_student_batches(
    records: Sequence[Dict[str, Any]],
    num_soft_tokens: int,
    batch_size: int,
    pad_token_id: int = 0,
) -> List[Dict[str, np.ndarray]]:
    """
    Pack cached records into uniform-length right-padded numpy batches so MLX `@mx.compile` sees
    static sequence dimensions (`L_max`, `A_max`, `K`) across batches without graph recompilation.
    """
    if not records:
        return []

    n_soft = int(num_soft_tokens)
    eff_bs = max(1, int(batch_size))
    pad_id = int(pad_token_id) if pad_token_id is not None and int(pad_token_id) >= 0 else 0
    dummy_prefix = [pad_id] * n_soft

    max_seq_len = max(
        n_soft + max(1, len(r["student_prompt_ids"])) + max(1, len(r["answer_ids"]))
        for r in records
    )
    max_ans_len = max(max(1, len(r["answer_ids"])) for r in records)
    top_k = int(np.asarray(records[0]["topk_logits"]).shape[1])

    batches: List[Dict[str, np.ndarray]] = []
    for start in range(0, len(records), eff_bs):
        chunk = records[start : start + eff_bs]
        bsz = len(chunk)

        b_input_ids = np.full((bsz, max_seq_len), pad_id, dtype=np.int32)
        b_ans_pos = np.zeros((bsz, max_ans_len), dtype=np.int32)
        b_ans_targets = np.zeros((bsz, max_ans_len), dtype=np.int32)
        b_topk_logits = np.zeros((bsz, max_ans_len, top_k), dtype=np.float16)
        b_topk_indices = np.zeros((bsz, max_ans_len, top_k), dtype=np.int32)
        b_ans_mask = np.zeros((bsz, max_ans_len), dtype=np.float32)

        for bi, rec in enumerate(chunk):
            p_ids = list(rec["student_prompt_ids"]) or [pad_id]
            a_ids = list(rec["answer_ids"]) or [pad_id]
            p_len = len(p_ids)
            a_len = len(a_ids)

            seq = dummy_prefix + p_ids + a_ids
            b_input_ids[bi, : len(seq)] = np.asarray(seq, dtype=np.int32)

            # CausalLM next-token shift: answer_ids[t] sits at index `n_soft + p_len + t`,
            # so it is predicted by Student logit at index `n_soft + p_len - 1 + t`.
            first_logit_pos = n_soft + p_len - 1
            valid_positions = np.arange(first_logit_pos, first_logit_pos + a_len, dtype=np.int32)
            b_ans_pos[bi, :a_len] = valid_positions
            if a_len < max_ans_len:
                b_ans_pos[bi, a_len:] = valid_positions[-1]

            b_ans_targets[bi, :a_len] = np.asarray(a_ids, dtype=np.int32)
            b_topk_logits[bi, :a_len, :] = np.asarray(rec["topk_logits"], dtype=np.float16)
            b_topk_indices[bi, :a_len, :] = np.asarray(rec["topk_indices"], dtype=np.int32)
            b_ans_mask[bi, :a_len] = 1.0

        batches.append(
            {
                "input_ids": b_input_ids,
                "ans_pos": b_ans_pos,
                "ans_targets": b_ans_targets,
                "topk_logits": b_topk_logits,
                "topk_indices": b_topk_indices,
                "ans_mask": b_ans_mask,
            }
        )
    return batches


def _write_or_update_manifest(
    output_dir: str,
    mode: str,
    cartridge_name: str,
    base_model_name: str,
    num_soft_tokens: int,
    loss_type: str,
    kl_temp: float,
    r_0: float,
    manifold_band_ratio: float = 0.25,
) -> Optional[str]:
    """Update existing `manifest.json` in `output_dir` or create v2.0 standalone manifest."""
    manifest_path = os.path.join(output_dir, "manifest.json")
    manifest_exists = os.path.isfile(manifest_path)

    if not manifest_exists and mode != "standalone":
        return None

    if manifest_exists:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest: Dict[str, Any] = json.load(f)
    else:
        manifest = {
            "version": "2.0",
            "name": cartridge_name,
            "base_model": base_model_name,
            "style": {"type": "none", "layers": []},
            "concept": {"mode": "none", "layers": []},
            "files": ["logic_prompt.safetensors"],
        }

    prev_logic = manifest.get("logic") if isinstance(manifest.get("logic"), dict) else {}
    manifest["logic"] = {
        "type": str(prev_logic.get("type", "prefix_soft_tokens")),
        "file": "logic_prompt.safetensors",
        "default_coeff": float(prev_logic.get("default_coeff", 1.0)),
        "num_soft_tokens": int(num_soft_tokens),
        "trained_via": "kl_distillation" if loss_type == "kl" else "ce_prefix_tuning",
        "kl_temp": float(kl_temp),
        "manifold_radius_r0": float(r_0),
        "manifold_band_ratio": float(manifold_band_ratio),
    }

    if isinstance(manifest.get("files"), list) and "logic_prompt.safetensors" not in manifest["files"]:
        manifest["files"].append("logic_prompt.safetensors")

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return manifest_path


# [BUG FIX - Manifold Radial Drift Under Temperature-Scaled KL & Decoupled Weight Decay]
# 1. Problem fixed: In Stage B KL distillation, `AdamW` default `weight_decay` (`0.01` in both MLX
#    and PyTorch) pulls `soft_prompt` toward the origin `0` rather than the vocabulary embedding
#    sphere `r_0`, while the `(T ** 2)` (`4.0`) multiplier on `loss_kl` combined with coordinate-wise
#    Adam adaptive step normalization allowed individual soft tokens to stretch radially up to `~2x r_0`
#    (e.g., `4.85` on MLX and `3.54` on Torch when `r_0 = 2.45`) before weak `lambda_norm` (`0.01~0.05`)
#    penalties could counteract radial growth.
# 2. Method / logic used:
#    - Explicitly set `weight_decay=0.0` on `AdamW` across both MLX and PyTorch so radial norm
#      regularization acts purely around `r_0` (`loss_norm`) without origin-pull interference.
#    - Added post-step spherical-shell trust-region projection (`manifold_band_ratio`, default `0.25`,
#      CLI `--manifold_band`) inside both MLX's `@mx.compile` `compiled_step` and PyTorch's
#      `with torch.no_grad():` update, radially clamping each soft token's L2 norm smoothly into
#      `[(1 - band) * r_0, (1 + band) * r_0]` (`[0.75 * r_0, 1.25 * r_0]`) while preserving 100% of
#      its learned angular alignment.
# 3. Caveats for subsequent development:
#    - Always keep `weight_decay=0.0` when `r_0 > 0` manifold anchoring is active.
#    - Set `manifold_band_ratio=0.0` (`--manifold_band 0.0`) only when intentionally experimenting
#      with unconstrained radial norms; otherwise keep `manifold_band_ratio` within `0.15~0.35` so
#      soft tokens remain scale-matched with downstream frozen attention and LayerNorm layers.
def run_stage_b_student_train(
    model: Any,
    tokenizer: Any,
    backend_name: str,
    cache_path: str,
    output_dir: str,
    logic_data: Optional[Dict[str, Any]] = None,
    num_soft_tokens: int = 20,
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 4,
    kl_temp: float = 2.0,
    lambda_norm: float = 0.01,
    manifold_band_ratio: float = 0.25,
    loss_type: str = "kl",
    mode: str = "component",
    cartridge_name: str = "Chat_Assistant",
    base_model_name: str = "",
    gradient_checkpointing: bool = False,
    seed: int = 42,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """
    Stage B · In-Manifold Soft Prompt KL Distillation:
      1. Reloads `teacher_topk_cache.npz` (or builds CE records if `loss_type == 'ce'` without cache).
      2. Initializes `soft_prompt` `[num_soft_tokens, d_model]` on vocabulary L2 sphere `r_0`.
      3. Optimizes `soft_prompt` via Top-K temperature-scaled KL + manifold norm anchor regularization
         + spherical-shell trust-region projection on either Apple MLX (`@mx.compile` +
         `mlx.optimizers.AdamW(..., weight_decay=0.0)`) or PyTorch (`torch.optim.AdamW(..., weight_decay=0.0)`).
      4. Restores original `embed_tokens`, saves `logic_prompt.safetensors` (`float32`), and updates
         or writes `manifest.json`.
    """
    resolved_backend = resolve_backend_name(backend_name)
    loss_mode = (loss_type or "kl").strip().lower()
    if loss_mode not in ("kl", "ce"):
        raise ValueError(f"Unsupported loss_type '{loss_type}'. Expected 'kl' or 'ce'.")

    os.makedirs(output_dir, exist_ok=True)

    cached_worldview = ""
    if os.path.isfile(cache_path):
        cache_bundle = load_teacher_topk_cache(cache_path)
        records = cache_bundle["records"]
        cached_worldview = cache_bundle.get("worldview_summary", "")
    elif loss_mode == "ce" and logic_data is not None:
        # Direct legacy CE fallback if no Stage A cache was generated
        records = []
        for item in logic_data.get("data", []):
            if "prompt" in item and "target" in item:
                p_txt, a_txt = str(item["prompt"]), str(item["target"])
            elif item.get("premise") and item.get("conclusion"):
                p_txt = f"Premise: {item['premise']}\nConclusion: "
                a_txt = f"{item['conclusion']}\nReason: {item.get('reason', '')}"
            else:
                continue
            p_ids, a_ids = encode_prompt_and_answer_ids(tokenizer, p_txt, a_txt, used_chat_template=False)
            records.append(
                {
                    "student_prompt_ids": p_ids,
                    "answer_ids": a_ids,
                    "topk_logits": np.zeros((len(a_ids), 1), dtype=np.float16),
                    "topk_indices": np.zeros((len(a_ids), 1), dtype=np.int32),
                }
            )
    else:
        raise FileNotFoundError(
            f"Teacher Top-K cache not found at '{cache_path}'. Run `--stage cache` or `--stage all` first."
        )

    init_soft_prompt, r_0 = initialize_in_manifold_soft_prompt(
        model=model,
        tokenizer=tokenizer,
        logic_data=logic_data,
        num_soft_tokens=num_soft_tokens,
        backend_name=resolved_backend,
        fallback_worldview_text=cached_worldview,
        seed=seed,
    )
    d_model = int(init_soft_prompt.shape[1])
    expected_trainable = int(num_soft_tokens) * d_model

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if not isinstance(pad_id, int) or pad_id < 0:
        pad_id = 0
    np_batches = build_padded_student_batches(
        records=records,
        num_soft_tokens=num_soft_tokens,
        batch_size=batch_size,
        pad_token_id=pad_id,
    )
    if not np_batches:
        raise ValueError("Dataset produced zero batches for Stage B training.")

    orig_embed = get_embed_tokens(model)
    epoch_losses: List[float] = []
    temp_val = float(kl_temp)
    lam_norm = float(lambda_norm)
    r0_val = float(r_0)
    band_ratio = max(0.0, float(manifold_band_ratio))
    min_norm_val = max(1e-6, (1.0 - band_ratio) * r0_val)
    max_norm_val = (1.0 + band_ratio) * r0_val

    logger.info(
        f"[Stage B] Starting {loss_mode.upper()} distillation on '{resolved_backend}' | "
        f"soft_tokens={num_soft_tokens}, d_model={d_model}, r_0={r0_val:.4f}, "
        f"band={band_ratio:.2f}, T={temp_val}, lambda_norm={lam_norm}, "
        f"batches={len(np_batches)}, epochs={epochs}"
    )

    if resolved_backend == "mlx":
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        import mlx.utils as mx_utils

        mlx_batches = [
            (
                mx.array(b["input_ids"], dtype=mx.int32),
                mx.array(b["ans_pos"], dtype=mx.int32),
                mx.array(b["ans_targets"], dtype=mx.int32),
                mx.array(b["topk_logits"], dtype=mx.float16),
                mx.array(b["topk_indices"], dtype=mx.int32),
                mx.array(b["ans_mask"], dtype=mx.float32),
            )
            for b in np_batches
        ]

        model.freeze()
        prefix_embed = _create_prefix_embed_mlx(orig_embed, init_soft_prompt)
        set_embed_tokens(model, prefix_embed)
        try:
            mx.eval(model.parameters())
            trainable_params = sum(
                v.size for _, v in mx_utils.tree_flatten(model.trainable_parameters())
            )
            if trainable_params != expected_trainable:
                raise RuntimeError(
                    f"MLX trainable parameter mismatch: expected {expected_trainable}, got {trainable_params}"
                )

            optimizer = optim.AdamW(learning_rate=float(lr), weight_decay=0.0)

            def mlx_loss_fn(
                mdl: Any,
                input_ids: Any,
                ans_pos: Any,
                ans_targets: Any,
                topk_logits: Any,
                topk_indices: Any,
                ans_mask: Any,
            ) -> Any:
                raw_out = mdl(input_ids)
                logits = raw_out[0] if isinstance(raw_out, tuple) else raw_out
                shift_logits = mx.take_along_axis(
                    logits, ans_pos[:, :, None], axis=1
                ).astype(mx.float32)

                if loss_mode == "kl":
                    z_S_k = mx.take_along_axis(shift_logits, topk_indices, axis=-1)
                    z_T_k = mx.stop_gradient(topk_logits.astype(mx.float32))
                    p_T = mx.softmax(z_T_k / temp_val, axis=-1)
                    log_p_S = nn.log_softmax(z_S_k / temp_val, axis=-1)
                    kl_per_tok = mx.sum(
                        p_T * (mx.log(mx.maximum(p_T, 1e-8)) - log_p_S), axis=-1
                    )
                    loss_main = (temp_val ** 2) * (
                        mx.sum(kl_per_tok * ans_mask) / mx.maximum(mx.sum(ans_mask), 1.0)
                    )
                else:
                    ce_per_tok = nn.losses.cross_entropy(
                        shift_logits, ans_targets, reduction="none"
                    )
                    loss_main = mx.sum(ce_per_tok * ans_mask) / mx.maximum(
                        mx.sum(ans_mask), 1.0
                    )

                sp = get_embed_tokens(mdl).soft_prompt.astype(mx.float32)
                soft_norms = mx.sqrt(mx.sum(sp * sp, axis=-1) + 1e-8)
                loss_norm = lam_norm * mx.mean((soft_norms - r0_val) ** 2)
                return loss_main + loss_norm

            loss_and_grad_fn = nn.value_and_grad(model, mlx_loss_fn)
            state = [model.state, optimizer.state]

            @partial(mx.compile, inputs=state, outputs=state)
            def compiled_step(
                input_ids: Any,
                ans_pos: Any,
                ans_targets: Any,
                topk_logits: Any,
                topk_indices: Any,
                ans_mask: Any,
            ) -> Any:
                loss_val, grads = loss_and_grad_fn(
                    model, input_ids, ans_pos, ans_targets, topk_logits, topk_indices, ans_mask
                )
                optimizer.update(model, grads)
                if band_ratio > 0.0:
                    embed_mod = get_embed_tokens(model)
                    sp_cur = embed_mod.soft_prompt.astype(mx.float32)
                    cur_norms = mx.sqrt(mx.sum(sp_cur * sp_cur, axis=-1, keepdims=True) + 1e-8)
                    clamped_norms = mx.minimum(
                        mx.maximum(cur_norms, min_norm_val), max_norm_val
                    )
                    embed_mod.soft_prompt = sp_cur * (clamped_norms / cur_norms)
                return loss_val

            for epoch in range(1, int(epochs) + 1):
                total_loss = 0.0
                pbar = tqdm(
                    mlx_batches,
                    desc=f"Epoch {epoch}/{epochs} [MLX]",
                    disable=not show_progress,
                )
                for b_inp, b_pos, b_tgt, b_tk_val, b_tk_idx, b_msk in pbar:
                    loss_val = compiled_step(b_inp, b_pos, b_tgt, b_tk_val, b_tk_idx, b_msk)
                    mx.eval(model.parameters(), optimizer.state, loss_val)
                    step_loss = float(loss_val.item())
                    total_loss += step_loss
                    pbar.set_postfix({"loss": f"{step_loss:.4f}"})

                avg_loss = total_loss / len(mlx_batches)
                epoch_losses.append(avg_loss)
                if show_progress:
                    logger.info(f"Epoch {epoch}/{epochs} | Avg Loss: {avg_loss:.4f}")

            sp_final_mx = prefix_embed.soft_prompt.astype(mx.float32)
            mx.eval(sp_final_mx)
            trained_soft_prompt = np.ascontiguousarray(
                np.array(sp_final_mx, dtype=np.float32), dtype=np.float32
            )
        finally:
            set_embed_tokens(model, orig_embed)
    else:
        import torch
        import torch.nn.functional as F

        for p in model.parameters():
            p.requires_grad_(False)

        if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

        prefix_embed = _create_prefix_embed_torch(orig_embed, init_soft_prompt)
        set_embed_tokens(model, prefix_embed)
        try:
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            if trainable_params != expected_trainable:
                raise RuntimeError(
                    f"Torch trainable parameter mismatch: expected {expected_trainable}, got {trainable_params}"
                )

            in_dev = prefix_embed.soft_prompt.device
            optimizer = torch.optim.AdamW(
                [prefix_embed.soft_prompt], lr=float(lr), weight_decay=0.0
            )

            torch_batches = [
                (
                    torch.from_numpy(b["input_ids"]).to(device=in_dev, dtype=torch.long),
                    torch.from_numpy(b["ans_pos"]).to(device=in_dev, dtype=torch.long),
                    torch.from_numpy(b["ans_targets"]).to(device=in_dev, dtype=torch.long),
                    torch.from_numpy(b["topk_logits"]).to(device=in_dev, dtype=torch.float16),
                    torch.from_numpy(b["topk_indices"]).to(device=in_dev, dtype=torch.long),
                    torch.from_numpy(b["ans_mask"]).to(device=in_dev, dtype=torch.float32),
                )
                for b in np_batches
            ]

            for epoch in range(1, int(epochs) + 1):
                total_loss = 0.0
                pbar = tqdm(
                    torch_batches,
                    desc=f"Epoch {epoch}/{epochs} [Torch]",
                    disable=not show_progress,
                )
                for b_inp, b_pos, b_tgt, b_tk_val, b_tk_idx, b_msk in pbar:
                    optimizer.zero_grad(set_to_none=True)

                    logits = _forward_torch_logits(model, b_inp)
                    out_dev = logits.device
                    pos_dev = b_pos.to(device=out_dev)
                    gather_idx = pos_dev.unsqueeze(-1).expand(-1, -1, logits.size(-1))
                    shift_logits = torch.gather(logits, dim=1, index=gather_idx).to(torch.float32)
                    mask_dev = b_msk.to(device=out_dev, dtype=torch.float32)

                    if loss_mode == "kl":
                        tk_idx_dev = b_tk_idx.to(device=out_dev, dtype=torch.long)
                        z_S_k = torch.gather(shift_logits, dim=-1, index=tk_idx_dev)
                        z_T_k = b_tk_val.to(device=out_dev, dtype=torch.float32)

                        p_T = F.softmax(z_T_k / temp_val, dim=-1)
                        log_p_S = F.log_softmax(z_S_k / temp_val, dim=-1)
                        kl_per_tok = torch.sum(
                            p_T * (torch.log(torch.clamp(p_T, min=1e-8)) - log_p_S), dim=-1
                        )
                        loss_main = (temp_val ** 2) * (
                            torch.sum(kl_per_tok * mask_dev)
                            / torch.clamp(torch.sum(mask_dev), min=1.0)
                        )
                    else:
                        tgt_dev = b_tgt.to(device=out_dev, dtype=torch.long)
                        ce_per_tok = F.cross_entropy(
                            shift_logits.reshape(-1, shift_logits.size(-1)),
                            tgt_dev.reshape(-1),
                            reduction="none",
                        ).reshape(shift_logits.size(0), shift_logits.size(1))
                        loss_main = torch.sum(ce_per_tok * mask_dev) / torch.clamp(
                            torch.sum(mask_dev), min=1.0
                        )

                    sp = prefix_embed.soft_prompt.to(dtype=torch.float32)
                    soft_norms = torch.sqrt(torch.sum(sp * sp, dim=-1) + 1e-8)
                    loss_norm = (lam_norm * torch.mean((soft_norms - r0_val) ** 2)).to(
                        device=out_dev
                    )
                    loss = loss_main + loss_norm

                    loss.backward()
                    optimizer.step()
                    if band_ratio > 0.0:
                        with torch.no_grad():
                            sp_data = prefix_embed.soft_prompt
                            cur_norms = torch.sqrt(
                                torch.sum(sp_data * sp_data, dim=-1, keepdim=True) + 1e-8
                            )
                            clamped_norms = torch.clamp(
                                cur_norms, min=min_norm_val, max=max_norm_val
                            )
                            sp_data.mul_(clamped_norms / cur_norms)

                    step_loss = float(loss.detach().cpu().item())
                    total_loss += step_loss
                    pbar.set_postfix({"loss": f"{step_loss:.4f}"})

                avg_loss = total_loss / len(torch_batches)
                epoch_losses.append(avg_loss)
                if show_progress:
                    logger.info(f"Epoch {epoch}/{epochs} | Avg Loss: {avg_loss:.4f}")

            trained_soft_prompt = np.ascontiguousarray(
                prefix_embed.soft_prompt.detach().to(device="cpu", dtype=torch.float32).numpy(),
                dtype=np.float32,
            )
        finally:
            set_embed_tokens(model, orig_embed)

    output_path = os.path.join(output_dir, "logic_prompt.safetensors")
    save_safetensors_numpy({"logic_prompt": trained_soft_prompt}, output_path)
    logger.info(f"[Stage B] Saved trained soft prompt {trained_soft_prompt.shape} to {output_path}")

    manifest_path = _write_or_update_manifest(
        output_dir=output_dir,
        mode=mode,
        cartridge_name=cartridge_name,
        base_model_name=base_model_name,
        num_soft_tokens=num_soft_tokens,
        loss_type=loss_mode,
        kl_temp=temp_val,
        r_0=r0_val,
        manifold_band_ratio=band_ratio,
    )
    if manifest_path:
        logger.info(f"[Stage B] Updated/wrote manifest at {manifest_path}")

    return {
        "output_path": output_path,
        "manifest_path": manifest_path,
        "soft_prompt": trained_soft_prompt,
        "r_0": r0_val,
        "loss_history": epoch_losses,
        "trainable_params": trainable_params,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Logic Trainer v2: Symmetric Dual-Backend Two-Stage Top-K KL Distillation"
    )
    parser.add_argument("--model_path", type=str, required=True, help="Local path or HF repo ID of base model")
    parser.add_argument(
        "--logic_data",
        type=str,
        default=None,
        help="Path to logic_data.json / logic_store.json (required for Stage A or worldview init)",
    )
    parser.add_argument("--output_dir", type=str, default="cartridges/logic_train_output")
    parser.add_argument(
        "--cache_path",
        type=str,
        default=None,
        help="Optional explicit path to teacher_topk_cache.npz (defaults to <output_dir>/teacher_topk_cache.npz)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "mlx", "torch"],
        default="auto",
        help="Compute backend ('auto' | 'mlx' | 'torch')",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["auto", "bf16", "fp16", "8bit", "4bit", "fp32"],
        default="auto",
        help="Model weight/compute precision ( primarily for PyTorch/CUDA )",
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=["cache", "train", "all"],
        default="all",
        help="Pipeline stage: 'cache' (Stage A), 'train' (Stage B), or 'all' (Stage A -> Stage B)",
    )
    parser.add_argument(
        "--loss_type",
        type=str,
        choices=["kl", "ce"],
        default="kl",
        help="Distillation loss objective ('kl' default Top-K forward KL, or 'ce' legacy fallback)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["component", "standalone"],
        default="component",
        help="component: output logic_prompt.safetensors (+ update manifest if present); standalone: create full v2 cartridge",
    )
    parser.add_argument("--cartridge_name", type=str, default="Chat_Assistant")
    parser.add_argument("--num_soft_tokens", type=int, default=20)
    parser.add_argument("--top_k_logits", type=int, default=128)
    parser.add_argument("--kl_temp", type=float, default=2.0)
    parser.add_argument("--lambda_norm", type=float, default=0.01)
    parser.add_argument(
        "--manifold_band",
        type=float,
        default=0.25,
        help="Spherical shell relative band around r_0 (`[(1-b)*r_0, (1+b)*r_0]`; set 0 to disable)",
    )
    parser.add_argument("--teacher_max_tokens", type=int, default=192)
    parser.add_argument("--teacher_temp", type=float, default=0.7)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--language", type=str, default=None)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--auto_download", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    base_model_name = os.path.basename(args.model_path.rstrip("/"))
    base_model_name = re.sub(
        r"-(4bit|8bit|awq|gptq|1m-4bit|int4|int8|bnb).*$",
        "",
        base_model_name,
        flags=re.IGNORECASE,
    )

    resolved_backend = resolve_backend_name(args.backend)
    output_dir = args.output_dir
    if args.mode == "standalone" and output_dir == "cartridges/logic_train_output":
        fw_tag = "MLX" if resolved_backend == "mlx" else "TORCH"
        dir_name = f"{base_model_name}_{args.cartridge_name}_SNone_CNone_{fw_tag}"
        output_dir = os.path.join("cartridges", dir_name)

    os.makedirs(output_dir, exist_ok=True)
    cache_path = args.cache_path or os.path.join(output_dir, "teacher_topk_cache.npz")

    logic_data: Optional[Dict[str, Any]] = None
    if args.logic_data:
        with open(args.logic_data, "r", encoding="utf-8") as f:
            logic_data = json.load(f)
    elif args.stage in ("cache", "all"):
        parser.error("`--logic_data` is required when running `--stage cache` or `--stage all`.")

    backend = create_backend(resolved_backend, precision=args.precision)
    logger.info(
        f"Loading base model '{args.model_path}' via backend='{backend.name}' (precision='{args.precision}')..."
    )
    model, tokenizer = backend.load_model_and_tokenizer(
        args.model_path,
        auto_download=args.auto_download,
        gradient_checkpointing=(args.gradient_checkpointing and args.stage == "train"),
    )

    if args.stage in ("cache", "all"):
        assert logic_data is not None
        cache_path = run_stage_a_teacher_cache(
            model=model,
            tokenizer=tokenizer,
            backend=backend,
            logic_data=logic_data,
            output_dir=output_dir,
            cache_path=cache_path,
            top_k_logits=args.top_k_logits,
            teacher_max_tokens=args.teacher_max_tokens,
            teacher_temp=args.teacher_temp,
            language=args.language,
        )

    if args.stage in ("train", "all"):
        run_stage_b_student_train(
            model=model,
            tokenizer=tokenizer,
            backend_name=backend.name,
            cache_path=cache_path,
            output_dir=output_dir,
            logic_data=logic_data,
            num_soft_tokens=args.num_soft_tokens,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            kl_temp=args.kl_temp,
            lambda_norm=args.lambda_norm,
            manifold_band_ratio=args.manifold_band,
            loss_type=args.loss_type,
            mode=args.mode,
            cartridge_name=args.cartridge_name,
            base_model_name=base_model_name,
            gradient_checkpointing=args.gradient_checkpointing,
        )


if __name__ == "__main__":
    main()
