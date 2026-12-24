"""
Chat-Turn Boundary, Latest-User Window Isolation & Deterministic Language Detection (`pipeline/runtime/chat_window.py`).

Extracted from `pipeline/backends/base.py`:
  - `KNOWN_CONTROL_TOKEN_STRINGS`, `get_special_token_ids`
  - `resolve_chat_role_token_ids`, `has_chat_turn_marker`, `format_messages_for_tokenizer`
  - `_find_latest_user_turn_bounds`, `extract_latest_user_probe_ids`, `locate_latest_user_window`
  - `detect_turn_language`, `extract_latest_user_text`, `find_assistant_header_index`
"""

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

# Common chat/template control token strings across Qwen2/Qwen3/Qwen3.5, Llama 3, Gemma 2/3/4
KNOWN_CONTROL_TOKEN_STRINGS: Tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<bos>",
    "<eos>",
    "<pad>",
    "<s>",
    "</s>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<think>",
    "</think>",
    "<start_of_turn>",
    "<end_of_turn>",
    "<|turn>",
    "<turn|>",
    "<|thought|>",
    "<|channel|>",
    "<channel|>",
)


def get_special_token_ids(
    tokenizer: Optional[Any] = None,
    extra_special_ids: Optional[Iterable[int]] = None,
) -> Set[int]:
    """
    Collect all special/template control token IDs (`<bos>`, `<eos>`, `<pad>`, `<|im_start|>`,
    `<|im_end|>`, `<start_of_turn>`, `<|turn>`, `<turn|>`, etc.) from `tokenizer` plus optional
    `extra_special_ids`.
    """
    special_ids: Set[int] = set()
    if extra_special_ids is not None:
        for tid in extra_special_ids:
            if tid is not None and int(tid) >= 0:
                special_ids.add(int(tid))

    if tokenizer is None:
        return special_ids

    raw_tok = getattr(tokenizer, "_tokenizer", tokenizer)

    for tok_obj in (tokenizer, raw_tok) if raw_tok is not tokenizer else (tokenizer,):
        all_spec = getattr(tok_obj, "all_special_ids", None)
        if all_spec is not None:
            for tid in all_spec:
                if isinstance(tid, (int, np.integer)) and int(tid) >= 0:
                    special_ids.add(int(tid))

        for attr in (
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "sep_token_id",
            "cls_token_id",
        ):
            val = getattr(tok_obj, attr, None)
            if isinstance(val, (int, np.integer)) and int(val) >= 0:
                special_ids.add(int(val))

        added_dec = getattr(tok_obj, "added_tokens_decoder", None)
        if isinstance(added_dec, dict):
            for tid, added_obj in added_dec.items():
                if getattr(added_obj, "special", False) and isinstance(tid, (int, np.integer)) and int(tid) >= 0:
                    special_ids.add(int(tid))

    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if not callable(conv):
        conv = getattr(raw_tok, "convert_tokens_to_ids", None)
    if callable(conv):
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if unk_id is None:
            unk_id = getattr(raw_tok, "unk_token_id", None)
        unk_tok = getattr(tokenizer, "unk_token", None)
        if unk_tok is None:
            unk_tok = getattr(raw_tok, "unk_token", None)
        for tok_str in KNOWN_CONTROL_TOKEN_STRINGS:
            try:
                tid = conv(tok_str)
                if isinstance(tid, (int, np.integer)) and int(tid) >= 0:
                    tid_int = int(tid)
                    if unk_id is None or tid_int != int(unk_id) or tok_str == unk_tok:
                        special_ids.add(tid_int)
            except Exception:
                continue

    return special_ids


def _lookup_single_token_id(
    tokenizer: Any, token_str: str, allow_encode: bool = False
) -> Optional[int]:
    if tokenizer is None:
        return None
    raw_tok = getattr(tokenizer, "_tokenizer", tokenizer)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if unk_id is None:
        unk_id = getattr(raw_tok, "unk_token_id", None)
    unk_tok = getattr(tokenizer, "unk_token", None)
    if unk_tok is None:
        unk_tok = getattr(raw_tok, "unk_token", None)

    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if not callable(conv):
        conv = getattr(raw_tok, "convert_tokens_to_ids", None)
    if callable(conv):
        try:
            tid = conv(token_str)
            if isinstance(tid, (int, np.integer)):
                tid_int = int(tid)
                if tid_int >= 0 and (unk_id is None or tid_int != int(unk_id) or token_str == unk_tok):
                    return tid_int
        except Exception:
            pass

    for tok_obj in (tokenizer, raw_tok) if raw_tok is not tokenizer else (tokenizer,):
        added_enc = getattr(tok_obj, "added_tokens_encoder", None)
        if isinstance(added_enc, dict) and token_str in added_enc:
            tid = added_enc[token_str]
            if isinstance(tid, (int, np.integer)) and int(tid) >= 0:
                return int(tid)

    if allow_encode:
        enc = getattr(tokenizer, "encode", None)
        if not callable(enc):
            enc = getattr(raw_tok, "encode", None)
        if callable(enc):
            try:
                enc_ids = enc(token_str, add_special_tokens=False)
            except TypeError:
                try:
                    enc_ids = enc(token_str)
                except Exception:
                    enc_ids = None
            except Exception:
                enc_ids = None
            if isinstance(enc_ids, (list, tuple)) and len(enc_ids) == 1:
                tid_int = int(enc_ids[0])
                if tid_int >= 0 and (unk_id is None or tid_int != int(unk_id) or token_str == unk_tok):
                    return tid_int
    return None


def _lookup_role_after_start(
    tokenizer: Any,
    start_tok: Optional[str],
    start_id: Optional[int],
    word: str,
) -> Optional[int]:
    """
    SentencePiece-safe boundary-concatenation role probe: encodes `f"{start_tok}{word}"`
    with `add_special_tokens=False` and returns `ids[1]` when `len(ids) == 2 and ids[0] == start_id`,
    resolving Gemma SentencePiece role IDs (`model`, `user`) accurately without leading-space mismatch.
    """
    if tokenizer is None:
        return None
    raw_tok = getattr(tokenizer, "_tokenizer", tokenizer)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if unk_id is None:
        unk_id = getattr(raw_tok, "unk_token_id", None)
    unk_tok = getattr(tokenizer, "unk_token", None)
    if unk_tok is None:
        unk_tok = getattr(raw_tok, "unk_token", None)

    if start_tok is not None and start_id is not None:
        enc = getattr(tokenizer, "encode", None)
        if not callable(enc):
            enc = getattr(raw_tok, "encode", None)
        if callable(enc):
            probe = f"{start_tok}{word}"
            ids: List[int] = []
            try:
                ids = [int(x) for x in enc(probe, add_special_tokens=False)]
            except TypeError:
                try:
                    ids = [int(x) for x in enc(probe)]
                except Exception:
                    ids = []
            except Exception:
                ids = []
            if len(ids) == 2 and ids[0] == int(start_id):
                cand = int(ids[1])
                if cand >= 0 and (unk_id is None or cand != int(unk_id) or word == unk_tok):
                    return cand
    return _lookup_single_token_id(tokenizer, word, allow_encode=True)


def resolve_chat_role_token_ids(tokenizer: Optional[Any]) -> Dict[str, Any]:
    """
    Resolve ChatML (`<|im_start|>`/`<|im_end|>`), Gemma 4 (`<|turn>`/`<turn|>`/`model`),
    Gemma 2/3 (`<start_of_turn>`/`<end_of_turn>`/`model`), Llama 3 (`<|start_header_id|>`/
    `<|end_header_id|>`/`<|eot_id|>`/`assistant`), single-token role IDs, and `newline_ids`
    from `tokenizer` without touching global vocab state.
    """
    im_start_id = _lookup_single_token_id(tokenizer, "<|im_start|>", allow_encode=False)
    im_end_id = _lookup_single_token_id(tokenizer, "<|im_end|>", allow_encode=False)
    gemma4_turn_start_id = _lookup_single_token_id(tokenizer, "<|turn>", allow_encode=False)
    gemma4_turn_end_id = _lookup_single_token_id(tokenizer, "<turn|>", allow_encode=False)
    start_of_turn_id = _lookup_single_token_id(tokenizer, "<start_of_turn>", allow_encode=False)
    end_of_turn_id = _lookup_single_token_id(tokenizer, "<end_of_turn>", allow_encode=False)
    start_header_id = _lookup_single_token_id(tokenizer, "<|start_header_id|>", allow_encode=False)
    end_header_id = _lookup_single_token_id(tokenizer, "<|end_header_id|>", allow_encode=False)
    eot_id = _lookup_single_token_id(tokenizer, "<|eot_id|>", allow_encode=False)

    # Priority order: Qwen/ChatML -> Gemma 4 -> Gemma 2/3 -> Llama 3
    primary_turn_start_id: Optional[int] = None
    primary_turn_end_id: Optional[int] = None
    matched_start_tok: Optional[str] = None
    assistant_role_word = "assistant"
    for start_tok, cand_start, cand_end, asst_word in (
        ("<|im_start|>", im_start_id, im_end_id, "assistant"),
        ("<|turn>", gemma4_turn_start_id, gemma4_turn_end_id, "model"),
        ("<start_of_turn>", start_of_turn_id, end_of_turn_id, "model"),
        ("<|start_header_id|>", start_header_id, eot_id, "assistant"),
    ):
        if cand_start is not None:
            primary_turn_start_id = cand_start
            primary_turn_end_id = cand_end
            matched_start_tok = start_tok
            assistant_role_word = asst_word
            break

    turn_start_ids: Set[int] = {
        tid
        for tid in (im_start_id, gemma4_turn_start_id, start_of_turn_id, start_header_id)
        if tid is not None
    }
    turn_end_ids: Set[int] = {
        tid
        for tid in (im_end_id, gemma4_turn_end_id, end_of_turn_id, eot_id)
        if tid is not None
    }

    primary_user_id = _lookup_role_after_start(
        tokenizer, matched_start_tok, primary_turn_start_id, "user"
    )
    primary_assistant_id = _lookup_role_after_start(
        tokenizer, matched_start_tok, primary_turn_start_id, assistant_role_word
    )
    if primary_assistant_id is None and assistant_role_word != "assistant":
        primary_assistant_id = _lookup_role_after_start(
            tokenizer, matched_start_tok, primary_turn_start_id, "assistant"
        )

    user_ids: Set[int] = set()
    if primary_user_id is not None:
        user_ids.add(primary_user_id)
    for start_tok, cand_start in (
        ("<|im_start|>", im_start_id),
        ("<|turn>", gemma4_turn_start_id),
        ("<start_of_turn>", start_of_turn_id),
        ("<|start_header_id|>", start_header_id),
    ):
        if cand_start is not None:
            uid = _lookup_role_after_start(tokenizer, start_tok, cand_start, "user")
            if uid is not None:
                user_ids.add(uid)
    bare_user_id = _lookup_single_token_id(tokenizer, "user", allow_encode=True)
    if bare_user_id is not None:
        user_ids.add(bare_user_id)

    assistant_ids: Set[int] = set()
    if primary_assistant_id is not None:
        assistant_ids.add(primary_assistant_id)
    for start_tok, cand_start, asst_word in (
        ("<|im_start|>", im_start_id, "assistant"),
        ("<|turn>", gemma4_turn_start_id, "model"),
        ("<start_of_turn>", start_of_turn_id, "model"),
        ("<|start_header_id|>", start_header_id, "assistant"),
    ):
        if cand_start is not None:
            aid = _lookup_role_after_start(tokenizer, start_tok, cand_start, asst_word)
            if aid is not None:
                assistant_ids.add(aid)
    for a_tok in ("assistant", "model"):
        tid = _lookup_single_token_id(tokenizer, a_tok, allow_encode=True)
        if tid is not None:
            assistant_ids.add(tid)

    system_ids: Set[int] = set()
    sys_after = _lookup_role_after_start(
        tokenizer, matched_start_tok, primary_turn_start_id, "system"
    )
    if sys_after is not None:
        system_ids.add(sys_after)
    sys_tid = _lookup_single_token_id(tokenizer, "system", allow_encode=True)
    if sys_tid is not None:
        system_ids.add(sys_tid)

    excluded_for_newline: Set[int] = set()
    excluded_for_newline.update(turn_start_ids)
    excluded_for_newline.update(turn_end_ids)
    if end_header_id is not None:
        excluded_for_newline.add(end_header_id)
    excluded_for_newline.update(user_ids)
    excluded_for_newline.update(assistant_ids)
    excluded_for_newline.update(system_ids)

    newline_ids: Set[int] = set()
    for nl_tok, allow_enc in (
        ("\n", True),
        ("\n", False),
        ("Ċ", False),
        ("\n\n", True),
        ("ĊĊ", False),
    ):
        nl_tid = _lookup_single_token_id(tokenizer, nl_tok, allow_encode=allow_enc)
        if nl_tid is not None and nl_tid not in excluded_for_newline:
            newline_ids.add(int(nl_tid))

    special_ids = get_special_token_ids(tokenizer)
    special_ids.update(turn_start_ids)
    special_ids.update(turn_end_ids)
    if end_header_id is not None:
        special_ids.add(end_header_id)

    return {
        "turn_start_ids": turn_start_ids,
        "turn_end_ids": turn_end_ids,
        "im_start_id": im_start_id,
        "im_end_id": im_end_id,
        "gemma4_turn_start_id": gemma4_turn_start_id,
        "gemma4_turn_end_id": gemma4_turn_end_id,
        "primary_turn_start_id": primary_turn_start_id,
        "primary_turn_end_id": primary_turn_end_id,
        "start_header_id": start_header_id,
        "end_header_id": end_header_id,
        "eot_id": eot_id,
        "start_of_turn_id": start_of_turn_id,
        "end_of_turn_id": end_of_turn_id,
        "user_ids": user_ids,
        "assistant_ids": assistant_ids,
        "system_ids": system_ids,
        "user_id": primary_user_id if primary_user_id is not None else next(iter(user_ids), None),
        "assistant_id": (
            primary_assistant_id if primary_assistant_id is not None else next(iter(assistant_ids), None)
        ),
        "newline_ids": newline_ids,
        "special_ids": special_ids,
    }


def format_messages_for_tokenizer(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    """
    Format chat `messages` across Qwen3/Qwen3.5, Gemma 2/3/4, and Llama 3 tokenizers:
      1. Try `apply_chat_template(..., tokenize=False, add_generation_prompt=..., enable_thinking=...)`.
      2. Fall back to `apply_chat_template(..., tokenize=False, add_generation_prompt=...)` (and `tokenize=False`).
      3. If a template rejects `role="system"` (e.g. Gemma 2/3), fold leading `system` content into
         the first `user` message (`f"{sys_content}\\n\\n{user_content}"`) and retry.
      4. Final fallback: deterministic ChatML string rendering.
    """
    msg_list = [
        {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
        for m in messages
    ]

    apply_fn = getattr(tokenizer, "apply_chat_template", None) if tokenizer is not None else None
    if not callable(apply_fn) and tokenizer is not None:
        raw_tok = getattr(tokenizer, "_tokenizer", None)
        apply_fn = getattr(raw_tok, "apply_chat_template", None) if raw_tok is not None else None

    if callable(apply_fn):
        try:
            return str(
                apply_fn(
                    msg_list,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=enable_thinking,
                )
            )
        except Exception:
            pass

        try:
            return str(
                apply_fn(
                    msg_list,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                )
            )
        except TypeError:
            try:
                return str(apply_fn(msg_list, tokenize=False))
            except Exception:
                pass
        except Exception:
            pass

        # Cross-model fallback for templates (e.g., Gemma 2/3) rejecting `role="system"`
        if (
            len(msg_list) >= 2
            and msg_list[0]["role"] == "system"
            and msg_list[1]["role"] == "user"
        ):
            sys_content = msg_list[0]["content"]
            user_content = msg_list[1]["content"]
            folded_msgs = [
                {"role": "user", "content": f"{sys_content}\n\n{user_content}"},
                *msg_list[2:],
            ]
            try:
                return str(
                    apply_fn(
                        folded_msgs,
                        tokenize=False,
                        add_generation_prompt=add_generation_prompt,
                        enable_thinking=enable_thinking,
                    )
                )
            except Exception:
                pass
            try:
                return str(
                    apply_fn(
                        folded_msgs,
                        tokenize=False,
                        add_generation_prompt=add_generation_prompt,
                    )
                )
            except Exception:
                pass

    rendered = "\n".join(
        f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in msg_list
    )
    if add_generation_prompt:
        return (rendered + "\n" if rendered else "") + "<|im_start|>assistant\n"
    return rendered


def _collect_turn_start_ids(role_ids: Optional[Mapping[str, Any]]) -> Set[int]:
    if not role_ids:
        return set()
    starts: Set[int] = {int(x) for x in (role_ids.get("turn_start_ids") or set())}
    if not starts:
        for key in (
            "primary_turn_start_id",
            "im_start_id",
            "gemma4_turn_start_id",
            "start_of_turn_id",
            "start_header_id",
        ):
            val = role_ids.get(key)
            if val is not None:
                starts.add(int(val))
    return starts


def _collect_turn_end_ids(role_ids: Optional[Mapping[str, Any]]) -> Set[int]:
    if not role_ids:
        return set()
    ends: Set[int] = {int(x) for x in (role_ids.get("turn_end_ids") or set())}
    if not ends:
        for key in (
            "primary_turn_end_id",
            "im_end_id",
            "gemma4_turn_end_id",
            "end_of_turn_id",
            "eot_id",
        ):
            val = role_ids.get(key)
            if val is not None:
                ends.add(int(val))
    return ends


def has_chat_turn_marker(token_ids: Sequence[int], role_ids: Optional[Dict[str, Any]]) -> bool:
    """Return True iff `role_ids` has chat-turn start tokens and at least one appears in `token_ids`."""
    if not role_ids:
        return False
    turn_starts = _collect_turn_start_ids(role_ids)
    if not turn_starts:
        return False
    for tid in token_ids:
        if int(tid) in turn_starts:
            return True
    return False


def _find_latest_user_turn_bounds(
    ids_list: List[int], role_ids: Optional[Dict[str, Any]]
) -> Optional[Tuple[int, int, int, int]]:
    """
    Locate `(turn_start_pos, content_start_pos, turn_end_pos, probe_end_pos)` for the latest
    user turn in `ids_list`, or `None` if no chat-turn start marker is found.
    Skips the role token, optional `end_header_id`, and leading `newline_ids` so
    `content_start_pos` points directly to actual user content across ChatML, Gemma 2/3/4,
    and Llama 3 templates.
    """
    if not role_ids or not ids_list:
        return None
    turn_start_ids = _collect_turn_start_ids(role_ids)
    if not turn_start_ids:
        return None

    turn_end_ids = _collect_turn_end_ids(role_ids)
    end_header_id = role_ids.get("end_header_id")
    user_ids: Set[int] = {int(x) for x in (role_ids.get("user_ids") or set())}
    if not user_ids and role_ids.get("user_id") is not None:
        user_ids.add(int(role_ids["user_id"]))
    assistant_ids: Set[int] = {int(x) for x in (role_ids.get("assistant_ids") or set())}
    if not assistant_ids and role_ids.get("assistant_id") is not None:
        assistant_ids.add(int(role_ids["assistant_id"]))
    system_ids: Set[int] = {int(x) for x in (role_ids.get("system_ids") or set())}
    newline_ids: Set[int] = {int(x) for x in (role_ids.get("newline_ids") or set())}

    n = len(ids_list)
    start_positions = [i for i, t in enumerate(ids_list) if t in turn_start_ids]
    if not start_positions:
        return None

    chosen_start: Optional[int] = None
    if user_ids:
        for pos in reversed(start_positions):
            if pos + 1 < n and ids_list[pos + 1] in user_ids:
                chosen_start = pos
                break
    if chosen_start is None:
        last_pos = start_positions[-1]
        if (
            len(start_positions) >= 2
            and last_pos + 1 < n
            and assistant_ids
            and ids_list[last_pos + 1] in assistant_ids
        ):
            chosen_start = start_positions[-2]
        else:
            chosen_start = last_pos

    turn_end = n
    probe_end = n
    for j in range(chosen_start + 1, n):
        if ids_list[j] in turn_start_ids:
            probe_end = j
            if turn_end == n:
                turn_end = j
            break
        if turn_end == n and ids_list[j] in turn_end_ids:
            turn_end = j

    content_start = chosen_start + 1
    if content_start < turn_end and (
        ids_list[content_start] in user_ids
        or ids_list[content_start] in assistant_ids
        or ids_list[content_start] in system_ids
    ):
        content_start += 1
    if (
        end_header_id is not None
        and content_start < turn_end
        and ids_list[content_start] == int(end_header_id)
    ):
        content_start += 1
    while content_start < turn_end and ids_list[content_start] in newline_ids:
        content_start += 1

    return chosen_start, min(content_start, turn_end), turn_end, probe_end


def extract_latest_user_probe_ids(
    token_ids: Sequence[int],
    role_ids: Optional[Dict[str, Any]],
    max_probe_tokens: Optional[int] = None,
) -> List[int]:
    """
    Extract only the latest `<|im_start|>user ...` turn from a multi-turn token sequence so
    thousands of prior technical KV tokens cannot dilute the Gearbox v2 / Concept register dial.
    """
    ids_list = [int(t) for t in token_ids]
    if not ids_list:
        return []
    bounds = _find_latest_user_turn_bounds(ids_list, role_ids)
    if bounds is None:
        if max_probe_tokens is not None and max_probe_tokens > 0 and len(ids_list) > max_probe_tokens:
            return ids_list[-int(max_probe_tokens) :]
        return ids_list

    turn_start, content_start, _turn_end, probe_end = bounds
    probe = ids_list[turn_start:probe_end]
    if max_probe_tokens is not None and max_probe_tokens > 0 and len(probe) > max_probe_tokens:
        header_len = max(0, min(content_start - turn_start, int(max_probe_tokens)))
        tail_len = int(max_probe_tokens) - header_len
        if tail_len > 0:
            probe = probe[:header_len] + probe[-tail_len:]
        else:
            probe = probe[-int(max_probe_tokens) :]
    return probe


def locate_latest_user_window(
    token_ids: Optional[Sequence[int]],
    seq_len: Optional[int] = None,
    latest_turn_window_tokens: int = 96,
    skip_prefix_positions: int = 2,
    role_ids: Optional[Dict[str, Any]] = None,
    special_token_ids: Optional[Set[int]] = None,
) -> Tuple[int, int, np.ndarray]:
    """
    Compute `(win_s, win_e, win_mask)` over a sequence of length `L`, isolating the trailing
    `latest_turn_window_tokens` content tokens of the latest user turn while excluding
    `skip_prefix_positions` attention sinks and `special_token_ids`.
    """
    if token_ids is not None:
        ids_list = [int(t) for t in token_ids]
        n = len(ids_list) if seq_len is None else min(len(ids_list), int(seq_len))
        ids_list = ids_list[:n]
    else:
        n = int(seq_len or 0)
        ids_list = []

    if n <= 0:
        return 0, 0, np.zeros((0,), dtype=bool)

    spec_ids: Set[int] = set(special_token_ids or set())
    if role_ids:
        spec_ids.update(_collect_turn_start_ids(role_ids))
        spec_ids.update(_collect_turn_end_ids(role_ids))
        if role_ids.get("end_header_id") is not None:
            spec_ids.add(int(role_ids["end_header_id"]))
        spec_ids.update(role_ids.get("special_ids") or set())

    win_k = max(1, int(latest_turn_window_tokens))
    skip_k = max(0, int(skip_prefix_positions))

    bounds = _find_latest_user_turn_bounds(ids_list, role_ids) if ids_list else None
    if bounds is not None:
        _turn_start, content_start, turn_end, _probe_end = bounds
        win_e = max(0, min(n, turn_end))
        win_s = max(content_start, win_e - win_k)
        # Preserve attention-sink skip at sequence start when the turn begins at pos 0
        if _turn_start == 0:
            win_s = max(win_s, min(skip_k, win_e))
    else:
        win_e = n
        win_s = max(min(skip_k, n), n - win_k)

    win_mask = np.zeros((n,), dtype=bool)
    for pos in range(win_s, win_e):
        if ids_list and ids_list[pos] in spec_ids:
            continue
        win_mask[pos] = True

    if not np.any(win_mask):
        # Fallback within [content_start_or_0, win_e) ignoring skip_k if prompt is ultra-short
        fb_start = bounds[1] if bounds is not None else 0
        fb_end = win_e if win_e > fb_start else n
        for pos in range(fb_start, fb_end):
            if ids_list and ids_list[pos] in spec_ids:
                continue
            win_mask[pos] = True
        if not np.any(win_mask) and ids_list:
            for pos in range(n):
                if ids_list[pos] not in spec_ids:
                    win_mask[pos] = True
        if np.any(win_mask):
            nz = np.flatnonzero(win_mask)
            win_s = int(nz[0])
            win_e = int(nz[-1]) + 1

    return int(win_s), int(win_e), win_mask


_FR_DIACRITICS = frozenset("àâäçéèêëîïôöùûüÿœæÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸŒÆ")
_FR_ELISION_RE = re.compile(
    r"\b(?:c'|l'|d'|qu'|j'|n'|s'il|s'est|jusqu'|lorsqu'|puisqu')",
    re.IGNORECASE,
)
_LATIN_WORD_RE = re.compile(r"[a-zàâäçéèêëîïôöùûüÿœæ]+", re.IGNORECASE)
_FR_FUNCTION_WORDS = frozenset(
    {
        "le", "la", "les", "des", "une", "est", "sont", "pour", "dans", "avec",
        "nous", "vous", "qui", "que", "mais", "pourquoi", "quand", "comment",
        "être", "avoir", "chez", "comme", "sans", "sous", "aux", "ce", "cette",
        "ces", "son", "sa", "ses", "mon", "ma", "mes", "au", "du", "ne", "pas",
        "très", "où", "par", "je", "tu", "il", "elle", "ils", "elles", "était",
        "été", "faire", "fait", "aussi", "tout", "tous", "après", "avant",
        "entre", "vers", "toujours", "jamais", "rien", "quelque", "plusieurs",
        "dont", "lorsque", "tandis",
    }
)
_EN_FUNCTION_WORDS = frozenset(
    {
        "the", "and", "that", "with", "for", "from", "why", "when", "what",
        "how", "this", "you", "your", "are", "have", "into", "about", "would",
        "could", "should", "was", "were", "been", "being", "their", "there",
        "these", "those", "which", "who", "whom", "where", "while", "after",
        "before", "between", "through", "during", "only", "just", "than",
        "then", "also", "some", "such", "more", "most", "very", "here",
        "does", "did", "can", "will",
    }
)


def detect_turn_language(text: str) -> str:
    """
    Deterministic script + function-word language router for Gearbox v2 (`zh | en | ja | fr | unknown`).
    """
    s = str(text or "")
    kana_count = 0
    cjk_count = 0
    latin_count = 0
    other_script_count = 0

    for ch in s:
        cp = ord(ch)
        if (0x3040 <= cp <= 0x309F) or (0x30A0 <= cp <= 0x30FF) or (0xFF66 <= cp <= 0xFF9F):
            kana_count += 1
        elif (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF):
            cjk_count += 1
        elif (
            (0x0041 <= cp <= 0x005A)
            or (0x0061 <= cp <= 0x007A)
            or (0x00C0 <= cp <= 0x024F and cp not in (0x00D7, 0x00F7))
        ):
            latin_count += 1
        elif (
            (0x0400 <= cp <= 0x04FF)
            or (0x0600 <= cp <= 0x06FF)
            or (0xAC00 <= cp <= 0xD7AF)
            or (0x1100 <= cp <= 0x11FF)
            or (0x3130 <= cp <= 0x318F)
            or (0x0900 <= cp <= 0x097F)
            or (0x0E00 <= cp <= 0x0E7F)
            or (0x0590 <= cp <= 0x05FF)
            or (0x0370 <= cp <= 0x03FF)
        ):
            other_script_count += 1

    total_alpha = kana_count + cjk_count + latin_count + other_script_count
    if total_alpha == 0:
        return "unknown"

    if kana_count >= 1 and ((kana_count + cjk_count) / total_alpha >= 0.2 or kana_count >= 2):
        return "ja"

    if other_script_count > 0 and (
        other_script_count >= max(latin_count, cjk_count, kana_count)
        or other_script_count > (latin_count + cjk_count + kana_count) * 0.3
    ):
        return "unknown"

    if kana_count == 0 and (cjk_count >= 2 or (cjk_count >= 1 and cjk_count >= latin_count * 0.25)):
        return "zh"

    if latin_count >= 3 and latin_count >= other_script_count * 2:
        fr_diacritic_count = sum(1 for ch in s if ch in _FR_DIACRITICS)
        fr_elision_hits = len(_FR_ELISION_RE.findall(s))
        words = [w.lower() for w in _LATIN_WORD_RE.findall(s)]
        fr_word_hits = sum(1 for w in words if w in _FR_FUNCTION_WORDS)
        en_word_hits = sum(1 for w in words if w in _EN_FUNCTION_WORDS)
        fr_score = fr_diacritic_count + 2 * fr_elision_hits + 2 * fr_word_hits
        en_score = 2 * en_word_hits
        return "fr" if (fr_score >= 2 and fr_score > en_score) else "en"

    return "unknown"


def extract_latest_user_text(prompt_or_messages: Union[str, Sequence[Mapping[str, str]]]) -> str:
    """Extract the latest user message text from a messages sequence or rendered chat prompt."""
    if not isinstance(prompt_or_messages, (str, bytes)) and isinstance(prompt_or_messages, Sequence):
        for item in reversed(prompt_or_messages):
            if isinstance(item, Mapping) and str(item.get("role", "")).strip().lower() == "user":
                return str(item.get("content", "")).strip()
        if len(prompt_or_messages) > 0 and isinstance(prompt_or_messages[-1], Mapping):
            return str(prompt_or_messages[-1].get("content", "")).strip()
        return ""

    s = str(prompt_or_messages or "")
    best_pos = -1
    best_marker = ""
    best_end = ""
    for start_tag, end_tag in (
        ("<|im_start|>user\n", "<|im_end|>"),
        ("<|turn>user\n", "<turn|>"),
        ("<|start_header_id|>user<|end_header_id|>", "<|eot_id|>"),
        ("<start_of_turn>user\n", "<end_of_turn>"),
    ):
        idx = s.rfind(start_tag)
        if idx > best_pos:
            best_pos = idx
            best_marker = start_tag
            best_end = end_tag

    if best_pos >= 0:
        tail = s[best_pos + len(best_marker) :]
        end_idx = tail.find(best_end)
        if end_idx >= 0:
            tail = tail[:end_idx]
        return tail.strip()
    return s.strip()


def find_assistant_header_index(
    token_ids: Sequence[int],
    role_ids: Optional[Mapping[str, Any]],
) -> Optional[int]:
    """
    Locate the start index of the trailing assistant turn header (`<|im_start|>assistant`,
    `<|turn>model`, `<start_of_turn>model`, `<|start_header_id|>assistant`) for turn-local
    pre-assistant splicing.
    """
    if not role_ids or not token_ids:
        return None
    ids = [int(t) for t in token_ids]
    n = len(ids)

    turn_start_ids = _collect_turn_start_ids(role_ids)
    if not turn_start_ids:
        return None

    assistant_ids: Set[int] = {int(x) for x in (role_ids.get("assistant_ids") or set())}
    if not assistant_ids and role_ids.get("assistant_id") is not None:
        assistant_ids.add(int(role_ids["assistant_id"]))

    if assistant_ids:
        for pos in range(n - 2, -1, -1):
            if ids[pos] in turn_start_ids and ids[pos + 1] in assistant_ids:
                return pos
        return None

    for pos in range(n - 1, max(2, n - 16) - 1, -1):
        if ids[pos] in turn_start_ids:
            return pos
    return None


__all__ = [
    "KNOWN_CONTROL_TOKEN_STRINGS",
    "_lookup_role_after_start",
    "detect_turn_language",
    "extract_latest_user_probe_ids",
    "extract_latest_user_text",
    "find_assistant_header_index",
    "format_messages_for_tokenizer",
    "get_special_token_ids",
    "has_chat_turn_marker",
    "locate_latest_user_window",
    "resolve_chat_role_token_ids",
]
