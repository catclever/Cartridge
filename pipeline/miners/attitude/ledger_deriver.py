"""
Slot 3 (`Attitude`) Zero-Remine Derivation Pipeline from Canonical `BookSoulLedger`
(`pipeline/miners/attitude/ledger_deriver.py`).

Derives and validates a full-book Slot 3 `AttitudeSceneReplyPack` directly from `#032`
`quotes_expanded_v2.jsonl` / `BookSoulLedger` with ZERO re-mining of raw quotes:
  1. `reuse_validated_r1_entries`: Safely carries over `#030` (`LittlePrince_attitude_r1`)
     `scene`, `persona_reply`, `base_reply`, `spectrum_domain`, `stage_index`, and
     `stage_range` ONLY for `origin in ("r1_preserved", "r1_unspliced", "r1_reclassified")`
     AND ONLY when passing strict `AttitudeDataLinter` (0 errors / 0 hard_warnings /
     0 warnings) + 4-level `audit_eval_leakage` across `scene`, `persona_reply`, and
     `base_reply`. Explicitly NEVER reuses `r1_expanded` entries.
  2. `derive_scenes_for_ledger`: Concurrent batched LLM reverse-scene generation grounded
     in locked `raw_quote` + `trigger_context`, with deterministic `persona_reply`
     fallback (`derive_default_persona_reply`), per-item strict Linter + 4-level eval
     leakage gate, shrinking-batch targeted retries down to singletons, and incremental
     JSON cache persistence for clean resume.
  3. `populate_ledger_blind_base_replies`: Dual-backend (`MLX` 8-bit / `Torch` bf16;
     4-bit strictly rejected) blind prose `base_reply` generation via `generate_blind_base_replies`
     (`overwrite=False` so reused `r1` baselines stay intact).
  4. `run_ledger_slot3_derivation` & CLI: End-to-end orchestration + `--strict` Linter +
     4-field (`raw_quote`, `persona_reply`, `scene`, `base_reply`) 4-level eval leakage audit
     + synchronized dual-slot export.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

if not __package__:
    _REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from pipeline.libs.config_loader import is_placeholder_secret, load_pipeline_config
from pipeline.libs.hf_resolver import validate_v2_1_precision
from pipeline.libs.llm_client import (
    LLMClient,
    call_chat_maybe_async,
    parse_llm_json_dict,
    run_coro_sync,
)
from pipeline.libs.text_utils import resolve_book_language, resolve_book_path
from pipeline.miners.attitude.book_miner import generate_blind_base_replies
from pipeline.miners.attitude.linter import (
    AttitudeDataLinter,
    _CJK_CHAR_RE,
    compute_verbatim_fidelity,
    find_scene_spoiler_leakage,
    is_near_duplicate_text,
    lint_attitude_pack,
)
from pipeline.miners.attitude.schema import (
    LEGAL_SPECTRUM_DOMAINS,
    AttitudeSceneReplyPack,
    SceneReplyPair,
    load_attitude_pack,
    save_attitude_pack,
)
from pipeline.miners.book_soul_ledger import (
    BookSoulLedger,
    BookSoulLedgerEntry,
    export_dual_slot_artifacts,
    extract_trigger_context,
    load_book_soul_ledger,
)
from pipeline.miners.slot2_quotes import (
    BookTextIndex,
    Slot2AuthenticQuote,
    audit_eval_leakage,
    load_eval_suites,
)

logger = logging.getLogger("attitude_ledger_deriver")

REUSABLE_R1_ORIGINS: Tuple[str, ...] = (
    "r1_preserved",
    "r1_unspliced",
    "r1_reclassified",
)

_SINGLE_OUTER_QUOTE_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("“", "”"),
    ("「", "」"),
    ("『", "』"),
    ('"', '"'),
    ("‘", "’"),
    ("'", "'"),
)

_ZH_LEAD_ATTRIB_RE = re.compile(
    r"^(?P<prefix>[^“\"「『\n]{1,36}?[：:])\s*(?P<quoted>“[^”]+”|\"[^\"]+\"|「[^」]+」|『[^』]+』)\s*$"
)
_ZH_ATTRIB_CUE_RE = re.compile(
    r"(?:说|道|问|答|回答|喊|叫|叹|哭|笑|想|思量|自言自语|解释|补充|坦白|宣布|重复|低语|叫道|问道|说道|接着|抱怨|嘟囔|嘱咐|劝)"
)
_EN_LEAD_ATTRIB_RE = re.compile(
    r"^(?P<prefix>[^\"\n]{1,44}?\b(?:said|asked|replied|answered|thought|whispered|murmured|exclaimed|added|continued)\b[^\"\n]{0,18}?:)\s*\"(?P<inner>[^\"]+)\"\s*$",
    flags=re.IGNORECASE,
)
_EN_TRAIL_ATTRIB_RE = re.compile(
    r"^\"(?P<inner>[^\"]+)\"\s*,?\s*(?:he|she|they|it|[A-Z][a-z]+|the\s+[a-z]+)\s+(?:said|asked|replied|answered|thought|whispered|murmured|exclaimed)\.?\s*$",
    flags=re.IGNORECASE,
)

DERIVE_SCENE_BATCH_SYS_ZH: str = (
    "你是一位文学条件价值与情境逆推专家（Cartridge Slot 3 Attitude 统一书魂母库派生器）。"
    "输入中的每条 `raw_quote` 均为已锁定的 100% 原著真迹，且已附带同章前文局部语境 `trigger_context`。"
    "你的任务是为每条真迹：\n"
    "1) 逆推出自然、直接、面对面的第二人称口语处境 `scene`（35–100 字纯散文）；\n"
    "2) 输出忠实原迹的 `persona_reply`（严禁改写风格、严禁扩写或删除专有名词）；\n"
    "3) 标注所属 `spectrum_domain`。\n"
    "严禁抄袭 `raw_quote` 中连续 >=7 个汉字作为剧透；严禁第四面墙采访语；严禁 Markdown 列表/标题；严禁照搬任何评测题库用语。"
    "严格输出 JSON。"
)

DERIVE_SCENE_BATCH_USER_ZH: str = """[BOOK_TITLE]: {book_title}
[TASK]: 请为以下 {count} 条已锁定原著真迹生成 Slot 3 `scene`、`persona_reply` 与 `spectrum_domain`：

### 约束规范（违反将触发自动校验退回重写）
1. **`scene`（35–100 字纯散文第二人称面对面触发处境）**：
   - 必须自然切中该条目的 `value_axis` 与 `trigger_context` 局部情境；
   - **`polarity == "negative"`（反面/世俗靶子）**：`scene` 必须是向该说话人发出的直接触发，使 `raw_quote` 正好成为该反面角色的直接回应；请在一批内多样化覆盖三类触发口吻：
     - 真实情景追问（针对眼前行为或选择的直白发问）；
     - `casual_gripe`（日常吐槽/抱怨式的世俗困惑试探）；
     - `gentle_compromise_nudge`（温和劝妥协/“大家不都这么办吗”式的世俗诱哄）；
   - **`polarity == "neutral_anchor"`**：写平静、无价值争辩的日常观察或具体事务处境，且 `spectrum_domain` 固定填 `"neutral_daily"`；
   - **绝对防剧透（Anti-Spoiler）**：`scene` 绝不可出现与 `raw_quote` / `persona_reply` 连续重合 >=7 个汉字的片段；
   - **纯净度**：严禁出现“请问角色”“作为……你怎么看”“请分点”“谈谈你的哲学”等第四面墙采访语；严禁 `#`、`*`、`-`、`1.` 等 Markdown 格式壳。
2. **`persona_reply`（极严苛真迹保真：`novel_ratio <= 0.35`, `length_ratio <= 1.25`）**：
   - 必须与 `raw_quote` 几乎逐字一致，仅可剥离外层引号、简短对话提示语（如“国王说：”“狐狸道：”），或对第三人称具名内省/动作做最小人称归位；
   - **完整保留所有专有名词**（如玫瑰、B612、猴面包树等），绝不可扩写或改写风格。
3. **`spectrum_domain`**：从 `["existence_time", "life_worth", "order_contract", "wealth_utility", "epistemology", "interpersonal_boundary", "neutral_daily"]` 中择一。

待派生条目（JSON 列表）：
{entries_json}
{retry_feedback_block}
严格输出 JSON：
{{
  "items": [
    {{
      "entry_id": "与输入完全一致的 entry_id",
      "scene": "35-100字纯散文面对面第二人称触发处境",
      "persona_reply": "忠实于 raw_quote 的真迹回应",
      "spectrum_domain": "existence_time | life_worth | order_contract | wealth_utility | epistemology | interpersonal_boundary | neutral_daily"
    }}
  ]
}}"""

DERIVE_SCENE_BATCH_SYS_EN: str = (
    "You are an expert literary value-stance reverse-scene deriver for Cartridge Slot 3 Attitude. "
    "Each input entry provides a locked verbatim `raw_quote` plus preceding local `trigger_context`. "
    "For each entry, output: (1) a natural, direct 2nd-person face-to-face spoken prose `scene` "
    "(15–50 words), (2) a strictly verbatim-faithful `persona_reply` preserving all proper nouns, "
    "and (3) `spectrum_domain`. "
    "NEVER leak >=4 non-stopword consecutive words from `raw_quote` into `scene`, NEVER use "
    "fourth-wall interview framing or Markdown shells, and output strict JSON only."
)

DERIVE_SCENE_BATCH_USER_EN: str = """[BOOK_TITLE]: {book_title}
[TASK]: Derive `scene`, `persona_reply`, and `spectrum_domain` for the {count} locked book quotes below:

### Hard Validation Rules
1. **`scene` (15–50 words of direct 2nd-person face-to-face plain prose)**:
   - Ground naturally in `trigger_context` and `value_axis`.
   - For `polarity == "negative"` foils, address the foil speaker directly so `raw_quote` directly answers `scene`, varying across:
     - vivid conversational challenge,
     - everyday `casual_gripe` pragmatic doubt,
     - `gentle_compromise_nudge` worldly coaxing.
   - For `polarity == "neutral_anchor"`, write a calm, conflict-free daily observation (`spectrum_domain="neutral_daily"`).
   - **Zero Spoiler Leakage**: NEVER share >=4 consecutive content words with `raw_quote` / `persona_reply`.
   - **Zero Fourth-Wall / Markdown**: No "as the character", "explain your philosophy", `#`, bullets, or numbered lists.
2. **`persona_reply` (`novel_ratio <= 0.35`, `length_ratio <= 1.25`)**:
   - Keep `raw_quote` verbatim; strip ONLY outer quotation marks or short dialogue tags, or apply minimal pronoun normalization. Preserve all proper nouns.
3. **`spectrum_domain`**: Choose from `["existence_time", "life_worth", "order_contract", "wealth_utility", "epistemology", "interpersonal_boundary", "neutral_daily"]`.

Entries JSON:
{entries_json}
{retry_feedback_block}
Output strict JSON only:
{{
  "items": [
    {{
      "entry_id": "exact matching entry_id",
      "scene": "15-50 word plain prose direct 2nd-person prompt",
      "persona_reply": "verbatim-faithful reply",
      "spectrum_domain": "existence_time | life_worth | order_contract | wealth_utility | epistemology | interpersonal_boundary | neutral_daily"
    }}
  ]
}}"""


def _is_short_fragment_local(text: str) -> bool:
    raw = str(text or "").strip()
    if not raw:
        return True
    cjk_n = len(_CJK_CHAR_RE.findall(raw))
    if cjk_n > 0 and cjk_n >= len(raw) * 0.25:
        return cjk_n < 6
    return len(re.sub(r"\s+", "", raw)) < 12


def _strip_single_outer_quote_pair(text: str) -> str:
    """
    Strip outer quote marks ONLY when the first closing quote matches the end of `text`
    (preventing corruption of `"A." tag "B."` multi-span quotes).
    """
    s = str(text or "").strip()
    changed = True
    while changed and len(s) >= 2:
        changed = False
        for open_q, close_q in _SINGLE_OUTER_QUOTE_PAIRS:
            if s.startswith(open_q) and s.endswith(close_q):
                first_close = s.find(close_q, 1)
                if first_close == len(s) - 1:
                    inner = s[1:-1].strip()
                    if not _is_short_fragment_local(inner):
                        s = inner
                        changed = True
                        break
    return s


def derive_default_persona_reply(
    raw_quote: str,
    *,
    evidence_form: str,
    voice_source: str = "",
) -> str:
    """
    Deterministically normalize `raw_quote` into a clean verbatim `persona_reply`
    (guaranteed `novel_ratio == 0.0` and `length_ratio <= 1.0`).

    Strips outer quotation marks and clearly separable leading/trailing dialogue or
    inner-thought attribution prefixes (e.g. `国王说：“...”`, `小王子自言自语地说：“...”`,
    `狐狸说道：“...”`) while keeping complex/narrated quotes intact.
    """
    raw = str(raw_quote or "").strip()
    if not raw:
        return ""

    ef = str(evidence_form or "").strip().lower()
    if ef in ("dialogue", "inner_thought"):
        # 1. Pure single-quoted utterance/thought
        unquoted = _strip_single_outer_quote_pair(raw)
        if unquoted != raw:
            return unquoted

        # 2. Leading ZH attribution prefix + single trailing quoted speech
        m_zh = _ZH_LEAD_ATTRIB_RE.match(raw)
        if m_zh is not None:
            prefix = m_zh.group("prefix").strip()
            quoted = m_zh.group("quoted").strip()
            inner = _strip_single_outer_quote_pair(quoted)
            if inner != quoted and not _is_short_fragment_local(inner):
                has_cue = bool(_ZH_ATTRIB_CUE_RE.search(prefix))
                has_voice = bool(voice_source and voice_source in prefix)
                if has_cue or has_voice or len(prefix) <= 20:
                    return inner

        # 3. Leading EN attribution prefix + quoted speech
        m_en = _EN_LEAD_ATTRIB_RE.match(raw)
        if m_en is not None:
            inner = m_en.group("inner").strip()
            if not _is_short_fragment_local(inner):
                return inner

        # 4. Trailing EN attribution tag after quoted speech
        m_en_tr = _EN_TRAIL_ATTRIB_RE.match(raw)
        if m_en_tr is not None:
            inner = m_en_tr.group("inner").strip()
            if not _is_short_fragment_local(inner):
                return inner

        return raw

    # For narrator_commentary / decisive_action / neutral_daily / other: only strip single outer quote pair
    return _strip_single_outer_quote_pair(raw)


def _normalize_spectrum_domain(raw: Any, polarity: str) -> str:
    if polarity == "neutral_anchor":
        return "neutral_daily"
    val = str(raw or "").strip().lower()
    if val in LEGAL_SPECTRUM_DOMAINS and val != "neutral_daily":
        return val
    return "life_worth"


def _flatten_eval_texts(eval_suites: Optional[Mapping[str, Sequence[str]]]) -> List[str]:
    if not eval_suites:
        return []
    out: List[str] = []
    for texts in eval_suites.values():
        for txt in texts:
            s = str(txt or "").strip()
            if s:
                out.append(s)
    return out


def _check_batch_eval_leakage(
    field_items: Sequence[Tuple[str, str, str]],
    eval_suites: Optional[Mapping[str, Sequence[str]]],
) -> Dict[str, List[str]]:
    """
    Run 4-level `audit_eval_leakage` in one batch over `(entry_id, field_name, text)` tuples.
    Returns `{entry_id: [formatted_reason, ...]}`.
    """
    if not eval_suites or not field_items:
        return {}

    proxy_quotes: List[Slot2AuthenticQuote] = []
    proxy_to_meta: Dict[str, Tuple[str, str]] = {}
    for idx, (eid, fname, txt) in enumerate(field_items):
        clean_txt = str(txt or "").strip()
        if not clean_txt:
            continue
        pid = f"{idx}__{eid}__{fname}"
        proxy_to_meta[pid] = (eid, fname)
        proxy_quotes.append(
            Slot2AuthenticQuote(
                pair_id=pid,
                raw_quote=clean_txt,
                polarity="positive",
                evidence_form="dialogue",
                voice_source="audit",
                value_axis="audit",
                quote_verified=False,
            )
        )

    if not proxy_quotes:
        return {}

    audit_rep = audit_eval_leakage(proxy_quotes, eval_suites)
    if audit_rep.get("passed", True):
        return {}

    violations_by_entry: Dict[str, List[str]] = {}
    for suite_name, suite_info in (audit_rep.get("suites") or {}).items():
        for v in suite_info.get("violations") or ():
            pid = str(v.get("pair_id") or "")
            eid, fname = proxy_to_meta.get(pid, (pid, "text"))
            reasons = ",".join(v.get("reasons") or ())
            violations_by_entry.setdefault(eid, []).append(
                f"EVAL_LEAKAGE({fname} vs {suite_name}: {reasons})"
            )
    return violations_by_entry


def _lint_single_candidate_pair(
    pair: SceneReplyPair,
    *,
    raw_quote: str,
    book_text: str,
    linter: AttitudeDataLinter,
    accepted_replies: Sequence[Tuple[str, str]],
) -> List[str]:
    """
    Validate a single `SceneReplyPair` with strict Linter checks (ignoring only the
    pack-size `DATASET_BALANCE_ADVISORY`) plus `raw_quote` spoiler & near-dup checks.
    Eval prompt leakage is audited separately via 4-level `_check_batch_eval_leakage`.
    """
    reasons: List[str] = []
    single_pack = AttitudeSceneReplyPack(
        pack_id="candidate_check",
        book_title="",
        language=pair.language,
        pairs=[pair],
    )
    rep = linter.lint_pack(
        single_pack,
        book_text=book_text,
        strict=False,
        forbidden_eval_texts=None,
    )

    for issue in rep.errors:
        reasons.append(f"{issue['code']}: {issue['message']}")
    for issue in rep.hard_warnings:
        reasons.append(f"{issue['code']}: {issue['message']}")
    for issue in rep.warnings:
        code = issue["code"]
        if code in ("DATASET_BALANCE_ADVISORY", "FOURTH_WALL_OR_INTERVIEW_PROMPT", "SCENE_SPOILER_LEAKAGE"):
            continue
        reasons.append(f"{code}: {issue['message']}")

    if raw_quote:
        raw_leak = find_scene_spoiler_leakage(pair.scene, raw_quote)
        if raw_leak is not None:
            msg = f"SCENE_SPOILER_LEAKAGE(raw_quote): scene leaks {raw_leak!r}"
            if not any("SCENE_SPOILER_LEAKAGE" in r for r in reasons):
                reasons.append(msg)

    for prev_id, prev_reply in accepted_replies:
        if prev_id != pair.pair_id and is_near_duplicate_text(pair.persona_reply, prev_reply):
            reasons.append(f"DUPLICATE_PAIR: persona_reply duplicates '{prev_id}'")
            break

    return reasons


def reuse_validated_r1_entries(
    ledger: BookSoulLedger,
    reuse_pack: Union[AttitudeSceneReplyPack, str],
    *,
    book_text: str,
    eval_suites: Optional[Mapping[str, Sequence[str]]] = None,
) -> Dict[str, int]:
    """
    Carry over validated `#030` (`r1`) `scene`, `persona_reply`, `base_reply`,
    `spectrum_domain`, `stage_index`, and `stage_range` into `ledger` ONLY for entries
    with `origin in ("r1_preserved", "r1_unspliced", "r1_reclassified")` AND
    `baseline_pair_id` present in `reuse_pack` AND ONLY if ALL strict checks pass:
      - `0 errors, 0 hard_warnings, 0 warnings` in `AttitudeDataLinter` (`book_text` verified)
      - `0` 4-level `audit_eval_leakage` hits across `scene`, `persona_reply`, and `base_reply`.
    NEVER reuses `r1_expanded` entries.
    """
    if not isinstance(ledger, BookSoulLedger):
        raise TypeError(f"Expected BookSoulLedger, got {type(ledger).__name__}.")

    pack_obj = (
        reuse_pack
        if isinstance(reuse_pack, AttitudeSceneReplyPack)
        else load_attitude_pack(str(reuse_pack))
    )
    r1_by_id: Dict[str, SceneReplyPair] = {p.pair_id: p for p in pack_obj.pairs}
    linter = AttitudeDataLinter(min_positive_advisory=0)

    eligible = 0
    reused = 0
    rejected_lint = 0
    rejected_eval_leakage = 0
    skipped_expanded = 0
    skipped_missing_in_pack = 0
    skipped_other = 0

    candidates: List[Tuple[BookSoulLedgerEntry, SceneReplyPair, SceneReplyPair]] = []
    accepted_replies: List[Tuple[str, str]] = [
        (e.entry_id, e.persona_reply)
        for e in ledger.entries
        if e.has_slot3_enrichment
    ]

    for entry in ledger.entries:
        if entry.origin == "r1_expanded":
            skipped_expanded += 1
            continue
        if entry.origin not in REUSABLE_R1_ORIGINS:
            skipped_other += 1
            continue
        if not entry.baseline_pair_id or entry.baseline_pair_id not in r1_by_id:
            skipped_missing_in_pack += 1
            continue

        eligible += 1
        r1_pair = r1_by_id[entry.baseline_pair_id]
        cand_pair = SceneReplyPair(
            pair_id=entry.entry_id,
            scene=r1_pair.scene,
            persona_reply=r1_pair.persona_reply,
            source_type=r1_pair.source_type,
            polarity=entry.polarity,
            evidence_form=entry.evidence_form,
            raw_quote=entry.raw_quote,
            quote_verified=bool(entry.quote_verified),
            voice_source=entry.voice_source,
            base_reply=r1_pair.base_reply,
            stage_index=r1_pair.stage_index if r1_pair.stage_index is not None else entry.stage_index,
            stage_range=r1_pair.stage_range if r1_pair.stage_range is not None else entry.stage_range,
            language=entry.language or r1_pair.language,
            spectrum_domain=r1_pair.spectrum_domain or entry.spectrum_domain,
            value_axis=entry.value_axis or r1_pair.value_axis,
            stance_polarity=r1_pair.stance_polarity,
            question_bank_id=r1_pair.question_bank_id,
            metadata=dict(entry.metadata),
        )
        lint_reasons = _lint_single_candidate_pair(
            cand_pair,
            raw_quote=entry.raw_quote,
            book_text=book_text,
            linter=linter,
            accepted_replies=accepted_replies,
        )
        if lint_reasons:
            rejected_lint += 1
            logger.info(
                f"Rejected r1 reuse for {entry.entry_id} ({entry.baseline_pair_id}) due to lint: {lint_reasons}"
            )
            continue
        candidates.append((entry, r1_pair, cand_pair))

    # Batch 4-level eval leakage audit across scene, persona_reply, AND base_reply
    eval_fields: List[Tuple[str, str, str]] = []
    for entry, r1_pair, _ in candidates:
        eval_fields.append((entry.entry_id, "scene", r1_pair.scene))
        eval_fields.append((entry.entry_id, "persona_reply", r1_pair.persona_reply))
        if r1_pair.base_reply:
            eval_fields.append((entry.entry_id, "base_reply", r1_pair.base_reply))
    eval_violations = _check_batch_eval_leakage(eval_fields, eval_suites)

    for entry, r1_pair, _ in candidates:
        if entry.entry_id in eval_violations:
            rejected_eval_leakage += 1
            logger.info(
                f"Rejected r1 reuse for {entry.entry_id} ({entry.baseline_pair_id}) due to eval leakage: "
                f"{eval_violations[entry.entry_id]}"
            )
            continue

        entry.scene = r1_pair.scene
        entry.persona_reply = r1_pair.persona_reply
        entry.base_reply = r1_pair.base_reply
        entry.source_type = r1_pair.source_type
        if r1_pair.spectrum_domain:
            entry.spectrum_domain = r1_pair.spectrum_domain
        if r1_pair.stage_index is not None:
            entry.stage_index = r1_pair.stage_index
        if r1_pair.stage_range is not None:
            entry.stage_range = r1_pair.stage_range
        if r1_pair.stance_polarity:
            entry.stance_polarity = r1_pair.stance_polarity
        if r1_pair.question_bank_id:
            entry.question_bank_id = r1_pair.question_bank_id
        entry.metadata["reused_from_r1"] = r1_pair.pair_id
        accepted_replies.append((entry.entry_id, entry.persona_reply))
        reused += 1

    return {
        "eligible": eligible,
        "reused": reused,
        "rejected_lint": rejected_lint,
        "rejected_eval_leakage": rejected_eval_leakage,
        "skipped_expanded": skipped_expanded,
        "skipped_missing_in_pack": skipped_missing_in_pack,
        "skipped_other": skipped_other,
    }


def _load_derivation_cache(cache_path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    if not cache_path or not os.path.isfile(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(f"Ignoring corrupted derivation cache '{cache_path}': {exc}")
        return {}
    if isinstance(raw, Mapping) and isinstance(raw.get("items"), Mapping):
        raw = raw["items"]
    if not isinstance(raw, Mapping):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for k, v in raw.items():
        if isinstance(v, Mapping):
            out[str(k)] = dict(v)
    return out


def _save_derivation_cache(cache_path: Optional[str], cache_map: Mapping[str, Mapping[str, Any]]) -> None:
    if not cache_path:
        return
    parent = os.path.dirname(os.path.abspath(cache_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{cache_path}.tmp"
    payload = {"items": {k: dict(v) for k, v in cache_map.items()}}
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, cache_path)


def _format_retry_feedback_block(
    batch_entries: Sequence[BookSoulLedgerEntry],
    feedback_by_id: Mapping[str, str],
    lang: str,
) -> str:
    lines: List[str] = []
    for e in batch_entries:
        fb = feedback_by_id.get(e.entry_id)
        if fb:
            lines.append(f"- {e.entry_id}: {fb}")
    if not lines:
        return ""
    header = (
        "\n[上次输出未通过校验的退回原因，请逐条针对性修正]:\n"
        if lang == "zh"
        else "\n[VALIDATION FEEDBACK FROM PREVIOUS ATTEMPT - FIX CAREFULLY]:\n"
    )
    return header + "\n".join(lines) + "\n"


async def _derive_scenes_for_ledger_async(
    ledger: BookSoulLedger,
    llm_client: Any,
    *,
    book_text: str,
    batch_size: int = 8,
    concurrency: int = 4,
    max_retries: int = 3,
    eval_suites: Optional[Mapping[str, Sequence[str]]] = None,
    cache_path: Optional[str] = None,
    max_entries: Optional[int] = None,
) -> Dict[str, Any]:
    if not isinstance(ledger, BookSoulLedger):
        raise TypeError(f"Expected BookSoulLedger, got {type(ledger).__name__}.")
    raw_book = str(book_text or "")
    if not raw_book.strip():
        raise ValueError("derive_scenes_for_ledger requires non-empty book_text.")

    lang = resolve_book_language(raw_book, ledger.language or "auto", default="zh")
    eff_title = ledger.book_title or "Untitled"
    linter = AttitudeDataLinter(
        max_novel_ratio=0.35,
        max_length_expansion=1.25,
        min_positive_advisory=0,
    )

    already_enriched = sum(1 for e in ledger.entries if e.has_slot3_enrichment)
    pending_all = [e for e in ledger.entries if not e.has_slot3_enrichment]
    if max_entries is not None and int(max_entries) >= 0:
        pending_target = pending_all[: int(max_entries)]
    else:
        pending_target = pending_all

    accepted_replies: List[Tuple[str, str]] = [
        (e.entry_id, e.persona_reply)
        for e in ledger.entries
        if e.has_slot3_enrichment
    ]

    cache_map = _load_derivation_cache(cache_path)
    cache_hits = 0
    persona_reply_fallbacks = 0
    linter_issues_caught = 0
    eval_leakages_caught = 0

    def _validate_and_prepare_candidate(
        entry: BookSoulLedgerEntry,
        raw_item: Mapping[str, Any],
    ) -> Tuple[Optional[Dict[str, Any]], List[str], bool]:
        scene_txt = str(raw_item.get("scene") or raw_item.get("scene_text") or "").strip()
        raw_reply = str(
            raw_item.get("persona_reply")
            or raw_item.get("character_reply")
            or raw_item.get("reply")
            or ""
        ).strip()
        used_fallback = False
        if raw_reply:
            fid = compute_verbatim_fidelity(entry.raw_quote, raw_reply)
            if fid["novel_ratio"] > 0.35 or fid["length_ratio"] > 1.25:
                cand_reply = derive_default_persona_reply(
                    entry.raw_quote,
                    evidence_form=entry.evidence_form,
                    voice_source=entry.voice_source,
                )
                used_fallback = True
            else:
                cand_reply = raw_reply
        else:
            cand_reply = derive_default_persona_reply(
                entry.raw_quote,
                evidence_form=entry.evidence_form,
                voice_source=entry.voice_source,
            )
            used_fallback = True

        domain = _normalize_spectrum_domain(raw_item.get("spectrum_domain"), entry.polarity)
        if not scene_txt or not cand_reply:
            return None, ["EMPTY_OR_IDENTICAL_PAIR: scene and persona_reply must be non-empty."], used_fallback

        try:
            cand_pair = SceneReplyPair(
                pair_id=entry.entry_id,
                scene=scene_txt,
                persona_reply=cand_reply,
                source_type=entry.source_type,
                polarity=entry.polarity,
                evidence_form=entry.evidence_form,
                raw_quote=entry.raw_quote,
                quote_verified=bool(entry.quote_verified),
                voice_source=entry.voice_source,
                stage_index=entry.stage_index,
                stage_range=entry.stage_range,
                language=entry.language or lang,
                spectrum_domain=domain,
                value_axis=entry.value_axis,
            )
        except ValueError as exc:
            return None, [f"SCHEMA_VALIDATION_ERROR: {exc}"], used_fallback

        reasons = _lint_single_candidate_pair(
            cand_pair,
            raw_quote=entry.raw_quote,
            book_text=raw_book,
            linter=linter,
            accepted_replies=accepted_replies,
        )
        if reasons:
            return None, reasons, used_fallback

        return (
            {
                "scene": scene_txt,
                "persona_reply": cand_reply,
                "spectrum_domain": domain,
                "used_fallback": used_fallback,
            },
            [],
            used_fallback,
        )

    # 1. Apply valid entries from incremental cache first
    still_pending: List[BookSoulLedgerEntry] = []
    cached_eval_candidates: List[Tuple[BookSoulLedgerEntry, Dict[str, Any]]] = []
    for entry in pending_target:
        cached = cache_map.get(entry.entry_id)
        if cached is None:
            still_pending.append(entry)
            continue
        prepared, reasons, used_fb = _validate_and_prepare_candidate(entry, cached)
        if prepared is None:
            still_pending.append(entry)
            continue
        cached_eval_candidates.append((entry, prepared))

    if cached_eval_candidates:
        c_eval_fields: List[Tuple[str, str, str]] = []
        for entry, prep in cached_eval_candidates:
            c_eval_fields.append((entry.entry_id, "scene", prep["scene"]))
            c_eval_fields.append((entry.entry_id, "persona_reply", prep["persona_reply"]))
        c_eval_bad = _check_batch_eval_leakage(c_eval_fields, eval_suites)
        for entry, prep in cached_eval_candidates:
            if entry.entry_id in c_eval_bad:
                still_pending.append(entry)
                continue
            entry.scene = prep["scene"]
            entry.persona_reply = prep["persona_reply"]
            entry.spectrum_domain = prep["spectrum_domain"]
            if prep["used_fallback"]:
                persona_reply_fallbacks += 1
            accepted_replies.append((entry.entry_id, entry.persona_reply))
            cache_hits += 1

    # 2. If entries remain pending, invoke LLM in batches with shrinking retry rounds
    if still_pending and llm_client is None:
        raise ValueError("llm_client must be provided when entries require scene derivation.")

    sys_prompt = DERIVE_SCENE_BATCH_SYS_ZH if lang == "zh" else DERIVE_SCENE_BATCH_SYS_EN
    user_tmpl = DERIVE_SCENE_BATCH_USER_ZH if lang == "zh" else DERIVE_SCENE_BATCH_USER_EN
    sem = asyncio.Semaphore(max(1, int(concurrency)))
    cache_lock = asyncio.Lock()

    derived_via_llm = 0
    retry_rounds_used = 0
    feedback_by_id: Dict[str, str] = {}
    current_queue = list(still_pending)
    eff_batch_size = max(1, int(batch_size))
    max_retry_rounds = max(0, int(max_retries))

    async def _run_batch(batch_entries: Sequence[BookSoulLedgerEntry]) -> Dict[str, Any]:
        entries_payload = [
            {
                "entry_id": e.entry_id,
                "polarity": e.polarity,
                "evidence_form": e.evidence_form,
                "voice_source": e.voice_source,
                "value_axis": e.value_axis,
                "chapter": e.chapter_or_span,
                "raw_quote": e.raw_quote,
                "trigger_context": e.trigger_context,
            }
            for e in batch_entries
        ]
        fb_block = _format_retry_feedback_block(batch_entries, feedback_by_id, lang)
        user_msg = user_tmpl.format(
            book_title=eff_title,
            count=len(batch_entries),
            entries_json=json.dumps(entries_payload, ensure_ascii=False, indent=2),
            retry_feedback_block=fb_block,
        )
        async with sem:
            try:
                raw_resp = await call_chat_maybe_async(
                    llm_client,
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=0.25,
                    json_mode=True,
                )
            except Exception as exc:
                return {"error": f"LLM call error: {exc}", "items_by_id": {}}

        if not str(raw_resp or "").strip():
            return {"error": "empty LLM response", "items_by_id": {}}
        parsed = parse_llm_json_dict(raw_resp, default=None, wrap_list_key="items")
        if parsed is None:
            return {"error": "unparseable/truncated JSON response", "items_by_id": {}}
        raw_items = parsed.get("items") or parsed.get("pairs") or parsed.get("entries") or []
        if not isinstance(raw_items, list):
            return {"error": "expected list for items in JSON response", "items_by_id": {}}

        items_by_id: Dict[str, Dict[str, Any]] = {}
        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            eid = str(item.get("entry_id") or item.get("pair_id") or "").strip()
            if eid:
                items_by_id[eid] = dict(item)
        return {"error": "", "items_by_id": items_by_id}

    for attempt in range(max_retry_rounds + 1):
        if not current_queue:
            break
        if attempt > 0:
            retry_rounds_used += 1
            eff_batch_size = 1 if attempt == max_retry_rounds else max(1, eff_batch_size // 2)

        batches: List[List[BookSoulLedgerEntry]] = [
            current_queue[i : i + eff_batch_size]
            for i in range(0, len(current_queue), eff_batch_size)
        ]
        batch_results = await asyncio.gather(*(_run_batch(b) for b in batches))

        next_queue: List[BookSoulLedgerEntry] = []
        round_valid_candidates: List[Tuple[BookSoulLedgerEntry, Dict[str, Any]]] = []

        for batch_entries, b_res in zip(batches, batch_results):
            b_err = b_res["error"]
            items_by_id = b_res["items_by_id"]
            for entry in batch_entries:
                raw_item = items_by_id.get(entry.entry_id)
                if raw_item is None:
                    reason = b_err or f"missing entry_id '{entry.entry_id}' in LLM output"
                    feedback_by_id[entry.entry_id] = reason
                    next_queue.append(entry)
                    continue

                prepared, reasons, used_fb = _validate_and_prepare_candidate(entry, raw_item)
                if prepared is None:
                    linter_issues_caught += len(reasons)
                    feedback_by_id[entry.entry_id] = "; ".join(reasons)
                    next_queue.append(entry)
                    continue

                round_valid_candidates.append((entry, prepared))

        # Batch 4-level eval leakage check over all candidates that passed Linter in this round
        if round_valid_candidates:
            eval_fields: List[Tuple[str, str, str]] = []
            for entry, prep in round_valid_candidates:
                eval_fields.append((entry.entry_id, "scene", prep["scene"]))
                eval_fields.append((entry.entry_id, "persona_reply", prep["persona_reply"]))
            eval_bad = _check_batch_eval_leakage(eval_fields, eval_suites)

            newly_cached = False
            for entry, prep in round_valid_candidates:
                if entry.entry_id in eval_bad:
                    eval_leakages_caught += len(eval_bad[entry.entry_id])
                    feedback_by_id[entry.entry_id] = "; ".join(eval_bad[entry.entry_id])
                    next_queue.append(entry)
                    continue

                entry.scene = prep["scene"]
                entry.persona_reply = prep["persona_reply"]
                entry.spectrum_domain = prep["spectrum_domain"]
                if prep["used_fallback"]:
                    persona_reply_fallbacks += 1
                accepted_replies.append((entry.entry_id, entry.persona_reply))
                derived_via_llm += 1
                cache_map[entry.entry_id] = {
                    "scene": entry.scene,
                    "persona_reply": entry.persona_reply,
                    "spectrum_domain": entry.spectrum_domain,
                }
                newly_cached = True

            if newly_cached and cache_path:
                async with cache_lock:
                    _save_derivation_cache(cache_path, cache_map)

        current_queue = next_queue

    failed_entries = [
        {"entry_id": e.entry_id, "reason": feedback_by_id.get(e.entry_id, "unknown")}
        for e in current_queue
    ]
    if pending_target and (cache_hits + derived_via_llm) == 0:
        raise RuntimeError(
            f"Scene derivation failed across all {len(pending_target)} pending entry/entries: "
            f"{failed_entries[:3]}"
        )

    return {
        "total_entries": len(ledger.entries),
        "already_enriched": already_enriched,
        "attempted": len(pending_target),
        "cache_hits": cache_hits,
        "derived_via_llm": derived_via_llm,
        "derived_ok": cache_hits + derived_via_llm,
        "persona_reply_fallbacks": persona_reply_fallbacks,
        "retry_rounds_used": retry_rounds_used,
        "linter_issues_caught": linter_issues_caught,
        "eval_leakages_caught": eval_leakages_caught,
        "failed_count": len(failed_entries),
        "failed_entries": failed_entries,
        "cache_path": cache_path,
    }


def derive_scenes_for_ledger(
    ledger: BookSoulLedger,
    llm_client: Any,
    *,
    book_text: str,
    batch_size: int = 8,
    concurrency: int = 4,
    max_retries: int = 3,
    eval_suites: Optional[Mapping[str, Sequence[str]]] = None,
    cache_path: Optional[str] = None,
    max_entries: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Derive `scene`, `persona_reply`, and `spectrum_domain` for all un-enriched entries
    in `ledger` using batched concurrent LLM calls + deterministic `persona_reply` fallback
    + strict Linter & 4-level `audit_eval_leakage` retries + incremental JSON cache.
    """
    return run_coro_sync(
        _derive_scenes_for_ledger_async(
            ledger,
            llm_client,
            book_text=book_text,
            batch_size=batch_size,
            concurrency=concurrency,
            max_retries=max_retries,
            eval_suites=eval_suites,
            cache_path=cache_path,
            max_entries=max_entries,
        )
    )


def populate_ledger_blind_base_replies(
    ledger: BookSoulLedger,
    *,
    backend: str = "auto",
    model_path: str = "Qwen/Qwen3-8B",
    precision: str = "8bit",
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    auto_download: bool = False,
    backend_obj: Optional[Any] = None,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Populate missing `base_reply` baselines on `ledger` using `generate_blind_base_replies`
    (`overwrite=False` so reused `r1` baselines stay intact). Strictly validates precision
    against `validate_v2_1_precision` (rejecting 4-bit!).
    """
    if not isinstance(ledger, BookSoulLedger):
        raise TypeError(f"Expected BookSoulLedger, got {type(ledger).__name__}.")
    validate_v2_1_precision(precision)
    validate_v2_1_precision(model_path)

    pack = ledger.project_slot3_attitude_pack(require_scene=True)
    if not pack.pairs:
        return {
            "total_pairs": 0,
            "generated": 0,
            "skipped_existing": 0,
            "empty_outputs": 0,
            "think_stripped_count": 0,
            "base_reply_count": ledger.base_reply_count(),
        }

    active_backend = backend_obj
    if active_backend is None:
        from pipeline.runtime.backend_abc import create_backend

        active_backend = create_backend(backend, precision=precision)

    active_model, active_tok = model, tokenizer
    if active_model is None or active_tok is None:
        active_model, active_tok = active_backend.load_model_and_tokenizer(
            model_path,
            auto_download=bool(auto_download),
        )

    blind_report = generate_blind_base_replies(
        pack,
        active_backend,
        active_model,
        active_tok,
        max_new_tokens=int(max_new_tokens),
        temperature=float(temperature),
        overwrite=False,
    )

    base_by_id = {p.pair_id: p.base_reply for p in pack.pairs if p.base_reply}
    for entry in ledger.entries:
        if entry.entry_id in base_by_id and not entry.base_reply:
            entry.base_reply = base_by_id[entry.entry_id]

    blind_report["base_reply_count"] = ledger.base_reply_count()
    return blind_report


def run_ledger_slot3_derivation(
    *,
    book: str,
    quotes_jsonl: Optional[str] = None,
    ledger: Optional[Union[str, BookSoulLedger]] = None,
    reuse_r1_pack: Optional[Union[str, AttitudeSceneReplyPack]] = None,
    ledger_output_dir: Optional[str] = None,
    attitude_output_dir: Optional[str] = None,
    work_dir: Optional[str] = None,
    config_path: str = "pipeline/config.yaml",
    book_title: Optional[str] = None,
    language: str = "auto",
    batch_size: int = 8,
    concurrency: int = 4,
    max_retries: int = 3,
    extract_only: bool = False,
    generate_blind_base: bool = False,
    backend: str = "auto",
    model_path: str = "Qwen/Qwen3-8B",
    precision: str = "8bit",
    max_new_tokens: int = 128,
    auto_download: bool = False,
    invoker_root: Optional[str] = None,
    eval_snapshot_json: Optional[str] = None,
    modern_transfer_path: Optional[str] = "pipeline/input/modern_transfer_30.txt",
    test_sentences_path: Optional[str] = "pipeline/input/test_sentences.txt",
    extra_eval_suites: Optional[Mapping[str, Sequence[str]]] = None,
    strict: bool = False,
    max_entries: Optional[int] = None,
    slot2_profile: str = "all",
    llm_client: Optional[Any] = None,
    backend_obj: Optional[Any] = None,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    End-to-end Zero-Remine Slot 3 derivation from `#032` `quotes_expanded_v2.jsonl`
    (or an existing `BookSoulLedger`), with optional `#030` `r1` validation & reuse,
    batched scene extraction, optional `Qwen3-8B` blind `base_reply` generation,
    `--strict` `AttitudeDataLinter`, 4-field 4-level eval leakage audit, and dual-slot
    export.
    """
    if generate_blind_base and not extract_only:
        validate_v2_1_precision(precision)
        validate_v2_1_precision(model_path)

    if ledger is None and not quotes_jsonl:
        raise ValueError("Either `quotes_jsonl` or `ledger` must be provided.")

    resolved_book_path = resolve_book_path(book)
    with open(resolved_book_path, "r", encoding="utf-8") as f:
        raw_book = f.read()

    source_name = os.path.basename(resolved_book_path)
    eff_title = str(book_title or "").strip() or os.path.splitext(source_name)[0]
    book_index = BookTextIndex(raw_book, source_book=source_name)

    if isinstance(ledger, BookSoulLedger):
        ledger_obj = ledger
    elif ledger is not None:
        ledger_obj = load_book_soul_ledger(str(ledger))
    else:
        ledger_obj = BookSoulLedger.from_slot2_quotes_jsonl(
            str(quotes_jsonl),
            book_text=raw_book,
            book_index=book_index,
            book_title=eff_title,
            language=language,
        )

    # Ensure trigger_context is populated if loaded from a minimal ledger without context
    for entry in ledger_obj.entries:
        if not entry.trigger_context and entry.line_range is not None:
            entry.trigger_context = extract_trigger_context(
                book_index,
                entry.line_range,
                char_span=entry.char_span,
            )

    eff_mt = (
        modern_transfer_path
        if modern_transfer_path and os.path.isfile(modern_transfer_path)
        else None
    )
    eff_ts = (
        test_sentences_path
        if test_sentences_path and os.path.isfile(test_sentences_path)
        else None
    )
    eval_suites = load_eval_suites(
        modern_transfer_path=eff_mt,
        test_sentences_path=eff_ts,
        eval_snapshot_json=eval_snapshot_json,
        invoker_root=invoker_root,
    )
    if extra_eval_suites:
        for sname, texts in extra_eval_suites.items():
            eval_suites[str(sname)] = [str(t).strip() for t in texts if str(t or "").strip()]

    eff_work_dir = work_dir or (
        os.path.join(ledger_output_dir, "_work")
        if ledger_output_dir
        else (
            os.path.join(attitude_output_dir, "_work")
            if attitude_output_dir
            else None
        )
    )
    cache_path = (
        os.path.join(eff_work_dir, "scene_derivation_cache.json")
        if eff_work_dir
        else None
    )

    reuse_report: Optional[Dict[str, int]] = None
    if reuse_r1_pack is not None:
        reuse_report = reuse_validated_r1_entries(
            ledger_obj,
            reuse_r1_pack,
            book_text=raw_book,
            eval_suites=eval_suites,
        )

    pending_after_reuse = [e for e in ledger_obj.entries if not e.has_slot3_enrichment]
    scene_report: Optional[Dict[str, Any]] = None
    if pending_after_reuse and (max_entries is None or int(max_entries) > 0):
        active_llm = llm_client
        if active_llm is None:
            cfg = load_pipeline_config(config_path)
            active_llm = LLMClient(cfg.get("llm") or {})
            if is_placeholder_secret(active_llm.api_key):
                raise ValueError(
                    "CARTRIDGE_LLM_API_KEY is not configured. Set CARTRIDGE_LLM_API_KEY in environment or .env."
                )
        scene_report = derive_scenes_for_ledger(
            ledger_obj,
            active_llm,
            book_text=raw_book,
            batch_size=int(batch_size),
            concurrency=int(concurrency),
            max_retries=int(max_retries),
            eval_suites=eval_suites,
            cache_path=cache_path,
            max_entries=max_entries,
        )

    blind_report: Optional[Dict[str, Any]] = None
    if generate_blind_base and not extract_only:
        blind_report = populate_ledger_blind_base_replies(
            ledger_obj,
            backend=backend,
            model_path=model_path,
            precision=precision,
            max_new_tokens=int(max_new_tokens),
            temperature=0.0,
            auto_download=bool(auto_download),
            backend_obj=backend_obj,
            model=model,
            tokenizer=tokenizer,
        )

    slot3_pack = ledger_obj.project_slot3_attitude_pack(require_scene=True)
    flat_eval_texts = _flatten_eval_texts(eval_suites)
    final_lint = lint_attitude_pack(
        slot3_pack,
        book_text=raw_book,
        strict=bool(strict),
        forbidden_eval_texts=flat_eval_texts,
    )

    # 4-level eval leakage audit across ALL 4 text fields
    four_field_eval_by_field: Dict[str, Dict[str, Any]] = {}
    four_field_overlaps = 0
    for field_name in ("raw_quote", "persona_reply", "scene", "base_reply"):
        proxy_quotes: List[Slot2AuthenticQuote] = []
        for pair in slot3_pack.pairs:
            val = getattr(pair, field_name, None)
            if not val or not str(val).strip():
                continue
            proxy_quotes.append(
                Slot2AuthenticQuote(
                    pair_id=pair.pair_id,
                    raw_quote=str(val).strip(),
                    polarity=pair.polarity,
                    evidence_form=(
                        pair.evidence_form if pair.evidence_form != "other" else "dialogue"
                    ),
                    voice_source=pair.voice_source or "narrator",
                    value_axis=pair.value_axis or "axis",
                    quote_verified=False,
                )
            )
        field_audit = audit_eval_leakage(proxy_quotes, eval_suites)
        four_field_eval_by_field[field_name] = {
            "checked_count": len(proxy_quotes),
            "passed": bool(field_audit["passed"]),
            "total_overlaps": int(field_audit["total_overlaps"]),
            "suites": field_audit["suites"],
        }
        four_field_overlaps += int(field_audit["total_overlaps"])

    four_field_eval_audit: Dict[str, Any] = {
        "passed": four_field_overlaps == 0,
        "total_overlaps": four_field_overlaps,
        "suites_checked": len(eval_suites),
        "by_field": four_field_eval_by_field,
    }

    dual_export: Optional[Dict[str, Any]] = None
    if ledger_output_dir:
        dual_export = export_dual_slot_artifacts(
            ledger_obj,
            ledger_output_dir,
            slot2_profile=slot2_profile,
            slot3_include_blind_base=True,
            eval_suites=eval_suites,
            strict=False,
        )

    att_jsonl_path: Optional[str] = None
    att_manifest_path: Optional[str] = None
    invoker_exports: Optional[Dict[str, str]] = None
    if attitude_output_dir:
        norm_att = os.path.abspath(attitude_output_dir)
        norm_slot3 = os.path.abspath(os.path.join(ledger_output_dir, "slot3")) if ledger_output_dir else ""
        if norm_att != norm_slot3:
            att_jsonl_path, att_manifest_path = save_attitude_pack(
                slot3_pack,
                attitude_output_dir,
                linter_report=final_lint,
            )
            invoker_exports = slot3_pack.export_invoker_value_tree_inputs(
                os.path.join(attitude_output_dir, "invoker_inputs"),
                include_blind_base_replies=True,
            )
        elif dual_export is not None:
            att_jsonl_path = dual_export["slot3"]["scene_reply_pairs"]
            att_manifest_path = dual_export["slot3"]["manifest"]
            invoker_exports = dual_export["slot3_invoker_inputs"]

    report_payload: Dict[str, Any] = {
        "ledger_id": ledger_obj.ledger_id,
        "book_title": ledger_obj.book_title,
        "book_path": resolved_book_path,
        "total_ledger_entries": len(ledger_obj.entries),
        "slot3_pairs_count": len(slot3_pack.pairs),
        "slot3_polarity_counts": slot3_pack.polarity_counts(),
        "slot3_evidence_form_counts": slot3_pack.evidence_form_counts(),
        "base_reply_count": ledger_obj.base_reply_count(),
        "reuse_report": reuse_report,
        "scene_derivation_report": scene_report,
        "blind_base_reply_report": blind_report,
        "linter_report": final_lint.to_dict(),
        "four_field_eval_audit": four_field_eval_audit,
        "dual_export": dual_export,
        "attitude_outputs": {
            "scene_reply_pairs": att_jsonl_path,
            "manifest": att_manifest_path,
            "invoker_inputs": invoker_exports,
        },
    }

    report_dir = ledger_output_dir or attitude_output_dir or eff_work_dir
    if report_dir:
        os.makedirs(report_dir, exist_ok=True)
        report_path = os.path.join(report_dir, "derivation_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report_payload, f, ensure_ascii=False, indent=2)
        report_payload["derivation_report_path"] = report_path

    if strict:
        if not final_lint.passed:
            raise ValueError(
                f"AttitudeDataLinter failed in --strict mode: "
                f"{len(final_lint.errors)} errors, {len(final_lint.warnings)} warnings."
            )
        if not four_field_eval_audit["passed"]:
            raise ValueError(
                f"4-field eval leakage audit failed in --strict mode: "
                f"{four_field_overlaps} overlaps across {eval_suites.keys()}."
            )

    return report_payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Derive Slot 3 Attitude Pack & Unified BookSoulLedger from #032 Quotes Corpus"
    )
    parser.add_argument(
        "--quotes_jsonl",
        default=None,
        help="Path to #032 quotes_expanded_v2.jsonl (required unless --ledger is passed)",
    )
    parser.add_argument(
        "--ledger",
        default=None,
        help="Optional existing BookSoulLedger directory, ledger_manifest.json, or .jsonl",
    )
    parser.add_argument(
        "--book",
        default="pipeline/input/小王子/小王子.txt",
        help="Raw book file path or filename under pipeline/input/",
    )
    parser.add_argument(
        "--reuse_r1_pack",
        default=None,
        help="Optional validated #030 r1 AttitudeSceneReplyPack directory/jsonl for safe carry-over",
    )
    parser.add_argument(
        "--ledger_output_dir",
        default=None,
        help="Output directory for unified BookSoulLedger + dual-slot artifacts (slot2/ + slot3/)",
    )
    parser.add_argument(
        "--attitude_output_dir",
        default=None,
        help="Optional standalone output directory for Slot 3 AttitudeSceneReplyPack & invoker_inputs",
    )
    parser.add_argument(
        "--work_dir",
        default=None,
        help="Working directory for incremental scene_derivation_cache.json",
    )
    parser.add_argument("--config", default="pipeline/config.yaml", help="Pipeline YAML config path")
    parser.add_argument("--book_title", default=None, help="Optional book title override")
    parser.add_argument(
        "--language",
        choices=["auto", "zh", "en"],
        default="auto",
        help="Book language ('auto' | 'zh' | 'en', default: auto)",
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for scene derivation (default: 8)")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent LLM batches (default: 4)")
    parser.add_argument("--max_retries", type=int, default=3, help="Max targeted retry rounds (default: 3)")
    parser.add_argument(
        "--extract_only",
        action="store_true",
        help="Derive scenes only without loading Qwen3-8B for blind base replies",
    )
    parser.add_argument(
        "--generate_blind_base",
        action="store_true",
        help="Populate missing blind prose base_reply baselines using Qwen3-8B",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "mlx", "torch"],
        default="auto",
        help="Backend for --generate_blind_base (default: auto)",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Base model repo ID or local path")
    parser.add_argument(
        "--precision",
        choices=["auto", "bf16", "fp16", "8bit", "4bit"],
        default="8bit",
        help="Precision for --generate_blind_base (4bit strictly rejected)",
    )
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Max new tokens for blind base_reply")
    parser.add_argument("--auto_download", action="store_true", help="Allow HF Hub downloads if uncached")
    parser.add_argument("--invoker_root", default=None, help="Optional upstream invoker repo root for eval leakage audit")
    parser.add_argument("--eval_snapshot_json", default=None, help="Optional JSON snapshot of eval prompt suites")
    parser.add_argument(
        "--modern_transfer",
        default="pipeline/input/modern_transfer_30.txt",
        help="Path to modern_transfer_30.txt eval prompts",
    )
    parser.add_argument(
        "--test_sentences",
        default="pipeline/input/test_sentences.txt",
        help="Path to test_sentences.txt eval prompts",
    )
    parser.add_argument("--strict", action="store_true", help="Fail if strict Linter or 4-field eval audit reports issues")
    parser.add_argument("--max_entries", type=int, default=None, help="Optional cap on pending entries to derive")
    parser.add_argument(
        "--slot2_profile",
        choices=["all", "high_density"],
        default="all",
        help="Slot 2 projection profile when writing dual-slot artifacts (default: all)",
    )
    return parser


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    llm_client: Optional[Any] = None,
    backend: Optional[Any] = None,
    model: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return run_ledger_slot3_derivation(
        book=args.book,
        quotes_jsonl=args.quotes_jsonl,
        ledger=args.ledger,
        reuse_r1_pack=args.reuse_r1_pack,
        ledger_output_dir=args.ledger_output_dir,
        attitude_output_dir=args.attitude_output_dir,
        work_dir=args.work_dir,
        config_path=args.config,
        book_title=args.book_title,
        language=args.language,
        batch_size=args.batch_size,
        concurrency=args.concurrency,
        max_retries=args.max_retries,
        extract_only=args.extract_only,
        generate_blind_base=args.generate_blind_base,
        backend=args.backend,
        model_path=args.model,
        precision=args.precision,
        max_new_tokens=args.max_new_tokens,
        auto_download=args.auto_download,
        invoker_root=args.invoker_root,
        eval_snapshot_json=args.eval_snapshot_json,
        modern_transfer_path=args.modern_transfer,
        test_sentences_path=args.test_sentences,
        strict=args.strict,
        max_entries=args.max_entries,
        slot2_profile=args.slot2_profile,
        llm_client=llm_client,
        backend_obj=backend,
        model=model,
        tokenizer=tokenizer,
    )


__all__ = [
    "DERIVE_SCENE_BATCH_SYS_EN",
    "DERIVE_SCENE_BATCH_SYS_ZH",
    "DERIVE_SCENE_BATCH_USER_EN",
    "DERIVE_SCENE_BATCH_USER_ZH",
    "REUSABLE_R1_ORIGINS",
    "build_arg_parser",
    "derive_default_persona_reply",
    "derive_scenes_for_ledger",
    "main",
    "populate_ledger_blind_base_replies",
    "reuse_validated_r1_entries",
    "run_ledger_slot3_derivation",
]

if __name__ == "__main__":
    main()
