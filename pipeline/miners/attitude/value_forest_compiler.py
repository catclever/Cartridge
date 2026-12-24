"""
Slot 3 (`Attitude`) Zero-SAE ValueForest (`#049`) + Lead-Window Anti-Capitulation
(`#050 v2` Token-0) Compiler & `ValueForestAttitudeAssembler`
(`pipeline/miners/attitude/value_forest_compiler.py`).

Pure-NumPy `float64` Stage-A & Stage-B compiler consuming `BookSoulLedger` or
`AttitudeSceneReplyPack` (`LittlePrince_attitude_v2`), enforcing:
  1. Zero-SAE `carrier_mode="residual_low_rank"` & 4-bit precision ban.
  2. Full-D Woodbury-Fisher multi-prototype probing (`probe_space="full_d"`,
     `gate_activation="tanh"`) preserving natural layer RMS scale — never re-normalizing
     inside a 32-dim PCA `U_bank`.
  3. Pure-objective `D_off` hard deadzone iron law (`deadzone_extra_margin >= 0.08` floor):
     `sieved_neutral` ONLY estimates `format_axis_dst` (when coherence >= 0.35), and neither
     `sieved_neutral` nor `SCENE_SHELL_CALIBRATION_PAIRS` / literary narratives EVER enter
     hard `max_off` deadzone calibration!
  4. `shell_mode="c2a"` default (omitting Rank-2 `V_shell` to avoid literary story-tech FPR
     leakage) vs explicit `shell_mode="c1_c2a"` opt-in.
  5. Chat-template aligned `[u0, u1)` user-span + `outlier_multiplier=5.0` pooling, exact
     Tap A `<|im_end|>` (`u1`, `tap_a_mode="im_end"`) alignment, and exact reply-only token
     slicing (`prompt_len`) for `persona_mean`/`persona_lead[:12]` & `base_mean`/`base_lead[:12]`.
  6. Top-down ancestor orthogonalization (`orthogonalize_forest_bank`, `max|cos| < 1e-6`),
     `#050 v2` `LeadAntiCapitulationSpec` with safe margin clamping (`0 <= margin <= 0.55 * sec_mean`),
     `linear_attention` hard rejection, optional `auto_layers` V3 golden layer discovery, and
     production zero-SAE slice export (`export_slot3_zero_sae_slice`).
"""

from __future__ import annotations

import copy
import json
import math
import os
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from pipeline.libs.hf_resolver import validate_v2_1_precision
from pipeline.miners.attitude.base import BaseAttitudeAssembler
from pipeline.miners.attitude.book_miner import generate_blind_base_replies, mine_attitude_pairs_from_book
from pipeline.miners.attitude.d_off_bank import get_d_off_objective_prompts
from pipeline.miners.attitude.layer_finder import (
    _encode_text_ids,
    _extract_multilayer_items,
    _pool_span_with_outlier_guard,
    discover_golden_layers,
    fit_woodbury_fisher_direction,
)
from pipeline.miners.attitude.schema import (
    AttitudeSceneReplyPack,
    SceneReplyPair,
    load_attitude_pack,
)
from pipeline.miners.book_soul_ledger import BookSoulLedger, load_book_soul_ledger
from pipeline.miners.cognition_multitopic import STORY_WRAPPED_TECH_PROMPTS
from pipeline.runtime.backend_abc import (
    assert_no_linear_attention_layers,
    list_all_layer_types,
)
from pipeline.runtime.chat_window import (
    _find_latest_user_turn_bounds,
    format_messages_for_tokenizer,
    has_chat_turn_marker,
    resolve_chat_role_token_ids,
)
from pipeline.runtime.slot2_cognition import (
    orthonormalize_columns,
    project_out_orthonormal,
    unit_vector_f64,
)
from pipeline.runtime.slot3_attitude import (
    LEGAL_CROSS_TREE_MODES,
    AfterglowImpulseSpec,
    LeadAntiCapitulationSpec,
    MultiLayerValueTreeBank,
    MultiLayerValueTreeCluster,
    ResidualSteerSlice,
    TapAIntentionProbeSpec,
    ValueForestNodeSpec,
    ValueForestTopology,
    export_cartridge_v2_6_attitude_coexistence_spec,
    validate_attitude_v2_6_contract,
)

# 24 topic-matched (long_scene, short_scene) neutral calibration pairs (`#041`),
# strictly disjoint from eval suites and persona books. Used ONLY for opt-in `shell_mode="c1_c2a"`
# Rank-2 `V_shell` projection — NEVER enters hard `max_off` deadzone calibration!
SCENE_SHELL_CALIBRATION_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("周二下班后我冒着毛毛雨去小区门口的生鲜超市买菜，收银台排了五六个人，结完账拎着袋子走到楼下才想起忘记买生姜了，晚饭改做番茄炒蛋方便吗？", "晚饭想做番茄炒蛋，不放生姜行不行？"),
    ("今天上午出门前看窗外阴沉沉的，手机天气预报说午后三点开始有阵雨并伴随四级东北风，我骑自行车去两公里外的图书馆，带雨衣还是折伞更合适？", "午后有阵雨和四级风，骑车出门带雨衣还是雨伞好？"),
    ("周末整理阳台花架时发现两盆绿萝的土表已经发白板结，根系从盆底排水孔露出来一点，准备换大一号的透气陶盆，换盆后需要立刻浇透水吗？", "绿萝换完新花盆后要立刻浇透水吗？"),
    ("昨晚把羽绒服放进滚筒洗衣机选了轻柔模式，洗完拿出来发现局部羽绒结成小块，现在正平铺在通风的晾衣架上，有什么办法能让它恢复蓬松？", "羽绒服洗完结块怎么拍回蓬松？"),
    ("准备这周五坐早班高铁去邻市办事，发车时间是七点二十，从家里打车到车站平时要四十分钟，早高峰可能会堵车，我几点出门进站比较稳妥？", "早七点二十的高铁，提前多久出门到车站稳妥？"),
    ("厨房水槽下面的软管接口这几天偶尔渗出几滴水，用纸巾擦干后过两小时又能摸到潮气，家里备了生料带和活动扳手，自己拆下来重新缠一下能修好吗？", "厨房水槽软管轻微渗水，缠生料带能修好吗？"),
    ("前天在农贸市场买了两斤刚挖出来的嫩姜和一袋红糖，打算周末熬一小锅红糖姜茶装进玻璃罐冷藏，普通冰箱冷藏室大概能保存几天不变味？", "自制红糖姜茶放冰箱冷藏能存几天？"),
    ("最近换了一套纯棉四件套，说明书上写着初次洗涤建议用冷水加少量中性洗涤剂单独过水，请问烘干机低温烘干会不会导致纯棉被套缩水变形？", "纯棉四件套用低温烘干会缩水吗？"),
    ("书房木门合页最近每次开关都发出刺耳的吱呀声，手边没有专门的机械润滑油，用家里平时擦缝纫机的白油或者滴一点食用油涂上去哪个更合适？", "木门合页响，涂缝纫机油还是食用油好？"),
    ("家里老人平时习惯上午十点在公园散步四十分钟，这几天连续高温预警，早上七点太阳就已经很晒，改为傍晚六点半以后出门散步需要注意补水吗？", "高温天傍晚散步需要注意什么补水事项？"),
    ("新买的不锈钢保温杯刚拆封闻起来有一点出厂金属味，说明书建议先用温水和中性洗洁精刷洗，能不能顺便放一点小苏打泡半小时去味？", "新保温杯用小苏打泡半小时去味可以吗？"),
    ("昨天煮了一大锅绿豆汤没喝完，晾凉后倒进陶瓷碗盖上保鲜膜放进了冰箱，今天中午拿出来看汤色有点偏红，这是正常氧化还是变质了？", "绿豆汤冷藏后变红是正常氧化吗？"),
    ("阳台纱窗积了一整季的灰尘和柳絮，拆下来直接拿花洒冲洗怕把窗框弄变形，用湿海绵配合软毛刷顺着网眼轻轻擦拭是不是更省事？", "纱窗积灰不拆卸直接用湿海绵擦干净吗？"),
    ("下周要去社区医院做常规年度体检，预约单上写着抽血和腹部超声需要空腹八小时以上，头天晚上十点以后还能喝几口白开水吗？", "体检要求空腹，前一晚十点后能喝白开水吗？"),
    ("家里路由器放在客厅电视柜角落里，主卧隔着两堵承重墙晚上看视频经常缓冲，如果把路由器挪到走廊中间的鞋柜顶部，无线信号能明显改善吗？", "路由器从客厅角落移到走廊中间能改善卧室信号吗？"),
    ("买回来的新鲜香菇一次吃不完，洗干净以后再放冰箱好像容易发黏，是不是应该先别沾水，用厨房纸吸干表面潮气后放保鲜袋冷藏？", "新鲜香菇不洗直接用厨房纸包着冷藏更好吗？"),
    ("平时穿的白色网面运动鞋鞋头蹭上了一点泥渍，直接丢进洗衣机怕把鞋底胶水泡开，用旧牙刷蘸一点中性肥皂水局部刷洗再阴干可行吗？", "白网面运动鞋用牙刷蘸肥皂水刷洗可行吗？"),
    ("书桌上那盏台灯最近调到最亮挡时会轻微闪烁，换了同规格的新 LED 灯泡后现象消失了，旧灯泡外壳有点发烫，是不是驱动电源老化了？", "LED 台灯最亮挡闪烁、换新灯泡就好了，是旧灯老化吗？"),
    ("冰箱冷冻室抽屉边缘结了一层厚霜，每次推拉都很费劲，打算周末断电除霜，提前把肉类装进保温袋并放两块冰袋能撑两个小时不化冻吗？", "冰箱断电除霜两小时，肉类放保温袋加冰袋会化吗？"),
    ("楼下快递驿站晚上八点关门，我今天加班大概要八点半才能到小区，包裹里只是两本平装书，明天中午再去取会被退回吗？", "快递晚一天去驿站取会被退回吗？"),
    ("客厅木地板靠近落地窗的那一小块长期晒太阳颜色变浅了，准备周末给窗户加装一层半遮光白纱帘，顺便把地毯换个方向铺能缓解色差吗？", "加装白纱帘能减缓木地板日晒褪色吗？"),
    ("刚煮好的白米饭如果一时吃不完，留在电饭锅里一直开着保温功能容易把锅底焖黄变干，趁热拨松盛到保鲜盒里晾凉冷藏，明天微波加热要洒点水吗？", "剩米饭冷藏后微波加热前需要洒一点水吗？"),
    ("去公园拍风景忘了带三脚架，傍晚光线暗下来快门速度降到三十分之一秒，手端着相机容易糊片，把身体靠在栏杆上并调高一点 ISO 会有帮助吗？", "傍晚没带三脚架，靠栏杆并提高 ISO 能防手抖吗？"),
    ("办公椅的气压杆升降有点卡顿，坐上去偶尔会缓慢下沉两厘米，这椅子已经用了四年多，这种情况是不是直接更换新气压棒比修更安全？", "办公椅气压杆缓慢下沉，直接换新气压棒更安全吗？"),
)

DEFAULT_ATTITUDE_PROBE_LAYERS: Tuple[int, ...] = (20, 22, 24)
DEFAULT_ATTITUDE_STEER_LAYERS: Tuple[int, ...] = (20, 22, 24)
LEGAL_SHELL_MODES: Tuple[str, ...] = ("c2a", "c1_c2a")
DEADZONE_EXTRA_MARGIN_FLOOR: float = 0.08


# ---------------------------------------------------------------------------
# Data Loading & v2 Compatibility Helpers
# ---------------------------------------------------------------------------


def is_neutral_anchor_pair(pair: SceneReplyPair) -> bool:
    """
    v2 Neutral Anchor Compatibility: recognizes neutral anchors across both v1 (`r1_neu_*`)
    and v2 (`lp_v2_neu_*` / `*_neu_*`) IDs as well as explicit `polarity == 'neutral_anchor'`.
    """
    pid = str(pair.pair_id or "").strip().lower()
    pol = str(pair.polarity or "").strip().lower()
    return pid.startswith("r1_neu_") or ("_neu_" in pid) or (pol == "neutral_anchor")


def load_blind_base_replies_map(path: str) -> Dict[str, str]:
    """
    Load reusable blind base replies supporting BOTH:
      1. Cartridge v2 flat dict `{pair_id: base_reply}` (345-key export), AND
      2. Upstream invoker list-cache dict `{"pairs": [...], "blind_base_replies": [...]}`.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"blind_base_replies file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected JSON object in '{path}', got {type(raw).__name__}.")

    if "pairs" in raw and "blind_base_replies" in raw and isinstance(raw["pairs"], list) and isinstance(
        raw["blind_base_replies"], list
    ):
        out: Dict[str, str] = {}
        for p_item, rep in zip(raw["pairs"], raw["blind_base_replies"]):
            pid = p_item.get("pair_id") if isinstance(p_item, Mapping) else str(p_item)
            if pid and isinstance(rep, str) and rep.strip():
                out[str(pid).strip()] = rep.strip()
        return out

    out_flat: Dict[str, str] = {}
    for k, v in raw.items():
        if isinstance(v, str) and v.strip():
            out_flat[str(k).strip()] = v.strip()
    return out_flat


def load_attitude_compilation_inputs(
    *,
    book_ledger: Optional[Union[BookSoulLedger, str]] = None,
    attitude_pack: Optional[Union[AttitudeSceneReplyPack, str]] = None,
    blind_base_replies_path: Optional[str] = None,
    lang: str = "zh",
) -> Dict[str, Any]:
    """
    Load Slot 3 ValueForest compilation inputs from `BookSoulLedger` OR `AttitudeSceneReplyPack`
    (object or directory), applying v2 `neutral_anchor` detection, flat-dict/list-cache
    `blind_base_replies.json` hydration, and pure-objective `D_off` bank loading.
    """
    if book_ledger is None and attitude_pack is None:
        raise ValueError("Provide either `book_ledger` or `attitude_pack` for Slot 3 compilation.")

    pack_dir_hint: Optional[str] = None
    if attitude_pack is not None:
        if isinstance(attitude_pack, AttitudeSceneReplyPack):
            pack = copy.deepcopy(attitude_pack)
        else:
            p_str = str(attitude_pack)
            pack_dir_hint = p_str if os.path.isdir(p_str) else os.path.dirname(os.path.abspath(p_str))
            pack = load_attitude_pack(p_str)
    else:
        assert book_ledger is not None
        if isinstance(book_ledger, BookSoulLedger):
            ledger = book_ledger
        else:
            p_str = str(book_ledger)
            pack_dir_hint = p_str if os.path.isdir(p_str) else os.path.dirname(os.path.abspath(p_str))
            ledger = load_book_soul_ledger(p_str)
        pack = ledger.project_slot3_attitude_pack(include_negative=True, require_scene=True)

    resolved_blind_path = blind_base_replies_path
    if resolved_blind_path is None and pack_dir_hint:
        for cand in (
            os.path.join(pack_dir_hint, "invoker_inputs", "blind_base_replies.json"),
            os.path.join(pack_dir_hint, "slot3", "invoker_inputs", "blind_base_replies.json"),
            os.path.join(pack_dir_hint, "blind_base_replies.json"),
        ):
            if os.path.isfile(cand):
                resolved_blind_path = cand
                break

    hydrated_from_file = 0
    if resolved_blind_path and os.path.isfile(resolved_blind_path):
        bmap = load_blind_base_replies_map(resolved_blind_path)
        for pair in pack.pairs:
            if not pair.base_reply and pair.pair_id in bmap:
                pair.base_reply = bmap[pair.pair_id]
                hydrated_from_file += 1

    eff_lang = str(lang or pack.language or "zh").strip().lower()
    if eff_lang not in ("zh", "en"):
        eff_lang = "zh"

    pos_and_neu = pack.positive_and_neutral_pairs()
    neg_foils = pack.negative_foil_pairs()
    pos_only = [p for p in pos_and_neu if not is_neutral_anchor_pair(p)]
    neu_anchors = [p for p in pos_and_neu if is_neutral_anchor_pair(p)]

    d_off_records = get_d_off_objective_prompts(
        language=eff_lang,
        exclude_texts=list(STORY_WRAPPED_TECH_PROMPTS),
    )

    return {
        "pack": pack,
        "positive_and_neutral": pos_and_neu,
        "positive_only": pos_only,
        "neutral_anchors": neu_anchors,
        "negative_foils": neg_foils,
        "d_off_objective": [r["prompt"] for r in d_off_records],
        "lang": eff_lang,
        "blind_base_replies_path": resolved_blind_path,
        "hydrated_from_blind_cache": hydrated_from_file,
        "counts": {
            "total": len(pack.pairs),
            "positive_and_neutral": len(pos_and_neu),
            "positive_only": len(pos_only),
            "neutral_anchor": len(neu_anchors),
            "negative_foils": len(neg_foils),
            "with_base_reply": sum(1 for p in pack.pairs if bool(p.base_reply)),
            "d_off_objective": len(d_off_records),
        },
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Stage-A & Stage-B Math (float64 compile precision)
# ---------------------------------------------------------------------------


def _otsu_threshold_1d(values: np.ndarray, n_bins: int = 64) -> float:
    """Deterministic pure-NumPy 1D Otsu threshold."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if v.size <= 1:
        return float(v[0]) if v.size == 1 else 0.0
    v_min, v_max = float(np.min(v)), float(np.max(v))
    if v_max - v_min <= 1e-12:
        return v_min

    uniq = np.unique(v)
    if uniq.size <= 1:
        return v_min
    mids = 0.5 * (uniq[:-1] + uniq[1:])
    best_t = float(mids[0])
    best_var = -1.0
    n = float(v.size)
    for t in mids:
        lo = v[v <= t]
        hi = v[v > t]
        if lo.size == 0 or hi.size == 0:
            continue
        w0 = float(lo.size) / n
        w1 = float(hi.size) / n
        m0 = float(np.mean(lo))
        m1 = float(np.mean(hi))
        between_var = w0 * w1 * (m0 - m1) ** 2
        if between_var > best_var:
            best_var = between_var
            best_t = float(t)
    return best_t


def sieve_divergent_reactions(
    records: Sequence[Mapping[str, Any]],
    *,
    min_divergent: int = 2,
    format_coherence_min: float = 0.35,
) -> Dict[str, Any]:
    """
    Stage-A Otsu Divergence Sieve separating `divergent_pair_ids` vs `sieved_neutral_pair_ids`.

    IRON LAW (`#030` Finding A):
      `sieved_neutral_pair_ids` is ONLY used to estimate `format_axis_dst` (when directional
      coherence >= 0.35) and MUST NEVER be passed into hard `max_off` deadzone calibration!
    """
    rec_list = list(records)
    if not rec_list:
        return {
            "divergent_pair_ids": [],
            "sieved_neutral_pair_ids": [],
            "otsu_threshold": 0.0,
            "divergences": {},
            "format_axis_dst": None,
            "format_axis_coherence": 0.0,
        }

    diffs: List[np.ndarray] = []
    divs: List[float] = []
    explicit_neu_mask: List[bool] = []
    for r in rec_list:
        hp = np.asarray(r["h_persona_dst"], dtype=np.float64).reshape(-1)
        hb = np.asarray(r["h_base_dst"], dtype=np.float64).reshape(-1)
        df = hp - hb
        diffs.append(df)
        divs.append(float(np.linalg.norm(df)))
        explicit_neu_mask.append(bool(r.get("is_neutral_anchor", False)))

    div_arr = np.asarray(divs, dtype=np.float64)
    otsu_t = _otsu_threshold_1d(div_arr)

    divergent_ids: List[str] = []
    sieved_neutral_ids: List[str] = []
    sieved_neutral_diffs: List[np.ndarray] = []
    div_map: Dict[str, float] = {}

    for idx, r in enumerate(rec_list):
        pid = str(r["pair_id"])
        div_map[pid] = float(div_arr[idx])
        if explicit_neu_mask[idx] or div_arr[idx] <= otsu_t:
            sieved_neutral_ids.append(pid)
            sieved_neutral_diffs.append(diffs[idx])
        else:
            divergent_ids.append(pid)

    if len(divergent_ids) < min(int(min_divergent), len(rec_list)):
        order = np.argsort(-div_arr, kind="stable").tolist()
        need = min(int(min_divergent), len(rec_list))
        top_set = set(order[:need])
        divergent_ids = [str(rec_list[i]["pair_id"]) for i in range(len(rec_list)) if i in top_set]
        sieved_neutral_ids = [str(rec_list[i]["pair_id"]) for i in range(len(rec_list)) if i not in top_set]
        sieved_neutral_diffs = [diffs[i] for i in range(len(rec_list)) if i not in top_set]

    format_axis: Optional[np.ndarray] = None
    coherence = 0.0
    if sieved_neutral_diffs:
        unit_diffs = [unit_vector_f64(d_v) for d_v in sieved_neutral_diffs if np.linalg.norm(d_v) > 1e-10]
        if unit_diffs:
            mean_u = np.mean(np.stack(unit_diffs, axis=0), axis=0)
            coherence = float(np.linalg.norm(mean_u))
            if coherence >= float(format_coherence_min):
                format_axis = unit_vector_f64(mean_u)

    return {
        "divergent_pair_ids": divergent_ids,
        "sieved_neutral_pair_ids": sieved_neutral_ids,
        "otsu_threshold": float(otsu_t),
        "divergences": div_map,
        "format_axis_dst": format_axis,
        "format_axis_coherence": float(coherence),
    }


def _balanced_binary_fork(unit_vecs: np.ndarray, indices: Sequence[int]) -> Tuple[List[int], List[int]]:
    """Deterministic PCA-sign / 2-means balanced binary split for oversized root nodes."""
    idx_list = list(indices)
    if len(idx_list) <= 1:
        return idx_list, []
    X = unit_vecs[idx_list]
    Xc = X - np.mean(X, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    proj = Xc @ vt[0]
    order = np.argsort(proj, kind="stable").tolist()
    mid = len(order) // 2
    left_idx = [idx_list[i] for i in order[:mid]]
    right_idx = [idx_list[i] for i in order[mid:]]
    for _ in range(3):
        if not left_idx or not right_idx:
            break
        c_l = unit_vector_f64(np.mean(unit_vecs[left_idx], axis=0))
        c_r = unit_vector_f64(np.mean(unit_vecs[right_idx], axis=0))
        new_l, new_r = [], []
        for idx in idx_list:
            if float(np.dot(unit_vecs[idx], c_l)) >= float(np.dot(unit_vecs[idx], c_r)):
                new_l.append(idx)
            else:
                new_r.append(idx)
        if not new_l or not new_r:
            break
        left_idx, right_idx = new_l, new_r
    return sorted(left_idx), sorted(right_idx)


def _partition_cluster_subgroups(
    vecs: np.ndarray,
    *,
    max_protos_per_cluster: int = 3,
    min_subgroup_size: int = 3,
) -> List[List[int]]:
    """
    Deterministic balanced sub-clustering inside a reaction cluster for full-D
    Woodbury-Fisher multi-prototype fitting (`1..max_protos_per_cluster` subgroups
    when `len(vecs) >= 2 * min_subgroup_size`, else `[all]`).
    """
    n = int(vecs.shape[0])
    max_p = max(1, int(max_protos_per_cluster))
    min_sg = max(2, int(min_subgroup_size))
    if n < 2 * min_sg or max_p <= 1:
        return [list(range(n))]

    target_k = min(max_p, max(1, n // min_sg))
    u_vecs = np.stack([unit_vector_f64(v) for v in vecs], axis=0)
    groups: List[List[int]] = [list(range(n))]
    while len(groups) < target_k:
        splittable = [i for i, g in enumerate(groups) if len(g) >= 2 * min_sg]
        if not splittable:
            break
        pick = max(splittable, key=lambda idx: (len(groups[idx]), -groups[idx][0]))
        left_g, right_g = _balanced_binary_fork(u_vecs, groups[pick])
        if len(left_g) < min_sg or len(right_g) < min_sg:
            break
        groups[pick] = left_g
        groups.append(right_g)
    groups.sort(key=lambda g: (-len(g), g[0]))
    return groups


def _centroid_linkage_dendrogram(unit_vecs: np.ndarray) -> List[Tuple[List[int], List[int], float]]:
    """Pure-NumPy unconstrained centroid-linkage cosine dendrogram merge history."""
    n = int(unit_vecs.shape[0])
    if n <= 1:
        return []
    clusters: Dict[int, List[int]] = {i: [i] for i in range(n)}
    centroids: Dict[int, np.ndarray] = {i: unit_vector_f64(unit_vecs[i]) for i in range(n)}
    active = list(range(n))
    merges: List[Tuple[List[int], List[int], float]] = []

    while len(active) > 1:
        k = len(active)
        C_mat = np.stack([centroids[cid] for cid in active], axis=0)
        sims = C_mat @ C_mat.T
        tri_r, tri_c = np.triu_indices(k, k=1)
        pair_s = sims[tri_r, tri_c]
        best = int(np.argmax(pair_s))
        best_sim = float(pair_s[best])
        ia = active[int(tri_r[best])]
        ib = active[int(tri_c[best])]
        if ia > ib:
            ia, ib = ib, ia
        merges.append((list(clusters[ia]), list(clusters[ib]), best_sim))
        clusters[ia] = sorted(clusters[ia] + clusters[ib])
        centroids[ia] = unit_vector_f64(np.mean(unit_vecs[clusters[ia]], axis=0))
        del clusters[ib]
        del centroids[ib]
        active.remove(ib)
    return merges


def build_value_forest_partition(
    records: Sequence[Mapping[str, Any]],
    *,
    format_axis_dst: Optional[np.ndarray] = None,
    max_roots: int = 6,
    max_root_size: int = 24,
    min_cluster_size: int = 3,
    override_min_divergence_z: float = 1.0,
    enable_subtrees: bool = True,
) -> Tuple[ValueForestTopology, Dict[int, List[str]]]:
    """
    Stage-A `#049` ValueForest Partitioner:
      1. Builds unconstrained centroid-linkage cosine dendrogram on format-stripped reactions.
      2. Cuts at largest merge-gap into multi-root trees (bounded by `max_roots`).
      3. Recursively splits oversized roots (`> max_root_size`) via balanced binary fork.
      4. Small groups (`< min_cluster_size`): preserves high-divergence outliers (`z >= override_min_divergence_z`)
         as `is_override=True` child nodes attached to nearest root; absorbs remaining tiny groups.
      5. Optional depth-1 subtree expansion for large roots (`>= 2 * min_cluster_size`).
    """
    rec_list = list(records)
    n = len(rec_list)
    if n == 0:
        raise ValueError("build_value_forest_partition requires at least 1 divergent record.")

    pids = [str(r["pair_id"]) for r in rec_list]
    diffs = np.stack(
        [
            np.asarray(r["h_persona_dst"], dtype=np.float64).reshape(-1)
            - np.asarray(r["h_base_dst"], dtype=np.float64).reshape(-1)
            for r in rec_list
        ],
        axis=0,
    )
    if format_axis_dst is not None and np.linalg.norm(format_axis_dst) > 1e-8:
        q_fmt = orthonormalize_columns(format_axis_dst)
        diffs_clean = project_out_orthonormal(diffs, q_fmt)
    else:
        diffs_clean = diffs

    divs = np.linalg.norm(diffs_clean, axis=1)
    div_mean = float(np.mean(divs))
    div_std = max(float(np.std(divs)), 1e-6)
    unit_vecs = np.stack([unit_vector_f64(v) for v in diffs_clean], axis=0)

    if n < max(2, int(min_cluster_size)):
        node = ValueForestNodeSpec(
            node_id="tree0_root",
            cluster_id=0,
            tree_id=0,
            parent_cluster_id=None,
            depth=0,
            is_override=False,
            label="root_0",
            pair_ids=pids,
        )
        return ValueForestTopology(nodes=[node], root_cluster_ids=[0]), {0: pids}

    merges = _centroid_linkage_dendrogram(unit_vecs)
    eff_max_roots = max(1, min(int(max_roots), max(1, n // max(1, int(min_cluster_size)))))

    cut_clusters_count = min(eff_max_roots, max(2, min(4, n // max(1, int(min_cluster_size)))))
    if len(merges) >= 2:
        best_gap = -1.0
        for target_k in range(2, eff_max_roots + 1):
            m_stop = n - target_k
            if 0 < m_stop < len(merges):
                gap = float(merges[m_stop - 1][2] - merges[m_stop][2])
                if gap > best_gap:
                    best_gap = gap
                    cut_clusters_count = target_k

    groups: List[List[int]] = [[i] for i in range(n)]
    n_merges = max(0, n - cut_clusters_count)
    for m_idx in range(min(n_merges, len(merges))):
        g_a, g_b, _ = merges[m_idx]
        set_a, set_b = set(g_a), set(g_b)
        new_groups: List[List[int]] = []
        merged_done = False
        for g in groups:
            sg = set(g)
            if sg == set_a or sg == set_b:
                if not merged_done:
                    new_groups.append(sorted(g_a + g_b))
                    merged_done = True
            else:
                new_groups.append(g)
        groups = new_groups

    split_groups: List[List[int]] = []
    queue = list(groups)
    while queue:
        g = queue.pop(0)
        if len(g) > int(max_root_size) and len(g) >= 2 * int(min_cluster_size):
            left_g, right_g = _balanced_binary_fork(unit_vecs, g)
            if len(left_g) >= int(min_cluster_size) and len(right_g) >= int(min_cluster_size):
                queue.append(left_g)
                queue.append(right_g)
                continue
        split_groups.append(sorted(g))

    eff_min_sz = max(1, int(min_cluster_size))
    root_groups = [g for g in split_groups if len(g) >= eff_min_sz]
    small_groups = [g for g in split_groups if len(g) < eff_min_sz]
    if not root_groups:
        root_groups = [list(range(n))]
        small_groups = []
    root_groups.sort(key=lambda g: (-len(g), g[0]))

    root_cents = np.stack([unit_vector_f64(np.mean(unit_vecs[g], axis=0)) for g in root_groups], axis=0)
    override_specs: List[Tuple[int, List[int]]] = []

    for sg in small_groups:
        sg_cent = unit_vector_f64(np.mean(unit_vecs[sg], axis=0))
        parent_r = int(np.argmax(root_cents @ sg_cent))
        sg_div_z = (float(np.mean(divs[sg])) - div_mean) / div_std
        if sg_div_z >= float(override_min_divergence_z):
            override_specs.append((parent_r, sg))
        else:
            root_groups[parent_r] = sorted(root_groups[parent_r] + sg)
            root_cents[parent_r] = unit_vector_f64(np.mean(unit_vecs[root_groups[parent_r]], axis=0))

    nodes: List[ValueForestNodeSpec] = []
    cluster_to_pids: Dict[int, List[str]] = {}
    root_cluster_ids: List[int] = []
    override_cluster_ids: List[int] = []

    next_cid = 0
    root_idx_to_cid: Dict[int, int] = {}
    for r_idx, r_grp in enumerate(root_groups):
        cid = next_cid
        next_cid += 1
        root_idx_to_cid[r_idx] = cid
        root_cluster_ids.append(cid)
        r_pids = [pids[i] for i in r_grp]
        cluster_to_pids[cid] = r_pids
        nodes.append(
            ValueForestNodeSpec(
                node_id=f"tree{r_idx}_root",
                cluster_id=cid,
                tree_id=r_idx,
                parent_cluster_id=None,
                depth=0,
                is_override=False,
                label=f"root_{r_idx}",
                pair_ids=r_pids,
            )
        )

        if enable_subtrees and len(r_grp) >= 2 * eff_min_sz:
            sub_l, sub_r = _balanced_binary_fork(unit_vecs, r_grp)
            if len(sub_l) >= eff_min_sz and len(sub_r) >= eff_min_sz:
                for sub_i, sub_grp in enumerate((sub_l, sub_r)):
                    sub_cid = next_cid
                    next_cid += 1
                    sub_pids = [pids[i] for i in sub_grp]
                    cluster_to_pids[sub_cid] = sub_pids
                    nodes.append(
                        ValueForestNodeSpec(
                            node_id=f"tree{r_idx}_branch{sub_i}",
                            cluster_id=sub_cid,
                            tree_id=r_idx,
                            parent_cluster_id=cid,
                            depth=1,
                            is_override=False,
                            label=f"branch_{r_idx}_{sub_i}",
                            pair_ids=sub_pids,
                        )
                    )

    for ov_i, (parent_r, sg) in enumerate(override_specs):
        cid = next_cid
        next_cid += 1
        p_cid = root_idx_to_cid[parent_r]
        override_cluster_ids.append(cid)
        ov_pids = [pids[i] for i in sg]
        cluster_to_pids[cid] = ov_pids
        nodes.append(
            ValueForestNodeSpec(
                node_id=f"tree{parent_r}_override{ov_i}",
                cluster_id=cid,
                tree_id=parent_r,
                parent_cluster_id=p_cid,
                depth=1,
                is_override=True,
                label=f"override_{parent_r}_{ov_i}",
                pair_ids=ov_pids,
            )
        )

    topology = ValueForestTopology(
        nodes=nodes,
        root_cluster_ids=root_cluster_ids,
        override_cluster_ids=override_cluster_ids,
        metadata={
            "n_divergent": n,
            "num_roots": len(root_cluster_ids),
            "num_overrides": len(override_cluster_ids),
        },
    )
    return topology, cluster_to_pids


def estimate_scene_shell_basis(
    long_vecs: np.ndarray,
    short_vecs: np.ndarray,
    *,
    max_rank: int = 2,
    min_var_ratio: float = 0.0,
) -> np.ndarray:
    """Estimate `V_shell [D, r_shell]` (`0 <= r_shell <= max_rank`) from topic-matched long vs short neutral scenes."""
    L = np.asarray(long_vecs, dtype=np.float64)
    S = np.asarray(short_vecs, dtype=np.float64)
    if L.ndim == 1:
        L = L[None, :]
    if S.ndim == 1:
        S = S[None, :]
    if L.size == 0 or S.size == 0 or int(max_rank) <= 0:
        d = int(L.shape[1]) if L.ndim == 2 and L.shape[1] > 0 else (int(S.shape[1]) if S.ndim == 2 else 0)
        return np.zeros((d, 0), dtype=np.float64)

    n = min(L.shape[0], S.shape[0])
    d = int(L.shape[1])
    diffs = L[:n] - S[:n]
    _, svals, vt = np.linalg.svd(diffs, full_matrices=False)
    tot_var = float(np.sum(svals * svals))
    if tot_var <= 1e-12:
        return np.zeros((d, 0), dtype=np.float64)

    cols: List[np.ndarray] = []
    for j in range(min(int(max_rank), vt.shape[0])):
        vr = float((svals[j] * svals[j]) / tot_var)
        if svals[j] > 1e-8 and vr >= float(min_var_ratio):
            cols.append(vt[j])
    if not cols:
        return np.zeros((d, 0), dtype=np.float64)
    return orthonormalize_columns(cols)


def mine_residual_steer_slice(
    layer: int,
    pos_persona_vecs: np.ndarray,
    pos_base_vecs: np.ndarray,
    *,
    pos_persona_early_vecs: Optional[np.ndarray] = None,
    pos_base_early_vecs: Optional[np.ndarray] = None,
    neg_foil_vecs: Optional[np.ndarray] = None,
    format_axis_dst: Optional[np.ndarray] = None,
    early_token_weight: float = 0.5,
    steer_rank: int = 2,
    suppress_rank: int = 2,
    alpha_res: float = 1.0,
    beta_suppress: float = 0.5,
    max_delta_ratio: float = 0.20,
) -> ResidualSteerSlice:
    """
    Stage-B zero-SAE low-rank residual slice miner (`float64` -> `float32`):
      - Blends full-reply and early-token `(persona - base)` diffs via `early_token_weight=0.5`.
      - Strips `format_axis_dst` and extracts rank `1..2` orthonormal `V_steer`.
      - Mines foil-augmented anti-capitulation tube `V_suppress [1..4, D]` strictly orthogonal
        to `[V_steer, format_axis_dst]` (`max|dot| < 1e-5`).
    """
    P_full = np.asarray(pos_persona_vecs, dtype=np.float64)
    B_full = np.asarray(pos_base_vecs, dtype=np.float64)
    if P_full.ndim == 1:
        P_full = P_full[None, :]
    if B_full.ndim == 1:
        B_full = B_full[None, :]
    d = int(P_full.shape[1])

    diffs_full = P_full - B_full
    if pos_persona_early_vecs is not None and pos_base_early_vecs is not None:
        P_e = np.asarray(pos_persona_early_vecs, dtype=np.float64)
        B_e = np.asarray(pos_base_early_vecs, dtype=np.float64)
        if P_e.ndim == 1:
            P_e = P_e[None, :]
        if B_e.ndim == 1:
            B_e = B_e[None, :]
        if P_e.shape == diffs_full.shape and B_e.shape == diffs_full.shape:
            w_e = float(np.clip(early_token_weight, 0.0, 1.0))
            diffs = (1.0 - w_e) * diffs_full + w_e * (P_e - B_e)
        else:
            diffs = diffs_full
    else:
        diffs = diffs_full

    q_fmt = (
        orthonormalize_columns(format_axis_dst)
        if format_axis_dst is not None and np.linalg.norm(format_axis_dst) > 1e-8
        else np.zeros((d, 0), dtype=np.float64)
    )
    diffs_clean = project_out_orthonormal(diffs, q_fmt)

    r_req = max(1, min(2, int(steer_rank), diffs_clean.shape[0], d))
    mean_d = np.mean(diffs_clean, axis=0)
    cols: List[np.ndarray] = []
    v0 = unit_vector_f64(mean_d)
    if np.linalg.norm(v0) > 1e-8:
        cols.append(v0)
    if len(cols) < r_req and diffs_clean.shape[0] >= 2:
        rem = project_out_orthonormal(diffs_clean, orthonormalize_columns(cols)) if cols else diffs_clean
        _, svals, vt = np.linalg.svd(rem, full_matrices=False)
        for j in range(min(r_req - len(cols), vt.shape[0])):
            if svals[j] > 1e-8:
                cand = project_out_orthonormal(vt[j], q_fmt)
                cand = unit_vector_f64(cand)
                if np.linalg.norm(cand) > 1e-8:
                    if float(np.mean(diffs_clean @ cand)) < 0.0:
                        cand = -cand
                    cols.append(cand)
    if not cols:
        e0 = np.zeros((d,), dtype=np.float64)
        e0[0] = 1.0
        cols = [unit_vector_f64(project_out_orthonormal(e0, q_fmt))]

    Q_steer = orthonormalize_columns(cols)[:, :r_req]
    for j in range(Q_steer.shape[1]):
        if float(np.mean(diffs_clean @ Q_steer[:, j])) < 0.0:
            Q_steer[:, j] = -Q_steer[:, j]
    V_steer = Q_steer.T

    neutral_mean_dst = np.mean(B_full, axis=0)
    target_shifts = np.maximum(np.mean((P_full - neutral_mean_dst[None, :]) @ V_steer.T, axis=0), 0.1)

    V_suppress_arr: Optional[np.ndarray] = None
    pos_mean_dst: Optional[np.ndarray] = None
    pos_safe_radius: Optional[np.ndarray] = None

    if int(suppress_rank) > 0 and float(beta_suppress) > 0.0:
        pos_mean = np.mean(P_full, axis=0)
        neg_blocks = [B_full]
        if neg_foil_vecs is not None:
            nf = np.asarray(neg_foil_vecs, dtype=np.float64)
            if nf.ndim == 1 and nf.size == d:
                nf = nf[None, :]
            if nf.ndim == 2 and nf.shape[0] > 0 and nf.shape[1] == d:
                neg_blocks.append(nf)
        neg_pool = np.concatenate(neg_blocks, axis=0)
        q_forbid = orthonormalize_columns([Q_steer, q_fmt])
        neg_rel = project_out_orthonormal(neg_pool - pos_mean[None, :], q_forbid)
        _, s_sup, vt_sup = np.linalg.svd(neg_rel, full_matrices=False)
        r_sup_req = max(1, min(4, int(suppress_rank), vt_sup.shape[0]))
        sup_cols: List[np.ndarray] = []
        for j in range(r_sup_req):
            if s_sup[j] > 1e-8:
                c_vec = project_out_orthonormal(vt_sup[j], q_forbid)
                c_vec = unit_vector_f64(c_vec)
                if np.linalg.norm(c_vec) > 1e-8:
                    if float(np.mean((neg_pool - pos_mean[None, :]) @ c_vec)) < 0.0:
                        c_vec = -c_vec
                    sup_cols.append(c_vec)
        if sup_cols:
            Q_sup = orthonormalize_columns(sup_cols)
            Q_sup = orthonormalize_columns(
                [project_out_orthonormal(Q_sup[:, j], Q_steer) for j in range(Q_sup.shape[1])]
            )
            if Q_sup.shape[1] > 0:
                V_sup64 = Q_sup.T
                pos_proj = (P_full - pos_mean[None, :]) @ V_sup64.T
                safe_rad = np.quantile(pos_proj, 0.85, axis=0) + 0.05
                V_suppress_arr = V_sup64.astype(np.float32)
                pos_mean_dst = pos_mean.astype(np.float32)
                pos_safe_radius = safe_rad.astype(np.float32)

    return ResidualSteerSlice(
        layer=layer,
        V_steer=V_steer.astype(np.float32),
        target_shifts=target_shifts.astype(np.float32),
        neutral_mean_dst=neutral_mean_dst.astype(np.float32),
        alpha_res=alpha_res,
        max_delta_ratio=max_delta_ratio,
        V_suppress=V_suppress_arr,
        pos_mean_dst=pos_mean_dst,
        pos_safe_radius=pos_safe_radius,
        beta_suppress=beta_suppress if V_suppress_arr is not None else 0.0,
    )


# [BUG FIX - #053 Invoker `c2a_tapa_bal` Parity: Style-Balanced Full-D Off Pool & Gate Scale Multiplier]:
# (1) Problem Fixed: On real `Qwen/Qwen3-8B` 8-bit MLX, whitening full-D Woodbury-Fisher
#     solely against 60 objective `d_off` prompts produced overly loose deadzones (`max_off=0.025`,
#     `tau=0.11`) allowing unseen everyday/daily (`0.3125`) and `tech_01` (`0.0962`) leakage,
#     while `gate_scale_multiplier=1.0` (`scales=0.65`) capped `inbook` `eff_gate` at `0.364`.
# (2) Resolution Logic: Match `invoker #053` `c2a_tapa_bal`: support `style_balanced_off=True`
#     in full-D mode (including disjoint everyday errands/commute `SCENE_SHELL_CALIBRATION_PAIRS`
#     + sampled causal running-mean prefixes in `off_fit`/`off_cal`, while STILL strictly
#     excluding persona `sieved_neutral` from hard deadzones!) and scale full-D prototype scales
#     by `gate_scale_multiplier=0.50` (`max((pos_median - dz) * gsm, min_scale=0.10)`).
# (3) Caveats: Keep `deadzone_extra_margin >= 0.08` floor unconditionally; NEVER pass
#     `sieved_neutral` here; legacy `subspace` mode ignores `style_balanced_off` and
#     `gate_scale_multiplier` for 100% backward compatibility.
def calibrate_union_bound_deadzones(
    cluster_protos_by_layer: Mapping[int, Sequence[np.ndarray]],
    bg_mean_by_layer: Mapping[int, np.ndarray],
    U_bank_by_layer: Optional[Mapping[int, np.ndarray]],
    shell_basis_by_layer: Optional[Mapping[int, np.ndarray]],
    *,
    d_off_vecs_by_layer: Mapping[int, np.ndarray],
    d_off_prefix_vecs_by_layer: Optional[Mapping[int, np.ndarray]] = None,
    style_neutral_vecs_by_layer: Optional[Mapping[int, np.ndarray]] = None,
    style_balanced_off: bool = False,
    deadzone_extra_margin: float = 0.08,
    gate_scale_multiplier: float = 0.50,
    min_scale: float = 0.10,
    pos_vecs_by_cluster_by_layer: Optional[Mapping[int, Mapping[int, np.ndarray]]] = None,
    pos_subgroups_by_cluster_by_layer: Optional[Mapping[int, Mapping[int, Sequence[np.ndarray]]]] = None,
) -> Dict[str, Any]:
    """
    Calibrate hard union-bound prototype deadzones from pure objective `d_off_vecs_by_layer`
    (+ causal prefix states and, when `style_balanced_off=True` in full-D mode, disjoint
    everyday errand/commute `style_neutral_vecs_by_layer`).

    IRON LAW: Persona `sieved_neutral` scenes MUST NEVER enter hard `max_off` calibration!
    """
    probe_layers = sorted(int(l) for l in cluster_protos_by_layer.keys())
    num_clusters = len(cluster_protos_by_layer[probe_layers[0]])
    eff_margin = max(float(deadzone_extra_margin), DEADZONE_EXTRA_MARGIN_FLOOR)
    eff_gsm = float(gate_scale_multiplier)
    if not math.isfinite(eff_gsm) or eff_gsm <= 0.0:
        raise ValueError(f"gate_scale_multiplier must be finite and > 0, got {gate_scale_multiplier!r}.")

    is_full_d_by_l: Dict[int, bool] = {}
    for l in probe_layers:
        raw_u = U_bank_by_layer.get(l) if U_bank_by_layer is not None else None
        is_full_d_by_l[l] = (raw_u is None) or (np.asarray(raw_u).size == 0)
    all_full_d = all(is_full_d_by_l.values())

    def _project_unit(layer: int, vecs: np.ndarray) -> np.ndarray:
        bg = np.asarray(bg_mean_by_layer[layer], dtype=np.float64)
        x = np.asarray(vecs, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        x = x - bg[None, :]
        if shell_basis_by_layer is not None and layer in shell_basis_by_layer:
            sh = np.asarray(shell_basis_by_layer[layer], dtype=np.float64)
            if sh.size > 0 and sh.ndim == 2 and sh.shape[1] > 0:
                x = project_out_orthonormal(x, sh)
        if is_full_d_by_l[layer]:
            z = x
        else:
            assert U_bank_by_layer is not None
            U = np.asarray(U_bank_by_layer[layer], dtype=np.float64)
            z = x @ U
        norms = np.linalg.norm(z, axis=-1, keepdims=True)
        return np.where(norms > 1e-12, z / np.maximum(norms, 1e-12), 0.0)

    off_unit_by_l: Dict[int, np.ndarray] = {}
    style_balanced_used = False
    for l in probe_layers:
        blocks = [np.asarray(d_off_vecs_by_layer[l], dtype=np.float64)]
        if (
            style_balanced_off
            and is_full_d_by_l[l]
            and style_neutral_vecs_by_layer is not None
            and l in style_neutral_vecs_by_layer
        ):
            sn = np.asarray(style_neutral_vecs_by_layer[l], dtype=np.float64)
            if sn.size > 0 and sn.ndim == 2 and sn.shape[0] > 0:
                blocks.append(sn)
                style_balanced_used = True
        if d_off_prefix_vecs_by_layer is not None and l in d_off_prefix_vecs_by_layer:
            pref = np.asarray(d_off_prefix_vecs_by_layer[l], dtype=np.float64)
            if pref.size > 0 and pref.ndim == 2 and pref.shape[0] > 0:
                blocks.append(pref)
        off_all = np.concatenate(blocks, axis=0)
        off_unit_by_l[l] = _project_unit(l, off_all)

    dz_per_cl: List[np.ndarray] = []
    sc_per_cl: List[np.ndarray] = []
    all_dz: List[np.ndarray] = []
    all_sc: List[np.ndarray] = []
    cmap: List[int] = []
    all_max_off_vals: List[float] = []
    all_pos_med_vals: List[float] = []
    all_margin_vals: List[float] = []
    per_cluster_diag: List[Dict[str, Any]] = []

    for cid in range(num_clusters):
        n_p = int(cluster_protos_by_layer[probe_layers[0]][cid].shape[0])
        max_off_p = np.full((n_p,), -1.0, dtype=np.float64)
        pos_med_accum = np.zeros((n_p,), dtype=np.float64)
        pos_med_cnt = np.zeros((n_p,), dtype=np.float64)

        for l in probe_layers:
            protos = np.asarray(cluster_protos_by_layer[l][cid], dtype=np.float64)
            if protos.ndim == 1:
                protos = protos[None, :]
            p_n = np.linalg.norm(protos, axis=-1, keepdims=True)
            p_u = np.where(p_n > 1e-12, protos / np.maximum(p_n, 1e-12), 0.0)
            off_scores = off_unit_by_l[l] @ p_u.T  # [N_off, P_c]
            max_off_p = np.maximum(max_off_p, np.max(off_scores, axis=0))

            # Compute actual positive median per prototype (prefer subgroup positives when available)
            sub_handled = False
            if (
                pos_subgroups_by_cluster_by_layer is not None
                and l in pos_subgroups_by_cluster_by_layer
                and cid in pos_subgroups_by_cluster_by_layer[l]
            ):
                sub_list = pos_subgroups_by_cluster_by_layer[l][cid]
                if len(sub_list) == n_p:
                    for p_i in range(n_p):
                        sv = np.asarray(sub_list[p_i], dtype=np.float64)
                        if sv.size > 0:
                            su = _project_unit(l, sv)
                            ps = su @ p_u[p_i]
                            pos_med_accum[p_i] += float(np.median(ps))
                            pos_med_cnt[p_i] += 1.0
                    sub_handled = True

            if (
                not sub_handled
                and pos_vecs_by_cluster_by_layer is not None
                and l in pos_vecs_by_cluster_by_layer
            ):
                pv = pos_vecs_by_cluster_by_layer[l].get(cid)
                if pv is not None and np.asarray(pv).shape[0] > 0:
                    pu = _project_unit(l, pv)
                    ps_mat = pu @ p_u.T  # [N_c, P_c]
                    if n_p == 1:
                        pos_med_accum[0] += float(np.median(ps_mat[:, 0]))
                        pos_med_cnt[0] += 1.0
                    else:
                        assign = np.argmax(ps_mat, axis=1)
                        for p_i in range(n_p):
                            sel = ps_mat[assign == p_i, p_i]
                            if sel.size == 0:
                                sel = ps_mat[:, p_i]
                            pos_med_accum[p_i] += float(np.median(sel))
                            pos_med_cnt[p_i] += 1.0

        pos_median_p = np.where(
            pos_med_cnt > 0.0,
            pos_med_accum / np.maximum(pos_med_cnt, 1.0),
            0.65,
        )
        dz_c = np.clip(np.maximum(max_off_p + eff_margin, 0.01), -0.95, 0.98)
        if all_full_d:
            sc_c = np.maximum((pos_median_p - dz_c) * eff_gsm, float(min_scale))
        else:
            sc_c = np.maximum(pos_median_p - dz_c, float(min_scale))

        dz_per_cl.append(dz_c.astype(np.float32))
        sc_per_cl.append(sc_c.astype(np.float32))
        all_dz.append(dz_c.astype(np.float32))
        all_sc.append(sc_c.astype(np.float32))
        cmap.extend([cid] * n_p)

        all_max_off_vals.extend(float(x) for x in max_off_p.tolist())
        all_pos_med_vals.extend(float(x) for x in pos_median_p.tolist())
        all_margin_vals.extend(float(pm - dz) for pm, dz in zip(pos_median_p.tolist(), dz_c.tolist()))
        per_cluster_diag.append(
            {
                "cluster_id": cid,
                "num_prototypes": n_p,
                "max_off": [round(float(x), 5) for x in max_off_p.tolist()],
                "deadzone": [round(float(x), 5) for x in dz_c.tolist()],
                "pos_median": [round(float(x), 5) for x in pos_median_p.tolist()],
                "scale": [round(float(x), 5) for x in sc_c.tolist()],
            }
        )

    probe_space_used = "full_d" if all_full_d else "subspace"
    return {
        "deadzones_per_cluster": dz_per_cl,
        "scales_per_cluster": sc_per_cl,
        "deadzones_bank_src": np.concatenate(all_dz, axis=0).astype(np.float32),
        "scales_bank_src": np.concatenate(all_sc, axis=0).astype(np.float32),
        "proto_cluster_map": np.asarray(cmap, dtype=np.int32),
        "probe_space": probe_space_used,
        "effective_deadzone_margin": float(eff_margin),
        "style_balanced_off": bool(style_balanced_used),
        "gate_scale_multiplier": float(eff_gsm if all_full_d else 1.0),
        "sieved_neutral_excluded_from_hard_deadzone": True,
        "diagnostics": {
            "probe_space": probe_space_used,
            "effective_deadzone_margin": float(eff_margin),
            "style_balanced_off": bool(style_balanced_used),
            "gate_scale_multiplier": float(eff_gsm if all_full_d else 1.0),
            "mean_max_off": float(np.mean(all_max_off_vals)) if all_max_off_vals else 0.0,
            "max_max_off": float(np.max(all_max_off_vals)) if all_max_off_vals else 0.0,
            "mean_deadzone": float(np.mean(np.concatenate(all_dz))) if all_dz else 0.0,
            "mean_pos_median": float(np.mean(all_pos_med_vals)) if all_pos_med_vals else 0.0,
            "mean_pos_minus_dz": float(np.mean(all_margin_vals)) if all_margin_vals else 0.0,
            "per_cluster": per_cluster_diag,
        },
    }


# [BUG FIX - Exact Tap A `<|im_end|>` Alignment & `tanh` Median Scale Calibration]:
# (1) Problem Fixed: Previously `fit_tap_a_intention_probe` defaulted to `tap_a_mode="pre_splice"`
#     and scaled using `quantile(0.75)` against raw last-token captures without chat template
#     alignment, misaligning compile-time Tap A vectors from runtime `im_end` probing and `tanh`
#     gate activation.
# (2) Resolution Logic: Default `tap_a_mode="im_end"` (matching compile-time capture at `u1`),
#     enforce `deadzone_margin >= 0.08`, and calibrate scales via `max(pos_median - dz, 0.15)`
#     so runtime `tanh((s - dz) / sc)` reaches healthy dynamic range (`~0.76` at median).
# (3) Caveats: Callers passing raw mock activations without chat markers still fall back
#     cleanly to the final sequence token.
def fit_tap_a_intention_probe(
    *,
    probe_layers: Sequence[int],
    pos_tap_a_by_layer: Mapping[int, np.ndarray],
    d_off_tap_a_by_layer: Mapping[int, np.ndarray],
    cluster_indices_by_cid: Mapping[int, Sequence[int]],
    tap_a_mode: str = "im_end",
    deadzone_margin: float = 0.08,
    gate_scale_multiplier: float = 0.50,
    drift_weight: float = 0.5,
    proto_weight: float = 0.5,
) -> TapAIntentionProbeSpec:
    """Fit `<|im_end|>` / `pre_splice` secular-drift & per-cluster intention probe."""
    p_layers = tuple(sorted({int(l) for l in probe_layers}))
    cids = sorted(int(c) for c in cluster_indices_by_cid.keys())
    eff_margin = max(float(deadzone_margin), DEADZONE_EXTRA_MARGIN_FLOOR)
    eff_gsm = float(gate_scale_multiplier)
    if not math.isfinite(eff_gsm) or eff_gsm <= 0.0:
        raise ValueError(f"gate_scale_multiplier must be finite and > 0, got {gate_scale_multiplier!r}.")

    # Strictly restrict global secular-drift positive pool to divergent cluster indices
    # so `sieved_neutral` rows never influence Tap A direction or deadzones.
    all_div_idxs = sorted({int(i) for idxs in cluster_indices_by_cid.values() for i in idxs})

    drift_dir_by_l: Dict[int, np.ndarray] = {}
    drift_dz_by_l: Dict[int, float] = {}
    drift_sc_by_l: Dict[int, float] = {}
    cl_protos_by_l: Dict[int, np.ndarray] = {}
    cl_dz_by_l: Dict[int, np.ndarray] = {}
    cl_sc_by_l: Dict[int, np.ndarray] = {}

    for l in p_layers:
        P = np.asarray(pos_tap_a_by_layer[l], dtype=np.float64)
        O = np.asarray(d_off_tap_a_by_layer[l], dtype=np.float64)
        P_u = np.stack([unit_vector_f64(v) for v in P], axis=0)
        O_u = np.stack([unit_vector_f64(v) for v in O], axis=0)
        P_div_u = P_u[all_div_idxs] if all_div_idxs else P_u

        d_dir = unit_vector_f64(np.mean(P_div_u, axis=0) - np.mean(O_u, axis=0))
        off_ds = O_u @ d_dir
        pos_ds = P_div_u @ d_dir
        dz_d = float(np.clip(max(float(np.max(off_ds)) + eff_margin, 0.01), -0.95, 0.98))
        pos_med = float(np.median(pos_ds))
        sc_d = max((pos_med - dz_d) * eff_gsm, 0.10)
        drift_dir_by_l[l] = d_dir.astype(np.float32)
        drift_dz_by_l[l] = dz_d
        drift_sc_by_l[l] = sc_d

        protos_l: List[np.ndarray] = []
        dzs_l: List[float] = []
        scs_l: List[float] = []
        for cid in cids:
            idxs = list(cluster_indices_by_cid[cid])
            proto = unit_vector_f64(np.mean(P_u[idxs], axis=0)) if idxs else d_dir
            off_ps = O_u @ proto
            pos_ps = P_u[idxs] @ proto if idxs else pos_ds
            dz_c = float(np.clip(max(float(np.max(off_ps)) + eff_margin, 0.01), -0.95, 0.98))
            pos_med_c = float(np.median(pos_ps))
            sc_c = max((pos_med_c - dz_c) * eff_gsm, 0.10)
            protos_l.append(proto.astype(np.float32))
            dzs_l.append(dz_c)
            scs_l.append(sc_c)
        cl_protos_by_l[l] = np.stack(protos_l, axis=0)
        cl_dz_by_l[l] = np.asarray(dzs_l, dtype=np.float32)
        cl_sc_by_l[l] = np.asarray(scs_l, dtype=np.float32)

    return TapAIntentionProbeSpec(
        probe_layers=p_layers,
        secular_drift_dir_by_layer=drift_dir_by_l,
        drift_deadzone_by_layer=drift_dz_by_l,
        drift_scale_by_layer=drift_sc_by_l,
        cluster_protos_by_layer=cl_protos_by_l,
        cluster_deadzones_by_layer=cl_dz_by_l,
        cluster_scales_by_layer=cl_sc_by_l,
        tap_a_mode=tap_a_mode,
        drift_weight=drift_weight,
        proto_weight=proto_weight,
    )


def orthogonalize_forest_bank(
    bank: MultiLayerValueTreeBank,
    topology: ValueForestTopology,
    *,
    min_surviving_norm_ratio: float = 0.20,
) -> Tuple[MultiLayerValueTreeBank, Dict[str, Any]]:
    """
    Top-down ancestor orthogonalization (`#049`): clones `bank` and projects every non-root
    node's `V_steer` rows strictly orthogonal to all of its ancestors' `V_steer` rows on
    each steer layer (`max|cos| < 1e-6`), while re-polishing `V_suppress ⟂ V_steer`.
    """
    out = copy.deepcopy(bank)
    out.forest_topology = copy.deepcopy(topology)
    by_cid = {c.cluster_id: c for c in out.clusters}
    ordered = sorted(topology.nodes, key=lambda n: (n.depth, n.cluster_id))

    max_cos_before = 0.0
    max_cos_after = 0.0
    collapsed_rows = 0
    processed_nodes = 0

    for node in ordered:
        anc_cids = topology.ancestors_of(node.cluster_id)
        if not anc_cids or node.cluster_id not in by_cid:
            continue
        cl = by_cid[node.cluster_id]
        processed_nodes += 1

        for l_int, sl in list(cl.residual_slices_by_layer.items()):
            anc_cols: List[np.ndarray] = []
            for a_cid in anc_cids:
                a_cl = by_cid.get(a_cid)
                if a_cl is not None and l_int in a_cl.residual_slices_by_layer:
                    anc_cols.append(a_cl.residual_slices_by_layer[l_int].V_steer.astype(np.float64).T)
            if not anc_cols:
                continue
            A = orthonormalize_columns(anc_cols)
            if A.shape[1] == 0:
                continue

            V_old = sl.V_steer.astype(np.float64)
            cb = float(np.max(np.abs(V_old @ A)))
            max_cos_before = max(max_cos_before, cb)

            new_rows: List[np.ndarray] = []
            new_shifts: List[float] = []
            best_fallback: Optional[Tuple[float, np.ndarray, float]] = None
            for row_i in range(V_old.shape[0]):
                v = V_old[row_i]
                v_proj = project_out_orthonormal(v, A)
                v_proj = project_out_orthonormal(v_proj, A)
                surv = float(np.linalg.norm(v_proj))
                if surv > 1e-8:
                    v_unit = v_proj / surv
                    if best_fallback is None or surv > best_fallback[0]:
                        best_fallback = (surv, v_unit, float(sl.target_shifts[row_i]))
                    if surv >= float(min_surviving_norm_ratio):
                        new_rows.append(v_unit)
                        new_shifts.append(float(sl.target_shifts[row_i]) * surv)
                    else:
                        collapsed_rows += 1
                else:
                    collapsed_rows += 1

            if not new_rows and best_fallback is not None:
                new_rows = [best_fallback[1]]
                new_shifts = [best_fallback[2] * best_fallback[0]]

            if new_rows:
                Q_new = orthonormalize_columns([r[:, None] for r in new_rows])
                Q_new = orthonormalize_columns(
                    [project_out_orthonormal(Q_new[:, j], A) for j in range(Q_new.shape[1])]
                )
                V_new32 = Q_new.T.astype(np.float32)
                shifts_new = np.asarray(new_shifts[: V_new32.shape[0]], dtype=np.float32)
                ca = float(np.max(np.abs(V_new32.astype(np.float64) @ A)))
                max_cos_after = max(max_cos_after, ca)

                v_sup_new = sl.V_suppress
                pos_mean_new = sl.pos_mean_dst
                pos_rad_new = sl.pos_safe_radius
                if sl.V_suppress is not None:
                    q_vn = orthonormalize_columns(V_new32.astype(np.float64).T)
                    sup_cols = [
                        project_out_orthonormal(sl.V_suppress[j].astype(np.float64), q_vn)
                        for j in range(sl.V_suppress.shape[0])
                    ]
                    Q_sup = orthonormalize_columns(sup_cols)
                    if Q_sup.shape[1] > 0:
                        v_sup_new = Q_sup.T.astype(np.float32)
                        assert sl.pos_safe_radius is not None
                        pos_rad_new = sl.pos_safe_radius[: v_sup_new.shape[0]].astype(np.float32)
                    else:
                        v_sup_new = None
                        pos_mean_new = None
                        pos_rad_new = None

                cl.residual_slices_by_layer[l_int] = ResidualSteerSlice(
                    layer=l_int,
                    V_steer=V_new32,
                    target_shifts=shifts_new,
                    neutral_mean_dst=sl.neutral_mean_dst,
                    alpha_res=sl.alpha_res,
                    max_delta_ratio=sl.max_delta_ratio,
                    V_suppress=v_sup_new,
                    pos_mean_dst=pos_mean_new,
                    pos_safe_radius=pos_rad_new,
                    beta_suppress=sl.beta_suppress if v_sup_new is not None else 0.0,
                )

    return out, {
        "processed_non_root_nodes": processed_nodes,
        "max_ancestor_cos_before": float(max_cos_before),
        "max_ancestor_cos_after": float(max_cos_after),
        "collapsed_rows": collapsed_rows,
    }


# [BUG FIX - #043 LeadAntiCapitulationSpec Margin Clamping & Compliance Axis Alignment]:
# (1) Problem Fixed: Previously `fit_forest_lead_anti_capitulation_spec` ran raw SVD on
#     concatenated negative residuals without anchoring primary compliance axis `u_0` to
#     `((1-fw)*(mu_base-mu_pos) + fw*(mu_foil-mu_pos))`, and left `margin = quantile(pos_proj, q)`
#     completely unclamped — allowing inflated margins to silence Token-0 firing on 1–2 of 3
#     steer layers (`s3_token0 = 1-2/3`).
# (2) Resolution Logic: Align directly with upstream `invoker/orrery/value_forest.py`:
#     (a) compute primary compliance axis `u_0 = unit(orth_fmt((1 - eff_fw)*(mu_base - mu_pos)
#     + eff_fw*(mu_foil - mu_pos)))`, (b) add optional secondary anti-foil axis `u_1 =
#     unit(orth_u0_fmt(mu_foil - mu_base))` when `anti_rank >= 2`, `len(F) >= 4`, and
#     `foil_pos_gap > max(1e-6, 0.10 * rms_pos_lead)`, and (c) clamp every axis's one-sided
#     margin strictly via `margin_r = clip(q_pos, 0.0, max(0.0, 0.55 * sec_mean))`.
# (3) Caveats: Preserve the `#050 v2` `shell_rank_by_layer == 0` safety guard (`margin_quantile
#     >= 0.65`, `gamma_lead <= 0.90`) when callers explicitly pass `shell_rank_by_layer` with a
#     0 entry, while `ValueForestAttitudeAssembler` only passes `shell_rank_by_layer` under
#     opt-in `shell_mode="c1_c2a"` (checking `probe_layers`, never `steer_layers`).
def fit_forest_lead_anti_capitulation_spec(
    *,
    layers: Sequence[int],
    pos_lead_vecs_by_layer: Mapping[int, np.ndarray],
    base_lead_vecs_by_layer: Mapping[int, np.ndarray],
    foil_lead_vecs_by_layer: Optional[Mapping[int, np.ndarray]] = None,
    format_axis_by_layer: Optional[Mapping[int, Optional[np.ndarray]]] = None,
    shell_rank_by_layer: Optional[Mapping[int, int]] = None,
    anti_rank: int = 2,
    gamma_lead: float = 1.35,
    margin_quantile: float = 0.45,
    lead_window_tokens: int = 16,
    lead_decay_tokens: int = 8,
    lead_tokens_k: int = 12,
    foil_weight: float = 0.65,
    include_prefill_last_token: bool = True,
    max_delta_ratio_by_layer: Optional[Mapping[int, float]] = None,
) -> LeadAntiCapitulationSpec:
    """
    Compile `#050 v2` Lead-Window & Token-0 `LeadAntiCapitulationSpec` from mean-pooled
    reply-only `[:lead_tokens_k]` (`lead_tokens_k=12`) lead tokens.

    Enforces `#050 v2` Safety Guard when `shell_rank_by_layer` explicitly reports `0`
    (`margin_quantile >= 0.65` & `gamma_lead <= 0.90`) and safe margin clamping
    `margin_r = clip(q_pos, 0.0, max(0.0, 0.55 * sec_mean))`.
    """
    layer_list = tuple(sorted({int(l) for l in layers}))
    if not layer_list:
        raise ValueError("fit_forest_lead_anti_capitulation_spec requires at least one layer.")

    has_zero_shell = False
    if shell_rank_by_layer is not None:
        has_zero_shell = any(int(shell_rank_by_layer.get(l, 0)) == 0 for l in layer_list)
    eff_margin_q = float(margin_quantile)
    eff_gamma = float(gamma_lead)
    safety_guard_applied = False
    if has_zero_shell:
        if eff_margin_q < 0.65:
            eff_margin_q = 0.65
            safety_guard_applied = True
        if eff_gamma > 0.90:
            eff_gamma = 0.90
            safety_guard_applied = True

    r_max = max(1, min(int(anti_rank), 2))
    fw_cfg = float(np.clip(foil_weight, 0.0, 1.0))

    V_anti_by_l: Dict[int, np.ndarray] = {}
    mu_pos_by_l: Dict[int, np.ndarray] = {}
    margin_by_l: Dict[int, np.ndarray] = {}
    diag_by_l: Dict[str, Any] = {}

    for l in layer_list:
        P = np.asarray(pos_lead_vecs_by_layer[l], dtype=np.float64)
        B = np.asarray(base_lead_vecs_by_layer[l], dtype=np.float64)
        if P.ndim == 1:
            P = P[None, :]
        if B.ndim == 1:
            B = B[None, :]
        d = int(P.shape[1])

        F: Optional[np.ndarray] = None
        if foil_lead_vecs_by_layer is not None and l in foil_lead_vecs_by_layer:
            f_arr = np.asarray(foil_lead_vecs_by_layer[l], dtype=np.float64)
            if f_arr.ndim == 1 and f_arr.size == d:
                f_arr = f_arr[None, :]
            if f_arr.ndim == 2 and f_arr.shape[0] > 0 and f_arr.shape[1] == d:
                F = f_arr

        fmt_axis = format_axis_by_layer.get(l) if format_axis_by_layer is not None else None
        q_fmt = (
            orthonormalize_columns(fmt_axis)
            if fmt_axis is not None and np.linalg.norm(fmt_axis) > 1e-8
            else np.zeros((d, 0), dtype=np.float64)
        )

        def _orth_fmt(vec: np.ndarray) -> np.ndarray:
            if q_fmt.shape[1] == 0:
                return vec
            out_v = project_out_orthonormal(vec, q_fmt)
            return project_out_orthonormal(out_v, q_fmt)

        mu_pos = np.mean(P, axis=0)
        mu_base = np.mean(B, axis=0)
        mu_foil = np.mean(F, axis=0) if F is not None else mu_base

        # Primary compliance axis u_0 orthogonal to format_axis_dst
        eff_fw = fw_cfg if F is not None else 0.0
        raw_0 = _orth_fmt((1.0 - eff_fw) * (mu_base - mu_pos) + eff_fw * (mu_foil - mu_pos))
        if float(np.linalg.norm(raw_0)) <= 1e-8:
            for b_i in range(d):
                e_i = np.zeros((d,), dtype=np.float64)
                e_i[b_i] = 1.0
                cand = _orth_fmt(e_i)
                if float(np.linalg.norm(cand)) > 1e-6:
                    raw_0 = cand
                    break
        u_0 = unit_vector_f64(raw_0)
        axes_f64: List[np.ndarray] = [u_0]

        # Optional secondary anti-foil axis u_1
        if r_max >= 2 and F is not None and int(F.shape[0]) >= 4:
            raw_1 = mu_foil - mu_base
            for _ in range(2):
                raw_1 = _orth_fmt(raw_1)
                raw_1 = raw_1 - float(np.dot(raw_1, u_0)) * u_0
            nrm_1 = float(np.linalg.norm(raw_1))
            if nrm_1 > 1e-6:
                u_1 = raw_1 / nrm_1
                pos_c_u1 = (P - mu_pos[None, :]) @ u_1
                rms_pos_lead = float(math.sqrt(float(np.mean(pos_c_u1 * pos_c_u1))))
                foil_pos_gap = float(np.mean(F @ u_1) - np.mean(P @ u_1))
                if foil_pos_gap > max(1e-6, 0.10 * rms_pos_lead):
                    axes_f64.append(u_1)

        # One-sided safe margin clamping per axis: 0.0 <= margin_r <= max(0.0, 0.55 * sec_mean)
        sec_pool = np.concatenate([B, F], axis=0) if F is not None else B
        margins_list: List[float] = []
        sec_means_list: List[float] = []
        pos_q_list: List[float] = []
        for r_idx, u_r in enumerate(axes_f64):
            pos_proj = (P - mu_pos[None, :]) @ u_r
            target_pool = F if (r_idx > 0 and F is not None) else sec_pool
            sec_mean = float(np.mean((target_pool - mu_pos[None, :]) @ u_r))
            q_pos = float(np.quantile(pos_proj, eff_margin_q))
            margin_r = float(np.clip(q_pos, 0.0, max(0.0, 0.55 * sec_mean)))
            margins_list.append(margin_r)
            sec_means_list.append(sec_mean)
            pos_q_list.append(q_pos)

        V_anti = np.stack(axes_f64, axis=0)
        V_anti_by_l[l] = V_anti.astype(np.float32)
        mu_pos_by_l[l] = mu_pos.astype(np.float32)
        margin_by_l[l] = np.asarray(margins_list, dtype=np.float32)
        diag_by_l[f"L{l}"] = {
            "rank": int(V_anti.shape[0]),
            "has_foils": bool(F is not None),
            "sec_mean": [round(x, 5) for x in sec_means_list],
            "pos_q": [round(x, 5) for x in pos_q_list],
            "margin": [round(x, 5) for x in margins_list],
        }

    return LeadAntiCapitulationSpec(
        layers=layer_list,
        V_anti_by_layer=V_anti_by_l,
        mu_pos_lead_by_layer=mu_pos_by_l,
        margin_by_layer=margin_by_l,
        gamma_lead=eff_gamma,
        lead_window_tokens=lead_window_tokens,
        lead_decay_tokens=lead_decay_tokens,
        lead_tokens_k=lead_tokens_k,
        foil_weight=fw_cfg,
        include_prefill_last_token=include_prefill_last_token,
        max_delta_ratio_by_layer=dict(max_delta_ratio_by_layer or {}),
        metadata={
            "margin_quantile": eff_margin_q,
            "requested_margin_quantile": float(margin_quantile),
            "requested_gamma_lead": float(gamma_lead),
            "safety_guard_applied": safety_guard_applied,
            "has_zero_shell": has_zero_shell,
            "diagnostics": diag_by_l,
        },
    )


# ---------------------------------------------------------------------------
# Chat-Aligned Capture Helper (Exact [u0, u1) User Span, Tap A u1 & Reply-Only Slice)
# ---------------------------------------------------------------------------


# [BUG FIX - #043 Compile-Time Chat-Template Alignment & Reply-Only Token Slicing]:
# (1) Problem Fixed: Previously `compile_attitude_slot` passed raw unformatted strings
#     `f"{p.scene}\n{p.persona_reply}"` into `extract_multilayer_sequences` and sliced
#     `valid[:lead_tokens_k]` from the BEGINNING of the combined string — pooling the first
#     12 tokens of the user scene instead of the assistant reply (so `persona_lead == base_lead`
#     on real prompts!), while also omitting chat-template formatting, `[u0, u1)` user-span
#     pooling, `outlier_multiplier=5.0`, and `<|im_end|>` (`u1`) Tap A extraction.
# (2) Resolution Logic: Wrap every scene and `d_off` prompt in `format_messages_for_tokenizer`
#     with `add_generation_prompt=True`; capture `exclude_special_tokens=False` items to retain
#     exact 1:1 `token_ids`; locate `[u0, u1)` via `resolve_chat_role_token_ids` +
#     `_find_latest_user_turn_bounds` and pool with `_pool_span_with_outlier_guard(..., 5.0)`;
#     extract Tap A strictly at `u1` (`<|im_end|>` / `<turn|>` / `<end_of_turn>`); and slice
#     reply hidden states strictly over `seq[prompt_len:]` (with graceful fallback for toy mock
#     backends emitting fixed short sequence lengths `<= prompt_len`).
# (3) Caveats: Always keep `exclude_special_tokens=False` during chat-aligned capture so
#     special role boundary token positions (`u0`, `u1`, `prompt_len`) remain exact.
def _sample_user_span_causal_prefixes(
    user_seq: np.ndarray,
    *,
    max_prefixes: int = 6,
    outlier_multiplier: float = 5.0,
) -> List[np.ndarray]:
    """
    Sample up to `max_prefixes` evenly spaced causal running-mean prefix vectors across
    `user_seq [T_u, D]` (`2 <= k < T_u`) matching runtime causal prefill probing.
    """
    t_u = int(user_seq.shape[0])
    if t_u < 3 or int(max_prefixes) <= 0:
        return []
    lo, hi = 2, t_u - 1
    if hi < lo:
        return []
    n_pts = min(int(max_prefixes), hi - lo + 1)
    raw_ks = np.linspace(lo, hi, n_pts)
    ks = sorted({int(round(float(k))) for k in raw_ks if lo <= int(round(float(k))) <= hi})
    return [
        _pool_span_with_outlier_guard(user_seq[:k], outlier_multiplier=outlier_multiplier)
        for k in ks
    ]


def _capture_chat_scene_and_reply_activations(
    backend: Any,
    model: Any,
    tokenizer: Any,
    *,
    pos_and_neu: Sequence[SceneReplyPair],
    neg_foils: Sequence[SceneReplyPair],
    d_off_prompts: Sequence[str],
    all_layers: Sequence[int],
    probe_layers: Sequence[int],
    shell_mode: str = "c2a",
    style_balanced_off: bool = True,
    shell_calibration_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    skip_prefix_positions: int = 2,
    lead_tokens_k: int = 12,
    outlier_multiplier: float = 5.0,
    max_causal_prefixes: int = 6,
) -> Dict[str, Any]:
    """
    Capture chat-aligned user-span scene vectors, exact `<|im_end|>` (`u1`) Tap A vectors,
    pure-objective `d_off` vectors (+ causal prefix states), optional everyday style-balanced
    calibration vectors/prefixes/Tap-A (`style_balanced_off=True` or `shell_mode='c1_c2a'`),
    and reply-only (`seq[prompt_len:]`) full/lead activation arrays across `all_layers`.
    """
    layer_list = sorted({int(l) for l in all_layers})
    p_layers = sorted({int(l) for l in probe_layers})
    role_ids = resolve_chat_role_token_ids(tokenizer) if tokenizer is not None else None
    skip_k = max(0, int(skip_prefix_positions))
    lead_k = max(1, int(lead_tokens_k))

    def _fmt_user(txt: str) -> str:
        return format_messages_for_tokenizer(
            tokenizer,
            [{"role": "user", "content": str(txt)}],
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def _pool_user_and_tap_a(
        item: Any, *, collect_prefixes: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        hs = np.asarray(item.hidden_states, dtype=np.float64)
        if hs.ndim == 1:
            hs = hs[None, :]
        t_len = int(hs.shape[0])
        tids = [int(x) for x in getattr(item, "token_ids", [])]

        bounds = (
            _find_latest_user_turn_bounds(tids, role_ids)
            if (role_ids and len(tids) == t_len and has_chat_turn_marker(tids, role_ids))
            else None
        )
        if bounds is not None:
            turn_start, u0, u1, _probe_end = bounds
            if turn_start == 0:
                u0 = max(u0, min(skip_k, u1))
            user_seq = hs[u0:u1] if u1 > u0 else hs[max(0, u1 - 1) : max(1, u1)]
            tap_a_idx = u1 if (0 <= u1 < t_len) else (t_len - 1)
            tap_a_v = hs[tap_a_idx]
        else:
            user_seq = hs[skip_k:] if t_len > skip_k else hs
            tap_a_v = hs[-1]

        mean_v = _pool_span_with_outlier_guard(user_seq, outlier_multiplier=outlier_multiplier)
        prefixes = (
            _sample_user_span_causal_prefixes(
                user_seq,
                max_prefixes=max_causal_prefixes,
                outlier_multiplier=outlier_multiplier,
            )
            if collect_prefixes
            else []
        )
        return mean_v, tap_a_v, prefixes

    def _pool_reply_only(item: Any, prompt_len: int) -> Tuple[np.ndarray, np.ndarray]:
        hs = np.asarray(item.hidden_states, dtype=np.float64)
        if hs.ndim == 1:
            hs = hs[None, :]
        t_len = int(hs.shape[0])
        if prompt_len > 0 and t_len > prompt_len:
            reply_seq = hs[prompt_len:]
        else:
            reply_seq = hs[skip_k:] if t_len > skip_k else hs
        full_m = _pool_span_with_outlier_guard(reply_seq, outlier_multiplier=outlier_multiplier)
        lead_m = _pool_span_with_outlier_guard(
            reply_seq[:lead_k], outlier_multiplier=outlier_multiplier
        )
        return full_m, lead_m

    # Build chat-formatted strings & exact prompt lengths
    scene_fmt = [_fmt_user(p.scene) for p in pos_and_neu]
    scene_prompt_lens = [len(_encode_text_ids(tokenizer, s)) for s in scene_fmt]
    persona_full_fmt = [f"{s}{p.persona_reply or ''}" for s, p in zip(scene_fmt, pos_and_neu)]
    base_full_fmt = [f"{s}{p.base_reply or ''}" for s, p in zip(scene_fmt, pos_and_neu)]

    foil_scene_fmt = [_fmt_user(p.scene) for p in neg_foils]
    foil_prompt_lens = [len(_encode_text_ids(tokenizer, s)) for s in foil_scene_fmt]
    foil_full_fmt = [f"{s}{p.persona_reply or ''}" for s, p in zip(foil_scene_fmt, neg_foils)]

    doff_fmt = [_fmt_user(q) for q in d_off_prompts]

    scene_items = _extract_multilayer_items(
        backend, model, tokenizer, scene_fmt, layer_list, exclude_special_tokens=False
    )
    persona_items = _extract_multilayer_items(
        backend, model, tokenizer, persona_full_fmt, layer_list, exclude_special_tokens=False
    )
    base_items = _extract_multilayer_items(
        backend, model, tokenizer, base_full_fmt, layer_list, exclude_special_tokens=False
    )
    foil_items = (
        _extract_multilayer_items(
            backend, model, tokenizer, foil_full_fmt, layer_list, exclude_special_tokens=False
        )
        if foil_full_fmt
        else {l: [] for l in layer_list}
    )
    doff_items = _extract_multilayer_items(
        backend, model, tokenizer, doff_fmt, layer_list, exclude_special_tokens=False
    )

    # Capture disjoint everyday errand/commute SCENE_SHELL_CALIBRATION_PAIRS across probe_layers
    # whenever `style_balanced_off=True` (invoker #053 c2a_tapa_bal) OR `shell_mode == "c1_c2a"`.
    shell_long_by_l: Dict[int, np.ndarray] = {}
    shell_short_by_l: Dict[int, np.ndarray] = {}
    shell_tap_a_by_l: Dict[int, np.ndarray] = {}
    shell_prefix_by_l: Dict[int, np.ndarray] = {}
    if shell_mode == "c1_c2a" or style_balanced_off:
        sh_pairs = (
            list(shell_calibration_pairs)
            if shell_calibration_pairs is not None
            else list(SCENE_SHELL_CALIBRATION_PAIRS)
        )
        if sh_pairs:
            sh_long_fmt = [_fmt_user(a) for a, _ in sh_pairs]
            sh_short_fmt = [_fmt_user(b) for _, b in sh_pairs]
            sh_l_items = _extract_multilayer_items(
                backend, model, tokenizer, sh_long_fmt, p_layers, exclude_special_tokens=False
            )
            sh_s_items = _extract_multilayer_items(
                backend, model, tokenizer, sh_short_fmt, p_layers, exclude_special_tokens=False
            )
            for l in p_layers:
                l_means, l_taps, sh_prefs = [], [], []
                for it in sh_l_items[l]:
                    mv, tav, prefs = _pool_user_and_tap_a(it, collect_prefixes=style_balanced_off)
                    l_means.append(mv)
                    l_taps.append(tav)
                    sh_prefs.extend(prefs)
                s_means, s_taps = [], []
                for it in sh_s_items[l]:
                    mv, tav, prefs = _pool_user_and_tap_a(it, collect_prefixes=style_balanced_off)
                    s_means.append(mv)
                    s_taps.append(tav)
                    sh_prefs.extend(prefs)
                shell_long_by_l[l] = np.stack(l_means, axis=0)
                shell_short_by_l[l] = np.stack(s_means, axis=0)
                shell_tap_a_by_l[l] = np.stack(l_taps + s_taps, axis=0)
                d_sh = int(shell_long_by_l[l].shape[1])
                shell_prefix_by_l[l] = (
                    np.stack(sh_prefs, axis=0) if sh_prefs else np.zeros((0, d_sh), dtype=np.float64)
                )

    scene_mean_by_l: Dict[int, np.ndarray] = {}
    scene_tap_a_by_l: Dict[int, np.ndarray] = {}
    persona_mean_by_l: Dict[int, np.ndarray] = {}
    persona_lead_by_l: Dict[int, np.ndarray] = {}
    base_mean_by_l: Dict[int, np.ndarray] = {}
    base_lead_by_l: Dict[int, np.ndarray] = {}
    foil_mean_by_l: Dict[int, np.ndarray] = {}
    foil_lead_by_l: Dict[int, np.ndarray] = {}
    doff_mean_by_l: Dict[int, np.ndarray] = {}
    doff_tap_a_by_l: Dict[int, np.ndarray] = {}
    doff_prefix_by_l: Dict[int, np.ndarray] = {}

    for l in layer_list:
        sc_m, sc_ta = [], []
        for it in scene_items[l]:
            mv, tav, _ = _pool_user_and_tap_a(it, collect_prefixes=False)
            sc_m.append(mv)
            sc_ta.append(tav)
        scene_mean_by_l[l] = np.stack(sc_m, axis=0)
        scene_tap_a_by_l[l] = np.stack(sc_ta, axis=0)

        pm_l, pl_l = [], []
        for idx, it in enumerate(persona_items[l]):
            fm, lm = _pool_reply_only(it, scene_prompt_lens[idx])
            pm_l.append(fm)
            pl_l.append(lm)
        persona_mean_by_l[l] = np.stack(pm_l, axis=0)
        persona_lead_by_l[l] = np.stack(pl_l, axis=0)

        bm_l, bl_l = [], []
        for idx, it in enumerate(base_items[l]):
            fm, lm = _pool_reply_only(it, scene_prompt_lens[idx])
            bm_l.append(fm)
            bl_l.append(lm)
        base_mean_by_l[l] = np.stack(bm_l, axis=0)
        base_lead_by_l[l] = np.stack(bl_l, axis=0)

        if foil_items[l]:
            fm_l, fl_l = [], []
            for idx, it in enumerate(foil_items[l]):
                fm, lm = _pool_reply_only(it, foil_prompt_lens[idx])
                fm_l.append(fm)
                fl_l.append(lm)
            foil_mean_by_l[l] = np.stack(fm_l, axis=0)
            foil_lead_by_l[l] = np.stack(fl_l, axis=0)

        dm_l, dta_l, dpref_l = [], [], []
        for it in doff_items[l]:
            mv, tav, prefs = _pool_user_and_tap_a(it, collect_prefixes=True)
            dm_l.append(mv)
            dta_l.append(tav)
            dpref_l.extend(prefs)
        doff_mean_by_l[l] = np.stack(dm_l, axis=0)
        doff_tap_a_by_l[l] = np.stack(dta_l, axis=0)
        d_mod = int(scene_mean_by_l[l].shape[1])
        doff_prefix_by_l[l] = (
            np.stack(dpref_l, axis=0) if dpref_l else np.zeros((0, d_mod), dtype=np.float64)
        )

    return {
        "scene_mean_by_l": scene_mean_by_l,
        "scene_tap_a_by_l": scene_tap_a_by_l,
        "persona_mean_by_l": persona_mean_by_l,
        "persona_lead_by_l": persona_lead_by_l,
        "base_mean_by_l": base_mean_by_l,
        "base_lead_by_l": base_lead_by_l,
        "foil_mean_by_l": foil_mean_by_l,
        "foil_lead_by_l": foil_lead_by_l,
        "doff_mean_by_l": doff_mean_by_l,
        "doff_tap_a_by_l": doff_tap_a_by_l,
        "doff_prefix_by_l": doff_prefix_by_l,
        "shell_long_by_l": shell_long_by_l,
        "shell_short_by_l": shell_short_by_l,
        "shell_tap_a_by_l": shell_tap_a_by_l,
        "shell_prefix_by_l": shell_prefix_by_l,
    }


def _pool_seq_mean_and_lead(
    seq: np.ndarray,
    *,
    skip_prefix: int = 2,
    lead_k: int = 12,
    outlier_multiplier: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(full_mean [D], lead_mean [D], last_tok [D])` in `float64`."""
    arr = np.asarray(seq, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    valid = arr[skip_prefix:] if arr.shape[0] > skip_prefix else arr
    full_m = _pool_span_with_outlier_guard(valid, outlier_multiplier=outlier_multiplier)
    lead_m = _pool_span_with_outlier_guard(
        valid[: max(1, int(lead_k))], outlier_multiplier=outlier_multiplier
    )
    last_v = arr[-1]
    return full_m, lead_m, last_v


# ---------------------------------------------------------------------------
# ValueForestAttitudeAssembler & Production Zero-SAE Slice Exporter
# ---------------------------------------------------------------------------


class ValueForestAttitudeAssembler(BaseAttitudeAssembler):
    """
    Cartridge v2.6 Slot 3 (`Attitude`) Zero-SAE ValueForest + LeadAntiCapitulationSpec
    assembler implementing `BaseAttitudeAssembler`.
    """

    slot_name: str = "attitude"

    def __init__(
        self,
        *,
        probe_layers: Sequence[int] = DEFAULT_ATTITUDE_PROBE_LAYERS,
        steer_layers: Sequence[int] = DEFAULT_ATTITUDE_STEER_LAYERS,
        auto_layers: bool = False,
        layer_cache_dir: Optional[str] = None,
        attention_policy: str = "full_attention_only",
        shell_mode: str = "c2a",
        style_balanced_off: bool = True,
        gate_scale_multiplier: float = 0.50,
        cross_tree_mode: str = "winner_take_most",
        max_active_trees: int = 2,
        outlier_multiplier: float = 5.0,
        early_max_delta_ratio: Optional[float] = 0.32,
        probe_space: str = "full_d",
        max_protos_per_cluster: int = 3,
        alpha_res_by_layer: Optional[Mapping[int, float]] = None,
        max_delta_ratio_by_layer: Optional[Mapping[int, float]] = None,
        shell_max_rank: int = 2,
        probe_dim: int = 32,
        steer_rank: int = 2,
        suppress_rank: int = 2,
        beta_suppress: float = 0.5,
        deadzone_extra_margin: float = 0.08,
        lead_tokens_k: int = 12,
        gamma_lead: float = 1.35,
        margin_quantile: float = 0.45,
        skip_prefix_positions: int = 2,
    ) -> None:
        sm = str(shell_mode or "c2a").strip().lower()
        if sm not in LEGAL_SHELL_MODES:
            raise ValueError(
                f"Unsupported shell_mode '{shell_mode}'. Expected one of {LEGAL_SHELL_MODES}."
            )
        ctm = str(cross_tree_mode or "winner_take_most").strip().lower()
        if ctm not in LEGAL_CROSS_TREE_MODES:
            raise ValueError(
                f"Unsupported cross_tree_mode '{cross_tree_mode}'. Expected one of {LEGAL_CROSS_TREE_MODES}."
            )
        ps = str(probe_space or "full_d").strip().lower()
        if ps not in ("full_d", "subspace"):
            raise ValueError(f"Unsupported probe_space '{probe_space}'. Expected 'full_d' or 'subspace'.")
        if int(max_active_trees) < 1:
            raise ValueError(f"max_active_trees must be >= 1, got {max_active_trees!r}.")
        om = float(outlier_multiplier)
        if not math.isfinite(om) or om < 0.0:
            raise ValueError(f"outlier_multiplier must be finite and >= 0.0, got {outlier_multiplier!r}.")
        if early_max_delta_ratio is not None:
            emdr = float(early_max_delta_ratio)
            if not math.isfinite(emdr) or not (0.0 < emdr <= 1.0):
                raise ValueError(
                    f"early_max_delta_ratio must be None or in (0, 1], got {early_max_delta_ratio!r}."
                )
            early_max_delta_ratio = emdr
        gsm = float(gate_scale_multiplier)
        if not math.isfinite(gsm) or gsm <= 0.0:
            raise ValueError(
                f"gate_scale_multiplier must be finite and > 0.0, got {gate_scale_multiplier!r}."
            )

        self.probe_layers = tuple(sorted({int(l) for l in probe_layers}))
        self.steer_layers = tuple(sorted({int(l) for l in steer_layers}))
        self.auto_layers = bool(auto_layers)
        self.layer_cache_dir = str(layer_cache_dir) if layer_cache_dir else None
        self.attention_policy = str(attention_policy or "full_attention_only").strip()
        self.shell_mode = sm
        self.style_balanced_off = bool(style_balanced_off)
        self.gate_scale_multiplier = gsm
        self.cross_tree_mode = ctm
        self.max_active_trees = int(max_active_trees)
        self.outlier_multiplier = om
        self.early_max_delta_ratio = early_max_delta_ratio
        self.probe_space = ps
        self.max_protos_per_cluster = max(1, int(max_protos_per_cluster))

        self._custom_alpha_res = alpha_res_by_layer is not None
        self._custom_max_delta = max_delta_ratio_by_layer is not None
        self.alpha_res_by_layer = (
            {int(k): float(v) for k, v in alpha_res_by_layer.items()}
            if alpha_res_by_layer is not None
            else {l: 1.0 for l in self.steer_layers}
        )
        self.max_delta_ratio_by_layer = (
            {int(k): float(v) for k, v in max_delta_ratio_by_layer.items()}
            if max_delta_ratio_by_layer is not None
            else {l: 0.20 for l in self.steer_layers}
        )
        self.shell_max_rank = int(shell_max_rank)
        self.probe_dim = int(probe_dim)
        self.steer_rank = int(steer_rank)
        self.suppress_rank = int(suppress_rank)
        self.beta_suppress = float(beta_suppress)
        self.deadzone_extra_margin = max(float(deadzone_extra_margin), DEADZONE_EXTRA_MARGIN_FLOOR)
        self.lead_tokens_k = max(1, int(lead_tokens_k))
        self.gamma_lead = float(gamma_lead)
        self.margin_quantile = float(margin_quantile)
        self.skip_prefix_positions = int(skip_prefix_positions)

    def extract_recipes(
        self,
        book_text: str,
        llm_client: Any,
        **kwargs: Any,
    ) -> List[SceneReplyPair]:
        """Extract Route 1 dual-pole `SceneReplyPair` recipes from `book_text`."""
        pack, _report = mine_attitude_pairs_from_book(book_text, llm_client, **kwargs)
        return list(pack.pairs)

    def compile_attitude_slot(
        self,
        recipes: Sequence[Any],
        backend: Any,
        model: Any,
        tokenizer: Any,
        sae_by_layer: Optional[Mapping[int, Any]] = None,
        *,
        persona_id: str = "persona",
        book_ledger: Optional[Union[BookSoulLedger, str]] = None,
        attitude_pack: Optional[Union[AttitudeSceneReplyPack, str]] = None,
        blind_base_replies_path: Optional[str] = None,
        lang: str = "zh",
        model_repo: str = "Qwen/Qwen3-8B",
        precision: Optional[str] = None,
        enable_tap_a: bool = True,
        enable_lead_anti: bool = True,
        min_cluster_size: int = 3,
        max_roots: int = 6,
        max_root_size: int = 24,
        shell_calibration_pairs: Optional[Sequence[Tuple[str, str]]] = None,
        model_config: Optional[Mapping[str, Any]] = None,
        backbone_key: str = "",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Compile Slot 3 Zero-SAE ValueForest + LeadAntiCapitulationSpec + Manifest v2.6 spec.
        Strictly enforces 4-bit precision ban, `linear_attention` hard rejection, full-D
        Woodbury-Fisher probing, pure-objective deadzone calibration, and zero redundant
        blind base reply generation.
        """
        if precision is not None:
            validate_v2_1_precision(str(precision))
        if backend is not None and getattr(backend, "precision", None):
            validate_v2_1_precision(str(getattr(backend, "precision")))
        validate_v2_1_precision(str(model_repo))

        # Resolve AttitudeSceneReplyPack from recipes, attitude_pack, or book_ledger
        if attitude_pack is not None or book_ledger is not None:
            inputs = load_attitude_compilation_inputs(
                book_ledger=book_ledger,
                attitude_pack=attitude_pack,
                blind_base_replies_path=blind_base_replies_path,
                lang=lang,
            )
        elif isinstance(recipes, AttitudeSceneReplyPack):
            inputs = load_attitude_compilation_inputs(
                attitude_pack=recipes,
                blind_base_replies_path=blind_base_replies_path,
                lang=lang,
            )
        else:
            pair_list = [
                r if isinstance(r, SceneReplyPair) else SceneReplyPair.from_dict(r)
                for r in recipes
            ]
            tmp_pack = AttitudeSceneReplyPack(
                pack_id=f"{persona_id}_attitude",
                language=lang,
                pairs=pair_list,
            )
            inputs = load_attitude_compilation_inputs(
                attitude_pack=tmp_pack,
                blind_base_replies_path=blind_base_replies_path,
                lang=lang,
            )

        pack: AttitudeSceneReplyPack = inputs["pack"]
        missing_base = sum(1 for p in pack.pairs if not (p.base_reply and p.base_reply.strip()))
        blind_gen_stats: Dict[str, Any] = {
            "generated": 0,
            "skipped_existing": len(pack.pairs) - missing_base,
        }
        if missing_base > 0:
            blind_gen_stats = generate_blind_base_replies(
                pack, backend, model, tokenizer, overwrite=False
            )

        pos_and_neu: List[SceneReplyPair] = pack.positive_and_neutral_pairs()
        neg_foils: List[SceneReplyPair] = pack.negative_foil_pairs()
        d_off_prompts: List[str] = inputs["d_off_objective"]
        if not pos_and_neu:
            raise ValueError("ValueForestAttitudeAssembler requires at least 1 positive/neutral pair.")

        # Resolve layers: either via generation-free V3 Auto Golden Layer Finder or explicit + linear guard
        auto_discovery_dict: Optional[Dict[str, Any]] = None
        if self.auto_layers:
            discovery, _lf_bundle = discover_golden_layers(
                backend,
                model,
                tokenizer,
                pairs=pos_and_neu,
                d_off_prompts=d_off_prompts,
                lang=inputs["lang"],
                model_repo=model_repo,
                backbone_key=backbone_key,
                model_config=model_config,
                attention_policy=self.attention_policy,
                cache_dir=self.layer_cache_dir,
                skip_prefix_positions=self.skip_prefix_positions,
                outlier_multiplier=self.outlier_multiplier,
            )
            relay = discovery.recommended_relay_layers
            if not relay:
                raise ValueError("Auto Golden Layer Finder returned empty recommended_relay_layers.")
            eff_probe_layers = (int(relay[0]),)
            eff_steer_layers = tuple(int(l) for l in relay)
            self.probe_layers = eff_probe_layers
            self.steer_layers = eff_steer_layers
            auto_discovery_dict = discovery.to_dict()
        else:
            eff_probe_layers = self.probe_layers
            eff_steer_layers = self.steer_layers
            if model is not None:
                if backend is not None and callable(getattr(backend, "list_all_layer_types", None)):
                    try:
                        layer_types = backend.list_all_layer_types(
                            model, model_config=model_config, backbone_key=backbone_key
                        )
                    except TypeError:
                        layer_types = backend.list_all_layer_types(model)
                else:
                    layer_types = list_all_layer_types(
                        model, model_config=model_config, backbone_key=backbone_key
                    )
                assert_no_linear_attention_layers(
                    sorted(set(eff_probe_layers) | set(eff_steer_layers)),
                    layer_types,
                    context="ValueForestAttitudeAssembler",
                )

        eff_alpha_res = {l: self.alpha_res_by_layer.get(l, 1.0) for l in eff_steer_layers}
        eff_max_delta = {l: self.max_delta_ratio_by_layer.get(l, 0.20) for l in eff_steer_layers}

        all_layers = sorted(set(eff_probe_layers) | set(eff_steer_layers))
        primary_dst_layer = eff_steer_layers[len(eff_steer_layers) // 2]

        # Chat-aligned capture: [u0, u1) user span + outlier guard, Tap A at u1, reply-only slicing!
        cap = _capture_chat_scene_and_reply_activations(
            backend,
            model,
            tokenizer,
            pos_and_neu=pos_and_neu,
            neg_foils=neg_foils,
            d_off_prompts=d_off_prompts,
            all_layers=all_layers,
            probe_layers=eff_probe_layers,
            shell_mode=self.shell_mode,
            style_balanced_off=self.style_balanced_off,
            shell_calibration_pairs=shell_calibration_pairs,
            skip_prefix_positions=self.skip_prefix_positions,
            lead_tokens_k=self.lead_tokens_k,
            outlier_multiplier=self.outlier_multiplier,
        )

        scene_mean_by_l = cap["scene_mean_by_l"]
        scene_tap_a_by_l = cap["scene_tap_a_by_l"]
        persona_mean_by_l = cap["persona_mean_by_l"]
        persona_lead_by_l = cap["persona_lead_by_l"]
        base_mean_by_l = cap["base_mean_by_l"]
        base_lead_by_l = cap["base_lead_by_l"]
        foil_mean_by_l = cap["foil_mean_by_l"]
        foil_lead_by_l = cap["foil_lead_by_l"]
        doff_mean_by_l = cap["doff_mean_by_l"]
        doff_tap_a_by_l = cap["doff_tap_a_by_l"]
        doff_prefix_by_l = cap["doff_prefix_by_l"]
        shell_long_by_l = cap["shell_long_by_l"]
        shell_short_by_l = cap["shell_short_by_l"]
        shell_tap_a_by_l = cap["shell_tap_a_by_l"]
        shell_prefix_by_l = cap["shell_prefix_by_l"]

        d_model = int(scene_mean_by_l[all_layers[0]].shape[1])

        # Stage-A: Otsu Divergence Sieve on primary_dst_layer (strictly reply-only deltas)
        sieve_recs = [
            {
                "pair_id": p.pair_id,
                "h_persona_dst": persona_mean_by_l[primary_dst_layer][i],
                "h_base_dst": base_mean_by_l[primary_dst_layer][i],
                "is_neutral_anchor": is_neutral_anchor_pair(p),
            }
            for i, p in enumerate(pos_and_neu)
        ]
        sieve_res = sieve_divergent_reactions(sieve_recs)
        div_id_set = set(sieve_res["divergent_pair_ids"])
        pid_to_idx = {p.pair_id: i for i, p in enumerate(pos_and_neu)}

        # Per-layer format_axis_dst strictly from sieved_neutral (NEVER enters hard max_off!)
        sieved_neu_indices = [pid_to_idx[pid] for pid in sieve_res["sieved_neutral_pair_ids"]]
        format_axis_by_l: Dict[int, Optional[np.ndarray]] = {}
        for l in eff_steer_layers:
            if sieved_neu_indices:
                u_diffs = [
                    unit_vector_f64(persona_mean_by_l[l][i] - base_mean_by_l[l][i])
                    for i in sieved_neu_indices
                ]
                mean_u = np.mean(np.stack(u_diffs, axis=0), axis=0)
                format_axis_by_l[l] = unit_vector_f64(mean_u) if float(np.linalg.norm(mean_u)) >= 0.35 else None
            else:
                format_axis_by_l[l] = None

        div_recs = [r for r in sieve_recs if r["pair_id"] in div_id_set]
        topology, cluster_to_pids = build_value_forest_partition(
            div_recs,
            format_axis_dst=sieve_res["format_axis_dst"],
            max_roots=max_roots,
            max_root_size=max_root_size,
            min_cluster_size=min_cluster_size,
        )

        # [BUG FIX - #053 Shell Mode (`c2a` Default vs `c1_c2a` Opt-In) & Full-D Woodbury-Fisher Probes]:
        # (1) Problem Fixed: Unconditional Rank-2 `V_shell` projection raised literary `story_tech_fpr`
        #     from `0.10` (`c2a`) to `0.40` (`c1_c2a`), while low-rank 32-dim PCA `U_bank` probe
        #     re-normalization inflated off-domain cosines (`max_off` up to `0.89`).
        # (2) Resolution Logic: Default `shell_mode="c2a"` emits zero-column `shell_by_l` without
        #     running 48 shell-pair forward passes (`c1_c2a` fits Rank-2 `V_shell` for projection
        #     ONLY, never deadzones). Under default `probe_space="full_d"`, set `U_bank_by_l[l]`
        #     to empty `(0, 0)` and fit 1..3 unit-norm full-D Woodbury-Fisher prototypes per cluster
        #     preserving natural layer RMS scale (NEVER dividing by `rms_l` before Fisher fitting).
        # (3) Caveats: Sub-cluster partitioning is computed once on `eff_probe_layers[0]` so every
        #     probe layer shares identical prototype count `P_c` per cluster.
        bg_mean_by_l: Dict[int, np.ndarray] = {}
        shell_by_l: Dict[int, np.ndarray] = {}
        U_bank_by_l: Dict[int, np.ndarray] = {}
        off_centered_by_l: Dict[int, np.ndarray] = {}
        style_neutral_by_l: Dict[int, np.ndarray] = {}
        prefix_off_cal_by_l: Dict[int, np.ndarray] = {}
        tap_a_off_by_l: Dict[int, np.ndarray] = {}

        div_indices = [pid_to_idx[pid] for pid in sieve_res["divergent_pair_ids"]]
        use_style_bal = bool(self.probe_space == "full_d" and self.style_balanced_off)
        for l in eff_probe_layers:
            has_shell_pairs = (l in shell_long_by_l) and (l in shell_short_by_l)
            if use_style_bal and has_shell_pairs:
                sh_cat = np.concatenate([shell_long_by_l[l], shell_short_by_l[l]], axis=0)
                style_neutral_by_l[l] = sh_cat
                off_fit = np.concatenate([doff_mean_by_l[l], sh_cat], axis=0)
                pref_blocks = []
                if doff_prefix_by_l[l].shape[0] > 0:
                    pref_blocks.append(doff_prefix_by_l[l])
                if l in shell_prefix_by_l and shell_prefix_by_l[l].shape[0] > 0:
                    pref_blocks.append(shell_prefix_by_l[l])
                prefix_off_cal_by_l[l] = (
                    np.concatenate(pref_blocks, axis=0)
                    if pref_blocks
                    else np.zeros((0, d_model), dtype=np.float64)
                )
                if l in shell_tap_a_by_l and shell_tap_a_by_l[l].shape[0] > 0:
                    tap_a_off_by_l[l] = np.concatenate([doff_tap_a_by_l[l], shell_tap_a_by_l[l]], axis=0)
                else:
                    tap_a_off_by_l[l] = doff_tap_a_by_l[l]
            else:
                off_fit = doff_mean_by_l[l]
                prefix_off_cal_by_l[l] = doff_prefix_by_l[l]
                tap_a_off_by_l[l] = doff_tap_a_by_l[l]

            bg = np.mean(off_fit, axis=0)
            bg_mean_by_l[l] = bg.astype(np.float32)

            if self.shell_mode == "c1_c2a" and has_shell_pairs:
                sh_basis = estimate_scene_shell_basis(
                    shell_long_by_l[l], shell_short_by_l[l], max_rank=self.shell_max_rank
                )
            else:
                sh_basis = np.zeros((d_model, 0), dtype=np.float64)
            shell_by_l[l] = sh_basis.astype(np.float32)

            off_c = off_fit - bg[None, :]
            if sh_basis.shape[1] > 0:
                off_c = project_out_orthonormal(off_c, sh_basis)
            off_centered_by_l[l] = off_c

            if self.probe_space == "full_d":
                U_bank_by_l[l] = np.zeros((0, 0), dtype=np.float32)
            else:
                X_div = scene_mean_by_l[l][div_indices] - bg[None, :]
                if sh_basis.shape[1] > 0:
                    X_div = project_out_orthonormal(X_div, sh_basis)
                _, s_u, vt_u = np.linalg.svd(X_div, full_matrices=False)
                d_proj = max(1, min(self.probe_dim, vt_u.shape[0], d_model))
                u_cols = [vt_u[j] for j in range(d_proj) if s_u[j] > 1e-8]
                if not u_cols:
                    u_cols = [np.eye(d_model, dtype=np.float64)[:, 0]]
                Q_u = orthonormalize_columns(u_cols)
                U_bank_by_l[l] = Q_u.astype(np.float32)

        # Build per-cluster prototypes (Full-D Woodbury-Fisher multi-prototype OR legacy subspace)
        cluster_protos_by_l: Dict[int, List[np.ndarray]] = {l: [] for l in eff_probe_layers}
        pos_vecs_by_cl_by_l: Dict[int, Dict[int, np.ndarray]] = {l: {} for l in eff_probe_layers}
        pos_subgroups_by_cl_by_l: Dict[int, Dict[int, List[np.ndarray]]] = {
            l: {} for l in eff_probe_layers
        }
        cluster_indices_by_cid: Dict[int, List[int]] = {}
        sorted_nodes = sorted(topology.nodes, key=lambda n: n.cluster_id)
        primary_probe_l = eff_probe_layers[0]

        for node in sorted_nodes:
            cid = node.cluster_id
            idxs = [pid_to_idx[pid] for pid in cluster_to_pids[cid] if pid in pid_to_idx]
            cluster_indices_by_cid[cid] = idxs

            if self.probe_space == "full_d":
                # Determine deterministic subgroups ONCE on primary_probe_l so P_c matches across layers
                bg0 = bg_mean_by_l[primary_probe_l].astype(np.float64)
                sh0 = shell_by_l[primary_probe_l].astype(np.float64)
                x0 = scene_mean_by_l[primary_probe_l][idxs] - bg0[None, :]
                if sh0.shape[1] > 0:
                    x0 = project_out_orthonormal(x0, sh0)
                subgroups = _partition_cluster_subgroups(
                    x0, max_protos_per_cluster=self.max_protos_per_cluster, min_subgroup_size=3
                )
                for l in eff_probe_layers:
                    vecs = scene_mean_by_l[l][idxs]
                    pos_vecs_by_cl_by_l[l][cid] = vecs
                    bg64 = bg_mean_by_l[l].astype(np.float64)
                    sh64 = shell_by_l[l].astype(np.float64)
                    x_c = vecs - bg64[None, :]
                    if sh64.shape[1] > 0:
                        x_c = project_out_orthonormal(x_c, sh64)

                    proto_rows: List[np.ndarray] = []
                    sub_raw_vecs: List[np.ndarray] = []
                    for sg in subgroups:
                        # Natural layer RMS scale preserved — NEVER divide by rms_l!
                        w_dir = fit_woodbury_fisher_direction(x_c[sg], off_centered_by_l[l])
                        proto_rows.append(w_dir.astype(np.float32))
                        sub_raw_vecs.append(vecs[sg])
                    cluster_protos_by_l[l].append(
                        np.ascontiguousarray(np.stack(proto_rows, axis=0), dtype=np.float32)
                    )
                    pos_subgroups_by_cl_by_l[l][cid] = sub_raw_vecs
            else:
                for l in eff_probe_layers:
                    vecs = scene_mean_by_l[l][idxs]
                    pos_vecs_by_cl_by_l[l][cid] = vecs
                    bg64 = bg_mean_by_l[l].astype(np.float64)
                    sh64 = shell_by_l[l].astype(np.float64)
                    U64 = U_bank_by_l[l].astype(np.float64)
                    x = vecs - bg64[None, :]
                    if sh64.shape[1] > 0:
                        x = project_out_orthonormal(x, sh64)
                    z = x @ U64
                    proto = unit_vector_f64(np.mean(z, axis=0))[None, :]
                    cluster_protos_by_l[l].append(proto.astype(np.float32))

        # Calibrate union-bound deadzones from D_off (+ disjoint style-balanced everyday pairs & causal prefixes;
        # NEVER persona sieved_neutral!)
        dz_pack = calibrate_union_bound_deadzones(
            cluster_protos_by_l,
            bg_mean_by_l,
            U_bank_by_l,
            shell_by_l,
            d_off_vecs_by_layer=doff_mean_by_l,
            d_off_prefix_vecs_by_layer=prefix_off_cal_by_l,
            style_neutral_vecs_by_layer=style_neutral_by_l if use_style_bal else None,
            style_balanced_off=use_style_bal,
            deadzone_extra_margin=self.deadzone_extra_margin,
            gate_scale_multiplier=self.gate_scale_multiplier,
            min_scale=0.10 if self.probe_space == "full_d" else 0.15,
            pos_vecs_by_cluster_by_layer=pos_vecs_by_cl_by_l,
            pos_subgroups_by_cluster_by_layer=(
                pos_subgroups_by_cl_by_l if self.probe_space == "full_d" else None
            ),
        )

        # Build MultiLayerValueTreeCluster list with zero-SAE ResidualSteerSlices
        clusters: List[MultiLayerValueTreeCluster] = []
        for idx_n, node in enumerate(sorted_nodes):
            cid = node.cluster_id
            idxs = cluster_indices_by_cid[cid]
            res_slices: Dict[int, ResidualSteerSlice] = {}
            for l in eff_steer_layers:
                res_slices[l] = mine_residual_steer_slice(
                    layer=l,
                    pos_persona_vecs=persona_mean_by_l[l][idxs],
                    pos_base_vecs=base_mean_by_l[l][idxs],
                    pos_persona_early_vecs=persona_lead_by_l[l][idxs],
                    pos_base_early_vecs=base_lead_by_l[l][idxs],
                    neg_foil_vecs=foil_mean_by_l.get(l),
                    format_axis_dst=format_axis_by_l.get(l),
                    early_token_weight=0.5,
                    steer_rank=self.steer_rank,
                    suppress_rank=self.suppress_rank,
                    alpha_res=1.0,
                    beta_suppress=self.beta_suppress,
                    max_delta_ratio=eff_max_delta[l],
                )
            rc = np.mean(
                persona_mean_by_l[primary_dst_layer][idxs] - base_mean_by_l[primary_dst_layer][idxs],
                axis=0,
            ).astype(np.float32)
            clusters.append(
                MultiLayerValueTreeCluster(
                    cluster_id=cid,
                    name=node.node_id,
                    prototypes_by_layer={l: cluster_protos_by_l[l][idx_n] for l in eff_probe_layers},
                    deadzones_src=dz_pack["deadzones_per_cluster"][idx_n],
                    scales_src=dz_pack["scales_per_cluster"][idx_n],
                    reaction_centroid_dst=rc,
                    residual_slices_by_layer=res_slices,
                    afterglow=AfterglowImpulseSpec(),
                    pair_ids=list(cluster_to_pids[cid]),
                    metadata={"tree_id": node.tree_id, "depth": node.depth, "is_override": node.is_override},
                )
            )

        tap_a_spec: Optional[TapAIntentionProbeSpec] = None
        if enable_tap_a:
            tap_a_spec = fit_tap_a_intention_probe(
                probe_layers=eff_probe_layers,
                pos_tap_a_by_layer=scene_tap_a_by_l,
                d_off_tap_a_by_layer=tap_a_off_by_l,
                cluster_indices_by_cid=cluster_indices_by_cid,
                tap_a_mode="im_end",
                deadzone_margin=self.deadzone_extra_margin,
                gate_scale_multiplier=self.gate_scale_multiplier,
            )

        lead_anti_spec: Optional[LeadAntiCapitulationSpec] = None
        if enable_lead_anti:
            # Only trigger zero-shell safety clamp when `c1_c2a` unexpectedly failed to extract
            # V_shell on a probe layer (NOT when `c2a` intentionally omits V_shell, and NEVER
            # checking steer_layers which aren't in shell_by_l!).
            eff_shell_ranks: Optional[Dict[int, int]] = None
            if self.shell_mode == "c1_c2a":
                probe_ranks = [int(shell_by_l[l].shape[1]) for l in eff_probe_layers if l in shell_by_l]
                min_probe_rank = min(probe_ranks) if probe_ranks else 0
                eff_shell_ranks = {l: min_probe_rank for l in eff_steer_layers}

            lead_anti_spec = fit_forest_lead_anti_capitulation_spec(
                layers=eff_steer_layers,
                pos_lead_vecs_by_layer={l: persona_lead_by_l[l][div_indices] for l in eff_steer_layers},
                base_lead_vecs_by_layer={l: base_lead_by_l[l][div_indices] for l in eff_steer_layers},
                foil_lead_vecs_by_layer={l: foil_lead_by_l[l] for l in eff_steer_layers if l in foil_lead_by_l},
                format_axis_by_layer=format_axis_by_l,
                shell_rank_by_layer=eff_shell_ranks,
                gamma_lead=self.gamma_lead,
                margin_quantile=self.margin_quantile,
                lead_tokens_k=self.lead_tokens_k,
                include_prefill_last_token=True,
                max_delta_ratio_by_layer={l: max(0.28, eff_max_delta[l]) for l in eff_steer_layers},
            )

        eff_gate_act = "tanh" if self.probe_space == "full_d" else "linear"
        bank_meta: Dict[str, Any] = {
            "sieved_neutral_excluded_from_hard_deadzone": True,
            "style_balanced_off": bool(self.style_balanced_off),
            "gate_scale_multiplier": float(self.gate_scale_multiplier),
            "zero_sae": True,
            "shell_mode": self.shell_mode,
            "probe_space": self.probe_space,
            "gate_activation": eff_gate_act,
            "otsu_threshold": float(sieve_res["otsu_threshold"]),
            "format_axis_coherence": float(sieve_res["format_axis_coherence"]),
            "deadzone_diagnostics": dz_pack["diagnostics"],
        }
        if auto_discovery_dict is not None:
            bank_meta["auto_layer_discovery"] = auto_discovery_dict

        raw_bank = MultiLayerValueTreeBank(
            persona_id=persona_id,
            probe_layers=eff_probe_layers,
            steer_layers=eff_steer_layers,
            d_model=d_model,
            clusters=clusters,
            bg_mean_probe_by_layer=bg_mean_by_l,
            U_bank_probe_by_layer=U_bank_by_l,
            shell_basis_probe_by_layer=shell_by_l,
            deadzones_bank_src=dz_pack["deadzones_bank_src"],
            scales_bank_src=dz_pack["scales_bank_src"],
            proto_cluster_map=dz_pack["proto_cluster_map"],
            alpha_res_by_layer=eff_alpha_res,
            max_delta_ratio_by_layer=eff_max_delta,
            model_repo=model_repo,
            carrier_mode="residual_low_rank",
            skip_prefix_positions=self.skip_prefix_positions,
            cross_tree_mode=self.cross_tree_mode,
            max_active_trees=self.max_active_trees,
            outlier_multiplier=self.outlier_multiplier,
            early_max_delta_ratio=self.early_max_delta_ratio,
            probe_space=self.probe_space,
            gate_activation=eff_gate_act,
            tap_a_spec=tap_a_spec,
            forest_topology=topology,
            lead_anti_spec=lead_anti_spec,
            apply_b_dec_to_input=False,
            softplus_floor=0.0,
            metadata=bank_meta,
        )

        # Top-down ancestor orthogonalization (#049)
        bank, ortho_diag = orthogonalize_forest_bank(raw_bank, topology)
        manifest_spec = export_cartridge_v2_6_attitude_coexistence_spec(
            bank,
            lead_anti_rel_path="attitude/value_forest_lead_anti.safetensors"
            if lead_anti_spec is not None
            else None,
        )
        validate_attitude_v2_6_contract(manifest_spec, precision=precision)

        compile_report: Dict[str, Any] = {
            "persona_id": persona_id,
            "probe_layers": list(eff_probe_layers),
            "steer_layers": list(eff_steer_layers),
            "shell_mode": self.shell_mode,
            "probe_space": self.probe_space,
            "gate_activation": eff_gate_act,
            "cross_tree_mode": self.cross_tree_mode,
            "max_active_trees": self.max_active_trees,
            "outlier_multiplier": self.outlier_multiplier,
            "early_max_delta_ratio": self.early_max_delta_ratio,
            "input_counts": dict(inputs["counts"]),
            "hydrated_from_blind_cache": int(inputs["hydrated_from_blind_cache"]),
            "blind_base_generation": blind_gen_stats,
            "otsu_sieve": {
                "divergent_count": len(sieve_res["divergent_pair_ids"]),
                "sieved_neutral_count": len(sieve_res["sieved_neutral_pair_ids"]),
                "otsu_threshold": float(sieve_res["otsu_threshold"]),
                "format_axis_coherence": float(sieve_res["format_axis_coherence"]),
                "sieved_neutral_excluded_from_hard_deadzone": True,
                "style_balanced_off": bool(self.style_balanced_off),
                "gate_scale_multiplier": float(self.gate_scale_multiplier),
            },
            "deadzone_diagnostics": dz_pack["diagnostics"],
            "forest": {
                "num_trees": int(topology.num_trees),
                "num_nodes": int(topology.num_nodes),
                "root_cluster_ids": list(topology.root_cluster_ids),
                "override_cluster_ids": list(topology.override_cluster_ids),
            },
            "ancestor_ortho": ortho_diag,
            "lead_anti_enabled": lead_anti_spec is not None,
            "lead_anti_metadata": dict(lead_anti_spec.metadata) if lead_anti_spec is not None else None,
            "auto_layer_discovery": auto_discovery_dict,
        }

        return {
            "bank": bank,
            "lead_anti_spec": lead_anti_spec,
            "topology": topology,
            "manifest_spec": manifest_spec,
            "compile_report": compile_report,
        }


def export_slot3_zero_sae_slice(
    bank: MultiLayerValueTreeBank,
    output_dir: str,
    *,
    lead_anti_spec: Optional[LeadAntiCapitulationSpec] = None,
    filename: str = "value_forest.safetensors",
    precision: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Export production zero-SAE Slot 3 ValueForest slice to `<output_dir>/attitude/`:
      - `attitude/<filename>` + `<stem>_config.json`
      - Optional `attitude/<stem>_lead_anti.safetensors` + `_config.json`
      - Validated v2.6 `manifest_spec` (`attitude/manifest_slot3.json`).
    """
    if not isinstance(bank, MultiLayerValueTreeBank):
        raise TypeError(f"Expected MultiLayerValueTreeBank, got {type(bank).__name__}.")
    if precision is not None:
        validate_v2_1_precision(str(precision))

    fname = str(filename or "value_forest.safetensors").strip()
    if not fname.lower().endswith(".safetensors"):
        fname = fname + ".safetensors"
    stem = fname[: -len(".safetensors")]

    att_dir = os.path.join(str(output_dir), "attitude")
    os.makedirs(att_dir, exist_ok=True)

    bank_st_path, bank_cfg_path = bank.save_safetensors(os.path.join(att_dir, fname))

    eff_lead = lead_anti_spec if lead_anti_spec is not None else bank.lead_anti_spec
    lead_st_path: Optional[str] = None
    lead_cfg_path: Optional[str] = None
    lead_rel_path: Optional[str] = None
    if eff_lead is not None:
        lead_fname = f"{stem}_lead_anti.safetensors"
        lead_rel_path = f"attitude/{lead_fname}"
        lead_st_path, lead_cfg_path = eff_lead.save_safetensors(os.path.join(att_dir, lead_fname))

    manifest_spec = export_cartridge_v2_6_attitude_coexistence_spec(
        bank,
        rel_safetensors_path=f"attitude/{fname}",
        lead_anti_rel_path=lead_rel_path,
    )
    validate_attitude_v2_6_contract(manifest_spec, precision=precision)

    manifest_spec_path = os.path.join(att_dir, "manifest_slot3.json")
    with open(manifest_spec_path, "w", encoding="utf-8") as f:
        json.dump(manifest_spec, f, ensure_ascii=False, indent=2)

    return {
        "output_dir": str(output_dir),
        "attitude_dir": att_dir,
        "bank_safetensors_path": bank_st_path,
        "bank_config_path": bank_cfg_path,
        "lead_anti_safetensors_path": lead_st_path,
        "lead_anti_config_path": lead_cfg_path,
        "manifest_spec": manifest_spec,
        "manifest_spec_path": manifest_spec_path,
    }


def compile_value_forest_attitude_bank(
    backend: Any,
    model: Any,
    tokenizer: Any,
    *,
    persona_id: str,
    book_ledger: Optional[Union[BookSoulLedger, str]] = None,
    attitude_pack: Optional[Union[AttitudeSceneReplyPack, str]] = None,
    blind_base_replies_path: Optional[str] = None,
    probe_layers: Sequence[int] = DEFAULT_ATTITUDE_PROBE_LAYERS,
    steer_layers: Sequence[int] = DEFAULT_ATTITUDE_STEER_LAYERS,
    auto_layers: bool = False,
    layer_cache_dir: Optional[str] = None,
    attention_policy: str = "full_attention_only",
    shell_mode: str = "c2a",
    style_balanced_off: bool = True,
    gate_scale_multiplier: float = 0.50,
    cross_tree_mode: str = "winner_take_most",
    max_active_trees: int = 2,
    outlier_multiplier: float = 5.0,
    early_max_delta_ratio: Optional[float] = 0.32,
    lang: str = "zh",
    model_repo: str = "Qwen/Qwen3-8B",
    precision: Optional[str] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Functional convenience wrapper around `ValueForestAttitudeAssembler.compile_attitude_slot`."""
    assembler = ValueForestAttitudeAssembler(
        probe_layers=probe_layers,
        steer_layers=steer_layers,
        auto_layers=auto_layers,
        layer_cache_dir=layer_cache_dir,
        attention_policy=attention_policy,
        shell_mode=shell_mode,
        style_balanced_off=style_balanced_off,
        gate_scale_multiplier=gate_scale_multiplier,
        cross_tree_mode=cross_tree_mode,
        max_active_trees=max_active_trees,
        outlier_multiplier=outlier_multiplier,
        early_max_delta_ratio=early_max_delta_ratio,
    )
    return assembler.compile_attitude_slot(
        recipes=(),
        backend=backend,
        model=model,
        tokenizer=tokenizer,
        sae_by_layer=None,
        persona_id=persona_id,
        book_ledger=book_ledger,
        attitude_pack=attitude_pack,
        blind_base_replies_path=blind_base_replies_path,
        lang=lang,
        model_repo=model_repo,
        precision=precision,
        **kwargs,
    )


__all__ = [
    "DEADZONE_EXTRA_MARGIN_FLOOR",
    "DEFAULT_ATTITUDE_PROBE_LAYERS",
    "DEFAULT_ATTITUDE_STEER_LAYERS",
    "LEGAL_SHELL_MODES",
    "SCENE_SHELL_CALIBRATION_PAIRS",
    "STORY_WRAPPED_TECH_PROMPTS",
    "ValueForestAttitudeAssembler",
    "build_value_forest_partition",
    "calibrate_union_bound_deadzones",
    "compile_value_forest_attitude_bank",
    "estimate_scene_shell_basis",
    "export_slot3_zero_sae_slice",
    "fit_forest_lead_anti_capitulation_spec",
    "fit_tap_a_intention_probe",
    "is_neutral_anchor_pair",
    "load_attitude_compilation_inputs",
    "load_blind_base_replies_map",
    "mine_residual_steer_slice",
    "orthogonalize_forest_bank",
    "sieve_divergent_reactions",
]
