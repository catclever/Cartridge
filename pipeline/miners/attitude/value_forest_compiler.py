"""
Slot 3 (`Attitude`) Zero-SAE ValueForest (`#049`) + Lead-Window Anti-Capitulation
(`#050 v2` Token-0) Compiler & `ValueForestAttitudeAssembler`
(`pipeline/miners/attitude/value_forest_compiler.py`).

Pure-NumPy `float64` Stage-A & Stage-B compiler consuming `BookSoulLedger` or
`AttitudeSceneReplyPack` (`LittlePrince_attitude_v2`), enforcing:
  1. Zero-SAE `carrier_mode="residual_low_rank"` & 4-bit precision ban.
  2. Otsu divergence sieve iron law: `sieved_neutral` ONLY estimates `format_axis_dst`
     (when coherence >= 0.35) and NEVER enters hard `max_off` deadzone calibration!
  3. v2 `neutral_anchor` ID compatibility (`r1_neu_*`, `*_neu_*`, or `polarity == 'neutral_anchor'`)
     and flat-dict `{pair_id: base_reply}` + legacy list-cache `blind_base_replies.json` reuse.
  4. Top-down ancestor orthogonalization (`orthogonalize_forest_bank`, `max|cos| < 1e-6`).
  5. `#050 v2` `LeadAntiCapitulationSpec` Token-0 + lead-window compilation with automatic
     `shell_rank == 0` safety guard (`margin_quantile >= 0.65` & `gamma_lead <= 0.90`).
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
from pipeline.miners.attitude.schema import (
    AttitudeSceneReplyPack,
    SceneReplyPair,
    load_attitude_pack,
)
from pipeline.miners.book_soul_ledger import BookSoulLedger, load_book_soul_ledger

from pipeline.miners.cognition_multitopic import (
    STORY_WRAPPED_TECH_PROMPTS,
    extract_multilayer_sequences,
)
from pipeline.runtime.slot2_cognition import (
    orthonormalize_columns,
    project_out_orthonormal,
    unit_vector_f64,
)
from pipeline.runtime.slot3_attitude import (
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
# strictly disjoint from eval suites and persona books.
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

    # Format 2: legacy invoker list-cache
    if "pairs" in raw and "blind_base_replies" in raw and isinstance(raw["pairs"], list) and isinstance(
        raw["blind_base_replies"], list
    ):
        out: Dict[str, str] = {}
        for p_item, rep in zip(raw["pairs"], raw["blind_base_replies"]):
            pid = p_item.get("pair_id") if isinstance(p_item, Mapping) else str(p_item)
            if pid and isinstance(rep, str) and rep.strip():
                out[str(pid).strip()] = rep.strip()
        return out

    # Format 1: flat dict {pair_id: base_reply}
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

    # Hydrate blind_base_replies.json if provided or auto-discovered under invoker_inputs/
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

    # Evaluate candidate thresholds at midpoints of sorted unique values (exact Otsu, zero bin artifacts)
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

    Each record provides `pair_id`, `h_persona_dst [D]`, `h_base_dst [D]`, and optional
    `is_neutral_anchor: bool`.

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

    # Guarantee at least `min_divergent` pairs survive
    if len(divergent_ids) < min(int(min_divergent), len(rec_list)):
        order = np.argsort(-div_arr, kind="stable").tolist()
        need = min(int(min_divergent), len(rec_list))
        top_set = set(order[:need])
        divergent_ids = [str(rec_list[i]["pair_id"]) for i in range(len(rec_list)) if i in top_set]
        sieved_neutral_ids = [str(rec_list[i]["pair_id"]) for i in range(len(rec_list)) if i not in top_set]
        sieved_neutral_diffs = [diffs[i] for i in range(len(rec_list)) if i not in top_set]

    # Estimate format_axis_dst strictly from sieved_neutral when coherence >= format_coherence_min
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
    # Refine 3 steps of 2-means with deterministic seeding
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

    # Replay merges up to cut point maximizing similarity drop within [2, eff_max_roots]
    # Number of clusters after m merges is (n - m).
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

    # Reconstruct groups at cut_clusters_count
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

    # Split oversized roots recursively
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
    override_specs: List[Tuple[int, List[int]]] = []  # (parent_root_idx, member_indices)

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

        # Optional depth-1 subtree expansion for large roots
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
                    # Orient positively along mean_d (or first sample)
                    if float(np.mean(diffs_clean @ cand)) < 0.0:
                        cand = -cand
                    cols.append(cand)
    if not cols:
        # Degenerate fallback unit vector orthogonal to q_fmt
        e0 = np.zeros((d,), dtype=np.float64)
        e0[0] = 1.0
        cols = [unit_vector_f64(project_out_orthonormal(e0, q_fmt))]

    Q_steer = orthonormalize_columns(cols)[:, :r_req]  # [D, r]
    # Re-orient columns so mean(diffs_clean @ q) >= 0
    for j in range(Q_steer.shape[1]):
        if float(np.mean(diffs_clean @ Q_steer[:, j])) < 0.0:
            Q_steer[:, j] = -Q_steer[:, j]
    V_steer = Q_steer.T  # [r, D]

    neutral_mean_dst = np.mean(B_full, axis=0)
    target_shifts = np.maximum(np.mean((P_full - neutral_mean_dst[None, :]) @ V_steer.T, axis=0), 0.1)

    # Foil-augmented anti-capitulation tube V_suppress strictly orthogonal to [V_steer, format_axis_dst]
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
            # Final strict float64 orthogonalization polish against V_steer (float32-safe < 1e-6!)
            Q_sup = orthonormalize_columns([project_out_orthonormal(Q_sup[:, j], Q_steer) for j in range(Q_sup.shape[1])])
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


def calibrate_union_bound_deadzones(
    cluster_protos_by_layer: Mapping[int, Sequence[np.ndarray]],
    bg_mean_by_layer: Mapping[int, np.ndarray],
    U_bank_by_layer: Mapping[int, np.ndarray],
    shell_basis_by_layer: Mapping[int, np.ndarray],
    *,
    d_off_vecs_by_layer: Mapping[int, np.ndarray],
    style_neutral_vecs_by_layer: Optional[Mapping[int, np.ndarray]] = None,
    deadzone_extra_margin: float = 0.08,
    pos_vecs_by_cluster_by_layer: Optional[Mapping[int, Mapping[int, np.ndarray]]] = None,
) -> Dict[str, Any]:
    """
    Calibrate hard union-bound prototype deadzones strictly from PURE OBJECTIVE
    `d_off_vecs_by_layer` (+ optional style-balanced neutral shell prefixes).

    IRON LAW: `sieved_neutral` persona scenes MUST NEVER be passed here!
    """
    probe_layers = sorted(int(l) for l in cluster_protos_by_layer.keys())
    num_clusters = len(cluster_protos_by_layer[probe_layers[0]])

    def _project_unit(layer: int, vecs: np.ndarray) -> np.ndarray:
        bg = np.asarray(bg_mean_by_layer[layer], dtype=np.float64)
        sh = np.asarray(shell_basis_by_layer[layer], dtype=np.float64)
        U = np.asarray(U_bank_by_layer[layer], dtype=np.float64)
        x = np.asarray(vecs, dtype=np.float64) - bg[None, :]
        if sh.size > 0 and sh.shape[1] > 0:
            x = project_out_orthonormal(x, sh)
        z = x @ U
        norms = np.linalg.norm(z, axis=-1, keepdims=True)
        return np.where(norms > 1e-12, z / np.maximum(norms, 1e-12), 0.0)

    off_unit_by_l: Dict[int, np.ndarray] = {}
    for l in probe_layers:
        blocks = [np.asarray(d_off_vecs_by_layer[l], dtype=np.float64)]
        if style_neutral_vecs_by_layer is not None and l in style_neutral_vecs_by_layer:
            sn = np.asarray(style_neutral_vecs_by_layer[l], dtype=np.float64)
            if sn.size > 0:
                blocks.append(sn)
        off_all = np.concatenate(blocks, axis=0)
        off_unit_by_l[l] = _project_unit(l, off_all)

    dz_per_cl: List[np.ndarray] = []
    sc_per_cl: List[np.ndarray] = []
    all_dz: List[np.ndarray] = []
    all_sc: List[np.ndarray] = []
    cmap: List[int] = []

    for cid in range(num_clusters):
        n_p = int(cluster_protos_by_layer[probe_layers[0]][cid].shape[0])
        max_off_p = np.full((n_p,), -1.0, dtype=np.float64)
        pos_q75_p = np.full((n_p,), 0.85, dtype=np.float64)

        for l in probe_layers:
            protos = np.asarray(cluster_protos_by_layer[l][cid], dtype=np.float64)
            p_n = np.linalg.norm(protos, axis=-1, keepdims=True)
            p_u = np.where(p_n > 1e-12, protos / np.maximum(p_n, 1e-12), 0.0)
            off_scores = off_unit_by_l[l] @ p_u.T  # [N_off, P_c]
            max_off_p = np.maximum(max_off_p, np.max(off_scores, axis=0))

            if pos_vecs_by_cluster_by_layer is not None and l in pos_vecs_by_cluster_by_layer:
                pv = pos_vecs_by_cluster_by_layer[l].get(cid)
                if pv is not None and pv.shape[0] > 0:
                    pu = _project_unit(l, pv)
                    ps = pu @ p_u.T
                    pos_q75_p = np.maximum(pos_q75_p, np.quantile(ps, 0.75, axis=0))

        dz_c = np.clip(max_off_p + float(deadzone_extra_margin), -0.95, 0.98)
        sc_c = np.maximum(pos_q75_p - dz_c, 0.15)
        dz_per_cl.append(dz_c.astype(np.float32))
        sc_per_cl.append(sc_c.astype(np.float32))
        all_dz.append(dz_c.astype(np.float32))
        all_sc.append(sc_c.astype(np.float32))
        cmap.extend([cid] * n_p)

    return {
        "deadzones_per_cluster": dz_per_cl,
        "scales_per_cluster": sc_per_cl,
        "deadzones_bank_src": np.concatenate(all_dz, axis=0).astype(np.float32),
        "scales_bank_src": np.concatenate(all_sc, axis=0).astype(np.float32),
        "proto_cluster_map": np.asarray(cmap, dtype=np.int32),
    }


def fit_tap_a_intention_probe(
    *,
    probe_layers: Sequence[int],
    pos_tap_a_by_layer: Mapping[int, np.ndarray],
    d_off_tap_a_by_layer: Mapping[int, np.ndarray],
    cluster_indices_by_cid: Mapping[int, Sequence[int]],
    tap_a_mode: str = "pre_splice",
    deadzone_margin: float = 0.08,
    drift_weight: float = 0.5,
    proto_weight: float = 0.5,
) -> TapAIntentionProbeSpec:
    """Fit `<|im_end|>` / `pre_splice` secular-drift & per-cluster intention probe."""
    p_layers = tuple(sorted({int(l) for l in probe_layers}))
    cids = sorted(int(c) for c in cluster_indices_by_cid.keys())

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

        d_dir = unit_vector_f64(np.mean(P_u, axis=0) - np.mean(O_u, axis=0))
        off_ds = O_u @ d_dir
        pos_ds = P_u @ d_dir
        dz_d = float(np.max(off_ds) + float(deadzone_margin))
        sc_d = max(float(np.quantile(pos_ds, 0.75)) - dz_d, 0.15)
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
            dz_c = float(np.max(off_ps) + float(deadzone_margin))
            sc_c = max(float(np.quantile(pos_ps, 0.75)) - dz_c, 0.15)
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
            A = orthonormalize_columns(anc_cols)  # [D, r_anc]
            if A.shape[1] == 0:
                continue

            V_old = sl.V_steer.astype(np.float64)  # [r, D]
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
                # Re-orthonormalize surviving rows among themselves & strictly orthogonal to A
                Q_new = orthonormalize_columns([r[:, None] for r in new_rows])
                Q_new = orthonormalize_columns([project_out_orthonormal(Q_new[:, j], A) for j in range(Q_new.shape[1])])
                V_new32 = Q_new.T.astype(np.float32)
                shifts_new = np.asarray(new_shifts[: V_new32.shape[0]], dtype=np.float32)
                ca = float(np.max(np.abs(V_new32.astype(np.float64) @ A)))
                max_cos_after = max(max_cos_after, ca)

                # Re-orthogonalize V_suppress against updated V_new32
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
    margin_quantile: float = 0.50,
    lead_window_tokens: int = 16,
    lead_decay_tokens: int = 8,
    lead_tokens_k: int = 12,
    foil_weight: float = 0.65,
    include_prefill_last_token: bool = True,
    max_delta_ratio_by_layer: Optional[Mapping[int, float]] = None,
) -> LeadAntiCapitulationSpec:
    """
    Compile `#050 v2` Lead-Window & Token-0 `LeadAntiCapitulationSpec` from mean-pooled
    `[:lead_tokens_k]` (`lead_tokens_k=12`) lead tokens.

    Enforces `#050 v2` Safety Guard:
      When `shell_rank == 0` (any layer or globally), automatically clamps `margin_quantile >= 0.65`
      and `gamma_lead <= 0.90` to prevent Inverted-U repetition loops!
    """
    layer_list = tuple(sorted({int(l) for l in layers}))
    if not layer_list:
        raise ValueError("fit_forest_lead_anti_capitulation_spec requires at least one layer.")

    # #050 v2 Safety Guard when shell_rank == 0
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

    V_anti_by_l: Dict[int, np.ndarray] = {}
    mu_pos_by_l: Dict[int, np.ndarray] = {}
    margin_by_l: Dict[int, np.ndarray] = {}

    for l in layer_list:
        P = np.asarray(pos_lead_vecs_by_layer[l], dtype=np.float64)
        B = np.asarray(base_lead_vecs_by_layer[l], dtype=np.float64)
        if P.ndim == 1:
            P = P[None, :]
        if B.ndim == 1:
            B = B[None, :]
        d = int(P.shape[1])
        mu_pos = np.mean(P, axis=0)

        fmt_axis = format_axis_by_layer.get(l) if format_axis_by_layer is not None else None
        q_fmt = (
            orthonormalize_columns(fmt_axis)
            if fmt_axis is not None and np.linalg.norm(fmt_axis) > 1e-8
            else np.zeros((d, 0), dtype=np.float64)
        )

        # Build weighted negative lead pool: base replies + optional negative foils
        base_rel = project_out_orthonormal(B - mu_pos[None, :], q_fmt)
        neg_rel_parts = [base_rel]
        if foil_lead_vecs_by_layer is not None and l in foil_lead_vecs_by_layer:
            F = np.asarray(foil_lead_vecs_by_layer[l], dtype=np.float64)
            if F.ndim == 1 and F.size == d:
                F = F[None, :]
            if F.ndim == 2 and F.shape[0] > 0 and F.shape[1] == d:
                f_rel = project_out_orthonormal(F - mu_pos[None, :], q_fmt)
                w_f = max(0.0, float(foil_weight))
                if w_f > 0.0:
                    neg_rel_parts.append(math.sqrt(w_f) * f_rel)
        neg_rel = np.concatenate(neg_rel_parts, axis=0)

        _, svals, vt = np.linalg.svd(neg_rel, full_matrices=False)
        r_req = max(1, min(int(anti_rank), vt.shape[0], d))
        cols: List[np.ndarray] = []
        for j in range(r_req):
            if svals[j] > 1e-8:
                c = unit_vector_f64(project_out_orthonormal(vt[j], q_fmt))
                if np.linalg.norm(c) > 1e-8:
                    if float(np.mean(neg_rel @ c)) < 0.0:
                        c = -c
                    cols.append(c)
        if not cols:
            e0 = np.zeros((d,), dtype=np.float64)
            e0[0] = 1.0
            cols = [unit_vector_f64(project_out_orthonormal(e0, q_fmt))]

        Q_anti = orthonormalize_columns(cols)[:, :r_req]
        for j in range(Q_anti.shape[1]):
            if float(np.mean(neg_rel @ Q_anti[:, j])) < 0.0:
                Q_anti[:, j] = -Q_anti[:, j]
        V_anti = Q_anti.T  # [r_l, D]

        pos_proj = (P - mu_pos[None, :]) @ V_anti.T
        margins = np.quantile(pos_proj, eff_margin_q, axis=0)

        V_anti_by_l[l] = V_anti.astype(np.float32)
        mu_pos_by_l[l] = mu_pos.astype(np.float32)
        margin_by_l[l] = margins.astype(np.float32)

    return LeadAntiCapitulationSpec(
        layers=layer_list,
        V_anti_by_layer=V_anti_by_l,
        mu_pos_lead_by_layer=mu_pos_by_l,
        margin_by_layer=margin_by_l,
        gamma_lead=eff_gamma,
        lead_window_tokens=lead_window_tokens,
        lead_decay_tokens=lead_decay_tokens,
        lead_tokens_k=lead_tokens_k,
        foil_weight=foil_weight,
        include_prefill_last_token=include_prefill_last_token,
        max_delta_ratio_by_layer=dict(max_delta_ratio_by_layer or {}),
        metadata={
            "margin_quantile": eff_margin_q,
            "requested_margin_quantile": float(margin_quantile),
            "requested_gamma_lead": float(gamma_lead),
            "safety_guard_applied": safety_guard_applied,
            "has_zero_shell": has_zero_shell,
        },
    )


# ---------------------------------------------------------------------------
# Dual-Backend Activation Capture & ValueForestAttitudeAssembler
# ---------------------------------------------------------------------------


def _pool_seq_mean_and_lead(
    seq: np.ndarray,
    *,
    skip_prefix: int = 2,
    lead_k: int = 12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(full_mean [D], lead_mean [D], last_tok [D])` in `float64`."""
    arr = np.asarray(seq, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    valid = arr[skip_prefix:] if arr.shape[0] > skip_prefix else arr
    full_m = np.mean(valid, axis=0)
    lead_m = np.mean(valid[: max(1, int(lead_k))], axis=0)
    last_v = arr[-1]
    return full_m, lead_m, last_v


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
        margin_quantile: float = 0.50,
        skip_prefix_positions: int = 2,
    ) -> None:
        self.probe_layers = tuple(sorted({int(l) for l in probe_layers}))
        self.steer_layers = tuple(sorted({int(l) for l in steer_layers}))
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
        self.deadzone_extra_margin = float(deadzone_extra_margin)
        self.lead_tokens_k = int(lead_tokens_k)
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
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Compile Slot 3 Zero-SAE ValueForest + LeadAntiCapitulationSpec + Manifest v2.6 spec.
        Strictly enforces 4-bit precision ban and reuses pre-populated `base_reply` /
        `blind_base_replies.json` with zero redundant generation.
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
        # Generate missing blind base replies ONLY when missing
        missing_base = sum(1 for p in pack.pairs if not (p.base_reply and p.base_reply.strip()))
        blind_gen_stats: Dict[str, Any] = {"generated": 0, "skipped_existing": len(pack.pairs) - missing_base}
        if missing_base > 0:
            blind_gen_stats = generate_blind_base_replies(
                pack, backend, model, tokenizer, overwrite=False
            )

        pos_and_neu: List[SceneReplyPair] = pack.positive_and_neutral_pairs()
        neg_foils: List[SceneReplyPair] = pack.negative_foil_pairs()
        d_off_prompts: List[str] = inputs["d_off_objective"]
        if not pos_and_neu:
            raise ValueError("ValueForestAttitudeAssembler requires at least 1 positive/neutral pair.")

        all_layers = sorted(set(self.probe_layers) | set(self.steer_layers))
        primary_dst_layer = self.steer_layers[len(self.steer_layers) // 2]

        # Capture activations across all_layers in single-pass batches
        scene_texts = [p.scene for p in pos_and_neu]
        persona_texts = [f"{p.scene}\n{p.persona_reply}" for p in pos_and_neu]
        base_texts = [f"{p.scene}\n{p.base_reply or ''}" for p in pos_and_neu]
        foil_texts = [f"{p.scene}\n{p.persona_reply}" for p in neg_foils]

        shell_pairs = list(shell_calibration_pairs) if shell_calibration_pairs is not None else list(SCENE_SHELL_CALIBRATION_PAIRS)
        shell_long_texts = [a for a, _ in shell_pairs]
        shell_short_texts = [b for _, b in shell_pairs]

        scene_seqs = extract_multilayer_sequences(backend, model, tokenizer, scene_texts, all_layers)
        persona_seqs = extract_multilayer_sequences(backend, model, tokenizer, persona_texts, all_layers)
        base_seqs = extract_multilayer_sequences(backend, model, tokenizer, base_texts, all_layers)
        foil_seqs = extract_multilayer_sequences(backend, model, tokenizer, foil_texts, all_layers) if foil_texts else {l: [] for l in all_layers}
        doff_seqs = extract_multilayer_sequences(backend, model, tokenizer, d_off_prompts, all_layers)
        sh_long_seqs = extract_multilayer_sequences(backend, model, tokenizer, shell_long_texts, self.probe_layers)
        sh_short_seqs = extract_multilayer_sequences(backend, model, tokenizer, shell_short_texts, self.probe_layers)

        def _extract_triplet_arrays(seqs_by_l: Mapping[int, Sequence[np.ndarray]], l_int: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            fulls, leads, lasts = [], [], []
            for s in seqs_by_l[l_int]:
                fm, lm, lv = _pool_seq_mean_and_lead(
                    s, skip_prefix=self.skip_prefix_positions, lead_k=self.lead_tokens_k
                )
                fulls.append(fm)
                leads.append(lm)
                lasts.append(lv)
            return np.stack(fulls, axis=0), np.stack(leads, axis=0), np.stack(lasts, axis=0)

        scene_mean_by_l: Dict[int, np.ndarray] = {}
        scene_last_by_l: Dict[int, np.ndarray] = {}
        persona_mean_by_l: Dict[int, np.ndarray] = {}
        persona_lead_by_l: Dict[int, np.ndarray] = {}
        base_mean_by_l: Dict[int, np.ndarray] = {}
        base_lead_by_l: Dict[int, np.ndarray] = {}
        foil_mean_by_l: Dict[int, np.ndarray] = {}
        foil_lead_by_l: Dict[int, np.ndarray] = {}
        doff_mean_by_l: Dict[int, np.ndarray] = {}
        doff_last_by_l: Dict[int, np.ndarray] = {}

        for l in all_layers:
            sm, _, slast = _extract_triplet_arrays(scene_seqs, l)
            pm, pl, _ = _extract_triplet_arrays(persona_seqs, l)
            bm, bl, _ = _extract_triplet_arrays(base_seqs, l)
            dm, _, dlast = _extract_triplet_arrays(doff_seqs, l)
            scene_mean_by_l[l] = sm
            scene_last_by_l[l] = slast
            persona_mean_by_l[l] = pm
            persona_lead_by_l[l] = pl
            base_mean_by_l[l] = bm
            base_lead_by_l[l] = bl
            doff_mean_by_l[l] = dm
            doff_last_by_l[l] = dlast
            if foil_seqs[l]:
                fm, fl, _ = _extract_triplet_arrays(foil_seqs, l)
                foil_mean_by_l[l] = fm
                foil_lead_by_l[l] = fl

        d_model = int(scene_mean_by_l[all_layers[0]].shape[1])

        # Stage-A: Otsu Divergence Sieve on primary_dst_layer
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

        # Per-layer format_axis_dst from sieved_neutral
        sieved_neu_indices = [pid_to_idx[pid] for pid in sieve_res["sieved_neutral_pair_ids"]]
        format_axis_by_l: Dict[int, Optional[np.ndarray]] = {}
        for l in self.steer_layers:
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

        # Estimate scene shell basis & probe projection matrices per probe layer
        bg_mean_by_l: Dict[int, np.ndarray] = {}
        shell_by_l: Dict[int, np.ndarray] = {}
        U_bank_by_l: Dict[int, np.ndarray] = {}
        style_neutral_by_l: Dict[int, np.ndarray] = {}

        div_indices = [pid_to_idx[pid] for pid in sieve_res["divergent_pair_ids"]]
        for l in self.probe_layers:
            bg = np.mean(doff_mean_by_l[l], axis=0)
            bg_mean_by_l[l] = bg.astype(np.float32)

            if sh_long_seqs[l] and sh_short_seqs[l]:
                sl_m, _, _ = _extract_triplet_arrays(sh_long_seqs, l)
                ss_m, _, _ = _extract_triplet_arrays(sh_short_seqs, l)
                sh_basis = estimate_scene_shell_basis(sl_m, ss_m, max_rank=self.shell_max_rank)
                style_neutral_by_l[l] = np.concatenate([sl_m, ss_m], axis=0)
            else:
                sh_basis = np.zeros((d_model, 0), dtype=np.float64)
            shell_by_l[l] = sh_basis.astype(np.float32)

            # Build probe subspace U_bank [D, d_proj] spanning divergent scenes centered on bg_mean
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

        # Build per-cluster prototypes in U_bank space & residual steer slices
        cluster_protos_by_l: Dict[int, List[np.ndarray]] = {l: [] for l in self.probe_layers}
        pos_vecs_by_cl_by_l: Dict[int, Dict[int, np.ndarray]] = {l: {} for l in self.probe_layers}
        cluster_indices_by_cid: Dict[int, List[int]] = {}
        sorted_nodes = sorted(topology.nodes, key=lambda n: n.cluster_id)

        for node in sorted_nodes:
            cid = node.cluster_id
            idxs = [pid_to_idx[pid] for pid in cluster_to_pids[cid] if pid in pid_to_idx]
            cluster_indices_by_cid[cid] = idxs
            for l in self.probe_layers:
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

        # Calibrate union-bound deadzones strictly from PURE OBJECTIVE D_off + style_neutral (NEVER sieved_neutral!)
        dz_pack = calibrate_union_bound_deadzones(
            cluster_protos_by_l,
            bg_mean_by_l,
            U_bank_by_l,
            shell_by_l,
            d_off_vecs_by_layer=doff_mean_by_l,
            style_neutral_vecs_by_layer=style_neutral_by_l,
            deadzone_extra_margin=self.deadzone_extra_margin,
            pos_vecs_by_cluster_by_layer=pos_vecs_by_cl_by_l,
        )

        # Build MultiLayerValueTreeCluster list with zero-SAE ResidualSteerSlices
        clusters: List[MultiLayerValueTreeCluster] = []
        for idx_n, node in enumerate(sorted_nodes):
            cid = node.cluster_id
            idxs = cluster_indices_by_cid[cid]
            res_slices: Dict[int, ResidualSteerSlice] = {}
            for l in self.steer_layers:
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
                    max_delta_ratio=self.max_delta_ratio_by_layer[l],
                )
            rc = np.mean(
                persona_mean_by_l[primary_dst_layer][idxs] - base_mean_by_l[primary_dst_layer][idxs],
                axis=0,
            ).astype(np.float32)
            clusters.append(
                MultiLayerValueTreeCluster(
                    cluster_id=cid,
                    name=node.node_id,
                    prototypes_by_layer={l: cluster_protos_by_l[l][idx_n] for l in self.probe_layers},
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
                probe_layers=self.probe_layers,
                pos_tap_a_by_layer=scene_last_by_l,
                d_off_tap_a_by_layer=doff_last_by_l,
                cluster_indices_by_cid=cluster_indices_by_cid,
                deadzone_margin=self.deadzone_extra_margin,
            )

        lead_anti_spec: Optional[LeadAntiCapitulationSpec] = None
        if enable_lead_anti:
            shell_ranks = {l: int(shell_by_l[l].shape[1]) if l in shell_by_l else 0 for l in self.steer_layers}
            lead_anti_spec = fit_forest_lead_anti_capitulation_spec(
                layers=self.steer_layers,
                pos_lead_vecs_by_layer={l: persona_lead_by_l[l][div_indices] for l in self.steer_layers},
                base_lead_vecs_by_layer={l: base_lead_by_l[l][div_indices] for l in self.steer_layers},
                foil_lead_vecs_by_layer={l: foil_lead_by_l[l] for l in self.steer_layers if l in foil_lead_by_l},
                format_axis_by_layer=format_axis_by_l,
                shell_rank_by_layer=shell_ranks,
                gamma_lead=self.gamma_lead,
                margin_quantile=self.margin_quantile,
                lead_tokens_k=self.lead_tokens_k,
                include_prefill_last_token=True,
                max_delta_ratio_by_layer={l: max(0.28, self.max_delta_ratio_by_layer[l]) for l in self.steer_layers},
            )

        raw_bank = MultiLayerValueTreeBank(
            persona_id=persona_id,
            probe_layers=self.probe_layers,
            steer_layers=self.steer_layers,
            d_model=d_model,
            clusters=clusters,
            bg_mean_probe_by_layer=bg_mean_by_l,
            U_bank_probe_by_layer=U_bank_by_l,
            shell_basis_probe_by_layer=shell_by_l,
            deadzones_bank_src=dz_pack["deadzones_bank_src"],
            scales_bank_src=dz_pack["scales_bank_src"],
            proto_cluster_map=dz_pack["proto_cluster_map"],
            alpha_res_by_layer=self.alpha_res_by_layer,
            max_delta_ratio_by_layer=self.max_delta_ratio_by_layer,
            model_repo=model_repo,
            carrier_mode="residual_low_rank",
            skip_prefix_positions=self.skip_prefix_positions,
            tap_a_spec=tap_a_spec,
            forest_topology=topology,
            lead_anti_spec=lead_anti_spec,
            apply_b_dec_to_input=False,
            softplus_floor=0.0,
            metadata={
                "sieved_neutral_excluded_from_hard_deadzone": True,
                "zero_sae": True,
                "otsu_threshold": float(sieve_res["otsu_threshold"]),
                "format_axis_coherence": float(sieve_res["format_axis_coherence"]),
            },
        )

        # Top-down ancestor orthogonalization (#049)
        bank, ortho_diag = orthogonalize_forest_bank(raw_bank, topology)
        manifest_spec = export_cartridge_v2_6_attitude_coexistence_spec(
            bank,
            lead_anti_rel_path="attitude/lead_anti_capitulation.safetensors" if lead_anti_spec is not None else None,
        )
        validate_attitude_v2_6_contract(manifest_spec, precision=precision)

        compile_report = {
            "persona_id": persona_id,
            "input_counts": dict(inputs["counts"]),
            "hydrated_from_blind_cache": int(inputs["hydrated_from_blind_cache"]),
            "blind_base_generation": blind_gen_stats,
            "otsu_sieve": {
                "divergent_count": len(sieve_res["divergent_pair_ids"]),
                "sieved_neutral_count": len(sieve_res["sieved_neutral_pair_ids"]),
                "otsu_threshold": float(sieve_res["otsu_threshold"]),
                "format_axis_coherence": float(sieve_res["format_axis_coherence"]),
                "sieved_neutral_excluded_from_hard_deadzone": True,
            },
            "forest": {
                "num_trees": int(topology.num_trees),
                "num_nodes": int(topology.num_nodes),
                "root_cluster_ids": list(topology.root_cluster_ids),
                "override_cluster_ids": list(topology.override_cluster_ids),
            },
            "ancestor_ortho": ortho_diag,
            "lead_anti_enabled": lead_anti_spec is not None,
            "lead_anti_metadata": dict(lead_anti_spec.metadata) if lead_anti_spec is not None else None,
        }

        return {
            "bank": bank,
            "lead_anti_spec": lead_anti_spec,
            "topology": topology,
            "manifest_spec": manifest_spec,
            "compile_report": compile_report,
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
    lang: str = "zh",
    model_repo: str = "Qwen/Qwen3-8B",
    precision: Optional[str] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Functional convenience wrapper around `ValueForestAttitudeAssembler.compile_attitude_slot`."""
    assembler = ValueForestAttitudeAssembler(
        probe_layers=probe_layers,
        steer_layers=steer_layers,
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
    "DEFAULT_ATTITUDE_PROBE_LAYERS",
    "DEFAULT_ATTITUDE_STEER_LAYERS",
    "SCENE_SHELL_CALIBRATION_PAIRS",
    "STORY_WRAPPED_TECH_PROMPTS",
    "ValueForestAttitudeAssembler",
    "build_value_forest_partition",
    "calibrate_union_bound_deadzones",
    "compile_value_forest_attitude_bank",
    "estimate_scene_shell_basis",
    "fit_forest_lead_anti_capitulation_spec",
    "fit_tap_a_intention_probe",
    "is_neutral_anchor_pair",
    "load_attitude_compilation_inputs",
    "load_blind_base_replies_map",
    "mine_residual_steer_slice",
    "orthogonalize_forest_bank",
    "sieve_divergent_reactions",
]
