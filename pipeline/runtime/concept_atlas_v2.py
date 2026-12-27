"""
Slot 4 Concepts v2 Runtime Engine (`concept_atlas_v2_4`):
Self-Indexing, Zero-FAQ, High-Scale (1k–5k Capsules) Multi-Capsule Router & Serialization.

Pure NumPy + Python stdlib (zero top-level `mlx` or `torch` imports).

Architecture & Charter Compliance:
  1. Strict Guards on construction, save, and reload:
     - Zero blacklist (`exclude_aliases` MUST be empty; raises `ValueError`).
     - Zero fourth-wall spoiler / stage meta-prohibition phrases (`ValueError`).
     - `apply_b_dec_to_input == False` strictly enforced (`ValueError` if `True`).
     - Zero conditional-NLL `prior_novelty` hard veto in 1-hop (`LEGAL_CONCEPT_V2_ONE_HOP_MODES`).
  2. High-Scale Indexing (`< 10 ms/turn` at 1,000–5,000 capsules):
     - Pure-Python Aho-Corasick automaton (`_AhoCorasickMatcher`) for O(|text| + matches)
       single-pass CJK substring + Latin word-boundary matching.
     - `AutoTermIndex`: equal-footed title + body mention indexing and `< 0.1 ms` 1-hop scanner.
  3. Vectorized Packed-CSR Storage (`packed_csr_v1`) + Upstream `invoker` Compatibility:
     - Contiguous float32 matrices per layer (`raw_chunks_L{l}`, `dual_chunks_L{l}`,
       `view_chunks_L{l}`, `proto_vecs`) with O(layers) tensor keys and BLAS GEMM +
       `np.maximum.reduceat` vectorized scoring.
     - `load_concept_atlas_v2_safetensors` transparently reloads BOTH `packed_csr_v1` and
       upstream `orrery/concepts_v2.py` per-entry `cap_{idx:03d}_*` layouts.
  4. Five-Stage Online Routing Pipeline + ALL 3 `#022` Real-Device Tuning Fixes:
     - Fix #1: Strict joint hard budget cap (`K <= max_active_capsules (3)` AND
       `tokens <= max_total_capsule_tokens (240)`) across Primary + 1-Hop combined.
     - Fix #2: Converged `character_private` global weight (no indiscriminate global bonus;
       wins via Stage 1 same-topic override & exact tie-breaking only) + bounded exact
       canonical `title` match priority boost (`+0.08` len 3–4 / `+0.12` len >= 5) after gate.
     - Fix #3: Automatic same `perspective_topic_key` Co-Pull of stage-eligible
       `subjective:<active_persona>` twins whenever an `objective` capsule enters `pool_ids`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import time
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import numpy as np

from pipeline.miners.capsules.schema import (
    FORBIDDEN_FOURTH_WALL_SPOILER_PHRASES,
    LEGAL_GRANULARITIES,
    LEGAL_SOURCE_PACKS,
    SOURCE_PACK_PRECEDENCE,
    AtomicCapsuleSpec,
    estimate_capsule_tokens,
)
from pipeline.runtime.chat_window import (
    _find_latest_user_turn_bounds,
    extract_latest_user_probe_ids,
    extract_latest_user_text,
    find_assistant_header_index,
    has_chat_turn_marker,
    locate_latest_user_window,
    resolve_chat_role_token_ids,
)
from pipeline.runtime.gearbox import (
    GearboxFadeSchedule,
    TurnProbeIsolationSpec,
    compute_latest_user_probe_isolation,
)

if TYPE_CHECKING:
    from pipeline.runtime.bundle_io import CartridgeRuntimeConfig


# ---------------------------------------------------------------------------
# Constants & Canonical Contracts
# ---------------------------------------------------------------------------

CONCEPT_ATLAS_V2_FORMAT_ID: str = "concept_atlas_v2_4"
CONCEPT_ATLAS_V2_PACKED_LAYOUT: str = "packed_csr_v1"

DEFAULT_CONCEPT_V2_PROBE_LAYERS: Tuple[int, ...] = (12, 15, 18, 20, 22, 24)
DEFAULT_CONCEPT_V2_FUSION_LAYERS: Tuple[int, ...] = (18, 22)

LEGAL_CONCEPT_V2_ROUTER_MODES: Tuple[str, ...] = (
    "baseline_l12_l15_raw_decl",
    "deep_residual_single",
    "deep_residual_fusion",
    "dual_mood_centered",
    "zero_human_view_aligned",
)

LEGAL_CONCEPT_V2_ABSORPTION_MODES: Tuple[str, ...] = (
    "none",
    "mmr_only",
    "hybrid_mmr_granularity_perspective",
)

# Strictly NO conditional-NLL `prior_novelty` hard veto!
LEGAL_CONCEPT_V2_ONE_HOP_MODES: Tuple[str, ...] = (
    "no_hop",
    "blind_all_hop",
    "semantic_gated_1hop",
)

LEGAL_CONCEPT_V2_SLOT_FORMATS: Tuple[str, ...] = (
    "structured_slot_lines",
    "flat_concat",
)

_ABSORPTION_MODE_UPSTREAM_ALIASES: Dict[str, str] = {
    "naive_topk_concat": "none",
    "cosine_mmr_only": "mmr_only",
}

# Universal domain-agnostic (declarative, interrogative) pairs for MoodCalibrationBank.
# Zero novel entities, motifs, or world terms.
UNIVERSAL_NEUTRAL_MOOD_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("今天上午下了阵小雨，空气比昨天湿润了许多。", "今天上午是不是下了小雨，空气有没有变湿润？"),
    ("这条地铁线路在早高峰每三分钟发一班车。", "这条地铁线路在早高峰每隔几分钟发一班车？"),
    ("番茄炒蛋先将鸡蛋滑炒盛出，再下番茄出汁会更香。", "番茄炒蛋应该先炒鸡蛋还是先炒番茄更好吃？"),
    ("社区图书馆周二至周日开放，周一闭馆整理书架。", "社区图书馆每周哪几天开放，周一是不是闭馆？"),
    ("把绿萝放在散射光充足的窗台边更容易长出新叶。", "绿萝应该放在哪里养护才能更快长出新叶？"),
    ("长跑前做十分钟动态拉伸可以明显降低拉伤风险。", "长跑前要不要做动态拉伸，需要做多长时间？"),
    ("一个三角形的内角和在平面几何中恒等于一百八十度。", "平面几何里三角形的三个内角之和是多少度？"),
    ("超市生鲜区傍晚七点后会对当天叶菜做折价处理。", "超市生鲜区晚上几点开始对当天叶菜打折？"),
    ("手冲咖啡的水温通常控制在九十度上下比较均衡。", "手冲咖啡一般用多少度的水温冲泡比较合适？"),
    ("雨后公园的木栈道比较湿滑，散步时需要放慢脚步。", "雨后公园的木栈道滑不滑，散步要注意什么？"),
    ("这台烘干机选择轻柔模式大约需要五十分钟完成。", "这台烘干机用轻柔模式大概要烘多久才能停？"),
    ("春季给果树修剪过密枝条能让夏天果实采光更均匀。", "为什么要在春季给果树修剪过密的枝条？"),
    ("火车票在开车前十五天通过官方渠道开始预售。", "火车票一般提前几天开始通过官方渠道预售？"),
    ("定期备份工作资料到异地硬盘能避免意外丢失。", "平时怎么备份工作资料才能防止意外丢失？"),
    ("棉麻衬衫低温熨烫可以抚平褶皱而不损伤纤维。", "棉麻衬衫应该用什么温度熨烫才不会伤面料？"),
    ("骑行头盔需要贴合额头并扣紧下巴卡扣才起保护作用。", "骑行头盔怎么佩戴才能真正起到保护作用？"),
    ("The morning train arrives at platform four at eight.", "When does the morning train arrive at platform four?"),
    ("Boiling pasta in salted water improves the final texture.", "Why do people boil pasta in salted water?"),
    ("Regularly cleaning keyboard vents keeps laptop fans quiet.", "How does cleaning vents help keep laptop fans quiet?"),
    ("Solar panels generate peak output near midday under clear skies.", "When do solar panels generate their peak output?"),
    ("Walking twenty minutes after dinner aids steady digestion.", "Does walking after dinner really help digestion?"),
    ("Fresh basil leaves should be added right before serving soup.", "When should fresh basil leaves be added to soup?"),
)

# Universal domain-agnostic secular calibration sentences for the pack-level
# world-vs-secular Woodbury Fisher gate. Zero overlap with held-out homonym traps.
UNIVERSAL_GENERIC_SECULAR_NEGATIVES: Tuple[str, ...] = (
    "国家统计局公布了第三季度居民消费价格指数与工业生产者出厂价格环比变化。",
    "央行通过公开市场逆回购操作维持银行体系月末流动性合理充裕。",
    "市政供水管道完成老旧铸铁管网更换后，片区水压稳定性显著提升。",
    "今年秋季小麦播种期土壤墒情良好，农技人员正指导农户科学追肥。",
    "民航局发布冬春航季航班时刻调整方案，新增多条支线城市直飞航线。",
    "医院儿科门诊推行分时段预约挂号制度，有效缩短了候诊排队时间。",
    "最高法发布劳动争议典型案例，明确加班工资计算基数的举证规则。",
    "高速公路服务区增设大功率直流快充桩以缓解节假日新能源车排队压力。",
    "气象台预计未来三天冷空气南下，华北与黄淮地区将出现大风降温天气。",
    "考古队在河南一处新石器时代遗址清理出完整陶窑与碳化粟粒遗存。",
    "科研团队利用冷冻电镜解析了某膜蛋白复合物在生理状态下的高分辨构象。",
    "某芯片代工厂宣布三纳米制程良率稳步爬坡，计划年底扩大晶圆月产能。",
    "浏览器引擎升级后优化了页面重排调度算法，长列表滚动帧率更加平稳。",
    "数据库运维工程师通过建立联合覆盖索引，将慢查询耗时从两秒降到十二毫秒。",
    "容器编排集群在滚动更新阶段启用了就绪探针，确保在线流量零中断切换。",
    "前端构建工具迁移到增量编译管线后，单次本地热重载耗时缩短了一半。",
    "体操锦标赛男子全能决赛中，选手在双杠与单杠项目上均取得高完成分。",
    "城市马拉松组委会沿赛道每两公里设置补给站并配备移动急救AED设备。",
    "交响乐团新年音乐会选演了德沃夏克自新大陆交响曲与数首圆舞曲。",
    "美术馆春季特展集中呈现了近百件明清青花瓷器与外销纹章瓷实物。",
    "口腔医生建议每天早晚使用含氟牙膏并配合巴氏刷牙法清洁牙龈沟。",
    "营养学会指出成年人每日膳食纤维摄入量宜保持在二十五克以上。",
    "物业管理条例规定住宅小区公共收益应当单独列账并定期向业主公示。",
    "海关总署统计前十个月机电产品与新能源电池出口总额保持两位数增长。",
    "铁路部门在高原冻土区段布设热棒监测传感器以预防路基季节性沉降。",
    "海洋观测浮标传回的数据显示副热带高压脊线较常年同期略微偏北。",
    "高校实验室新购置的质谱仪完成校准验收，正式面向校内课题组开放预约。",
    "出版行业协会报告称今年青少年科普读物与有声书销量均实现稳步增长。",
    "超市冷链物流中心启用了自动分拣机械臂，生鲜配送损耗率进一步下降。",
    "园林部门采用生物防治手段释放天敌昆虫来控制行道树春尺蠖虫害。",
    "Central banks monitor core inflation trends before adjusting benchmark interest rates.",
    "Municipal transit agencies upgraded signaling software to reduce peak commuter headways.",
    "Clinical researchers published a randomized trial comparing two hypertension regimens.",
    "Structural engineers inspected suspension bridge cables using ultrasonic sensors.",
    "Semiconductor foundries expanded packaging lines to handle rising server demand.",
    "Agricultural cooperatives adopted drip irrigation to conserve seasonal groundwater.",
    "Commercial airlines optimized cruising altitudes to cut fuel burn on transoceanic routes.",
    "Software teams added automated regression benchmarks to their continuous integration suite.",
)

_INTERROGATIVE_ZH_RE = re.compile(
    r"[？?]|(?:吗|呢|么|怎么|怎样|如何|为何|为什么|谁|哪儿|哪里|哪个|哪些|什么|多少|几岁|几点|几年|何时|几时|是不是|能不能|有没有|会不会|要不要|到底|究竟|是否|可否|凭什么)"
)
_INTERROGATIVE_EN_RE = re.compile(
    r"\b(?:what|who|whom|whose|which|why|how|where|when|did|does|do|is|are|was|were|can|could|would|should)\b",
    re.IGNORECASE,
)

_TECH_VETO_RE = re.compile(
    r"\b(?:python|asyncio|semaphore|sql|postgres|redis|docker|kubernetes|git|rebase|pytest|numpy|pytorch|mlx|http|json|yaml|regex|malloc|segfault|cpu|gpu)\b"
    r"|代码|报错|函数|脚本|索引|数据库|服务器|终端|并发|协程|编译|命令行|算法|接口|配置文件",
    re.IGNORECASE,
)

_GENERIC_TERM_STOPWORDS: FrozenSet[str] = frozenset(
    {
        "事件", "真相", "往事", "记忆", "行动", "总览", "概览", "全貌", "细节",
        "补充", "社区补充", "同人补录", "人物", "地点", "历史", "关系", "背景",
        "传说", "经过", "起因", "余波", "秘密", "来历", "身份", "视角", "官方记录",
        "官方", "记录", "关于", "目前", "现在", "当时", "后来", "之后", "如今",
        "这里", "那里", "他们", "她们", "自己", "大家", "人们", "所有", "一切",
        "这个", "那个", "这件事", "那件事", "时候", "地方", "东西", "问题", "情况",
        "双面", "行动总览", "受伤", "背盟", "突围", "护送", "护送行动", "陨落",
        "之战", "之死", "重伤", "默契", "双子", "双子默契", "魔法", "学校",
        "临阵脱逃", "工坊", "灯塔", "灯塔工坊", "旧海图", "暗礁线", "断伤",
        "数字", "大人", "眼睛", "死后", "反响", "圆圈",
    }
)

_CJK_FUNC_CHARS: FrozenSet[str] = frozenset(
    "的了在是有和与就都而及把被让给向从到为以这那他她它们不没很最也还又但却只要会能可说道看想知来去上下中里后前时年月日天人事物处个位场次段种样"
)

_TITLE_PREFIX_STRIP_RE = re.compile(
    r"^(?:社区补充|同人补录|设定补充|人物档案|个人视角|官方记录|关于)[：:\s]*"
)
_TITLE_VIEW_SPLIT_RE = re.compile(r"(?:眼中的|所知的|记忆里的|关于|记忆中的)")
_TITLE_DELIM_RE = re.compile(r"[·—\-:：、，,（）()《》“”\"与和及之的\s]+")
_TITLE_SUFFIX_STRIP_RE = re.compile(
    r"(?:行动总览|总览|概览|全貌|官方记录|双面真相|背盟真相|临阵脱逃|护送行动|护送战|双子默契|左耳重伤|无名指寒霜断伤|神锋无影受伤|之战|之死|行动|往事|事件|真相|起因|经过|余波|记忆|身份|受伤|背盟|突围|护送|陨落|断伤|秘密|来历|补充|传说|重伤)$"
)
_BODY_ENTITY_CUE_RE = re.compile(
    r"(?:与|和|同|跟|由|向|给|找|叫|名叫|名为|称为|搭档|师兄|好友|教授|校长|司长|船长|队长|带着|护送|救回|追击|怀疑|面对|交给|托付给)([\u4e00-\u9fff]{2,4})"
)
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]{2,4}")
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{2,}")
_SUBJ_OWNER_RE = re.compile(
    r"^(?P<owner>[^眼记视看心对]{1,8}?)(?:眼中的|眼里的|记忆里的|记忆中的|视角下的|视角里的|看来的|心中的|对)(?P<target>.+)$"
)
_SUBJ_TAIL_RE = re.compile(r"(?:真相|看法|记忆|记录|印象|视角|的)+$")


# ---------------------------------------------------------------------------
# Pure-NumPy Linear Algebra, Strict Validation & Text Helpers
# ---------------------------------------------------------------------------


def _sigmoid(x: float) -> float:
    x_c = max(-30.0, min(30.0, float(x)))
    return float(1.0 / (1.0 + math.exp(-x_c)))


def _unit_norm(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < eps:
        return np.zeros_like(v, dtype=np.float32)
    return (v / n).astype(np.float32)


def _unit_norm_rows(mat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[0] == 0:
        return arr.astype(np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norms >= eps, norms, 1.0)
    out = np.where(norms >= eps, arr / safe, 0.0)
    return out.astype(np.float32)


def _as_f32_1d(arr: np.ndarray, expected_d: int, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if out.shape != (expected_d,):
        raise ValueError(f"Tensor '{name}' expected shape ({expected_d},), got {out.shape}.")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"Tensor '{name}' contains non-finite values.")
    return out


def _as_f32_2d(arr: np.ndarray, expected_d: int, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if out.ndim == 1:
        out = out[None, :]
    if out.ndim != 2 or out.shape[1] != expected_d:
        raise ValueError(
            f"Tensor '{name}' expected 2D shape (*, {expected_d}), got {out.shape}."
        )
    if not np.all(np.isfinite(out)):
        raise ValueError(f"Tensor '{name}' contains non-finite values.")
    return out


def fit_woodbury_fisher_direction(
    pos_x: np.ndarray,
    neg_x: np.ndarray,
    *,
    ridge: float = 1.5,
) -> np.ndarray:
    """Fit L2-regularized Fisher LDA direction via Dual-Gram Woodbury identity."""
    p = np.asarray(pos_x, dtype=np.float32)
    n = np.asarray(neg_x, dtype=np.float32)
    if p.ndim == 1:
        p = p[None, :]
    if n.ndim == 1:
        n = n[None, :]
    if p.shape[0] == 0 or n.shape[0] == 0:
        raise ValueError("Woodbury Fisher fit requires non-empty positive and negative matrices.")
    d_model = int(p.shape[1])
    mu_pos = np.mean(p, axis=0, dtype=np.float64)
    mu_neg = np.mean(n, axis=0, dtype=np.float64)
    delta = mu_pos - mu_neg

    pc = p.astype(np.float64) - mu_pos[None, :]
    nc = n.astype(np.float64) - mu_neg[None, :]
    xc = np.concatenate([pc, nc], axis=0)
    n_tot = int(xc.shape[0])
    lam = max(float(ridge), 1e-4)

    if n_tot <= d_model:
        u_t = xc / math.sqrt(float(max(1, n_tot)))
        gram = (u_t @ u_t.T) + lam * np.eye(n_tot, dtype=np.float64)
        rhs = u_t @ delta
        solved = np.linalg.solve(gram, rhs)
        w = (delta - (u_t.T @ solved)) / lam
    else:
        cov = (xc.T @ xc) / float(max(1, n_tot)) + lam * np.eye(d_model, dtype=np.float64)
        w = np.linalg.solve(cov, delta)

    if float(np.dot(w, delta)) < 0.0:
        w = -w
    return _unit_norm(w.astype(np.float32))


def validate_concept_atlas_v2_charter(
    capsules: Sequence[AtomicCapsuleSpec],
    *,
    apply_b_dec_to_input: bool = False,
) -> None:
    """Enforce Zero-Blacklist, Honest-Present, and `apply_b_dec_to_input == False` invariants."""
    if bool(apply_b_dec_to_input):
        raise ValueError(
            "Slot 4 Concepts v2 Charter violation: `apply_b_dec_to_input` MUST be strictly False."
        )
    for cap in capsules:
        if cap.exclude_aliases:
            raise ValueError(
                f"Zero-Blacklist Charter violation on '{cap.capsule_id}': "
                f"`exclude_aliases` must be empty, got {list(cap.exclude_aliases)!r}."
            )
        joined = f"{cap.title} {cap.text}".lower()
        for phrase in FORBIDDEN_FOURTH_WALL_SPOILER_PHRASES:
            if phrase.lower() in joined:
                raise ValueError(
                    f"Honest Present-Only Charter violation on '{cap.capsule_id}': "
                    f"forbidden fourth-wall phrase {phrase!r} detected."
                )


def detect_interrogative_mood(text: str) -> bool:
    """Language-generic detector for interrogative vs declarative mood."""
    s = str(text or "").strip()
    if not s:
        return False
    return bool(_INTERROGATIVE_ZH_RE.search(s) or _INTERROGATIVE_EN_RE.search(s))


def _is_latin_term(term: str) -> bool:
    return bool(term) and all(ord(ch) < 128 for ch in term)


def _is_ascii_word_char(ch: str) -> bool:
    o = ord(ch)
    return (
        (48 <= o <= 57)   # 0-9
        or (65 <= o <= 90)  # A-Z
        or (97 <= o <= 122)  # a-z
        or o == 95          # _
    )


def _match_term_in_text(term: str, text: str) -> bool:
    if not term or not text:
        return False
    if _is_latin_term(term):
        pat = rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])"
        return re.search(pat, text, flags=re.IGNORECASE) is not None
    return term in text


def split_capsule_sentences(text: str) -> List[str]:
    parts = re.split(r"[。！？!?;\n]+", str(text or "").strip())
    return [p.strip() for p in parts if len(p.strip()) >= 4]


def generate_mechanical_title_views(title: str) -> List[str]:
    """Strictly mechanical domain-agnostic title views (zero human FAQs)."""
    core = _TITLE_PREFIX_STRIP_RE.sub("", str(title)).strip() or str(title).strip()
    return [
        f"{core}是怎么回事？",
        f"请讲讲关于{core}的情况。",
        f"{core}到底发生了什么？",
    ]


def _tokenize_content_ngrams(text: str) -> FrozenSet[str]:
    """Extract content CJK bigrams & Latin words for asymmetric coverage & topic overlap."""
    s = str(text or "")
    grams: Set[str] = set()
    for m in _LATIN_WORD_RE.finditer(s.lower()):
        w = m.group(0)
        if len(w) >= 2:
            grams.add(w)
    for run in re.findall(r"[\u4e00-\u9fff]+", s):
        cleaned = "".join(ch for ch in run if ch not in _CJK_FUNC_CHARS)
        if len(cleaned) < 2:
            continue
        for i in range(len(cleaned) - 1):
            bg = cleaned[i : i + 2]
            if bg not in _GENERIC_TERM_STOPWORDS:
                grams.add(bg)
    return frozenset(grams)


def _clean_canonical_title(title: str) -> str:
    cleaned = _TITLE_PREFIX_STRIP_RE.sub("", str(title or "").strip()).strip()
    return cleaned or str(title or "").strip()


def _encode_ids(tokenizer: Any, text: str) -> List[int]:
    if tokenizer is None or not hasattr(tokenizer, "encode"):
        return []
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    if isinstance(ids, dict) and "input_ids" in ids:
        ids = ids["input_ids"]
    return [int(i) for i in ids]


# ---------------------------------------------------------------------------
# High-Scale Pure-Python Aho-Corasick Automaton & `AutoTermIndex`
# ---------------------------------------------------------------------------


class _AhoCorasickMatcher:
    """
    Lightweight pure-Python Aho-Corasick automaton for O(|text| + matches) single-pass
    matching of both CJK substrings and Latin word-boundary terms (scales cleanly to 5,000+
    capsules / 20,000+ terms with sub-millisecond query latency).
    """

    __slots__ = ("_goto", "_fail", "_out", "_num_patterns")

    def __init__(self, terms: Iterable[str]) -> None:
        # Each node: dict[char, next_state]
        goto: List[Dict[str, int]] = [{}]
        # Output list per state: list of (canonical_term, pattern_len, is_latin)
        out: List[List[Tuple[str, int, bool]]] = [[]]

        seen_lower: Set[str] = set()
        num_pat = 0
        for raw in terms:
            canon = str(raw or "").strip()
            if not canon:
                continue
            low = canon.lower()
            if low in seen_lower:
                continue
            seen_lower.add(low)
            is_lat = _is_latin_term(canon)
            state = 0
            for ch in low:
                nxt = goto[state].get(ch)
                if nxt is None:
                    nxt = len(goto)
                    goto[state][ch] = nxt
                    goto.append({})
                    out.append([])
                state = nxt
            out[state].append((canon, len(low), is_lat))
            num_pat += 1

        # Build BFS failure links and propagate dictionary outputs
        fail: List[int] = [0] * len(goto)
        queue: deque[int] = deque()
        for ch, nxt in goto[0].items():
            fail[nxt] = 0
            queue.append(nxt)

        while queue:
            curr = queue.popleft()
            curr_fail = fail[curr]
            for ch, nxt in goto[curr].items():
                queue.append(nxt)
                f = curr_fail
                while f != 0 and ch not in goto[f]:
                    f = fail[f]
                f_next = goto[f].get(ch, 0)
                fail[nxt] = f_next
                if out[f_next]:
                    out[nxt].extend(out[f_next])

        self._goto = goto
        self._fail = fail
        self._out = out
        self._num_patterns = num_pat

    @property
    def num_patterns(self) -> int:
        return self._num_patterns

    def find_matches(self, text: str) -> List[str]:
        """Single-pass O(|text| + matches) scan returning deduplicated canonical matched terms."""
        if not text or self._num_patterns == 0:
            return []
        s_low = text.lower()
        n = len(s_low)
        goto = self._goto
        fail = self._fail
        out = self._out

        state = 0
        matched: List[str] = []
        seen: Set[str] = set()

        for idx, ch in enumerate(s_low):
            while state != 0 and ch not in goto[state]:
                state = fail[state]
            state = goto[state].get(ch, 0)
            hits = out[state]
            if hits:
                for canon, pat_len, is_lat in hits:
                    if canon in seen:
                        continue
                    if is_lat:
                        start = idx - pat_len + 1
                        end = idx + 1
                        if start > 0 and _is_ascii_word_char(s_low[start - 1]):
                            continue
                        if end < n and _is_ascii_word_char(s_low[end]):
                            continue
                    seen.add(canon)
                    matched.append(canon)
        return matched


class AutoTermIndex:
    """
    Zero-alias, zero-blacklist full-text inverted index & `< 0.1ms` 1-hop mention scanner
    powered by `_AhoCorasickMatcher` (O(|text| + matches) single-pass lookup).

    Task #038 enhancements:
      - Automatic 2–3 char CJK subword expansion from unpunctuated 4–6 char compound titles
        (gated by low corpus DF; strictly separated from `exact_title_to_capsules` and
        `capsule_title_terms` so 1-hop scanning & `discover_overview_subsumed_children` remain clean).
      - Corpus DF/IDF statistics (`total_docs`, `df_by_term`, `idf_by_term`, `low_df_terms`)
        with `idf_excess(term)` and greedy non-overlapping character-span specificity bonus.
    """

    def __init__(
        self,
        term_to_capsules: Mapping[str, Sequence[str]],
        exact_title_to_capsules: Mapping[str, Sequence[str]],
        capsule_title_terms: Mapping[str, FrozenSet[str]],
        canonical_title_to_capsules: Optional[Mapping[str, Sequence[str]]] = None,
        *,
        capsule_subword_terms: Optional[Mapping[str, FrozenSet[str]]] = None,
        total_docs: Optional[int] = None,
        df_by_term: Optional[Mapping[str, int]] = None,
    ) -> None:
        self.term_to_capsules: Dict[str, Tuple[str, ...]] = {
            str(k): tuple(sorted(set(str(cid) for cid in v)))
            for k, v in term_to_capsules.items()
            if str(k).strip() and v
        }
        self.exact_title_to_capsules: Dict[str, Tuple[str, ...]] = {
            str(k): tuple(sorted(set(str(cid) for cid in v)))
            for k, v in exact_title_to_capsules.items()
            if str(k).strip() and v
        }
        self.capsule_title_terms: Dict[str, FrozenSet[str]] = {
            str(cid): frozenset(ts) for cid, ts in capsule_title_terms.items()
        }
        self.capsule_subword_terms: Dict[str, FrozenSet[str]] = (
            {str(cid): frozenset(ts) for cid, ts in capsule_subword_terms.items() if ts}
            if capsule_subword_terms is not None
            else {}
        )
        self.canonical_title_to_capsules: Dict[str, Tuple[str, ...]] = (
            {
                str(k): tuple(sorted(set(str(cid) for cid in v)))
                for k, v in canonical_title_to_capsules.items()
                if str(k).strip() and v
            }
            if canonical_title_to_capsules is not None
            else {}
        )

        # Derive corpus DF/IDF metadata (fully backward-compatible when omitted)
        if total_docs is not None:
            self.total_docs: int = max(0, int(total_docs))
        else:
            seen_docs: Set[str] = set(self.capsule_title_terms.keys())
            for cids in self.term_to_capsules.values():
                seen_docs.update(cids)
            self.total_docs = len(seen_docs)

        computed_df: Dict[str, int] = {
            t: len(cids) for t, cids in self.term_to_capsules.items()
        }
        if df_by_term is not None:
            for k, v in df_by_term.items():
                ks = str(k).strip()
                if ks:
                    computed_df[ks] = max(0, int(v))
        self.df_by_term: Dict[str, int] = computed_df

        n_docs = float(max(1, self.total_docs))
        self.idf_by_term: Dict[str, float] = {
            t: math.log((n_docs + 1.0) / (float(df) + 1.0)) + 1.0
            for t, df in self.df_by_term.items()
        }
        if self.total_docs >= 6:
            self.low_df_terms: FrozenSet[str] = frozenset(
                t
                for t, df in self.df_by_term.items()
                if (float(df) / float(self.total_docs)) < 0.30
            )
        else:
            # Small synthetic packs (<6 docs): keep MMR new-term exemption active while
            # `idf_excess()` still strictly returns 0.0.
            self.low_df_terms = frozenset(self.term_to_capsules.keys())

        self._query_ac = _AhoCorasickMatcher(self.term_to_capsules.keys())
        self._hop_ac = _AhoCorasickMatcher(self.exact_title_to_capsules.keys())
        # Filter eligible canonical titles for Fix #2b exact-title priority boost
        boost_titles = [
            t
            for t in self.canonical_title_to_capsules.keys()
            if t not in _GENERIC_TERM_STOPWORDS
            and ((_is_latin_term(t) and len(t) >= 4) or (not _is_latin_term(t) and len(t) >= 3))
        ]
        self._canonical_title_ac = _AhoCorasickMatcher(boost_titles)

    def get_query_title_terms(self, capsule_id: str) -> FrozenSet[str]:
        """Return direct title terms union admitted low-DF compound-title subwords for query matching."""
        cid = str(capsule_id)
        direct = self.capsule_title_terms.get(cid, frozenset())
        subs = self.capsule_subword_terms.get(cid, frozenset())
        if not subs:
            return direct
        if not direct:
            return subs
        return direct | subs

    def idf_excess(self, term: str) -> float:
        """
        Normalized specificity excess in `[0.0, 1.0]` for `term`.
        Returns `0.0` when `total_docs < 6`, `df / total_docs >= 0.30`, or dynamic range `<= 0.15`.
        """
        n = self.total_docs
        if n < 6:
            return 0.0
        df = self.df_by_term.get(term)
        if df is None or df <= 0 or (float(df) / float(n)) >= 0.30:
            return 0.0
        idf_floor = math.log((n + 1.0) / (0.30 * n + 1.0)) + 1.0
        idf_max = math.log((n + 1.0) / 2.0) + 1.0
        denom = idf_max - idf_floor
        if denom <= 0.15:
            return 0.0
        idf_val = self.idf_by_term.get(term, math.log((n + 1.0) / (float(df) + 1.0)) + 1.0)
        return max(0.0, min(1.0, (idf_val - idf_floor) / denom))

    @staticmethod
    def _extract_title_terms(title: str) -> List[str]:
        cleaned = _TITLE_PREFIX_STRIP_RE.sub("", str(title or "").strip()).strip()
        raw_parts: List[str] = []
        if cleaned:
            raw_parts.append(cleaned)
        for view_seg in _TITLE_VIEW_SPLIT_RE.split(cleaned):
            vs = view_seg.strip()
            if vs:
                raw_parts.append(vs)
                stripped = _TITLE_SUFFIX_STRIP_RE.sub("", vs).strip()
                if stripped:
                    raw_parts.append(stripped)
            for seg in _TITLE_DELIM_RE.split(vs):
                sg = seg.strip()
                if sg:
                    raw_parts.append(sg)
                    sg_strip = _TITLE_SUFFIX_STRIP_RE.sub("", sg).strip()
                    if sg_strip:
                        raw_parts.append(sg_strip)
                    for sub_m in re.finditer(
                        r"[\u4e00-\u9fff]{2,6}|[A-Za-z][A-Za-z0-9_]{2,}", sg_strip
                    ):
                        raw_parts.append(sub_m.group(0))

        out: List[str] = []
        seen: Set[str] = set()
        for tok in raw_parts:
            t = tok.strip()
            if len(t) < 2 or t in _GENERIC_TERM_STOPWORDS:
                continue
            low = t.lower()
            if low not in seen:
                seen.add(low)
                out.append(t)
        return out

    @staticmethod
    def _extract_title_subwords(title: str) -> List[str]:
        """
        Extract 2–3 char contiguous CJK subwords from unpunctuated 4–6 char compound segments
        inside stripped capsule titles (e.g. `小羊嘴套` -> `小羊`, `嘴套`; `羊嘴套皮带` -> `皮带`).
        """
        cleaned = _TITLE_PREFIX_STRIP_RE.sub("", str(title or "").strip()).strip()
        if not cleaned:
            return []
        out: List[str] = []
        seen: Set[str] = set()
        for view_seg in _TITLE_VIEW_SPLIT_RE.split(cleaned):
            for seg in _TITLE_DELIM_RE.split(view_seg.strip()):
                sg_strip = _TITLE_SUFFIX_STRIP_RE.sub("", seg.strip()).strip()
                if not sg_strip:
                    continue
                for sub_m in re.finditer(r"[\u4e00-\u9fff]{4,6}", sg_strip):
                    span = sub_m.group(0)
                    span_len = len(span)
                    for k in (2, 3):
                        for i in range(span_len - k + 1):
                            sub = span[i : i + k]
                            if (
                                sub not in seen
                                and sub not in _GENERIC_TERM_STOPWORDS
                                and not any(ch in _CJK_FUNC_CHARS for ch in sub)
                            ):
                                seen.add(sub)
                                out.append(sub)
        return out

    @classmethod
    def build_from_capsules(cls, capsules: Sequence[AtomicCapsuleSpec]) -> "AutoTermIndex":
        title_terms_by_cap: Dict[str, Set[str]] = {}
        cand_subwords_by_cap: Dict[str, List[str]] = {}
        subword_title_owners: Dict[str, Set[str]] = {}
        exact_title_map: Dict[str, Set[str]] = {}
        canonical_title_to_caps: Dict[str, Set[str]] = {}
        all_terms: Set[str] = set()

        # Pass 1: Extract title terms, compound-title subword candidates & crisp canonical 1-hop targets
        split_exact_map: Dict[str, Set[str]] = {}
        canonical_titles: Dict[str, str] = {}
        for cap in capsules:
            t_terms = cls._extract_title_terms(cap.title)
            title_terms_by_cap[cap.capsule_id] = set(t_terms)
            all_terms.update(t_terms)

            sub_cands = cls._extract_title_subwords(cap.title)
            if sub_cands:
                cand_subwords_by_cap[cap.capsule_id] = sub_cands
                for sw in sub_cands:
                    subword_title_owners.setdefault(sw, set()).add(cap.capsule_id)

            cleaned_title = _clean_canonical_title(cap.title)
            if len(cleaned_title) >= 2:
                canonical_title_to_caps.setdefault(cleaned_title, set()).add(cap.capsule_id)
                all_terms.add(cleaned_title)

            # Core exact title terms for 1-hop following (exclude community duplicates from 1-hop map)
            if cap.source_pack != "community_addon":
                canonical_titles[cap.capsule_id] = cleaned_title
                if len(cleaned_title) >= 2 and cleaned_title not in _GENERIC_TERM_STOPWORDS:
                    exact_title_map.setdefault(cleaned_title, set()).add(cap.capsule_id)
                for seg in _TITLE_VIEW_SPLIT_RE.split(cleaned_title):
                    seg_clean = _TITLE_SUFFIX_STRIP_RE.sub("", seg.strip()).strip()
                    for part in _TITLE_DELIM_RE.split(seg_clean):
                        p = _TITLE_SUFFIX_STRIP_RE.sub("", part.strip()).strip()
                        if len(p) >= 3 and p not in _GENERIC_TERM_STOPWORDS:
                            if len(p) <= 8 or _is_latin_term(p):
                                split_exact_map.setdefault(p, set()).add(cap.capsule_id)

        # Strip shared short-name fragments in O(N * L_title) via Aho-Corasick instead of O(N^2)
        unique_split_candidates = {
            p: next(iter(cids)) for p, cids in split_exact_map.items() if len(cids) == 1
        }
        if unique_split_candidates:
            split_ac = _AhoCorasickMatcher(unique_split_candidates.keys())
            collided: Set[str] = set()
            for other_cid, other_title in canonical_titles.items():
                for hit_term in split_ac.find_matches(other_title):
                    if unique_split_candidates.get(hit_term) != other_cid:
                        collided.add(hit_term)
            for p, only_cid in unique_split_candidates.items():
                if p in collided:
                    continue
                existing = exact_title_map.get(p)
                if existing is None or existing == {only_cid}:
                    exact_title_map.setdefault(p, set()).add(only_cid)

        # Pass 2: Mine repeated or cue-bound body proper nouns across capsules (e.g. "卢平")
        body_span_caps: Dict[str, Set[str]] = {}
        cued_body_terms: Set[str] = set()
        for cap in capsules:
            for m in _BODY_ENTITY_CUE_RE.finditer(cap.text):
                cand = m.group(1)
                if (
                    len(cand) >= 2
                    and cand not in _GENERIC_TERM_STOPWORDS
                    and not any(ch in _CJK_FUNC_CHARS for ch in cand)
                ):
                    cued_body_terms.add(cand)
                    body_span_caps.setdefault(cand, set()).add(cap.capsule_id)
            for m in _CJK_SPAN_RE.finditer(cap.text):
                span = m.group(0)
                if (
                    2 <= len(span) <= 3
                    and span not in _GENERIC_TERM_STOPWORDS
                    and not any(ch in _CJK_FUNC_CHARS for ch in span)
                ):
                    body_span_caps.setdefault(span, set()).add(cap.capsule_id)
            for m in _LATIN_WORD_RE.finditer(cap.text):
                w = m.group(0)
                if w[0].isupper() and len(w) >= 3:
                    body_span_caps.setdefault(w, set()).add(cap.capsule_id)

        for term, cids in body_span_caps.items():
            if len(cids) >= 2 or (term in cued_body_terms and len(term) <= 3):
                all_terms.add(term)

        # Gate ONLY auto-expanded subword-only terms by title-DF (direct title/body terms are never dropped)
        n_caps = len(capsules)
        subword_df_cap = max(4, min(64, int(0.18 * n_caps)))
        subword_only_terms: Set[str] = {
            sw
            for sw, owners in subword_title_owners.items()
            if sw not in all_terms and len(owners) <= subword_df_cap
        }

        # Pass 3: Equal-footed full-text pooling across BOTH title AND body via Aho-Corasick O(N*L)
        term_to_caps: Dict[str, Set[str]] = {}
        pooled_vocab = all_terms | subword_only_terms
        if pooled_vocab:
            build_ac = _AhoCorasickMatcher(sorted(pooled_vocab))
            for cap in capsules:
                full_txt = f"{cap.title}\n{cap.text}"
                for hit in build_ac.find_matches(full_txt):
                    term_to_caps.setdefault(hit, set()).add(cap.capsule_id)

        # Drop high-corpus-DF subword-only expansions (e.g. "独一无", "沙漠" >= 30%) so generic
        # fragments never clutter term_to_capsules; direct title/body terms remain untouched.
        if n_caps >= 6 and subword_only_terms:
            for sw in subword_only_terms:
                cids = term_to_caps.get(sw)
                if cids is not None and (float(len(cids)) / float(n_caps)) >= 0.30:
                    del term_to_caps[sw]

        # Build capsule_subword_terms strictly from admitted low-DF subwords (separate from
        # `capsule_title_terms` and `exact_title_to_capsules`).
        admitted_subwords_by_cap: Dict[str, FrozenSet[str]] = {}
        for cid, sw_list in cand_subwords_by_cap.items():
            kept_sw = frozenset(
                sw
                for sw in sw_list
                if sw in term_to_caps
                and (
                    n_caps < 6
                    or (float(len(term_to_caps[sw])) / float(n_caps)) < 0.30
                )
            )
            if kept_sw:
                admitted_subwords_by_cap[cid] = kept_sw

        final_term_map = {k: sorted(v) for k, v in term_to_caps.items()}
        final_df_map = {k: len(v) for k, v in final_term_map.items()}
        return cls(
            term_to_capsules=final_term_map,
            exact_title_to_capsules={k: sorted(v) for k, v in exact_title_map.items()},
            capsule_title_terms={k: frozenset(v) for k, v in title_terms_by_cap.items()},
            canonical_title_to_capsules={
                k: sorted(v) for k, v in canonical_title_to_caps.items()
            },
            capsule_subword_terms=admitted_subwords_by_cap,
            total_docs=n_caps,
            df_by_term=final_df_map,
        )

    def lookup_query_candidates(self, query_text: str) -> Tuple[List[str], List[str]]:
        """Single-pass O(|query| + matches) lookup returning `(matched_terms, candidate_capsule_ids)`."""
        q = str(query_text or "")
        if not q or self._query_ac.num_patterns == 0:
            return [], []
        matched_terms = self._query_ac.find_matches(q)
        if not matched_terms:
            return [], []
        cand_ids: Set[str] = set()
        for term in matched_terms:
            cand_ids.update(self.term_to_capsules.get(term, ()))
        return matched_terms, sorted(cand_ids)

    def compute_idf_specificity_bonus(
        self,
        query_text: str,
        matched_terms: Sequence[str],
        candidate_ids: Optional[Sequence[str]] = None,
    ) -> Dict[str, float]:
        """
        Compute bounded per-capsule IDF specificity bonus in `(0.0, 0.15]` using greedy
        non-overlapping character-span cover over `query_text` sorted by `(-idf, -len)` so
        overlapping matches (e.g. `羊嘴套皮带`, `嘴套`, `皮带`) never double-count.
        Weights:
          - Title / admitted compound-title subword hit: `0.08 * idf_excess`
          - Body-only hit: `0.05 * idf_excess`
          - Total bonus per capsule capped at `0.15`.
        """
        q = str(query_text or "")
        if not q or not matched_terms or self.total_docs < 6:
            return {}
        q_low = q.lower()
        q_len = len(q_low)

        cand_filter: Optional[Set[str]] = set(candidate_ids) if candidate_ids is not None else None
        # Collect active low-DF terms with their character-span bitmasks
        term_entries: List[Tuple[float, int, str, float, List[int]]] = []
        seen_terms: Set[str] = set()
        for raw_t in matched_terms:
            term = str(raw_t or "")
            if not term or term in seen_terms:
                continue
            seen_terms.add(term)
            exc = self.idf_excess(term)
            if exc <= 0.0:
                continue
            t_low = term.lower()
            t_len = len(t_low)
            is_lat = _is_latin_term(term)
            span_masks: List[int] = []
            start = 0
            while start <= q_len - t_len:
                pos = q_low.find(t_low, start)
                if pos < 0:
                    break
                end = pos + t_len
                if is_lat:
                    left_ok = pos == 0 or not _is_ascii_word_char(q_low[pos - 1])
                    right_ok = end == q_len or not _is_ascii_word_char(q_low[end])
                    if not (left_ok and right_ok):
                        start = pos + 1
                        continue
                # Bitmask covering character range [pos, end)
                span_masks.append(((1 << t_len) - 1) << pos)
                start = pos + t_len
            if span_masks:
                idf_val = float(self.idf_by_term.get(term, 0.0))
                term_entries.append((idf_val, t_len, term, exc, span_masks))

        if not term_entries:
            return {}

        # Sort by (-idf, -len) so the most specific, longest term claims overlapping spans first
        term_entries.sort(key=lambda row: (-row[0], -row[1], row[2]))

        used_masks: Dict[str, int] = {}
        bonuses: Dict[str, float] = {}
        cap_title_map = self.capsule_title_terms
        cap_sub_map = self.capsule_subword_terms

        for _idf_val, _t_len, term, exc, span_masks in term_entries:
            owners = self.term_to_capsules.get(term, ())
            if not owners:
                continue
            for cid in owners:
                if cand_filter is not None and cid not in cand_filter:
                    continue
                cur_bonus = bonuses.get(cid, 0.0)
                if cur_bonus >= 0.15:
                    continue
                u_mask = used_masks.get(cid, 0)
                picked_mask = 0
                for s_mask in span_masks:
                    if (u_mask & s_mask) == 0:
                        picked_mask = s_mask
                        break
                if picked_mask == 0:
                    continue
                used_masks[cid] = u_mask | picked_mask
                is_title_hit = (term in cap_title_map.get(cid, ())) or (
                    term in cap_sub_map.get(cid, ())
                )
                w = 0.08 if is_title_hit else 0.05
                new_bonus = min(0.15, cur_bonus + w * exc)
                if new_bonus > 0.0:
                    bonuses[cid] = new_bonus

        return bonuses

    def match_exact_canonical_titles(self, query_text: str) -> Dict[str, str]:
        """Return `{capsule_id: matched_canonical_title}` for Fix #2b exact canonical title boosts."""
        q = str(query_text or "")
        if not q or self._canonical_title_ac.num_patterns == 0:
            return {}
        matched_titles = self._canonical_title_ac.find_matches(q)
        if not matched_titles:
            return {}
        hits: Dict[str, str] = {}
        for title in matched_titles:
            for cid in self.canonical_title_to_capsules.get(title, ()):
                prev = hits.get(cid)
                if prev is None or len(title) > len(prev):
                    hits[cid] = title
        return hits

    def scan_1hop_mentions(
        self,
        source_text: str,
        *,
        exclude_capsule_ids: Optional[Set[str]] = None,
        exclude_terms: Optional[Set[str]] = None,
    ) -> List[Tuple[str, Tuple[str, ...]]]:
        """`< 0.1ms` single-pass Aho-Corasick scan for 1-hop entity/artifact mentions."""
        if not source_text or self._hop_ac.num_patterns == 0:
            return []
        excl_cids = exclude_capsule_ids or set()
        excl_terms = {t.lower() for t in (exclude_terms or set())}
        results: List[Tuple[str, Tuple[str, ...]]] = []
        for canon in self._hop_ac.find_matches(source_text):
            if canon.lower() in excl_terms:
                continue
            targets = tuple(
                cid for cid in self.exact_title_to_capsules.get(canon, ()) if cid not in excl_cids
            )
            if targets:
                results.append((canon, targets))
        return results


# ---------------------------------------------------------------------------
# Pillar 1: `MoodCalibrationBank`
# ---------------------------------------------------------------------------


@dataclass
class MoodCalibrationBank:
    """Universal domain-agnostic declarative/interrogative mood-shift alignment bank."""

    layers: Tuple[int, ...]
    mu_decl: Dict[int, np.ndarray]
    mu_interrog: Dict[int, np.ndarray]
    mu_all: Dict[int, np.ndarray]
    mood_basis: Dict[int, np.ndarray]  # layer -> [r, D] orthonormal rows

    @classmethod
    def fit_from_hidden_pairs(
        cls,
        decl_vecs_by_layer: Mapping[int, np.ndarray],
        interrog_vecs_by_layer: Mapping[int, np.ndarray],
        *,
        rank: int = 3,
    ) -> "MoodCalibrationBank":
        layers = tuple(sorted(int(l) for l in decl_vecs_by_layer.keys()))
        mu_decl: Dict[int, np.ndarray] = {}
        mu_interrog: Dict[int, np.ndarray] = {}
        mu_all: Dict[int, np.ndarray] = {}
        mood_basis: Dict[int, np.ndarray] = {}

        for lyr in layers:
            hd = np.asarray(decl_vecs_by_layer[lyr], dtype=np.float32)
            hq = np.asarray(interrog_vecs_by_layer[lyr], dtype=np.float32)
            if hd.ndim != 2 or hq.ndim != 2 or hd.shape != hq.shape or hd.shape[0] < 2:
                raise ValueError(
                    f"MoodCalibrationBank layer {lyr} expects matched 2D [N>=2, D], "
                    f"got decl={hd.shape}, interrog={hq.shape}."
                )
            md = np.mean(hd, axis=0, dtype=np.float32)
            mq = np.mean(hq, axis=0, dtype=np.float32)
            ma = (0.5 * (md + mq)).astype(np.float32)
            diffs = (hq - hd).astype(np.float64)
            _, _, vh = np.linalg.svd(diffs, full_matrices=False)
            eff_r = min(max(1, int(rank)), int(vh.shape[0]))
            basis = np.ascontiguousarray(vh[:eff_r], dtype=np.float32)
            mu_decl[lyr] = md
            mu_interrog[lyr] = mq
            mu_all[lyr] = ma
            mood_basis[lyr] = basis

        return cls(
            layers=layers,
            mu_decl=mu_decl,
            mu_interrog=mu_interrog,
            mu_all=mu_all,
            mood_basis=mood_basis,
        )

    def transform_window(
        self,
        h_raw: np.ndarray,
        layer: int,
        *,
        is_interrogative: bool,
        mode: str = "dual_mood_centered",
    ) -> np.ndarray:
        """Transform raw hidden window `[T, D]` (or `[D]`) under the specified alignment mode."""
        arr = np.asarray(h_raw, dtype=np.float32)
        was_1d = arr.ndim == 1
        if was_1d:
            arr = arr[None, :]
        lyr = int(layer)
        if mode == "raw_decl" or lyr not in self.mu_decl:
            out = arr
        elif mode == "mood_projected_uncond":
            basis = self.mood_basis[lyr]
            out = arr - (arr @ basis.T) @ basis
        elif mode == "dual_mood_centered":
            mu = self.mu_interrog[lyr] if is_interrogative else self.mu_decl[lyr]
            centered = arr - mu[None, :]
            basis = self.mood_basis[lyr]
            out = centered - (centered @ basis.T) @ basis
        else:
            raise ValueError(f"Unsupported MoodCalibrationBank transform mode: {mode!r}")
        return out[0] if was_1d else out


# ---------------------------------------------------------------------------
# Pillar 2: Dynamic Multi-Capsule Absorption (Perspective, Granularity, MMR)
# ---------------------------------------------------------------------------


@dataclass
class DynamicAbsorptionPolicy:
    """Policy governing multi-capsule deduplication, granularity selection, and perspective override."""

    mode: str = "hybrid_mmr_granularity_perspective"
    max_active_capsules: int = 3
    max_total_capsule_tokens: int = 240
    mmr_lambda: float = 0.65
    redundancy_cosine_weight: float = 0.55
    duplicate_absorb_threshold: float = 0.50
    granularity_detail_margin: float = 0.045
    perspective_override_sim_threshold: float = 0.80
    min_relative_score_ratio: float = 0.62

    def __post_init__(self) -> None:
        self.mode = str(self.mode or "").strip()
        if self.mode not in LEGAL_CONCEPT_V2_ABSORPTION_MODES:
            raise ValueError(
                f"Illegal absorption mode {self.mode!r}; expected one of {LEGAL_CONCEPT_V2_ABSORPTION_MODES}."
            )
        self.max_active_capsules = max(1, int(self.max_active_capsules))
        self.max_total_capsule_tokens = max(24, int(self.max_total_capsule_tokens))
        self.mmr_lambda = float(max(0.0, min(1.0, self.mmr_lambda)))
        self.redundancy_cosine_weight = float(max(0.0, min(1.0, self.redundancy_cosine_weight)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "max_active_capsules": int(self.max_active_capsules),
            "max_total_capsule_tokens": int(self.max_total_capsule_tokens),
            "mmr_lambda": float(self.mmr_lambda),
            "redundancy_cosine_weight": float(self.redundancy_cosine_weight),
            "duplicate_absorb_threshold": float(self.duplicate_absorb_threshold),
            "granularity_detail_margin": float(self.granularity_detail_margin),
            "perspective_override_sim_threshold": float(self.perspective_override_sim_threshold),
            "min_relative_score_ratio": float(self.min_relative_score_ratio),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DynamicAbsorptionPolicy":
        raw_mode = str(payload.get("mode", "hybrid_mmr_granularity_perspective")).strip()
        norm_mode = _ABSORPTION_MODE_UPSTREAM_ALIASES.get(raw_mode, raw_mode)
        return cls(
            mode=norm_mode,
            max_active_capsules=int(payload.get("max_active_capsules", 3)),
            max_total_capsule_tokens=int(payload.get("max_total_capsule_tokens", 240)),
            mmr_lambda=float(payload.get("mmr_lambda", 0.65)),
            redundancy_cosine_weight=float(payload.get("redundancy_cosine_weight", 0.55)),
            duplicate_absorb_threshold=float(payload.get("duplicate_absorb_threshold", 0.50)),
            granularity_detail_margin=float(payload.get("granularity_detail_margin", 0.045)),
            perspective_override_sim_threshold=float(
                payload.get("perspective_override_sim_threshold", 0.80)
            ),
            min_relative_score_ratio=float(payload.get("min_relative_score_ratio", 0.62)),
        )


@dataclass
class ScoredCapsuleCandidate:
    """Runtime candidate entry supplied to `DynamicCapsuleAbsorber`."""

    capsule: AtomicCapsuleSpec
    score: float
    proto_vec: np.ndarray
    token_count: int
    resolved_granularity: str
    subsumed_child_ids: Tuple[str, ...]
    content_ngrams: FrozenSet[str]
    title_terms: FrozenSet[str]
    extra_query_terms: FrozenSet[str] = field(default_factory=frozenset)


class DynamicCapsuleAbsorber:
    """Three-stage dynamic multi-capsule selector (Perspective -> Granularity -> Composite MMR)."""

    def __init__(self, policy: Optional[DynamicAbsorptionPolicy] = None) -> None:
        self.policy: DynamicAbsorptionPolicy = policy or DynamicAbsorptionPolicy()

    @staticmethod
    def _cosine_sim(v1: np.ndarray, v2: np.ndarray) -> float:
        a = _unit_norm(v1)
        b = _unit_norm(v2)
        if a.shape != b.shape or a.size == 0:
            return 0.0
        return float(max(0.0, float(np.dot(a, b))))

    @classmethod
    def _asymmetric_redundancy(
        cls,
        cand: ScoredCapsuleCandidate,
        other: ScoredCapsuleCandidate,
        *,
        beta: float,
    ) -> float:
        cos = cls._cosine_sim(cand.proto_vec, other.proto_vec)
        if beta >= 0.9999:
            return cos
        w_cand = cand.content_ngrams
        w_other = other.content_ngrams
        cov = (
            float(len(w_cand & w_other)) / float(max(1, len(w_cand)))
            if w_cand and w_other
            else 0.0
        )
        return float(beta * cos + (1.0 - beta) * cov)

    @staticmethod
    def _precedence_key(c: ScoredCapsuleCandidate) -> Tuple[int, float, str]:
        return (
            int(SOURCE_PACK_PRECEDENCE.get(c.capsule.source_pack, 0)),
            float(c.score),
            c.capsule.capsule_id,
        )

    def select(
        self,
        candidates: Sequence[ScoredCapsuleCandidate],
        *,
        active_persona: Optional[str] = None,
        mode_override: Optional[str] = None,
        max_active_override: Optional[int] = None,
        max_tokens_override: Optional[int] = None,
        user_text: str = "",
        low_df_terms: Optional[FrozenSet[str]] = None,
    ) -> Dict[str, Any]:
        raw_mode = str(mode_override or self.policy.mode).strip()
        mode = _ABSORPTION_MODE_UPSTREAM_ALIASES.get(raw_mode, raw_mode)
        if mode not in LEGAL_CONCEPT_V2_ABSORPTION_MODES:
            raise ValueError(
                f"Illegal absorption mode {mode!r}; expected one of {LEGAL_CONCEPT_V2_ABSORPTION_MODES}."
            )
        max_k = max(1, int(max_active_override or self.policy.max_active_capsules))
        max_tok = max(24, int(max_tokens_override or self.policy.max_total_capsule_tokens))

        visible = [c for c in candidates if c.capsule.is_visible_for_persona(active_persona)]
        if not visible:
            return {
                "mode": mode,
                "selected_ids": [],
                "overridden_objective_ids": [],
                "absorbed_duplicate_ids": [],
                "absorbed_child_ids": [],
                "suppressed_overview_ids": [],
                "mmr_coverage_exempt_ids": [],
                "total_tokens": 0,
            }

        # Arm A: No absorption (pure score-ranked top-K under budget)
        if mode == "none":
            ranked = sorted(
                visible,
                key=lambda c: (
                    -float(c.score),
                    -int(SOURCE_PACK_PRECEDENCE.get(c.capsule.source_pack, 0)),
                    c.capsule.capsule_id,
                ),
            )
            chosen: List[ScoredCapsuleCandidate] = []
            used_tok = 0
            for c in ranked:
                if len(chosen) >= max_k:
                    break
                if chosen and used_tok + c.token_count > max_tok:
                    continue
                chosen.append(c)
                used_tok += c.token_count
            return {
                "mode": mode,
                "selected_ids": [c.capsule.capsule_id for c in chosen],
                "overridden_objective_ids": [],
                "absorbed_duplicate_ids": [],
                "absorbed_child_ids": [],
                "suppressed_overview_ids": [],
                "mmr_coverage_exempt_ids": [],
                "total_tokens": int(used_tok),
            }

        # Arm B: Pure cosine MMR only (no perspective override, no granularity, beta=1.0)
        if mode == "mmr_only":
            return self._greedy_mmr_select(
                visible,
                max_k=max_k,
                max_tok=max_tok,
                beta=1.0,
                dup_threshold=0.92,
                mode=mode,
            )

        # Arm C: Full hybrid 3-stage absorption (Perspective Override -> Granularity -> Composite MMR)
        working: Dict[str, ScoredCapsuleCandidate] = {
            c.capsule.capsule_id: ScoredCapsuleCandidate(
                capsule=c.capsule,
                score=float(c.score),
                proto_vec=c.proto_vec,
                token_count=int(c.token_count),
                resolved_granularity=c.resolved_granularity,
                subsumed_child_ids=c.subsumed_child_ids,
                content_ngrams=c.content_ngrams,
                title_terms=c.title_terms,
                extra_query_terms=c.extra_query_terms,
            )
            for c in visible
        }

        # Stage 1: Subjective Perspective Override (prevent God's-eye leak)
        overridden_obj: List[str] = []
        subj_cands = [
            c for c in working.values() if c.capsule.is_subjective_for(active_persona)
        ]
        if subj_cands:
            persona_tokens = {
                tok for tok in re.split(r"[_\-\s]+", str(active_persona or "").lower()) if tok
            }
            for s_cand in subj_cands:
                s_key = s_cand.capsule.perspective_topic_key
                owner_name = ""
                m_own = _SUBJ_OWNER_RE.match(s_cand.capsule.title.strip())
                if m_own is not None:
                    owner_name = m_own.group("owner").strip()
                    raw_target = _SUBJ_TAIL_RE.sub("", m_own.group("target").strip())
                    target_terms: Set[str] = set()
                    for seg in _TITLE_DELIM_RE.split(raw_target):
                        seg_c = _SUBJ_TAIL_RE.sub("", seg.strip())
                        if len(seg_c) >= 2 and seg_c != owner_name:
                            target_terms.add(seg_c)
                            if len(seg_c) >= 4:
                                target_terms.add(seg_c[-2:])
                                target_terms.add(seg_c[:2])
                else:
                    target_terms = {
                        t
                        for t in s_cand.title_terms
                        if len(t) >= 2 and t.lower() not in persona_tokens
                    }
                target_terms = {
                    t
                    for t in target_terms
                    if len(t) >= 2 and t != owner_name and t.lower() not in persona_tokens
                }

                for cid in list(working.keys()):
                    o_cand = working.get(cid)
                    if o_cand is None or o_cand.capsule.perspective != "objective":
                        continue
                    o_key = o_cand.capsule.perspective_topic_key
                    sim = self._cosine_sim(s_cand.proto_vec, o_cand.proto_vec)
                    if s_key and o_key:
                        should_override = s_key == o_key
                    elif s_key and not o_key:
                        cov = (
                            float(len(s_cand.content_ngrams & o_cand.content_ngrams))
                            / float(max(1, len(s_cand.content_ngrams)))
                            if s_cand.content_ngrams and o_cand.content_ngrams
                            else 0.0
                        )
                        should_override = (sim >= 0.88) and (cov >= 0.55)
                    else:
                        # [BUG FIX - Prevent cross-topic Stage 1 override when perspective_topic_key is absent]
                        # 1. Problem fixed: When both subjective and objective capsules omit `perspective_topic_key`,
                        #    using raw `sim >= 0.80` alone allowed unrelated `character_private` cards sharing the
                        #    same book's residual world subspace to hijack unrelated `world_base` cards.
                        # 2. Method used: Require either target title overlap (`sim >= 0.42`) OR high cosine
                        #    (`>= perspective_override_sim_threshold`) paired with content n-gram coverage (`>= 0.35`).
                        # 3. Caveat: Always prefer explicit `perspective_topic_key` pairing (which overrides 100%).
                        target_title_hit = any(t in o_cand.capsule.title for t in target_terms)
                        cov = (
                            float(len(s_cand.content_ngrams & o_cand.content_ngrams))
                            / float(max(1, len(s_cand.content_ngrams)))
                            if s_cand.content_ngrams and o_cand.content_ngrams
                            else 0.0
                        )
                        should_override = (
                            (target_title_hit and sim >= 0.42)
                            or (
                                sim >= self.policy.perspective_override_sim_threshold
                                and cov >= 0.35
                            )
                        )
                    if should_override:
                        s_cand.score = max(float(s_cand.score), float(o_cand.score))
                        # Propagate overridden objective card's query-term coverage onto subjective twin
                        # so Stage 3b still grants low-DF coverage exemption when titles differ.
                        s_cand.extra_query_terms = (
                            s_cand.extra_query_terms
                            | o_cand.title_terms
                            | o_cand.extra_query_terms
                        )
                        overridden_obj.append(cid)
                        del working[cid]

        # Stage 2: Overview vs Focused Detail Granularity Adaptation
        absorbed_children: List[str] = []
        suppressed_overviews: List[str] = []
        query_str = str(user_text or "").strip()
        for ov_id in list(working.keys()):
            ov = working.get(ov_id)
            if ov is None or ov.resolved_granularity != "overview" or not ov.subsumed_child_ids:
                continue
            present_children = [working[ch] for ch in ov.subsumed_child_ids if ch in working]
            if not present_children:
                continue
            present_children.sort(key=lambda c: -float(c.score))
            best_child = present_children[0]
            preserve_detail_ids: Set[str] = set()
            if query_str:
                # Require detail granularity so sibling overviews never mutually mute each other.
                distinctly_mentioned = [
                    ch
                    for ch in present_children
                    if ch.resolved_granularity == "detail"
                    and any(
                        _match_term_in_text(t, query_str)
                        for t in ch.title_terms
                        if len(t) >= 2
                        and t not in ov.title_terms
                        and t not in ov.capsule.title
                        and t not in _GENERIC_TERM_STOPWORDS
                    )
                ]
                best_dm_score = (
                    max(float(ch.score) for ch in distinctly_mentioned)
                    if distinctly_mentioned
                    else -1e9
                )
                child_title_union: Set[str] = set()
                for ch in present_children:
                    child_title_union.update(ch.title_terms)
                ov_own_terms = {
                    t
                    for t in (set(ov.title_terms) | {ov.capsule.title.strip()})
                    if len(t) >= 2
                    and t not in _GENERIC_TERM_STOPWORDS
                    and t not in child_title_union
                }
                ov_mentioned = any(_match_term_in_text(t, query_str) for t in ov_own_terms)
                suppress_ov = (
                    best_child.score >= ov.score + self.policy.granularity_detail_margin
                    or len(distinctly_mentioned) >= 2
                    or (best_child in distinctly_mentioned and best_child.score >= ov.score)
                    or (
                        len(distinctly_mentioned) >= 1
                        and not ov_mentioned
                        and best_dm_score >= float(ov.score) - 0.015
                    )
                )
                if not suppress_ov:
                    # Keep distinctly-mentioned detail children introducing a low-DF query term
                    # not covered by ov.title_terms so Stage 3b can pair them with the overview.
                    preserve_detail_ids = {
                        ch.capsule.capsule_id
                        for ch in distinctly_mentioned
                        if any(
                            _match_term_in_text(t, query_str)
                            for t in ch.title_terms
                            if len(t) >= 2
                            and t not in ov.title_terms
                            and t not in ov.capsule.title
                            and t not in _GENERIC_TERM_STOPWORDS
                            and (low_df_terms is None or t in low_df_terms)
                        )
                    }
            else:
                strong_children = [
                    ch for ch in present_children if float(ch.score) >= float(ov.score) - 0.025
                ]
                suppress_ov = (
                    best_child.score >= ov.score + self.policy.granularity_detail_margin
                    or len(strong_children) >= 2
                )
            if suppress_ov:
                suppressed_overviews.append(ov_id)
                del working[ov_id]
            else:
                for ch in present_children:
                    cid_ch = ch.capsule.capsule_id
                    if cid_ch in working and cid_ch not in preserve_detail_ids:
                        absorbed_children.append(cid_ch)
                        del working[cid_ch]

        # Stage 3a: Pre-MMR Near-Duplicate Absorption respecting SOURCE_PACK_PRECEDENCE
        # `duplicate_absorb_threshold` (0.50) applies strictly to `community_addon`;
        # `world_base` / `character_private` require `>= 0.78`.
        # Precompute [M, M] cosine matrix in one BLAS GEMM (cuts 48-cand Stage 3a from ~9ms to ~0.1ms).
        absorbed_dups: List[str] = []
        beta = float(self.policy.redundancy_cosine_weight)
        one_minus_beta = 1.0 - beta
        dup_thr = float(self.policy.duplicate_absorb_threshold)
        same_tier_dup_thr = max(dup_thr + 0.26, 0.78)
        ordered_all = sorted(
            working.values(),
            key=lambda c: (
                -self._precedence_key(c)[0],
                -self._precedence_key(c)[1],
                c.capsule.capsule_id,
            ),
        )
        m_ord = len(ordered_all)
        if m_ord > 1:
            proto_mat = _unit_norm_rows(
                np.stack([c.proto_vec for c in ordered_all], axis=0)
            )
            cos_mat = np.maximum(0.0, proto_mat @ proto_mat.T)
        else:
            cos_mat = np.zeros((m_ord, m_ord), dtype=np.float32)

        dedup_survivors: List[ScoredCapsuleCandidate] = []
        kept_indices: List[int] = []
        stage3a_match_cache: Dict[str, bool] = {}

        def _stage3a_elig_terms(c: ScoredCapsuleCandidate) -> Set[str]:
            if not query_str:
                return set()
            out_t: Set[str] = set()
            for t in c.title_terms | c.extra_query_terms:
                if (
                    len(t) >= 2
                    and t not in _GENERIC_TERM_STOPWORDS
                    and (low_df_terms is None or t in low_df_terms)
                ):
                    hit = stage3a_match_cache.get(t)
                    if hit is None:
                        hit = _match_term_in_text(t, query_str)
                        stage3a_match_cache[t] = hit
                    if hit:
                        out_t.add(t)
            return out_t

        for i_cand, cand in enumerate(ordered_all):
            dup_found = False
            cand_prec = int(SOURCE_PACK_PRECEDENCE.get(cand.capsule.source_pack, 0))
            w_cand = cand.content_ngrams
            len_cand = max(1, len(w_cand))
            cand_elig_terms = _stage3a_elig_terms(cand) if query_str else set()
            for k_pos, kept in enumerate(dedup_survivors):
                kept_prec = int(SOURCE_PACK_PRECEDENCE.get(kept.capsule.source_pack, 0))
                is_comm_lower = (
                    cand.capsule.source_pack == "community_addon" and cand_prec < kept_prec
                )
                eff_thr = dup_thr if is_comm_lower else same_tier_dup_thr
                cos = float(cos_mat[i_cand, kept_indices[k_pos]])
                # Upper-bound short-circuit: even with 100% n-gram coverage, max redundancy is beta*cos + (1-beta)
                if beta * cos + one_minus_beta < eff_thr:
                    continue
                if beta >= 0.9999:
                    max_r = cos
                else:
                    w_kept = kept.content_ngrams
                    if w_cand and w_kept:
                        inter = len(w_cand & w_kept)
                        cov_ck = float(inter) / float(len_cand)
                        cov_kc = float(inter) / float(max(1, len(w_kept)))
                        max_r = beta * cos + one_minus_beta * max(cov_ck, cov_kc)
                    else:
                        max_r = beta * cos
                if max_r >= eff_thr:
                    # Preserve non-community candidates introducing a new low-DF query term so
                    # Stage 3b can evaluate them under its coverage exemption.
                    if (not is_comm_lower) and cand_elig_terms:
                        kept_elig = _stage3a_elig_terms(kept)
                        if any(
                            not any(t == kt or t in kt for kt in kept_elig)
                            for t in cand_elig_terms
                        ):
                            continue
                    kept.score = max(float(kept.score), float(cand.score))
                    absorbed_dups.append(cand.capsule.capsule_id)
                    dup_found = True
                    break
            if not dup_found:
                dedup_survivors.append(cand)
                kept_indices.append(i_cand)

        # Stage 3b: Composite Cosine + Asymmetric Coverage Greedy MMR
        res = self._greedy_mmr_select(
            dedup_survivors,
            max_k=max_k,
            max_tok=max_tok,
            beta=beta,
            dup_threshold=dup_thr,
            mode=mode,
            user_text=query_str,
            low_df_terms=low_df_terms,
        )
        res["overridden_objective_ids"] = sorted(set(overridden_obj))
        res["absorbed_duplicate_ids"] = sorted(set(absorbed_dups + res["absorbed_duplicate_ids"]))
        res["absorbed_child_ids"] = sorted(set(absorbed_children))
        res["suppressed_overview_ids"] = sorted(set(suppressed_overviews))
        return res

    def _greedy_mmr_select(
        self,
        pool: Sequence[ScoredCapsuleCandidate],
        *,
        max_k: int,
        max_tok: int,
        beta: float,
        dup_threshold: float,
        mode: str,
        user_text: str = "",
        low_df_terms: Optional[FrozenSet[str]] = None,
    ) -> Dict[str, Any]:
        if not pool:
            return {
                "mode": mode,
                "selected_ids": [],
                "overridden_objective_ids": [],
                "absorbed_duplicate_ids": [],
                "absorbed_child_ids": [],
                "suppressed_overview_ids": [],
                "mmr_coverage_exempt_ids": [],
                "total_tokens": 0,
            }
        # Fix #2a: Score is strictly primary; SOURCE_PACK_PRECEDENCE breaks exact ties ONLY.
        remaining = sorted(
            pool,
            key=lambda c: (
                -float(c.score),
                -int(SOURCE_PACK_PRECEDENCE.get(c.capsule.source_pack, 0)),
                c.capsule.capsule_id,
            ),
        )
        top_score = max(float(remaining[0].score), 1e-6)
        selected: List[ScoredCapsuleCandidate] = [remaining.pop(0)]
        used_tok = int(selected[0].token_count)
        absorbed_dups: List[str] = []
        mmr_coverage_exempt_ids: List[str] = []
        lam = float(self.policy.mmr_lambda)
        min_rel = float(self.policy.min_relative_score_ratio)
        query_str = str(user_text or "").strip()
        use_anti_padding = (mode == "hybrid_mmr_granularity_perspective") and bool(query_str)
        match_cache: Dict[str, bool] = {}

        def _is_elig_query_term(t: str) -> bool:
            if (
                len(t) < 2
                or t in _GENERIC_TERM_STOPWORDS
                or (low_df_terms is not None and t not in low_df_terms)
            ):
                return False
            hit = match_cache.get(t)
            if hit is None:
                hit = _match_term_in_text(t, query_str)
                match_cache[t] = hit
            return hit

        while remaining and len(selected) < max_k:
            best_idx: Optional[int] = None
            best_mmr = -1e9
            best_was_exempt = False
            to_drop: List[int] = []
            covered_user_terms: Set[str] = set()
            if use_anti_padding:
                for sel in selected:
                    for t in sel.title_terms | sel.extra_query_terms:
                        if _is_elig_query_term(t):
                            covered_user_terms.add(t)
            for idx, cand in enumerate(remaining):
                introduces_new_user_term = False
                if use_anti_padding:
                    cand_terms = cand.title_terms | cand.extra_query_terms
                    introduces_new_user_term = any(
                        _is_elig_query_term(t)
                        and not any(t == c or t in c for c in covered_user_terms)
                        for t in cand_terms
                    )
                    if introduces_new_user_term:
                        if float(cand.score) < top_score * min_rel:
                            continue
                    else:
                        shares_rare_term_with_selected = (
                            cand.capsule.source_pack != "community_addon"
                            and any(
                                _is_elig_query_term(t) and t in covered_user_terms
                                for t in cand_terms
                            )
                        )
                        if shares_rare_term_with_selected:
                            if (
                                float(cand.score) < top_score * min_rel
                                or float(cand.score) < top_score * 0.82
                            ):
                                continue
                        else:
                            # Single-topic anti-noise-padding
                            if (
                                float(cand.score) < top_score * 0.90
                                or float(cand.score) < top_score - 0.05
                            ):
                                continue
                elif float(cand.score) < top_score * min_rel:
                    continue
                if used_tok + int(cand.token_count) > max_tok:
                    continue
                max_red = max(
                    self._asymmetric_redundancy(cand, sel, beta=beta) for sel in selected
                )
                cand_prec = int(SOURCE_PACK_PRECEDENCE.get(cand.capsule.source_pack, 0))
                max_sel_prec = max(
                    int(SOURCE_PACK_PRECEDENCE.get(sel.capsule.source_pack, 0))
                    for sel in selected
                )
                is_comm_lower_dup = (
                    cand.capsule.source_pack == "community_addon" and cand_prec < max_sel_prec
                )
                eff_drop_thr = dup_threshold if is_comm_lower_dup else max(dup_threshold + 0.26, 0.78)
                coverage_exempt = use_anti_padding and introduces_new_user_term and (not is_comm_lower_dup)
                if max_red >= eff_drop_thr and not coverage_exempt:
                    to_drop.append(idx)
                    absorbed_dups.append(cand.capsule.capsule_id)
                    continue
                eff_red = 0.0 if coverage_exempt else max_red
                norm_rel = float(cand.score) / top_score
                mmr_val = lam * norm_rel - (1.0 - lam) * eff_red
                if mmr_val > best_mmr:
                    best_mmr = mmr_val
                    best_idx = idx
                    best_was_exempt = coverage_exempt
            if best_idx is None:
                for d_i in reversed(to_drop):
                    remaining.pop(d_i)
                break
            chosen = remaining[best_idx]
            if best_was_exempt:
                mmr_coverage_exempt_ids.append(chosen.capsule.capsule_id)
            drop_set = set(to_drop) | {best_idx}
            remaining = [c for i, c in enumerate(remaining) if i not in drop_set]
            selected.append(chosen)
            used_tok += int(chosen.token_count)

        return {
            "mode": mode,
            "selected_ids": [c.capsule.capsule_id for c in selected],
            "overridden_objective_ids": [],
            "absorbed_duplicate_ids": sorted(set(absorbed_dups)),
            "absorbed_child_ids": [],
            "suppressed_overview_ids": [],
            "mmr_coverage_exempt_ids": sorted(set(mmr_coverage_exempt_ids)),
            "total_tokens": int(used_tok),
        }


# ---------------------------------------------------------------------------
# Pillar 3: Bounded 1-Hop Entity Following (`max_depth == 1`, zero NLL veto)
# ---------------------------------------------------------------------------


@dataclass
class OneHopFollowPolicy:
    """Strictly bounded 1-hop mention follower policy (zero conditional-NLL hard veto)."""

    mode: str = "semantic_gated_1hop"
    max_depth: int = 1
    max_1hop_capsules: int = 2
    max_1hop_tokens: int = 180
    semantic_gate_threshold: float = 0.24

    def __post_init__(self) -> None:
        self.mode = str(self.mode or "").strip()
        if self.mode not in LEGAL_CONCEPT_V2_ONE_HOP_MODES:
            raise ValueError(
                f"Illegal 1-hop mode {self.mode!r}; expected one of {LEGAL_CONCEPT_V2_ONE_HOP_MODES} "
                "(conditional-NLL prior_novelty hard veto is strictly forbidden)."
            )
        if int(self.max_depth) != 1:
            raise ValueError(
                f"OneHopFollowPolicy strictly requires max_depth == 1 to prevent avalanche overflow, "
                f"got {self.max_depth!r}."
            )
        self.max_depth = 1
        self.max_1hop_capsules = max(1, int(self.max_1hop_capsules))
        self.max_1hop_tokens = max(16, int(self.max_1hop_tokens))
        self.semantic_gate_threshold = float(self.semantic_gate_threshold)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "max_depth": 1,
            "max_1hop_capsules": int(self.max_1hop_capsules),
            "max_1hop_tokens": int(self.max_1hop_tokens),
            "semantic_gate_threshold": float(self.semantic_gate_threshold),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "OneHopFollowPolicy":
        return cls(
            mode=str(payload.get("mode", "semantic_gated_1hop")),
            max_depth=int(payload.get("max_depth", 1)),
            max_1hop_capsules=int(payload.get("max_1hop_capsules", 2)),
            max_1hop_tokens=int(payload.get("max_1hop_tokens", 180)),
            semantic_gate_threshold=float(payload.get("semantic_gate_threshold", 0.24)),
        )


class OneHopEntityFollower:
    """Bounded `< 0.1ms` 1-hop mention follower with strict joint budget compliance."""

    def __init__(self, policy: Optional[OneHopFollowPolicy] = None) -> None:
        self.policy: OneHopFollowPolicy = policy or OneHopFollowPolicy()

    def follow(
        self,
        primary_capsules: Sequence[AtomicCapsuleSpec],
        auto_index: AutoTermIndex,
        *,
        capsule_lookup: Mapping[str, AtomicCapsuleSpec],
        semantic_scores: Mapping[str, float],
        token_counts: Mapping[str, int],
        current_stage: Optional[int] = None,
        active_persona: Optional[str] = None,
        mode_override: Optional[str] = None,
        remaining_slots: Optional[int] = None,
        remaining_token_budget: Optional[int] = None,
        exclude_terms: Optional[Sequence[str]] = None,
        exclude_capsule_ids: Optional[Sequence[str]] = None,
        user_text: str = "",
    ) -> Dict[str, Any]:
        mode = str(mode_override or self.policy.mode).strip()
        if mode not in LEGAL_CONCEPT_V2_ONE_HOP_MODES:
            raise ValueError(
                f"Illegal 1-hop mode {mode!r}; expected one of {LEGAL_CONCEPT_V2_ONE_HOP_MODES}."
            )

        primary_ids = {c.capsule_id for c in primary_capsules}
        source_text = "\n".join(c.text for c in primary_capsules)
        t0 = time.perf_counter()
        raw_mentions = auto_index.scan_1hop_mentions(
            source_text,
            exclude_capsule_ids=primary_ids,
        )
        scan_latency_ms = float((time.perf_counter() - t0) * 1000.0)

        excluded_lower = {
            str(t).strip().lower() for t in (exclude_terms or ()) if str(t).strip()
        }
        query_str = str(user_text or "").strip()
        filtered_mentions: List[Tuple[str, Tuple[str, ...]]] = []
        for term, targets in raw_mentions:
            t_low = term.strip().lower()
            if t_low in excluded_lower:
                continue
            if query_str and _match_term_in_text(term, query_str):
                continue
            filtered_mentions.append((term, targets))

        if mode == "no_hop" or not filtered_mentions:
            return {
                "mode": mode,
                "followed_ids": [],
                "candidate_mentions": [m[0] for m in filtered_mentions],
                "scan_latency_ms": scan_latency_ms,
                "added_tokens": 0,
                "depth_reached": 0,
                "avalanche_overflow": False,
                "budget_clipped": False,
            }

        # Deduplicate 1-hop targets and enforce stage/visibility/perspective override
        excluded_cids = {str(c) for c in (exclude_capsule_ids or ())}
        cand_ids: List[str] = []
        seen_cids: Set[str] = set()
        for _term, targets in filtered_mentions:
            for cid in targets:
                if cid in seen_cids or cid in primary_ids or cid in excluded_cids:
                    continue
                cap = capsule_lookup.get(cid)
                if cap is None or cap.source_pack == "community_addon":
                    continue
                if not cap.matches_stage(current_stage) or not cap.is_visible_for_persona(
                    active_persona
                ):
                    continue
                seen_cids.add(cid)
                cand_ids.append(cid)

        # If a subjective twin exists in `primary_capsules` OR the 1-hop candidate pool,
        # drop its objective counterpart so 1-hop never leaks a Stage-1-overridden secret!
        subj_topics = {
            cap.perspective_topic_key
            for cap in primary_capsules
            if cap.is_subjective_for(active_persona) and cap.perspective_topic_key
        }
        subj_topics.update(
            capsule_lookup[cid].perspective_topic_key
            for cid in cand_ids
            if capsule_lookup[cid].is_subjective_for(active_persona)
            and capsule_lookup[cid].perspective_topic_key
        )
        cand_ids = [
            cid
            for cid in cand_ids
            if not (
                capsule_lookup[cid].perspective == "objective"
                and capsule_lookup[cid].perspective_topic_key in subj_topics
            )
        ]

        # Fix #1: Strict joint slot and token budget enforcement
        max_caps = int(self.policy.max_1hop_capsules)
        if remaining_slots is not None:
            max_caps = min(max_caps, max(0, int(remaining_slots)))
        tok_budget = int(self.policy.max_1hop_tokens)
        if remaining_token_budget is not None:
            tok_budget = min(tok_budget, max(0, int(remaining_token_budget)))

        scored_hops: List[Tuple[float, str, int]] = []
        for cid in cand_ids:
            sem = float(max(0.0, semantic_scores.get(cid, 0.0)))
            tok = int(token_counts.get(cid, 32))
            if mode == "blind_all_hop":
                scored_hops.append((1.0 + sem, cid, tok))
            elif mode == "semantic_gated_1hop":
                if sem >= self.policy.semantic_gate_threshold:
                    scored_hops.append((sem, cid, tok))

        scored_hops.sort(key=lambda row: (-row[0], row[1]))

        followed: List[str] = []
        added_tok = 0
        budget_clipped = False
        for _score, cid, tok in scored_hops:
            if len(followed) >= max_caps:
                budget_clipped = True
                break
            if added_tok + tok > tok_budget:
                budget_clipped = True
                continue
            followed.append(cid)
            added_tok += tok

        return {
            "mode": mode,
            "followed_ids": followed,
            "candidate_mentions": [m[0] for m in filtered_mentions],
            "scan_latency_ms": scan_latency_ms,
            "added_tokens": int(added_tok),
            "depth_reached": 1 if followed else 0,
            "avalanche_overflow": False,
            "budget_clipped": bool(budget_clipped),
        }


# ---------------------------------------------------------------------------
# Pillar 4: Multi-Slot Concurrent Focus State Machine
# ---------------------------------------------------------------------------


@dataclass
class MultiSlotFocusPolicy:
    """Multi-entity concurrent focus slot carryover & 1-turn flush policy."""

    max_focus_slots: int = 3
    salience_decay: float = 0.72
    carryover_threshold: float = 0.35
    tech_veto_flush: bool = True
    topic_switch_flush: bool = True
    gray_zone_isolation_mode: str = "strict_no_write"
    anaphora_cues: Tuple[str, ...] = (
        "他", "她", "他们", "她们", "他们俩", "两人", "俩人", "那件事", "那场",
        "那个", "它", "后来", "之后", "当时", "为什么", "怎么", "结果", "然后",
        "那位", "这位", "这两人", "那两个", "they", "them", "both", "he", "she", "it",
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_focus_slots": int(self.max_focus_slots),
            "salience_decay": float(self.salience_decay),
            "carryover_threshold": float(self.carryover_threshold),
            "tech_veto_flush": bool(self.tech_veto_flush),
            "topic_switch_flush": bool(self.topic_switch_flush),
            "gray_zone_isolation_mode": str(self.gray_zone_isolation_mode or "strict_no_write"),
            "anaphora_cues": list(self.anaphora_cues),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MultiSlotFocusPolicy":
        return cls(
            max_focus_slots=int(payload.get("max_focus_slots", 3)),
            salience_decay=float(payload.get("salience_decay", 0.72)),
            carryover_threshold=float(payload.get("carryover_threshold", 0.35)),
            tech_veto_flush=bool(payload.get("tech_veto_flush", True)),
            topic_switch_flush=bool(payload.get("topic_switch_flush", True)),
            gray_zone_isolation_mode=str(
                payload.get("gray_zone_isolation_mode", "strict_no_write") or "strict_no_write"
            ),
            anaphora_cues=tuple(payload.get("anaphora_cues") or cls().anaphora_cues),
        )


@dataclass
class FocusSlotV2:
    """Single concurrent slot inside `MultiSlotFocusStateMachine`."""

    capsule_id: str
    title: str
    salience: float
    last_active_turn: int
    hit_count: int = 1


class MultiSlotFocusStateMachine:
    """Tracks up to `max_focus_slots` active capsules with LRU eviction and 1-turn flush."""

    def __init__(self, policy: Optional[MultiSlotFocusPolicy] = None) -> None:
        self.policy: MultiSlotFocusPolicy = policy or MultiSlotFocusPolicy()
        self.slots: Dict[str, FocusSlotV2] = {}
        self.turn_idx: int = 0
        self._anaphora_ac = _AhoCorasickMatcher(self.policy.anaphora_cues)

    def reset(self) -> None:
        self.slots.clear()
        self.turn_idx = 0

    def flush_all(self) -> None:
        self.slots.clear()

    def has_anaphora(self, text: str) -> bool:
        s = str(text or "").strip()
        if not s:
            return False
        return bool(self._anaphora_ac.find_matches(s))

    def active_slot_ids(self) -> List[str]:
        ordered = sorted(
            self.slots.values(),
            key=lambda sl: (-float(sl.salience), -int(sl.last_active_turn), sl.capsule_id),
        )
        return [
            sl.capsule_id
            for sl in ordered
            if sl.salience >= self.policy.carryover_threshold
        ]

    def step(
        self,
        user_text: str,
        direct_capsule_ids: Sequence[str],
        *,
        titles_by_id: Mapping[str, str],
        is_tech_or_secular_veto: bool = False,
    ) -> Dict[str, Any]:
        self.turn_idx += 1
        anaph = self.has_anaphora(user_text)

        if is_tech_or_secular_veto and self.policy.tech_veto_flush:
            flushed = sorted(self.slots.keys())
            self.flush_all()
            return {
                "turn_idx": self.turn_idx,
                "action": "flushed_veto",
                "active_capsule_ids": [],
                "flushed_ids": flushed,
                "slot_salience": {},
            }

        if direct_capsule_ids:
            for cid in list(self.slots.keys()):
                self.slots[cid].salience *= float(self.policy.salience_decay)
                if self.slots[cid].salience < self.policy.carryover_threshold:
                    del self.slots[cid]

            for cid in direct_capsule_ids:
                if cid in self.slots:
                    self.slots[cid].salience = 1.0
                    self.slots[cid].last_active_turn = self.turn_idx
                    self.slots[cid].hit_count += 1
                else:
                    self.slots[cid] = FocusSlotV2(
                        capsule_id=str(cid),
                        title=str(titles_by_id.get(cid, cid)),
                        salience=1.0,
                        last_active_turn=self.turn_idx,
                        hit_count=1,
                    )

            max_s = max(1, int(self.policy.max_focus_slots))
            if len(self.slots) > max_s:
                ranked = sorted(
                    self.slots.values(),
                    key=lambda sl: (-float(sl.salience), -int(sl.last_active_turn), sl.capsule_id),
                )
                keep_ids = {sl.capsule_id for sl in ranked[:max_s]}
                self.slots = {k: v for k, v in self.slots.items() if k in keep_ids}

            return {
                "turn_idx": self.turn_idx,
                "action": "direct_hit",
                "active_capsule_ids": list(direct_capsule_ids),
                "flushed_ids": [],
                "slot_salience": {k: round(v.salience, 4) for k, v in self.slots.items()},
            }

        if anaph and self.slots:
            for cid in list(self.slots.keys()):
                self.slots[cid].salience *= float(self.policy.salience_decay)
                if self.slots[cid].salience < self.policy.carryover_threshold:
                    del self.slots[cid]
            carried = self.active_slot_ids()[: max(1, int(self.policy.max_focus_slots))]
            if carried:
                return {
                    "turn_idx": self.turn_idx,
                    "action": "anaphora_carryover",
                    "active_capsule_ids": carried,
                    "flushed_ids": [],
                    "slot_salience": {k: round(v.salience, 4) for k, v in self.slots.items()},
                }

        flushed = sorted(self.slots.keys())
        if self.policy.topic_switch_flush:
            self.flush_all()
        return {
            "turn_idx": self.turn_idx,
            "action": "flushed_topic_switch" if flushed else "idle",
            "active_capsule_ids": [],
            "flushed_ids": flushed,
            "slot_salience": {},
        }


# ---------------------------------------------------------------------------
# Vectorized `ConceptAtlasV2Config` & Packed-CSR Serialization
# ---------------------------------------------------------------------------


@dataclass
class CompiledCapsuleMeta:
    """Lightweight per-capsule metadata paired with CSR rows in `ConceptAtlasV2Config`."""

    capsule: AtomicCapsuleSpec
    token_count: int
    resolved_granularity: str = "detail"
    subsumed_child_ids: Tuple[str, ...] = ()
    content_ngrams: FrozenSet[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        self.token_count = max(1, int(self.token_count))
        self.resolved_granularity = str(self.resolved_granularity or self.capsule.granularity).strip()
        if self.resolved_granularity not in LEGAL_GRANULARITIES:
            raise ValueError(
                f"Illegal resolved_granularity {self.resolved_granularity!r} on '{self.capsule.capsule_id}'."
            )
        self.subsumed_child_ids = tuple(str(c) for c in (self.subsumed_child_ids or ()))
        if not self.content_ngrams:
            self.content_ngrams = _tokenize_content_ngrams(
                f"{self.capsule.title} {self.capsule.text}"
            )


def _validate_csr_offsets(offsets: np.ndarray, n_entries: int, n_rows: int, label: str) -> np.ndarray:
    arr = np.ascontiguousarray(offsets, dtype=np.int32).reshape(-1)
    if arr.shape != (n_entries + 1,):
        raise ValueError(f"{label} expected shape ({n_entries + 1},), got {arr.shape}.")
    if n_entries > 0:
        if int(arr[0]) != 0 or int(arr[-1]) != n_rows:
            raise ValueError(
                f"{label} endpoints mismatch: start={int(arr[0])} (expected 0), "
                f"end={int(arr[-1])} (expected {n_rows})."
            )
        if np.any(arr[1:] <= arr[:-1]):
            raise ValueError(f"{label} must be strictly increasing (each capsule requires >= 1 chunk).")
    return arr


@dataclass
class ConceptAtlasV2Config:
    """
    Framework-agnostic vectorized `concept_atlas_v2_4` artifact supporting 1k–5k+ capsules
    with packed CSR chunk matrices, O(layers) safetensors keys, and `< 2ms` BLAS GEMM scoring.
    """

    world_id: str
    model_repo: str
    d_model: int
    probe_layers: Tuple[int, ...]
    default_fusion_layers: Tuple[int, ...]
    mood_bank: MoodCalibrationBank
    world_dir_raw: Dict[int, np.ndarray]
    world_bias_raw: Dict[int, float]
    world_scale_raw: Dict[int, float]
    sim_deadzone_raw: Dict[int, float]
    world_dir_dual: Dict[int, np.ndarray]
    world_bias_dual: Dict[int, float]
    world_scale_dual: Dict[int, float]
    sim_deadzone_dual: Dict[int, float]
    entries: List[CompiledCapsuleMeta]
    proto_vecs: np.ndarray  # [N, D] float32 unit-norm
    raw_chunks_by_layer: Dict[int, np.ndarray]  # layer -> [M_raw, D] float32
    raw_offsets: np.ndarray  # [N + 1] int32
    dual_chunks_by_layer: Dict[int, np.ndarray]  # layer -> [M_dual, D] float32
    dual_offsets: np.ndarray  # [N + 1] int32
    view_chunks_by_layer: Dict[int, np.ndarray]  # layer -> [M_view, D] float32
    view_offsets: np.ndarray  # [N + 1] int32
    default_router_mode: str = "dual_mood_centered"
    slot_format: str = "structured_slot_lines"
    apply_b_dec_to_input: bool = False
    latest_turn_window_tokens: int = 96
    skip_prefix_positions: int = 2
    require_chat_turn: bool = True
    auto_index: Optional[AutoTermIndex] = None
    absorption_policy: DynamicAbsorptionPolicy = field(default_factory=DynamicAbsorptionPolicy)
    one_hop_policy: OneHopFollowPolicy = field(default_factory=OneHopFollowPolicy)
    focus_policy: MultiSlotFocusPolicy = field(default_factory=MultiSlotFocusPolicy)
    gray_zone_policy: Dict[str, Any] = field(
        default_factory=lambda: {"curve_mode": "hard_gate", "length_norm_eta": 0.0}
    )
    fade_schedule: GearboxFadeSchedule = field(
        default_factory=lambda: GearboxFadeSchedule(fade_start_step=None)
    )
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.world_id = str(self.world_id or "").strip()
        if not self.world_id:
            raise ValueError("ConceptAtlasV2Config.world_id must be non-empty.")
        self.model_repo = str(self.model_repo or "").strip() or "Qwen/Qwen3-8B"
        self.d_model = int(self.d_model)
        if self.d_model <= 0:
            raise ValueError(f"ConceptAtlasV2Config.d_model must be > 0, got {self.d_model}.")

        self.probe_layers = tuple(sorted({int(l) for l in self.probe_layers}))
        if not self.probe_layers:
            raise ValueError("ConceptAtlasV2Config.probe_layers must be non-empty.")
        self.default_fusion_layers = tuple(
            int(l) for l in self.default_fusion_layers if int(l) in self.probe_layers
        )
        if not self.default_fusion_layers:
            self.default_fusion_layers = self.probe_layers[-min(2, len(self.probe_layers)) :]

        if self.default_router_mode not in LEGAL_CONCEPT_V2_ROUTER_MODES:
            raise ValueError(
                f"Illegal default_router_mode {self.default_router_mode!r}; "
                f"expected one of {LEGAL_CONCEPT_V2_ROUTER_MODES}."
            )
        if self.slot_format not in LEGAL_CONCEPT_V2_SLOT_FORMATS:
            raise ValueError(
                f"Illegal slot_format {self.slot_format!r}; "
                f"expected one of {LEGAL_CONCEPT_V2_SLOT_FORMATS}."
            )

        self.apply_b_dec_to_input = bool(self.apply_b_dec_to_input)
        capsules = [e.capsule for e in self.entries]
        validate_concept_atlas_v2_charter(
            capsules, apply_b_dec_to_input=self.apply_b_dec_to_input
        )

        n = len(self.entries)
        self.proto_vecs = _unit_norm_rows(
            _as_f32_2d(
                self.proto_vecs if n > 0 else np.zeros((0, self.d_model), dtype=np.float32),
                self.d_model,
                "proto_vecs",
            )
        )
        if self.proto_vecs.shape[0] != n:
            raise ValueError(
                f"proto_vecs row count {self.proto_vecs.shape[0]} != num entries {n}."
            )

        # Normalize & validate CSR chunk matrices across all probe layers
        for lyr in self.probe_layers:
            self.world_dir_raw[lyr] = _unit_norm(
                _as_f32_1d(self.world_dir_raw[lyr], self.d_model, f"world_dir_raw_L{lyr}")
            )
            self.world_dir_dual[lyr] = _unit_norm(
                _as_f32_1d(self.world_dir_dual[lyr], self.d_model, f"world_dir_dual_L{lyr}")
            )
            self.raw_chunks_by_layer[lyr] = _as_f32_2d(
                self.raw_chunks_by_layer[lyr], self.d_model, f"raw_chunks_L{lyr}"
            )
            self.dual_chunks_by_layer[lyr] = _as_f32_2d(
                self.dual_chunks_by_layer[lyr], self.d_model, f"dual_chunks_L{lyr}"
            )
            self.view_chunks_by_layer[lyr] = _as_f32_2d(
                self.view_chunks_by_layer[lyr], self.d_model, f"view_chunks_L{lyr}"
            )

        first_l = self.probe_layers[0]
        self.raw_offsets = _validate_csr_offsets(
            self.raw_offsets, n, int(self.raw_chunks_by_layer[first_l].shape[0]), "raw_offsets"
        )
        self.dual_offsets = _validate_csr_offsets(
            self.dual_offsets, n, int(self.dual_chunks_by_layer[first_l].shape[0]), "dual_offsets"
        )
        self.view_offsets = _validate_csr_offsets(
            self.view_offsets, n, int(self.view_chunks_by_layer[first_l].shape[0]), "view_offsets"
        )
        for lyr in self.probe_layers[1:]:
            if self.raw_chunks_by_layer[lyr].shape[0] != int(self.raw_offsets[-1]):
                raise ValueError(f"raw_chunks_L{lyr} row count mismatches raw_offsets.")
            if self.dual_chunks_by_layer[lyr].shape[0] != int(self.dual_offsets[-1]):
                raise ValueError(f"dual_chunks_L{lyr} row count mismatches dual_offsets.")
            if self.view_chunks_by_layer[lyr].shape[0] != int(self.view_offsets[-1]):
                raise ValueError(f"view_chunks_L{lyr} row count mismatches view_offsets.")

        if self.auto_index is None:
            self.auto_index = AutoTermIndex.build_from_capsules(capsules)

        self.latest_turn_window_tokens = max(8, int(self.latest_turn_window_tokens))
        self.skip_prefix_positions = max(0, int(self.skip_prefix_positions))
        self.require_chat_turn = bool(self.require_chat_turn)

        # Fast lookup tables for O(1) runtime access & Fix #3 Co-Pull (zero per-turn O(N) rebuilds)
        self._id_to_idx: Dict[str, int] = {}
        self._capsule_by_id: Dict[str, AtomicCapsuleSpec] = {}
        self._titles_by_id: Dict[str, str] = {}
        self._token_counts_by_id: Dict[str, int] = {}
        self._ptk_to_subj_indices: Dict[Tuple[str, str], List[int]] = {}
        for idx, entry in enumerate(self.entries):
            cid = entry.capsule.capsule_id
            if cid in self._id_to_idx:
                raise ValueError(f"Duplicate capsule_id '{cid}' in ConceptAtlasV2Config.")
            self._id_to_idx[cid] = idx
            self._capsule_by_id[cid] = entry.capsule
            self._titles_by_id[cid] = entry.capsule.title
            self._token_counts_by_id[cid] = int(entry.token_count)
            if (
                entry.capsule.perspective.startswith("subjective:")
                and entry.capsule.perspective_topic_key
            ):
                persona_owner = entry.capsule.perspective.split(":", 1)[1].strip()
                key = (persona_owner, entry.capsule.perspective_topic_key)
                self._ptk_to_subj_indices.setdefault(key, []).append(idx)

    @property
    def num_capsules(self) -> int:
        return len(self.entries)

    def get_index(self, capsule_id: str) -> Optional[int]:
        return self._id_to_idx.get(str(capsule_id))

    def get_entry(self, capsule_id: str) -> Optional[CompiledCapsuleMeta]:
        idx = self._id_to_idx.get(str(capsule_id))
        return self.entries[idx] if idx is not None else None

    def get_proto_vec(self, capsule_id: str) -> Optional[np.ndarray]:
        idx = self._id_to_idx.get(str(capsule_id))
        return self.proto_vecs[idx] if idx is not None else None

    def source_pack_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {k: 0 for k in LEGAL_SOURCE_PACKS}
        for e in self.entries:
            counts[e.capsule.source_pack] = counts.get(e.capsule.source_pack, 0) + 1
        return counts

    def to_config_dict(self) -> Dict[str, Any]:
        assert self.auto_index is not None
        return {
            "format": CONCEPT_ATLAS_V2_FORMAT_ID,
            "tensor_layout": CONCEPT_ATLAS_V2_PACKED_LAYOUT,
            "world_id": self.world_id,
            "model_repo": self.model_repo,
            "d_model": int(self.d_model),
            "probe_layers": [int(l) for l in self.probe_layers],
            "default_fusion_layers": [int(l) for l in self.default_fusion_layers],
            "default_router_mode": self.default_router_mode,
            "slot_format": self.slot_format,
            "zero_blacklist_enforced": True,
            "zero_faq_compiled": True,
            "apply_b_dec_to_input": False,
            "latest_turn_window_tokens": int(self.latest_turn_window_tokens),
            "skip_prefix_positions": int(self.skip_prefix_positions),
            "require_chat_turn": bool(self.require_chat_turn),
            "world_bias_raw": {str(k): float(v) for k, v in self.world_bias_raw.items()},
            "world_scale_raw": {str(k): float(v) for k, v in self.world_scale_raw.items()},
            "sim_deadzone_raw": {str(k): float(v) for k, v in self.sim_deadzone_raw.items()},
            "world_bias_dual": {str(k): float(v) for k, v in self.world_bias_dual.items()},
            "world_scale_dual": {str(k): float(v) for k, v in self.world_scale_dual.items()},
            "sim_deadzone_dual": {str(k): float(v) for k, v in self.sim_deadzone_dual.items()},
            "absorption_policy": self.absorption_policy.to_dict(),
            "one_hop_policy": self.one_hop_policy.to_dict(),
            "focus_policy": self.focus_policy.to_dict(),
            "gray_zone_policy": dict(
                self.gray_zone_policy or {"curve_mode": "hard_gate", "length_norm_eta": 0.0}
            ),
            "fade_schedule": {
                "fade_start_step": self.fade_schedule.fade_start_step,
                "fade_biases": [float(b) for b in self.fade_schedule.fade_biases],
            },
            "auto_index_stats": {
                "num_indexed_terms": len(self.auto_index.term_to_capsules),
                "num_exact_1hop_titles": len(self.auto_index.exact_title_to_capsules),
            },
            "metadata": dict(self.metadata),
            "entries": [
                {
                    "idx": idx,
                    "capsule": e.capsule.to_dict(),
                    "token_count": int(e.token_count),
                    "resolved_granularity": e.resolved_granularity,
                    "subsumed_child_ids": list(e.subsumed_child_ids),
                }
                for idx, e in enumerate(self.entries)
            ],
        }


def _config_path_for(safetensors_path: Union[str, Path]) -> Path:
    p = Path(safetensors_path)
    return p.with_name(f"{p.stem}_config.json")


def save_concept_atlas_v2_safetensors(
    path: Union[str, Path],
    cfg: ConceptAtlasV2Config,
) -> Tuple[Path, Path]:
    """Save `ConceptAtlasV2Config` in packed CSR layout (`<stem>.safetensors` + `<stem>_config.json`)."""
    from safetensors.numpy import save_file  # noqa: PLC0415

    validate_concept_atlas_v2_charter(
        [e.capsule for e in cfg.entries],
        apply_b_dec_to_input=cfg.apply_b_dec_to_input,
    )

    st_path = Path(path)
    if st_path.is_dir() or not st_path.name.lower().endswith(".safetensors"):
        st_path = st_path / "concept_atlas_v2.safetensors"
    st_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path = _config_path_for(st_path)

    tensors: Dict[str, np.ndarray] = {
        "proto_vecs": np.ascontiguousarray(cfg.proto_vecs, dtype=np.float32),
        "raw_offsets": np.ascontiguousarray(cfg.raw_offsets, dtype=np.int32),
        "dual_offsets": np.ascontiguousarray(cfg.dual_offsets, dtype=np.int32),
        "view_offsets": np.ascontiguousarray(cfg.view_offsets, dtype=np.int32),
    }
    for lyr in cfg.probe_layers:
        tensors[f"mood_mu_decl_L{lyr}"] = _as_f32_1d(
            cfg.mood_bank.mu_decl[lyr], cfg.d_model, f"mood_mu_decl_L{lyr}"
        )
        tensors[f"mood_mu_interrog_L{lyr}"] = _as_f32_1d(
            cfg.mood_bank.mu_interrog[lyr], cfg.d_model, f"mood_mu_interrog_L{lyr}"
        )
        tensors[f"mood_mu_all_L{lyr}"] = _as_f32_1d(
            cfg.mood_bank.mu_all[lyr], cfg.d_model, f"mood_mu_all_L{lyr}"
        )
        tensors[f"mood_basis_L{lyr}"] = _as_f32_2d(
            cfg.mood_bank.mood_basis[lyr], cfg.d_model, f"mood_basis_L{lyr}"
        )
        tensors[f"world_dir_raw_L{lyr}"] = _as_f32_1d(
            cfg.world_dir_raw[lyr], cfg.d_model, f"world_dir_raw_L{lyr}"
        )
        tensors[f"world_dir_dual_L{lyr}"] = _as_f32_1d(
            cfg.world_dir_dual[lyr], cfg.d_model, f"world_dir_dual_L{lyr}"
        )
        tensors[f"raw_chunks_L{lyr}"] = np.ascontiguousarray(
            cfg.raw_chunks_by_layer[lyr], dtype=np.float32
        )
        tensors[f"dual_chunks_L{lyr}"] = np.ascontiguousarray(
            cfg.dual_chunks_by_layer[lyr], dtype=np.float32
        )
        tensors[f"view_chunks_L{lyr}"] = np.ascontiguousarray(
            cfg.view_chunks_by_layer[lyr], dtype=np.float32
        )

    save_file(tensors, str(st_path))
    cfg_path.write_text(
        json.dumps(cfg.to_config_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return st_path, cfg_path


def _resolve_atlas_paths(path: Union[str, Path]) -> Tuple[Path, Path]:
    p = Path(path)
    if p.is_dir():
        default_st = p / "concept_atlas_v2.safetensors"
        if default_st.is_file():
            st_path = default_st
        else:
            st_cands = sorted(p.glob("*.safetensors"))
            if not st_cands:
                raise FileNotFoundError(f"No .safetensors atlas found in directory: {p}")
            st_path = st_cands[0]
        return st_path, _config_path_for(st_path)
    if p.name.lower().endswith("_config.json"):
        stem = p.name[: -len("_config.json")]
        st_path = p.with_name(f"{stem}.safetensors")
        return st_path, p
    return p, _config_path_for(p)


def load_concept_atlas_v2_safetensors(path: Union[str, Path]) -> ConceptAtlasV2Config:
    """
    Load `ConceptAtlasV2Config` from `.safetensors` + `_config.json`, seamlessly supporting
    BOTH our packed CSR layout (`packed_csr_v1`) AND upstream `invoker/orrery/concepts_v2.py`'s
    per-entry `cap_{idx:03d}_{raw,dual,view}_L{l}` layout.
    """
    from safetensors.numpy import load_file  # noqa: PLC0415

    st_path, cfg_path = _resolve_atlas_paths(path)
    if not st_path.is_file() or not cfg_path.is_file():
        raise FileNotFoundError(
            f"ConceptAtlasV2Config requires both '{st_path}' and '{cfg_path}'."
        )

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("format") != CONCEPT_ATLAS_V2_FORMAT_ID:
        raise ValueError(
            f"Expected format {CONCEPT_ATLAS_V2_FORMAT_ID!r}, got {cfg.get('format')!r}."
        )
    if bool(cfg.get("apply_b_dec_to_input", False)):
        raise ValueError(
            "Slot 4 Concepts v2 Charter violation: config specifies `apply_b_dec_to_input=True`."
        )

    tensors = load_file(str(st_path))
    d_model = int(cfg["d_model"])
    probe_layers = tuple(sorted(int(l) for l in cfg["probe_layers"]))
    fusion_layers = tuple(int(l) for l in cfg.get("default_fusion_layers", probe_layers[-2:]))

    mu_decl: Dict[int, np.ndarray] = {}
    mu_interrog: Dict[int, np.ndarray] = {}
    mu_all: Dict[int, np.ndarray] = {}
    mood_basis: Dict[int, np.ndarray] = {}
    w_raw: Dict[int, np.ndarray] = {}
    w_dual: Dict[int, np.ndarray] = {}
    for lyr in probe_layers:
        mu_decl[lyr] = _as_f32_1d(tensors[f"mood_mu_decl_L{lyr}"], d_model, f"mood_mu_decl_L{lyr}")
        mu_interrog[lyr] = _as_f32_1d(
            tensors[f"mood_mu_interrog_L{lyr}"], d_model, f"mood_mu_interrog_L{lyr}"
        )
        mu_all[lyr] = _as_f32_1d(tensors[f"mood_mu_all_L{lyr}"], d_model, f"mood_mu_all_L{lyr}")
        mood_basis[lyr] = _as_f32_2d(
            tensors[f"mood_basis_L{lyr}"], d_model, f"mood_basis_L{lyr}"
        )
        w_raw[lyr] = _as_f32_1d(tensors[f"world_dir_raw_L{lyr}"], d_model, f"world_dir_raw_L{lyr}")
        w_dual[lyr] = _as_f32_1d(
            tensors[f"world_dir_dual_L{lyr}"], d_model, f"world_dir_dual_L{lyr}"
        )

    mood_bank = MoodCalibrationBank(
        layers=probe_layers,
        mu_decl=mu_decl,
        mu_interrog=mu_interrog,
        mu_all=mu_all,
        mood_basis=mood_basis,
    )

    entries_raw = list(cfg.get("entries") or ())
    entries: List[CompiledCapsuleMeta] = []
    for row in entries_raw:
        cap = AtomicCapsuleSpec.from_dict(row["capsule"])
        entries.append(
            CompiledCapsuleMeta(
                capsule=cap,
                token_count=int(row.get("token_count", estimate_capsule_tokens(f"【{cap.title}】{cap.text}"))),
                resolved_granularity=str(row.get("resolved_granularity", cap.granularity)),
                subsumed_child_ids=tuple(str(c) for c in (row.get("subsumed_child_ids") or ())),
            )
        )

    validate_concept_atlas_v2_charter(
        [e.capsule for e in entries],
        apply_b_dec_to_input=bool(cfg.get("apply_b_dec_to_input", False)),
    )

    # Detect packed CSR vs upstream per-entry layout
    is_packed = (
        "proto_vecs" in tensors
        and "raw_offsets" in tensors
        and f"raw_chunks_L{probe_layers[0]}" in tensors
    )

    if is_packed:
        proto_vecs = _as_f32_2d(tensors["proto_vecs"], d_model, "proto_vecs")
        raw_offsets = np.ascontiguousarray(tensors["raw_offsets"], dtype=np.int32)
        dual_offsets = np.ascontiguousarray(tensors["dual_offsets"], dtype=np.int32)
        view_offsets = np.ascontiguousarray(tensors["view_offsets"], dtype=np.int32)
        raw_chunks_by_layer = {
            lyr: _as_f32_2d(tensors[f"raw_chunks_L{lyr}"], d_model, f"raw_chunks_L{lyr}")
            for lyr in probe_layers
        }
        dual_chunks_by_layer = {
            lyr: _as_f32_2d(tensors[f"dual_chunks_L{lyr}"], d_model, f"dual_chunks_L{lyr}")
            for lyr in probe_layers
        }
        view_chunks_by_layer = {
            lyr: _as_f32_2d(tensors[f"view_chunks_L{lyr}"], d_model, f"view_chunks_L{lyr}")
            for lyr in probe_layers
        }
    else:
        # Upstream `invoker/orrery/concepts_v2.py` per-entry layout (`cap_{idx:03d}_*`)
        proto_list: List[np.ndarray] = []
        raw_lists: Dict[int, List[np.ndarray]] = {l: [] for l in probe_layers}
        dual_lists: Dict[int, List[np.ndarray]] = {l: [] for l in probe_layers}
        view_lists: Dict[int, List[np.ndarray]] = {l: [] for l in probe_layers}
        raw_offs: List[int] = [0]
        dual_offs: List[int] = [0]
        view_offs: List[int] = [0]

        for pos_i, row in enumerate(entries_raw):
            idx = int(row.get("idx", pos_i))
            prefix = f"cap_{idx:03d}"
            if f"{prefix}_proto" not in tensors and f"cap_{idx}_proto" in tensors:
                prefix = f"cap_{idx}"
            proto_list.append(_as_f32_1d(tensors[f"{prefix}_proto"], d_model, f"{prefix}_proto"))
            n_r = 0
            n_d = 0
            n_v = 0
            for lyr in probe_layers:
                rm = _as_f32_2d(tensors[f"{prefix}_raw_L{lyr}"], d_model, f"{prefix}_raw_L{lyr}")
                dm = _as_f32_2d(tensors[f"{prefix}_dual_L{lyr}"], d_model, f"{prefix}_dual_L{lyr}")
                vm = _as_f32_2d(tensors[f"{prefix}_view_L{lyr}"], d_model, f"{prefix}_view_L{lyr}")
                raw_lists[lyr].append(rm)
                dual_lists[lyr].append(dm)
                view_lists[lyr].append(vm)
                if lyr == probe_layers[0]:
                    n_r = int(rm.shape[0])
                    n_d = int(dm.shape[0])
                    n_v = int(vm.shape[0])
            raw_offs.append(raw_offs[-1] + n_r)
            dual_offs.append(dual_offs[-1] + n_d)
            view_offs.append(view_offs[-1] + n_v)

        proto_vecs = (
            np.stack(proto_list, axis=0).astype(np.float32)
            if proto_list
            else np.zeros((0, d_model), dtype=np.float32)
        )
        raw_offsets = np.asarray(raw_offs, dtype=np.int32)
        dual_offsets = np.asarray(dual_offs, dtype=np.int32)
        view_offsets = np.asarray(view_offs, dtype=np.int32)
        raw_chunks_by_layer = {
            lyr: (
                np.concatenate(raw_lists[lyr], axis=0).astype(np.float32)
                if raw_lists[lyr]
                else np.zeros((0, d_model), dtype=np.float32)
            )
            for lyr in probe_layers
        }
        dual_chunks_by_layer = {
            lyr: (
                np.concatenate(dual_lists[lyr], axis=0).astype(np.float32)
                if dual_lists[lyr]
                else np.zeros((0, d_model), dtype=np.float32)
            )
            for lyr in probe_layers
        }
        view_chunks_by_layer = {
            lyr: (
                np.concatenate(view_lists[lyr], axis=0).astype(np.float32)
                if view_lists[lyr]
                else np.zeros((0, d_model), dtype=np.float32)
            )
            for lyr in probe_layers
        }

    fs_cfg = cfg.get("fade_schedule") or {}
    fade_sched = GearboxFadeSchedule(
        fade_start_step=(
            int(fs_cfg["fade_start_step"])
            if fs_cfg.get("fade_start_step") is not None
            else None
        ),
        fade_biases=tuple(
            float(b) for b in fs_cfg.get("fade_biases", (-2.0, -5.0, -10.0, -10000.0))
        ),
    )

    return ConceptAtlasV2Config(
        world_id=str(cfg["world_id"]),
        model_repo=str(cfg.get("model_repo", "Qwen/Qwen3-8B")),
        d_model=d_model,
        probe_layers=probe_layers,
        default_fusion_layers=fusion_layers,
        default_router_mode=str(cfg.get("default_router_mode", "dual_mood_centered")),
        slot_format=str(cfg.get("slot_format", "structured_slot_lines")),
        apply_b_dec_to_input=False,
        latest_turn_window_tokens=int(cfg.get("latest_turn_window_tokens", 96)),
        skip_prefix_positions=int(cfg.get("skip_prefix_positions", 2)),
        require_chat_turn=bool(cfg.get("require_chat_turn", True)),
        mood_bank=mood_bank,
        world_dir_raw=w_raw,
        world_bias_raw={int(k): float(v) for k, v in cfg["world_bias_raw"].items()},
        world_scale_raw={int(k): float(v) for k, v in cfg["world_scale_raw"].items()},
        sim_deadzone_raw={int(k): float(v) for k, v in cfg["sim_deadzone_raw"].items()},
        world_dir_dual=w_dual,
        world_bias_dual={int(k): float(v) for k, v in cfg["world_bias_dual"].items()},
        world_scale_dual={int(k): float(v) for k, v in cfg["world_scale_dual"].items()},
        sim_deadzone_dual={int(k): float(v) for k, v in cfg["sim_deadzone_dual"].items()},
        entries=entries,
        proto_vecs=proto_vecs,
        raw_chunks_by_layer=raw_chunks_by_layer,
        raw_offsets=raw_offsets,
        dual_chunks_by_layer=dual_chunks_by_layer,
        dual_offsets=dual_offsets,
        view_chunks_by_layer=view_chunks_by_layer,
        view_offsets=view_offsets,
        absorption_policy=DynamicAbsorptionPolicy.from_dict(cfg.get("absorption_policy") or {}),
        one_hop_policy=OneHopFollowPolicy.from_dict(cfg.get("one_hop_policy") or {}),
        focus_policy=MultiSlotFocusPolicy.from_dict(cfg.get("focus_policy") or {}),
        gray_zone_policy=dict(
            cfg.get("gray_zone_policy") or {"curve_mode": "hard_gate", "length_norm_eta": 0.0}
        ),
        fade_schedule=fade_sched,
        metadata=dict(cfg.get("metadata") or {}),
    )


def discover_overview_subsumed_children(
    entries: List[CompiledCapsuleMeta],
    proto_vecs: np.ndarray,
    auto_index: AutoTermIndex,
    *,
    explicit_overview_children: Optional[Mapping[str, Sequence[str]]] = None,
) -> None:
    """
    Auto-discover `overview -> subsumed_child_ids` in O(N * L) via Aho-Corasick + dot product,
    respecting `explicit_overview_children` hints when provided. Mutates `entries` in place.
    """
    n = len(entries)
    if n == 0:
        return

    id_to_idx = {e.capsule.capsule_id: i for i, e in enumerate(entries)}
    p_norm = _unit_norm_rows(proto_vecs)
    explicit_map = explicit_overview_children or {}

    # Build term -> eligible child indices for fast O(N * L) candidate lookup
    term_to_child_indices: Dict[str, List[int]] = {}
    for c_idx, e_child in enumerate(entries):
        if e_child.capsule.source_pack == "community_addon":
            continue
        c_terms = auto_index.capsule_title_terms.get(e_child.capsule.capsule_id, frozenset())
        for t in c_terms:
            if len(t) >= 2 and t not in _GENERIC_TERM_STOPWORDS:
                term_to_child_indices.setdefault(t, []).append(c_idx)

    child_term_ac = _AhoCorasickMatcher(term_to_child_indices.keys())

    for p_idx, e_parent in enumerate(entries):
        if e_parent.capsule.source_pack == "community_addon":
            if e_parent.resolved_granularity == "auto":
                e_parent.resolved_granularity = "detail"
            e_parent.subsumed_child_ids = ()
            continue

        parent_full = f"{e_parent.capsule.title} {e_parent.capsule.text}"
        cand_child_indices: Set[int] = set()
        for hit in child_term_ac.find_matches(parent_full):
            cand_child_indices.update(term_to_child_indices.get(hit, ()))

        children: Set[str] = set()
        for c_idx in cand_child_indices:
            if c_idx == p_idx:
                continue
            e_child = entries[c_idx]
            if e_child.capsule.perspective != e_parent.capsule.perspective:
                continue
            cos_pc = float(np.dot(p_norm[p_idx], p_norm[c_idx]))
            if cos_pc >= 0.35:
                children.add(e_child.capsule.capsule_id)

        # Merge any explicit pack-level hints for this parent
        for hinted_cid in explicit_map.get(e_parent.capsule.capsule_id, ()):
            if hinted_cid in id_to_idx and hinted_cid != e_parent.capsule.capsule_id:
                children.add(hinted_cid)

        if e_parent.capsule.granularity == "overview":
            e_parent.resolved_granularity = "overview"
            e_parent.subsumed_child_ids = tuple(sorted(children))
        elif e_parent.capsule.granularity == "auto" and len(children) >= 2:
            e_parent.resolved_granularity = "overview"
            e_parent.subsumed_child_ids = tuple(sorted(children))
        elif e_parent.resolved_granularity == "auto":
            e_parent.resolved_granularity = "detail"
            e_parent.subsumed_child_ids = ()
        elif e_parent.resolved_granularity == "overview":
            e_parent.subsumed_child_ids = tuple(sorted(children | set(e_parent.subsumed_child_ids)))


def merge_concept_atlas_v2_configs(
    configs: Sequence[ConceptAtlasV2Config],
    *,
    world_id: Optional[str] = None,
) -> ConceptAtlasV2Config:
    """
    Losslessly merge multiple compiled `ConceptAtlasV2Config` packs
    (`character_private > world_base > community_addon`) at load time while preserving
    all compiled vectors, rebuilding `AutoTermIndex`, resolving `overview -> subsumed_child_ids`,
    and validating matching `model_repo` / `d_model` / `probe_layers`.
    """
    if not configs:
        raise ValueError("merge_concept_atlas_v2_configs requires at least one config.")

    ref = configs[0]
    for cfg in configs[1:]:
        if cfg.model_repo.strip().lower() != ref.model_repo.strip().lower():
            raise ValueError(
                f"Cannot merge ConceptAtlasV2Config with mismatched model_repo: "
                f"{ref.model_repo!r} vs {cfg.model_repo!r}."
            )
        if cfg.d_model != ref.d_model:
            raise ValueError(
                f"Cannot merge ConceptAtlasV2Config with mismatched d_model: "
                f"{ref.d_model} vs {cfg.d_model}."
            )
        if cfg.probe_layers != ref.probe_layers:
            raise ValueError(
                f"Cannot merge ConceptAtlasV2Config with mismatched probe_layers: "
                f"{ref.probe_layers} vs {cfg.probe_layers}."
            )

    probe_layers = ref.probe_layers
    d_model = ref.d_model

    # Collect entries across configs grouped by bare capsule_id
    # Each item: (cfg_idx, local_idx, CompiledCapsuleMeta, cap_dict)
    groups: Dict[str, List[Tuple[int, int, CompiledCapsuleMeta, Dict[str, Any]]]] = {}
    ordered_ids: List[str] = []
    for c_idx, cfg in enumerate(configs):
        for l_idx, entry in enumerate(cfg.entries):
            cid = entry.capsule.capsule_id
            cd = entry.capsule.to_dict()
            if cid not in groups:
                groups[cid] = [(c_idx, l_idx, entry, cd)]
                ordered_ids.append(cid)
            else:
                if any(prev_cd == cd for _, _, _, prev_cd in groups[cid]):
                    continue
                groups[cid].append((c_idx, l_idx, entry, cd))

    used_ids: Set[str] = {cid for cid, grp in groups.items() if len(grp) == 1}

    def _alloc_id(base_cand: str) -> str:
        if base_cand not in used_ids:
            used_ids.add(base_cand)
            return base_cand
        k = 2
        while f"{base_cand}_{k}" in used_ids:
            k += 1
        final = f"{base_cand}_{k}"
        used_ids.add(final)
        return final

    merged_entries: List[CompiledCapsuleMeta] = []
    merged_origin: List[Tuple[int, int]] = []  # (cfg_idx, local_idx)
    id_remap: Dict[Tuple[int, str], str] = {}

    for bare_id in ordered_ids:
        grp = groups[bare_id]
        if len(grp) == 1:
            c_idx, l_idx, entry, _ = grp[0]
            merged_entries.append(
                CompiledCapsuleMeta(
                    capsule=entry.capsule,
                    token_count=entry.token_count,
                    resolved_granularity=entry.capsule.granularity,
                    subsumed_child_ids=(),
                    content_ngrams=entry.content_ngrams,
                )
            )
            merged_origin.append((c_idx, l_idx))
            id_remap[(c_idx, bare_id)] = bare_id
            continue

        # Higher SOURCE_PACK_PRECEDENCE keeps bare ID; lower precedence is namespaced & preserved
        winner_pos = max(
            range(len(grp)),
            key=lambda i: (SOURCE_PACK_PRECEDENCE[grp[i][2].capsule.source_pack], -grp[i][0]),
        )
        w_c_idx, w_l_idx, w_entry, _ = grp[winner_pos]
        used_ids.add(bare_id)
        merged_entries.append(
            CompiledCapsuleMeta(
                capsule=w_entry.capsule,
                token_count=w_entry.token_count,
                resolved_granularity=w_entry.capsule.granularity,
                subsumed_child_ids=(),
                content_ngrams=w_entry.content_ngrams,
            )
        )
        merged_origin.append((w_c_idx, w_l_idx))
        id_remap[(w_c_idx, bare_id)] = bare_id

        for pos, (c_idx, l_idx, entry, cd) in enumerate(grp):
            if pos == winner_pos:
                continue
            new_id = _alloc_id(f"{bare_id}__{entry.capsule.source_pack}")
            new_payload = dict(cd)
            new_payload["capsule_id"] = new_id
            new_cap = AtomicCapsuleSpec.from_dict(new_payload)
            merged_entries.append(
                CompiledCapsuleMeta(
                    capsule=new_cap,
                    token_count=entry.token_count,
                    resolved_granularity=new_cap.granularity,
                    subsumed_child_ids=(),
                    content_ngrams=entry.content_ngrams,
                )
            )
            merged_origin.append((c_idx, l_idx))
            id_remap[(c_idx, bare_id)] = new_id

    # Non-destructive backfill of portable persona overlay `target_topic_links` metadata
    obj_idx_by_cid: Dict[str, int] = {}
    for m_idx, me in enumerate(merged_entries):
        if me.capsule.perspective == "objective":
            obj_idx_by_cid[me.capsule.capsule_id] = m_idx
            if me.capsule.capsule_id.endswith("__world_base"):
                bare = me.capsule.capsule_id[: -len("__world_base")]
                obj_idx_by_cid.setdefault(bare, m_idx)

    merged_metadata: Dict[str, Any] = {}
    merged_links: Dict[str, str] = {}
    for c_idx, cfg in enumerate(configs):
        merged_metadata.update(cfg.metadata)
        raw_links = cfg.metadata.get("target_topic_links")
        if not isinstance(raw_links, Mapping):
            continue
        for raw_target, raw_ptk in raw_links.items():
            t_cid = str(raw_target or "").strip()
            ptk = str(raw_ptk or "").strip()
            if not t_cid or not ptk:
                continue
            obj_idx = obj_idx_by_cid.get(t_cid)
            if obj_idx is None:
                continue
            obj_me = merged_entries[obj_idx]
            if obj_me.capsule.perspective_topic_key is None:
                obj_payload = obj_me.capsule.to_dict()
                obj_payload["perspective_topic_key"] = ptk
                merged_entries[obj_idx] = CompiledCapsuleMeta(
                    capsule=AtomicCapsuleSpec.from_dict(obj_payload),
                    token_count=obj_me.token_count,
                    resolved_granularity=obj_me.resolved_granularity,
                    subsumed_child_ids=obj_me.subsumed_child_ids,
                    content_ngrams=obj_me.content_ngrams,
                )
                merged_links[obj_me.capsule.capsule_id] = ptk
            else:
                merged_links[obj_me.capsule.capsule_id] = obj_me.capsule.perspective_topic_key
    if merged_links:
        merged_metadata["target_topic_links"] = merged_links

    # Assemble packed CSR vectors from origin slices
    proto_rows: List[np.ndarray] = []
    raw_lists: Dict[int, List[np.ndarray]] = {l: [] for l in probe_layers}
    dual_lists: Dict[int, List[np.ndarray]] = {l: [] for l in probe_layers}
    view_lists: Dict[int, List[np.ndarray]] = {l: [] for l in probe_layers}
    raw_offs: List[int] = [0]
    dual_offs: List[int] = [0]
    view_offs: List[int] = [0]

    for c_idx, l_idx in merged_origin:
        src = configs[c_idx]
        proto_rows.append(src.proto_vecs[l_idx])
        rs, re_ = int(src.raw_offsets[l_idx]), int(src.raw_offsets[l_idx + 1])
        ds, de = int(src.dual_offsets[l_idx]), int(src.dual_offsets[l_idx + 1])
        vs, ve = int(src.view_offsets[l_idx]), int(src.view_offsets[l_idx + 1])
        for lyr in probe_layers:
            raw_lists[lyr].append(src.raw_chunks_by_layer[lyr][rs:re_])
            dual_lists[lyr].append(src.dual_chunks_by_layer[lyr][ds:de])
            view_lists[lyr].append(src.view_chunks_by_layer[lyr][vs:ve])
        raw_offs.append(raw_offs[-1] + (re_ - rs))
        dual_offs.append(dual_offs[-1] + (de - ds))
        view_offs.append(view_offs[-1] + (ve - vs))

    proto_vecs = (
        np.stack(proto_rows, axis=0).astype(np.float32)
        if proto_rows
        else np.zeros((0, d_model), dtype=np.float32)
    )
    raw_chunks_by_layer = {
        lyr: (
            np.concatenate(raw_lists[lyr], axis=0).astype(np.float32)
            if raw_lists[lyr]
            else np.zeros((0, d_model), dtype=np.float32)
        )
        for lyr in probe_layers
    }
    dual_chunks_by_layer = {
        lyr: (
            np.concatenate(dual_lists[lyr], axis=0).astype(np.float32)
            if dual_lists[lyr]
            else np.zeros((0, d_model), dtype=np.float32)
        )
        for lyr in probe_layers
    }
    view_chunks_by_layer = {
        lyr: (
            np.concatenate(view_lists[lyr], axis=0).astype(np.float32)
            if view_lists[lyr]
            else np.zeros((0, d_model), dtype=np.float32)
        )
        for lyr in probe_layers
    }

    auto_index = AutoTermIndex.build_from_capsules([e.capsule for e in merged_entries])
    discover_overview_subsumed_children(merged_entries, proto_vecs, auto_index)

    # Prefer the config containing `world_base` for pack-level Fisher world gate parameters
    anchor = next(
        (c for c in configs if any(e.capsule.source_pack == "world_base" for e in c.entries)),
        ref,
    )

    return ConceptAtlasV2Config(
        world_id=str(world_id or anchor.world_id),
        model_repo=anchor.model_repo,
        d_model=d_model,
        probe_layers=probe_layers,
        default_fusion_layers=anchor.default_fusion_layers,
        default_router_mode=anchor.default_router_mode,
        slot_format=anchor.slot_format,
        apply_b_dec_to_input=False,
        latest_turn_window_tokens=anchor.latest_turn_window_tokens,
        skip_prefix_positions=anchor.skip_prefix_positions,
        require_chat_turn=anchor.require_chat_turn,
        mood_bank=anchor.mood_bank,
        world_dir_raw={k: v.copy() for k, v in anchor.world_dir_raw.items()},
        world_bias_raw=dict(anchor.world_bias_raw),
        world_scale_raw=dict(anchor.world_scale_raw),
        sim_deadzone_raw=dict(anchor.sim_deadzone_raw),
        world_dir_dual={k: v.copy() for k, v in anchor.world_dir_dual.items()},
        world_bias_dual=dict(anchor.world_bias_dual),
        world_scale_dual=dict(anchor.world_scale_dual),
        sim_deadzone_dual=dict(anchor.sim_deadzone_dual),
        entries=merged_entries,
        proto_vecs=proto_vecs,
        raw_chunks_by_layer=raw_chunks_by_layer,
        raw_offsets=np.asarray(raw_offs, dtype=np.int32),
        dual_chunks_by_layer=dual_chunks_by_layer,
        dual_offsets=np.asarray(dual_offs, dtype=np.int32),
        view_chunks_by_layer=view_chunks_by_layer,
        view_offsets=np.asarray(view_offs, dtype=np.int32),
        auto_index=auto_index,
        absorption_policy=DynamicAbsorptionPolicy.from_dict(anchor.absorption_policy.to_dict()),
        one_hop_policy=OneHopFollowPolicy.from_dict(anchor.one_hop_policy.to_dict()),
        focus_policy=MultiSlotFocusPolicy.from_dict(anchor.focus_policy.to_dict()),
        gray_zone_policy=dict(
            anchor.gray_zone_policy or {"curve_mode": "hard_gate", "length_norm_eta": 0.0}
        ),
        fade_schedule=GearboxFadeSchedule(
            fade_start_step=anchor.fade_schedule.fade_start_step,
            fade_biases=anchor.fade_schedule.fade_biases,
        ),
        metadata=merged_metadata,
    )


def export_concept_atlas_v2_manifest_section(
    cfg: ConceptAtlasV2Config,
    *,
    rel_weights_path: str = "concepts/concept_atlas_v2.safetensors",
    enabled: bool = True,
    concept_stage: Optional[int] = None,
    concept_persona: Optional[str] = None,
) -> Dict[str, Any]:
    """Export declarative `Cartridge v2.4` `manifest.json['concepts']` slot specification."""
    validate_concept_atlas_v2_charter(
        [e.capsule for e in cfg.entries],
        apply_b_dec_to_input=cfg.apply_b_dec_to_input,
    )
    assert cfg.auto_index is not None
    rel_st = str(rel_weights_path).strip()
    rel_cfg = str(_config_path_for(Path(rel_st)))
    section: Dict[str, Any] = {
        "slot": 4,
        "slot_name": "concepts",
        "format": CONCEPT_ATLAS_V2_FORMAT_ID,
        "type": CONCEPT_ATLAS_V2_FORMAT_ID,
        "compiled": True,
        "enabled": bool(enabled),
        "world_id": cfg.world_id,
        "model_repo": cfg.model_repo,
        "weights_path": rel_st,
        "config_path": rel_cfg,
        "default_router_mode": cfg.default_router_mode,
        "probe_layers": [int(l) for l in cfg.probe_layers],
        "default_fusion_layers": [int(l) for l in cfg.default_fusion_layers],
        "slot_format": cfg.slot_format,
        "zero_blacklist_enforced": True,
        "zero_faq_compiled": True,
        "apply_b_dec_to_input": False,
        "latest_turn_window_tokens": int(cfg.latest_turn_window_tokens),
        "skip_prefix_positions": int(cfg.skip_prefix_positions),
        "splice_contract": {
            "target": "pre_assistant_header",
            "co_splice_order": ["gearbox_p_prose_optional", "concept_v2_capsules"],
            "preserve_attention_sinks": [0, 1],
            "fade_start_step": cfg.fade_schedule.fade_start_step,
            "fade_biases": [float(b) for b in cfg.fade_schedule.fade_biases],
            "fade_capsule": False,
        },
        "absorption_policy": cfg.absorption_policy.to_dict(),
        "one_hop_policy": cfg.one_hop_policy.to_dict(),
        "focus_policy": cfg.focus_policy.to_dict(),
        "gray_zone_policy": dict(
            cfg.gray_zone_policy or {"curve_mode": "hard_gate", "length_norm_eta": 0.0}
        ),
        "num_capsules": cfg.num_capsules,
        "source_pack_counts": cfg.source_pack_counts(),
        "auto_index_terms": len(cfg.auto_index.term_to_capsules),
        "auto_1hop_titles": len(cfg.auto_index.exact_title_to_capsules),
    }
    if concept_stage is not None:
        section["stage"] = int(concept_stage)
    if concept_persona:
        section["persona"] = str(concept_persona).strip()
    return section


# ---------------------------------------------------------------------------
# Five-Stage Online Routing Pipeline (`ConceptAtlasV2Router`)
# ---------------------------------------------------------------------------


def default_concept_atlas_telemetry(enabled: bool = False) -> Dict[str, Any]:
    """Return canonical initial Slot 4 Concepts v2 telemetry dictionary."""
    return {
        "enabled": bool(enabled),
        "engine": CONCEPT_ATLAS_V2_FORMAT_ID,
        "chat_turn_detected": False,
        "router_mode": "",
        "one_hop_mode": "",
        "active_layers": [],
        "slot_format": "structured_slot_lines",
        "world_prob": 0.0,
        "world_z": -10.0,
        "sim_deadzone": 0.0,
        "is_interrogative": False,
        "matched_terms": [],
        "pool_ids": [],
        "co_pulled_ids": [],
        "title_exact_boosted_ids": [],
        "idf_boosted_ids": [],
        "mmr_coverage_exempt_ids": [],
        "overridden_objective_ids": [],
        "suppressed_overview_ids": [],
        "absorbed_child_ids": [],
        "absorbed_duplicate_ids": [],
        "selected_primary_ids": [],
        "followed_1hop_ids": [],
        "final_capsule_ids": [],
        "focus_slots": {},
        "stage": None,
        "active_persona": None,
        "capsule_active": False,
        "capsule_text": "",
        "capsule_num_tokens": 0,
        "max_active_capsules": 3,
        "max_total_capsule_tokens": 240,
        "capsule_kv_start": None,
        "capsule_kv_end": None,
        "fade_start_step": None,
        "fade_capsule": False,
        "fade_steps_applied": 0,
        "decode_step": 0,
        "last_fade_bias": 0.0,
        "short_circuited": False,
        "short_circuit_reason": "",
        "probe_forward_layers": [],
        "afterglow_impulses": {},
        "focus_action": "idle",
        "latency_ms": 0.0,
    }


def format_multicapsule_text(
    capsules: Sequence[AtomicCapsuleSpec],
    *,
    slot_format: str = "structured_slot_lines",
) -> str:
    """Render 1..K capsules into zero-markdown slot lines (`【当前场景档案】\\n【标题】正文`) or flat concat."""
    if slot_format not in LEGAL_CONCEPT_V2_SLOT_FORMATS:
        raise ValueError(
            f"Illegal slot_format {slot_format!r}; expected one of {LEGAL_CONCEPT_V2_SLOT_FORMATS}."
        )
    if not capsules:
        return ""
    if slot_format == "flat_concat":
        joined = " ".join(c.text.strip() for c in capsules if c.text.strip())
        return f"【当前角色设定：{joined}】"
    lines = ["【当前场景档案】"]
    for cap in capsules:
        lines.append(f"【{cap.title.strip()}】{cap.text.strip()}")
    return "\n".join(lines)


def _encode_bounded_capsule_ids(
    tokenizer: Any,
    capsule_text: str,
    *,
    max_tokens: int,
) -> List[int]:
    ids = _encode_ids(tokenizer, capsule_text)
    if not ids:
        return []
    cap_lim = max(16, int(max_tokens))
    if len(ids) <= cap_lim:
        return ids
    close_ids = _encode_ids(tokenizer, "】") if capsule_text.endswith("】") else []
    keep_n = max(8, cap_lim - len(close_ids))
    return ids[:keep_n] + close_ids


class ConceptAtlasV2Router:
    """
    Five-stage vectorized online router for Slot 4 Concepts v2 (`concept_atlas_v2_4`),
    incorporating all 3 `#022` real-device tuning fixes and `< 10ms` 5k-capsule scaling.
    """

    def __init__(self, config: ConceptAtlasV2Config) -> None:
        self.config: ConceptAtlasV2Config = config
        self.absorber = DynamicCapsuleAbsorber(config.absorption_policy)
        self.follower = OneHopEntityFollower(config.one_hop_policy)
        self.focus_sm = MultiSlotFocusStateMachine(config.focus_policy)

    def reset(self) -> None:
        self.focus_sm.reset()

    def reset_focus(self) -> None:
        self.focus_sm.reset()

    def resolve_router_config(
        self,
        router_mode: Optional[str] = None,
        probe_layers_override: Optional[Sequence[int]] = None,
    ) -> Tuple[Tuple[int, ...], str, bool, bool]:
        """Resolve `(active_layers, transform_mode, use_views, use_dual_world)`."""
        eff_mode = str(router_mode or self.config.default_router_mode).strip()
        if eff_mode not in LEGAL_CONCEPT_V2_ROUTER_MODES:
            raise ValueError(
                f"Illegal router_mode {eff_mode!r}; expected one of {LEGAL_CONCEPT_V2_ROUTER_MODES}."
            )
        avail = set(self.config.probe_layers)
        override = (
            tuple(int(l) for l in probe_layers_override if int(l) in avail)
            if probe_layers_override is not None
            else ()
        )
        if eff_mode == "baseline_l12_l15_raw_decl":
            layers = (
                override
                or tuple(l for l in (12, 15) if l in avail)
                or self.config.probe_layers[:2]
            )
            return layers, "raw_decl", False, False
        if eff_mode == "deep_residual_single":
            default_single = (24,) if 24 in avail else (self.config.probe_layers[-1],)
            layers = override[:1] if override else default_single
            return layers, "raw_decl", False, False
        if eff_mode == "deep_residual_fusion":
            layers = override or self.config.default_fusion_layers
            return layers, "raw_decl", False, False
        if eff_mode == "dual_mood_centered":
            layers = override or self.config.default_fusion_layers
            return layers, "dual_mood_centered", False, True
        # zero_human_view_aligned
        layers = override or self.config.default_fusion_layers
        return layers, "dual_mood_centered", True, True

    def resolve_active_layers(
        self,
        router_mode: Optional[str] = None,
        probe_layers_override: Optional[Sequence[int]] = None,
    ) -> Tuple[int, ...]:
        layers, _, _, _ = self.resolve_router_config(
            router_mode=router_mode, probe_layers_override=probe_layers_override
        )
        return layers

    def _compute_world_gate_and_query_vecs(
        self,
        win_by_layer: Mapping[int, np.ndarray],
        *,
        is_interrogative: bool,
        active_layers: Sequence[int],
        transform_mode: str,
        use_dual_world: bool,
    ) -> Tuple[float, float, float, Dict[int, Tuple[np.ndarray, np.ndarray]]]:
        """Compute pack-level Woodbury Fisher world gate and normalized query representations."""
        z_vals: List[float] = []
        dz_vals: List[float] = []
        q_by_layer: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        for lyr in active_layers:
            h_win = win_by_layer.get(int(lyr))
            if h_win is None:
                continue
            h_arr = np.asarray(h_win, dtype=np.float32)
            if h_arr.ndim == 3:
                h_arr = h_arr[0]
            if h_arr.ndim == 1:
                h_arr = h_arr[None, :]
            if h_arr.shape[0] == 0:
                continue

            h_tr = self.config.mood_bank.transform_window(
                h_arr, int(lyr), is_interrogative=is_interrogative, mode=transform_mode
            )
            q_mean = _unit_norm(np.mean(h_tr, axis=0, dtype=np.float32))
            q_tok = _unit_norm_rows(h_tr)
            q_by_layer[int(lyr)] = (q_mean, q_tok)

            w_dir = (
                self.config.world_dir_dual[lyr]
                if use_dual_world
                else self.config.world_dir_raw[lyr]
            )
            w_bias = (
                self.config.world_bias_dual[lyr]
                if use_dual_world
                else self.config.world_bias_raw[lyr]
            )
            w_scale = (
                self.config.world_scale_dual[lyr]
                if use_dual_world
                else self.config.world_scale_raw[lyr]
            )
            dz = (
                self.config.sim_deadzone_dual[lyr]
                if use_dual_world
                else self.config.sim_deadzone_raw[lyr]
            )
            z_vals.append(
                (float(np.dot(q_mean, w_dir)) - float(w_bias)) / max(float(w_scale), 0.12)
            )
            dz_vals.append(float(dz))

        world_z = float(np.mean(z_vals)) if z_vals else -5.0
        world_prob = _sigmoid(3.2 * world_z)
        sim_deadzone = float(np.mean(dz_vals)) if dz_vals else 0.35
        return world_z, world_prob, sim_deadzone, q_by_layer

    def _score_indices_vectorized(
        self,
        q_by_layer: Mapping[int, Tuple[np.ndarray, np.ndarray]],
        indices: Optional[Sequence[int]],
        *,
        use_views: bool,
        use_dual_world: bool,
    ) -> Dict[str, float]:
        """
        Vectorized BLAS GEMM + `np.maximum.reduceat` scoring (`0.70 * mean_sim + 0.30 * top2_tok_sim`)
        for either a subset of capsule indices or the full pack (`indices is None`).
        """
        n_total = self.config.num_capsules
        if n_total == 0 or not q_by_layer:
            return {}

        if use_views:
            chunks_map = self.config.view_chunks_by_layer
            offsets = self.config.view_offsets
        elif use_dual_world:
            chunks_map = self.config.dual_chunks_by_layer
            offsets = self.config.dual_offsets
        else:
            chunks_map = self.config.raw_chunks_by_layer
            offsets = self.config.raw_offsets

        # [BUG FIX - Exact index mapping in full-pack vectorized scoring + high-scale BLAS threshold]
        # 1. Problem fixed: When `target_indices` was unsorted (e.g. from lexicographically sorted
        #    `AutoTermIndex.lookup_query_candidates` -> `[1, 0]`) and equal in length to `n_total`,
        #    the `full_pack` branch computed `acc` in canonical index order `[0..n_total-1]` but
        #    mapped `acc[pos]` instead of `acc[idx]`, swapping capsule scores; furthermore,
        #    large subsets (> 256) incurred Python `np.arange` + copy overhead in the gather branch.
        # 2. Method used: Trigger contiguous full-pack BLAS GEMM whenever `indices is None` or
        #    `len(target_indices) >= max(256, n_total // 4)`, allocate `acc` of size `n_total` in
        #    full-pack mode, and always read `acc[idx]` (full-pack) vs `acc[pos]` (gathered subset).
        # 3. Caveat: `target_indices` may arrive in arbitrary order; never assume `pos == idx`.
        if indices is None:
            target_indices = list(range(n_total))
            full_pack = True
        else:
            seen: Set[int] = set()
            target_indices = []
            for idx in indices:
                if 0 <= idx < n_total and idx not in seen:
                    seen.add(idx)
                    target_indices.append(idx)
            if not target_indices:
                return {}
            full_pack = len(target_indices) >= min(n_total, max(256, n_total // 4))

        acc = np.zeros((n_total if full_pack else len(target_indices),), dtype=np.float32)
        n_layers_used = 0

        if full_pack:
            starts = offsets[:-1]
            for lyr, (q_mean, q_tok) in q_by_layer.items():
                c_mat = chunks_map[lyr]
                # Single BLAS sgemv + reduceat for mean_sim
                mean_dots = c_mat @ q_mean
                mean_sim = np.maximum.reduceat(mean_dots, starts)
                # Single BLAS sgemm + reduceat for top-2 token similarity
                tok_dots = c_mat @ q_tok.T  # [M, T]
                cap_tok_max = np.maximum.reduceat(tok_dots, starts, axis=0)  # [N, T]
                t_len = int(cap_tok_max.shape[1])
                if t_len == 1:
                    top_tok_sim = cap_tok_max[:, 0]
                elif t_len == 2:
                    top_tok_sim = 0.5 * (cap_tok_max[:, 0] + cap_tok_max[:, 1])
                else:
                    top_tok_sim = np.mean(np.partition(cap_tok_max, -2, axis=1)[:, -2:], axis=1)
                acc += (0.70 * mean_sim + 0.30 * top_tok_sim).astype(np.float32)
                n_layers_used += 1
        else:
            # Build compact contiguous slice indices once across layers
            row_slices: List[np.ndarray] = []
            sub_starts_list: List[int] = []
            cursor = 0
            for idx in target_indices:
                s = int(offsets[idx])
                e = int(offsets[idx + 1])
                sub_starts_list.append(cursor)
                row_slices.append(np.arange(s, e, dtype=np.int32))
                cursor += e - s
            gather_idx = np.concatenate(row_slices, axis=0)
            sub_starts = np.asarray(sub_starts_list, dtype=np.int32)

            for lyr, (q_mean, q_tok) in q_by_layer.items():
                c_sub = chunks_map[lyr][gather_idx]
                mean_dots = c_sub @ q_mean
                mean_sim = np.maximum.reduceat(mean_dots, sub_starts)
                tok_dots = c_sub @ q_tok.T  # [M_sub, T]
                cap_tok_max = np.maximum.reduceat(tok_dots, sub_starts, axis=0)
                t_len = int(cap_tok_max.shape[1])
                if t_len == 1:
                    top_tok_sim = cap_tok_max[:, 0]
                elif t_len == 2:
                    top_tok_sim = 0.5 * (cap_tok_max[:, 0] + cap_tok_max[:, 1])
                else:
                    top_tok_sim = np.mean(np.partition(cap_tok_max, -2, axis=1)[:, -2:], axis=1)
                acc += (0.70 * mean_sim + 0.30 * top_tok_sim).astype(np.float32)
                n_layers_used += 1

        if n_layers_used > 0:
            acc /= float(n_layers_used)

        if full_pack:
            return {
                self.config.entries[idx].capsule.capsule_id: float(acc[idx])
                for idx in target_indices
            }
        return {
            self.config.entries[idx].capsule.capsule_id: float(acc[pos])
            for pos, idx in enumerate(target_indices)
        }

    def _prefilter_global_top_indices(
        self,
        q_by_layer: Mapping[int, Tuple[np.ndarray, np.ndarray]],
        eligible_indices: Sequence[int],
        *,
        use_views: bool,
        use_dual_world: bool,
        top_n: int = 64,
    ) -> List[int]:
        """Fast `< 1ms` BLAS sgemv prefilter when `pool_ids` is empty and pack size > 128."""
        if len(eligible_indices) <= top_n:
            return list(eligible_indices)
        if use_views:
            chunks_map = self.config.view_chunks_by_layer
            offsets = self.config.view_offsets
        elif use_dual_world:
            chunks_map = self.config.dual_chunks_by_layer
            offsets = self.config.dual_offsets
        else:
            chunks_map = self.config.raw_chunks_by_layer
            offsets = self.config.raw_offsets
        starts = offsets[:-1]
        acc = np.zeros((self.config.num_capsules,), dtype=np.float32)
        for lyr, (q_mean, _q_tok) in q_by_layer.items():
            acc += np.maximum.reduceat(chunks_map[lyr] @ q_mean, starts)
        elig_arr = np.asarray(eligible_indices, dtype=np.int32)
        elig_scores = acc[elig_arr]
        k = min(int(top_n), int(elig_arr.shape[0]))
        top_local = np.argpartition(elig_scores, -k)[-k:]
        return [int(elig_arr[i]) for i in top_local]

    def _apply_copull(
        self,
        pool_ids: List[str],
        *,
        active_persona: Optional[str],
        current_stage: Optional[int],
    ) -> Tuple[List[str], List[str]]:
        """
        Fix #3 (Co-Pull): Whenever an `objective` capsule with non-empty `perspective_topic_key`
        enters `pool_ids` and `active_persona` is set, automatically co-pull ALL stage-eligible
        `subjective:<active_persona>` capsules sharing that exact `perspective_topic_key`.
        """
        if not active_persona or not pool_ids:
            return pool_ids, []
        persona_clean = str(active_persona).strip()
        if not persona_clean:
            return pool_ids, []

        pool_set = set(pool_ids)
        co_pulled: List[str] = []
        for cid in list(pool_ids):
            entry = self.config.get_entry(cid)
            if entry is None:
                continue
            cap = entry.capsule
            if cap.perspective != "objective" or not cap.perspective_topic_key:
                continue
            for subj_idx in self.config._ptk_to_subj_indices.get(
                (persona_clean, cap.perspective_topic_key), ()
            ):
                subj_cap = self.config.entries[subj_idx].capsule
                if subj_cap.capsule_id in pool_set:
                    continue
                if not subj_cap.matches_stage(current_stage):
                    continue
                if not subj_cap.is_visible_for_persona(persona_clean):
                    continue
                pool_set.add(subj_cap.capsule_id)
                pool_ids.append(subj_cap.capsule_id)
                co_pulled.append(subj_cap.capsule_id)
        return pool_ids, sorted(co_pulled)

    def _build_scored_candidates(
        self,
        candidate_ids: Sequence[str],
        sem_scores: Mapping[str, float],
        *,
        exact_title_hits: Mapping[str, str],
        max_k: int = 3,
        active_persona: Optional[str] = None,
        query_text: str = "",
        matched_terms: Sequence[str] = (),
    ) -> Tuple[List[ScoredCapsuleCandidate], List[str], List[str]]:
        """
        Build `ScoredCapsuleCandidate` entries applying Fix #2b (bounded exact canonical `title`
        match priority boost after the world/deadzone gate passes), Task #038 bounded IDF
        specificity bonus (non-overlapping character-span cover), and O(M log M) shortlist
        pruning so `DynamicCapsuleAbsorber` stays strictly sub-millisecond even when a broad
        entity matches thousands of capsules in a 5k-capsule atlas.
        """
        # [BUG FIX - Sub-millisecond absorber shortlist on broad high-scale lexical pools]
        # 1. Problem fixed: When a common world term matches 2,000+ capsules in `pool_ids`, passing
        #    all 2,000 candidates into `DynamicCapsuleAbsorber` triggered O(|pool|^2) pairwise
        #    redundancy checks (~15s/turn instead of < 10ms/turn).
        # 2. Method used: Apply exact-title boosts and bounded IDF bonuses in O(|pool|), then
        #    shortlist the top `max(48, max_k * 12)` scored candidates PLUS all exact-title hits,
        #    high-IDF boosted hits, co-pulled subjective twins, and linked overview/child capsules
        #    before 3-stage absorption.
        # 3. Caveat: Never prunes exact-title matches, IDF-boosted hits, or same-topic subjective twins.
        assert self.config.auto_index is not None
        idf_bonuses = (
            self.config.auto_index.compute_idf_specificity_bonus(
                query_text, matched_terms, candidate_ids
            )
            if query_text and matched_terms
            else {}
        )
        ranked_rows: List[Tuple[float, int, str, bool]] = []
        boosted_ids: List[str] = []
        idf_boosted_ids: List[str] = []
        for cid in candidate_ids:
            idx = self.config.get_index(cid)
            if idx is None:
                continue
            entry = self.config.entries[idx]
            score = float(sem_scores.get(cid, 0.0))
            matched_title = exact_title_hits.get(cid)
            is_boosted = matched_title is not None
            if matched_title is not None:
                boost = 0.08 if len(matched_title) <= 4 else 0.12
                score += boost
                boosted_ids.append(cid)
            idf_bonus = float(idf_bonuses.get(cid, 0.0))
            if idf_bonus > 0.0:
                score += idf_bonus
                idf_boosted_ids.append(cid)
            prec = int(SOURCE_PACK_PRECEDENCE.get(entry.capsule.source_pack, 0))
            ranked_rows.append((score, prec, cid, is_boosted))

        shortlist_cap = max(48, int(max_k) * 12)
        if len(ranked_rows) > shortlist_cap:
            ranked_rows.sort(key=lambda r: (-r[0], -r[1], r[2]))
            keep_cids: Set[str] = {r[2] for r in ranked_rows[:shortlist_cap]}
            keep_cids.update(boosted_ids)
            if idf_boosted_ids:
                top_idf_keep = sorted(
                    idf_boosted_ids,
                    key=lambda cid: (-float(idf_bonuses.get(cid, 0.0)), cid),
                )[:shortlist_cap]
                keep_cids.update(top_idf_keep)
            # Preserve subjective override twins & overview/child links for retained candidates
            pool_lookup = {r[2] for r in ranked_rows}
            retained_ptks: Set[str] = set()
            for cid in list(keep_cids):
                e = self.config.get_entry(cid)
                if e is None:
                    continue
                if e.capsule.perspective_topic_key:
                    retained_ptks.add(e.capsule.perspective_topic_key)
                for ch_id in e.subsumed_child_ids:
                    if ch_id in pool_lookup:
                        keep_cids.add(ch_id)
            if active_persona and retained_ptks:
                p_clean = str(active_persona).strip()
                for ptk in retained_ptks:
                    for subj_idx in self.config._ptk_to_subj_indices.get((p_clean, ptk), ()):
                        scid = self.config.entries[subj_idx].capsule.capsule_id
                        if scid in pool_lookup:
                            keep_cids.add(scid)
            score_map = {r[2]: r[0] for r in ranked_rows}
            selected_pairs = [(cid, score_map[cid]) for cid in candidate_ids if cid in keep_cids]
        else:
            selected_pairs = [(r[2], r[0]) for r in ranked_rows]

        scored: List[ScoredCapsuleCandidate] = []
        for cid, score in selected_pairs:
            idx = self.config.get_index(cid)
            if idx is None:
                continue
            entry = self.config.entries[idx]
            scored.append(
                ScoredCapsuleCandidate(
                    capsule=entry.capsule,
                    score=score,
                    proto_vec=self.config.proto_vecs[idx],
                    token_count=int(entry.token_count),
                    resolved_granularity=entry.resolved_granularity,
                    subsumed_child_ids=entry.subsumed_child_ids,
                    content_ngrams=entry.content_ngrams,
                    title_terms=self.config.auto_index.capsule_title_terms.get(
                        cid, frozenset()
                    ),
                    extra_query_terms=self.config.auto_index.capsule_subword_terms.get(
                        cid, frozenset()
                    ),
                )
            )
        return scored, sorted(set(boosted_ids)), sorted(set(idf_boosted_ids))

    def _clip_primary_to_budget(
        self,
        primary_ids: Sequence[str],
        *,
        max_k: int,
        max_tok: int,
    ) -> Tuple[List[str], int]:
        kept: List[str] = []
        used = 0
        for cid in primary_ids:
            if len(kept) >= max_k:
                break
            entry = self.config.get_entry(cid)
            if entry is None:
                continue
            tok = int(entry.token_count)
            if kept and used + tok > max_tok:
                continue
            kept.append(cid)
            used += tok
        return kept, used

    def route_turn(
        self,
        latest_user_text: str,
        hidden_window_by_layer: Optional[Mapping[int, np.ndarray]] = None,
        *,
        tokenizer: Optional[Any] = None,
        target_split_idx: Optional[int] = None,
        chat_turn_detected: bool = True,
        router_mode: Optional[str] = None,
        probe_layers_override: Optional[Sequence[int]] = None,
        absorption_mode: Optional[str] = None,
        one_hop_mode: Optional[str] = None,
        slot_format: Optional[str] = None,
        active_persona: Optional[str] = None,
        current_stage: Optional[int] = None,
        max_active_capsules: Optional[int] = None,
        max_total_capsule_tokens: Optional[int] = None,
        force_capsule_ids: Optional[Sequence[str]] = None,
        update_state: bool = True,
    ) -> Dict[str, Any]:
        """Execute the 5-stage routing pipeline and return unified route + telemetry + explain dict."""
        t_start = time.perf_counter()
        assert self.config.auto_index is not None

        user_txt = str(latest_user_text or "").strip()
        eff_router = str(router_mode or self.config.default_router_mode).strip()
        eff_abs = str(absorption_mode or self.config.absorption_policy.mode).strip()
        eff_hop = str(one_hop_mode or self.config.one_hop_policy.mode).strip()
        eff_fmt = str(slot_format or self.config.slot_format).strip()
        eff_max_k = max(
            1,
            int(
                max_active_capsules
                if max_active_capsules is not None
                else self.config.absorption_policy.max_active_capsules
            ),
        )
        eff_max_tok = max(
            24,
            int(
                max_total_capsule_tokens
                if max_total_capsule_tokens is not None
                else self.config.absorption_policy.max_total_capsule_tokens
            ),
        )

        is_interrog = detect_interrogative_mood(user_txt)
        active_layers, transform_mode, use_views, use_dual_world = self.resolve_router_config(
            eff_router, probe_layers_override
        )
        titles_by_id = self.config._titles_by_id

        pool_ids: List[str] = []
        co_pulled_ids: List[str] = []
        title_exact_boosted_ids: List[str] = []
        idf_boosted_ids: List[str] = []
        sem_scores: Dict[str, float] = {}
        sim_deadzone = 0.35

        if force_capsule_ids is not None:
            valid_forced = [
                cid for cid in force_capsule_ids if self.config.get_entry(cid) is not None
            ]
            pool_ids = list(valid_forced)
            primary_ids, _ = self._clip_primary_to_budget(
                valid_forced, max_k=eff_max_k, max_tok=eff_max_tok
            )
            final_ids = list(primary_ids)
            followed_ids: List[str] = []
            world_z, world_prob = 5.0, 1.0
            matched_terms: List[str] = []
            abs_audit: Dict[str, Any] = {"mode": "forced", "selected_ids": primary_ids}
            hop_audit: Dict[str, Any] = {
                "mode": "forced",
                "followed_ids": [],
                "candidate_mentions": [],
                "scan_latency_ms": 0.0,
                "added_tokens": 0,
                "depth_reached": 0,
                "avalanche_overflow": False,
                "budget_clipped": False,
            }
            focus_audit: Dict[str, Any] = {"action": "forced", "active_capsule_ids": primary_ids}
            short_reason: Optional[str] = None
        else:
            is_tech_cue = bool(_TECH_VETO_RE.search(user_txt))
            matched_terms, indexed_cids = self.config.auto_index.lookup_query_candidates(user_txt)

            # Stage 1: Stage/Persona filter + Equal-Footed Pooling + Fix #3 Co-Pull
            pool_ids = [
                cid
                for cid in indexed_cids
                if (e := self.config.get_entry(cid)) is not None
                and e.capsule.matches_stage(current_stage)
                and e.capsule.is_visible_for_persona(active_persona)
            ]
            pool_ids, co_pulled_ids = self._apply_copull(
                pool_ids, active_persona=active_persona, current_stage=current_stage
            )

            primary_ids = []
            abs_audit = {}
            short_reason = None
            is_veto = False
            q_by_layer: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

            # O(1) short-circuit on pure tech veto with no lexical hits
            if not pool_ids and is_tech_cue:
                world_z, world_prob = -5.0, 0.0
                is_veto = True
                short_reason = "tech_veto"
            else:
                # Stage 2: Dual-Mood De-biasing + Vectorized Woodbury Fisher World Gate
                world_z, world_prob, sim_deadzone, q_by_layer = (
                    self._compute_world_gate_and_query_vecs(
                        hidden_window_by_layer or {},
                        is_interrogative=is_interrog,
                        active_layers=active_layers,
                        transform_mode=transform_mode,
                        use_dual_world=use_dual_world,
                    )
                )
                exact_title_hits = self.config.auto_index.match_exact_canonical_titles(user_txt)

                if pool_ids:
                    pool_indices = [
                        idx for cid in pool_ids if (idx := self.config.get_index(cid)) is not None
                    ]
                    sem_scores.update(
                        self._score_indices_vectorized(
                            q_by_layer,
                            pool_indices,
                            use_views=use_views,
                            use_dual_world=use_dual_world,
                        )
                    )
                    best_pool_sem = max((sem_scores.get(cid, 0.0) for cid in pool_ids), default=0.0)
                    in_active_anaphora_ctx = (
                        bool(self.focus_sm.slots)
                        and self.focus_sm.has_anaphora(user_txt)
                        and (not is_tech_cue)
                    )
                    eff_world_prob_min = 0.35 if in_active_anaphora_ctx else 0.50
                    world_ok = (world_prob >= eff_world_prob_min) and (
                        best_pool_sem >= sim_deadzone
                    )
                    if is_tech_cue and world_prob < 0.78:
                        world_ok = False

                    if world_ok:
                        # Stage 3: Fix #2b Exact Title Boost + Task #038 IDF Specificity Bonus
                        # + Three-Stage DynamicCapsuleAbsorber with low-DF MMR coverage exemption
                        scored_cands, title_exact_boosted_ids, idf_boosted_ids = (
                            self._build_scored_candidates(
                                pool_ids,
                                sem_scores,
                                exact_title_hits=exact_title_hits,
                                max_k=eff_max_k,
                                active_persona=active_persona,
                                query_text=user_txt,
                                matched_terms=matched_terms,
                            )
                        )
                        abs_audit = self.absorber.select(
                            scored_cands,
                            active_persona=active_persona,
                            mode_override=eff_abs,
                            max_active_override=eff_max_k,
                            max_tokens_override=eff_max_tok,
                            user_text=user_txt,
                            low_df_terms=self.config.auto_index.low_df_terms,
                        )
                        primary_ids = list(abs_audit["selected_ids"])
                    else:
                        is_veto = True
                        short_reason = "world_fisher_secular_reject"
                else:
                    # Global semantic fallback when no lexical term hit and not anaphora carryover
                    if (
                        world_prob >= 0.65
                        and q_by_layer
                        and not (self.focus_sm.has_anaphora(user_txt) and self.focus_sm.slots)
                    ):
                        eligible_indices = [
                            i
                            for i, e in enumerate(self.config.entries)
                            if e.capsule.matches_stage(current_stage)
                            and e.capsule.is_visible_for_persona(active_persona)
                        ]
                        cand_global_indices = self._prefilter_global_top_indices(
                            q_by_layer,
                            eligible_indices,
                            use_views=use_views,
                            use_dual_world=use_dual_world,
                            top_n=64,
                        )
                        sem_scores.update(
                            self._score_indices_vectorized(
                                q_by_layer,
                                cand_global_indices,
                                use_views=use_views,
                                use_dual_world=use_dual_world,
                            )
                        )
                        best_all_sem = max(sem_scores.values(), default=0.0)
                        if best_all_sem >= sim_deadzone + 0.10:
                            top_global_ids = sorted(
                                sem_scores.keys(), key=lambda c: -float(sem_scores[c])
                            )[: max(eff_max_k + 2, 4)]
                            top_global_ids, extra_co = self._apply_copull(
                                top_global_ids,
                                active_persona=active_persona,
                                current_stage=current_stage,
                            )
                            if extra_co:
                                co_pulled_ids = sorted(set(co_pulled_ids) | set(extra_co))
                                extra_indices = [
                                    idx
                                    for cid in extra_co
                                    if (idx := self.config.get_index(cid)) is not None
                                ]
                                sem_scores.update(
                                    self._score_indices_vectorized(
                                        q_by_layer,
                                        extra_indices,
                                        use_views=use_views,
                                        use_dual_world=use_dual_world,
                                    )
                                )
                            scored_cands, title_exact_boosted_ids, idf_boosted_ids = (
                                self._build_scored_candidates(
                                    top_global_ids,
                                    sem_scores,
                                    exact_title_hits=exact_title_hits,
                                    max_k=eff_max_k,
                                    active_persona=active_persona,
                                    query_text=user_txt,
                                    matched_terms=matched_terms,
                                )
                            )
                            abs_audit = self.absorber.select(
                                scored_cands,
                                active_persona=active_persona,
                                mode_override=eff_abs,
                                max_active_override=eff_max_k,
                                max_tokens_override=eff_max_tok,
                                user_text=user_txt,
                                low_df_terms=self.config.auto_index.low_df_terms,
                            )
                            primary_ids = list(abs_audit["selected_ids"])
                        else:
                            short_reason = "no_candidate_match"
                    else:
                        short_reason = "no_candidate_match"

            # Stage 5a: Multi-slot focus state machine (carryover + 1-turn flush)
            if update_state:
                focus_audit = self.focus_sm.step(
                    user_txt,
                    primary_ids,
                    titles_by_id=titles_by_id,
                    is_tech_or_secular_veto=is_veto,
                )
                if not primary_ids and focus_audit.get("active_capsule_ids"):
                    carried_elig = [
                        cid
                        for cid in focus_audit["active_capsule_ids"]
                        if (e := self.config.get_entry(cid)) is not None
                        and e.capsule.matches_stage(current_stage)
                        and e.capsule.is_visible_for_persona(active_persona)
                    ]
                    primary_ids = carried_elig
                    short_reason = None
            else:
                focus_audit = {"action": "stateless", "active_capsule_ids": list(primary_ids)}

            # Fix #1: Enforce strict Primary budget first, then bound 1-Hop strictly inside remaining budget
            primary_ids, used_primary_tok = self._clip_primary_to_budget(
                primary_ids, max_k=eff_max_k, max_tok=eff_max_tok
            )
            remaining_slots = max(0, eff_max_k - len(primary_ids))
            remaining_tokens = max(0, eff_max_tok - used_primary_tok)

            # Stage 4: Bounded `< 0.1ms` 1-Hop (`semantic_gated_1hop`, zero NLL veto)
            primary_caps = [
                e.capsule
                for cid in primary_ids
                if (e := self.config.get_entry(cid)) is not None
            ]
            if primary_caps:
                # Score any unscored 1-hop mention targets cleanly via vectorized subset GEMM
                if eff_hop != "no_hop" and remaining_slots > 0 and remaining_tokens > 0 and q_by_layer:
                    pre_mentions = self.config.auto_index.scan_1hop_mentions(
                        "\n".join(c.text for c in primary_caps),
                        exclude_capsule_ids=set(primary_ids),
                    )
                    unscored_hop_indices = [
                        idx
                        for _t, targs in pre_mentions
                        for cid in targs
                        if cid not in sem_scores
                        and (idx := self.config.get_index(cid)) is not None
                    ]
                    if unscored_hop_indices:
                        sem_scores.update(
                            self._score_indices_vectorized(
                                q_by_layer,
                                unscored_hop_indices,
                                use_views=use_views,
                                use_dual_world=use_dual_world,
                            )
                        )

                overridden_for_hop = (
                    abs_audit.get("overridden_objective_ids") or ()
                    if isinstance(abs_audit, Mapping)
                    else ()
                )
                hop_audit = self.follower.follow(
                    primary_caps,
                    self.config.auto_index,
                    capsule_lookup=self.config._capsule_by_id,
                    semantic_scores=sem_scores,
                    token_counts=self.config._token_counts_by_id,
                    current_stage=current_stage,
                    active_persona=active_persona,
                    mode_override=eff_hop,
                    remaining_slots=remaining_slots,
                    remaining_token_budget=remaining_tokens,
                    exclude_terms=matched_terms,
                    exclude_capsule_ids=overridden_for_hop,
                    user_text=user_txt,
                )
                followed_ids = list(hop_audit["followed_ids"])
            else:
                hop_audit = {
                    "mode": eff_hop,
                    "followed_ids": [],
                    "candidate_mentions": [],
                    "scan_latency_ms": 0.0,
                    "added_tokens": 0,
                    "depth_reached": 0,
                    "avalanche_overflow": False,
                    "budget_clipped": False,
                }
                followed_ids = []

            final_ids = list(primary_ids) + [
                cid for cid in followed_ids if cid not in primary_ids
            ]
            # Final defensive hard cap invariant: never exceed eff_max_k or eff_max_tok
            final_ids, _ = self._clip_primary_to_budget(
                final_ids, max_k=eff_max_k, max_tok=eff_max_tok
            )
            primary_set = set(primary_ids)
            followed_ids = [cid for cid in final_ids if cid not in primary_set]

        # Stage 5b: `structured_slot_lines` Formatting, Tokenization & Afterglow Impulses
        final_caps = [
            e.capsule for cid in final_ids if (e := self.config.get_entry(cid)) is not None
        ]
        capsule_text = format_multicapsule_text(final_caps, slot_format=eff_fmt)
        cap_tok_ids: List[int] = []
        if capsule_text and tokenizer is not None:
            cap_tok_ids = _encode_bounded_capsule_ids(
                tokenizer, capsule_text, max_tokens=eff_max_tok
            )

        est_total_tokens = sum(
            int(e.token_count)
            for cid in final_ids
            if (e := self.config.get_entry(cid)) is not None
        )
        impulses: Dict[str, float] = {}
        for cap in final_caps:
            for ch, val in cap.afterglow_impulse.items():
                impulses[ch] = max(float(impulses.get(ch, 0.0)), float(val))

        if tokenizer is not None:
            capsule_active = bool(len(cap_tok_ids) > 0 and target_split_idx is not None)
        else:
            capsule_active = bool(len(final_caps) > 0 and (target_split_idx is None or target_split_idx >= 0))

        latency_ms = float((time.perf_counter() - t_start) * 1000.0)
        eff_short_reason = "" if capsule_active else str(short_reason or "no_active_capsules")

        focus_slots_map = (
            dict(focus_audit.get("slot_salience") or {})
            if isinstance(focus_audit, Mapping)
            else {}
        )
        overridden_obj_ids = (
            list(abs_audit.get("overridden_objective_ids") or ())
            if isinstance(abs_audit, Mapping)
            else []
        )
        suppressed_ov_ids = (
            list(abs_audit.get("suppressed_overview_ids") or ())
            if isinstance(abs_audit, Mapping)
            else []
        )
        absorbed_ch_ids = (
            list(abs_audit.get("absorbed_child_ids") or ())
            if isinstance(abs_audit, Mapping)
            else []
        )
        absorbed_dup_ids = (
            list(abs_audit.get("absorbed_duplicate_ids") or ())
            if isinstance(abs_audit, Mapping)
            else []
        )
        mmr_coverage_exempt_ids = (
            list(abs_audit.get("mmr_coverage_exempt_ids") or ())
            if isinstance(abs_audit, Mapping)
            else []
        )

        tel = default_concept_atlas_telemetry(enabled=True)
        tel.update(
            {
                "chat_turn_detected": bool(chat_turn_detected),
                "router_mode": eff_router,
                "one_hop_mode": eff_hop,
                "active_layers": [int(l) for l in active_layers],
                "slot_format": eff_fmt,
                "world_prob": float(world_prob),
                "world_z": float(world_z),
                "sim_deadzone": float(sim_deadzone),
                "is_interrogative": bool(is_interrog),
                "matched_terms": list(matched_terms),
                "pool_ids": list(pool_ids),
                "co_pulled_ids": list(co_pulled_ids),
                "title_exact_boosted_ids": list(title_exact_boosted_ids),
                "idf_boosted_ids": list(idf_boosted_ids),
                "mmr_coverage_exempt_ids": mmr_coverage_exempt_ids,
                "overridden_objective_ids": overridden_obj_ids,
                "suppressed_overview_ids": suppressed_ov_ids,
                "absorbed_child_ids": absorbed_ch_ids,
                "absorbed_duplicate_ids": absorbed_dup_ids,
                "selected_primary_ids": list(primary_ids),
                "followed_1hop_ids": list(followed_ids),
                "final_capsule_ids": list(final_ids),
                "focus_slots": focus_slots_map,
                "stage": int(current_stage) if current_stage is not None else None,
                "active_persona": str(active_persona).strip() if active_persona else None,
                "capsule_active": bool(capsule_active),
                "capsule_text": capsule_text if capsule_active else "",
                "capsule_num_tokens": len(cap_tok_ids) if tokenizer is not None else est_total_tokens,
                "max_active_capsules": int(eff_max_k),
                "max_total_capsule_tokens": int(eff_max_tok),
                "fade_start_step": self.config.fade_schedule.fade_start_step,
                "fade_capsule": False,
                "short_circuited": not capsule_active,
                "short_circuit_reason": eff_short_reason,
                "probe_forward_layers": [int(l) for l in active_layers],
                "afterglow_impulses": dict(impulses),
                "focus_action": str(focus_audit.get("action", "idle")),
                "latency_ms": latency_ms,
            }
        )

        explain = {
            "latency_ms": latency_ms,
            "router_mode": eff_router,
            "one_hop_mode": eff_hop,
            "active_layers": [int(l) for l in active_layers],
            "world_z": float(world_z),
            "world_prob": float(world_prob),
            "sim_deadzone": float(sim_deadzone),
            "is_interrogative": bool(is_interrog),
            "matched_terms": list(matched_terms),
            "pool_ids": list(pool_ids),
            "co_pulled_ids": list(co_pulled_ids),
            "title_exact_boosted_ids": list(title_exact_boosted_ids),
            "idf_boosted_ids": list(idf_boosted_ids),
            "mmr_coverage_exempt_ids": mmr_coverage_exempt_ids,
            "overridden_objective_ids": overridden_obj_ids,
            "suppressed_overview_ids": suppressed_ov_ids,
            "absorbed_child_ids": absorbed_ch_ids,
            "absorbed_duplicate_ids": absorbed_dup_ids,
            "focus_slots": focus_slots_map,
            "absorption_audit": abs_audit,
            "one_hop_audit": hop_audit,
            "focus_audit": focus_audit,
            "afterglow_impulses": dict(impulses),
            "total_capsule_tokens_est": int(est_total_tokens),
            "max_active_capsules": int(eff_max_k),
            "max_total_capsule_tokens": int(eff_max_tok),
        }

        return {
            "enabled": True,
            "engine": CONCEPT_ATLAS_V2_FORMAT_ID,
            "active": bool(final_caps),
            "chat_turn_detected": bool(chat_turn_detected),
            "target_split_idx": target_split_idx,
            "capsule_active": bool(capsule_active),
            "capsule_text": capsule_text if capsule_active else "",
            "capsule_token_ids": cap_tok_ids if capsule_active else [],
            "k_cap": len(cap_tok_ids) if capsule_active else 0,
            "capsule_tokens": len(cap_tok_ids) if tokenizer is not None else est_total_tokens,
            "fade_start_step": self.config.fade_schedule.fade_start_step,
            "fade_biases": tuple(float(b) for b in self.config.fade_schedule.fade_biases),
            "fade_capsule": False,
            "short_circuited": not capsule_active,
            "short_circuit_reason": eff_short_reason,
            "probe_forward_layers": [int(l) for l in active_layers],
            "latest_user_text": user_txt,
            "router_mode": eff_router,
            "active_layers": [int(l) for l in active_layers],
            "slot_format": eff_fmt,
            "selected_primary_ids": list(primary_ids),
            "followed_1hop_ids": list(followed_ids),
            "final_capsule_ids": list(final_ids),
            "world_prob": float(world_prob),
            "world_z": float(world_z),
            "sim_deadzone": float(sim_deadzone),
            "is_interrogative": bool(is_interrog),
            "matched_terms": list(matched_terms),
            "co_pulled_ids": list(co_pulled_ids),
            "title_exact_boosted_ids": list(title_exact_boosted_ids),
            "idf_boosted_ids": list(idf_boosted_ids),
            "mmr_coverage_exempt_ids": mmr_coverage_exempt_ids,
            "absorption_audit": abs_audit,
            "one_hop_audit": hop_audit,
            "focus_audit": focus_audit,
            "afterglow_impulses": dict(impulses),
            "latency_ms": latency_ms,
            "explain": explain,
            "telemetry": tel,
        }


# ---------------------------------------------------------------------------
# Backend Probe Bridge Helpers (Symmetric across MLXBackend & TorchBackend)
# ---------------------------------------------------------------------------


def _make_concept_atlas_short_route(
    *,
    enabled: bool,
    chat_turn_detected: bool = False,
    target_split_idx: Optional[int] = None,
    stage: Optional[int] = None,
    active_persona: Optional[str] = None,
    fade_schedule: Optional[GearboxFadeSchedule] = None,
    short_circuit_reason: str = "",
) -> Dict[str, Any]:
    fs = fade_schedule or GearboxFadeSchedule(fade_start_step=None)
    tel = default_concept_atlas_telemetry(enabled=enabled)
    tel["chat_turn_detected"] = bool(chat_turn_detected)
    tel["stage"] = int(stage) if stage is not None else None
    tel["active_persona"] = str(active_persona).strip() if active_persona else None
    tel["fade_start_step"] = fs.fade_start_step
    tel["fade_capsule"] = False
    tel["short_circuited"] = True
    tel["short_circuit_reason"] = str(short_circuit_reason)
    return {
        "enabled": bool(enabled),
        "engine": CONCEPT_ATLAS_V2_FORMAT_ID,
        "active": False,
        "chat_turn_detected": bool(chat_turn_detected),
        "target_split_idx": target_split_idx,
        "capsule_active": False,
        "capsule_text": "",
        "capsule_token_ids": [],
        "k_cap": 0,
        "capsule_tokens": 0,
        "fade_start_step": fs.fade_start_step,
        "fade_biases": tuple(float(b) for b in fs.fade_biases),
        "fade_capsule": False,
        "short_circuited": True,
        "short_circuit_reason": str(short_circuit_reason),
        "probe_forward_layers": [],
        "selected_primary_ids": [],
        "followed_1hop_ids": [],
        "final_capsule_ids": [],
        "co_pulled_ids": [],
        "title_exact_boosted_ids": [],
        "idf_boosted_ids": [],
        "mmr_coverage_exempt_ids": [],
        "afterglow_impulses": {},
        "explain": {"short_circuit_reason": str(short_circuit_reason)},
        "telemetry": tel,
    }


def _decode_latest_user_text_from_ids(
    tokenizer: Optional[Any],
    ids_list: List[int],
    role_ids: Optional[Dict[str, Any]],
) -> str:
    if tokenizer is None or not hasattr(tokenizer, "decode"):
        return ""
    bounds = _find_latest_user_turn_bounds(ids_list, role_ids)
    user_ids_slice = ids_list[bounds[1] : bounds[2]] if bounds is not None else ids_list
    try:
        return str(tokenizer.decode(user_ids_slice, skip_special_tokens=True) or "")
    except Exception:
        return ""


def prepare_concept_atlas_probe_context(
    tokenizer: Optional[Any],
    token_ids: Sequence[int],
    config: "CartridgeRuntimeConfig",
    router: ConceptAtlasV2Router,
    *,
    prompt_text: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Prepare pre-generation read-only Slot 4 Concepts v2 probe context for `MLXBackend` / `TorchBackend`.
    Performs O(1) short-circuiting on non-chat bare prompts (protecting WMT21 PPL) and pure tech
    queries with no indexed candidates (still flushing focus slots cleanly).
    """
    atlas = getattr(config, "concept_atlas", None)
    atlas_enabled = bool(getattr(config, "concept_atlas_enabled", True))
    if atlas is None or not atlas_enabled:
        return None, _make_concept_atlas_short_route(
            enabled=False, short_circuit_reason="concept_atlas_disabled"
        )

    ids_list = [int(t) for t in token_ids]
    role_ids = resolve_chat_role_token_ids(tokenizer)
    split_idx = find_assistant_header_index(ids_list, role_ids)
    chat_detected = (split_idx is not None) or has_chat_turn_marker(ids_list, role_ids)
    eff_stage = getattr(config, "concept_stage", None)
    eff_persona = getattr(config, "concept_persona", None)

    if len(ids_list) <= 1:
        return None, _make_concept_atlas_short_route(
            enabled=True,
            chat_turn_detected=chat_detected,
            stage=eff_stage,
            active_persona=eff_persona,
            fade_schedule=atlas.fade_schedule,
            short_circuit_reason="empty_or_single_token",
        )

    if atlas.require_chat_turn and split_idx is None:
        return None, _make_concept_atlas_short_route(
            enabled=True,
            chat_turn_detected=chat_detected,
            stage=eff_stage,
            active_persona=eff_persona,
            fade_schedule=atlas.fade_schedule,
            short_circuit_reason="missing_assistant_header",
        )

    if prompt_text is not None:
        user_text = extract_latest_user_text(prompt_text)
    else:
        user_text = _decode_latest_user_text_from_ids(tokenizer, ids_list, role_ids)

    # Pure O(1) tech-veto short-circuit (0 forward passes, still flushes focus state)
    assert atlas.auto_index is not None
    _, indexed_cids = atlas.auto_index.lookup_query_candidates(user_text)
    has_elig_hit = any(
        (e := atlas.get_entry(cid)) is not None
        and e.capsule.matches_stage(eff_stage)
        and e.capsule.is_visible_for_persona(eff_persona)
        for cid in indexed_cids
    )
    if (not has_elig_hit) and bool(_TECH_VETO_RE.search(user_text)):
        route = router.route_turn(
            user_text,
            hidden_window_by_layer={},
            tokenizer=tokenizer,
            target_split_idx=split_idx,
            chat_turn_detected=chat_detected,
            router_mode=getattr(config, "concept_router_mode", None),
            one_hop_mode=getattr(config, "concept_1hop_mode", None),
            active_persona=eff_persona,
            current_stage=eff_stage,
            max_active_capsules=getattr(config, "concept_max_active", None),
            max_total_capsule_tokens=getattr(config, "concept_max_tokens", None),
            update_state=True,
        )
        route["probe_forward_layers"] = []
        if isinstance(route.get("telemetry"), dict):
            route["telemetry"]["probe_forward_layers"] = []
        return None, route

    probe_ids = extract_latest_user_probe_ids(ids_list, role_ids) or ids_list
    req_layers = list(
        router.resolve_active_layers(router_mode=getattr(config, "concept_router_mode", None))
    )
    ctx: Dict[str, Any] = {
        "atlas": atlas,
        "router": router,
        "user_text": user_text,
        "probe_ids": probe_ids,
        "role_ids": role_ids,
        "split_idx": split_idx,
        "chat_detected": chat_detected,
        "required_layers": req_layers,
    }
    return ctx, {}


def finalize_concept_atlas_route(
    probe_ctx: Dict[str, Any],
    hidden_by_layer: Mapping[int, np.ndarray],
    config: "CartridgeRuntimeConfig",
    *,
    tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Extract latest-user hidden windows (skipping `[0, 1]` BOS sinks via `locate_latest_user_window`),
    invoke `ConceptAtlasV2Router.route_turn`, and return unified route dict.
    """
    atlas: ConceptAtlasV2Config = probe_ctx["atlas"]
    router: ConceptAtlasV2Router = probe_ctx["router"]
    role_ids: Dict[str, Any] = probe_ctx["role_ids"]
    probe_ids: List[int] = probe_ctx["probe_ids"]

    merged_special: Set[int] = set(getattr(config, "special_token_ids", set()) or set())
    merged_special.update(role_ids.get("special_ids") or set())

    win_by_layer: Dict[int, np.ndarray] = {}
    for lyr in probe_ctx["required_layers"]:
        h_layer = hidden_by_layer.get(int(lyr))
        if h_layer is None:
            continue
        h_arr = np.asarray(h_layer, dtype=np.float32)
        if h_arr.ndim == 3:
            h_arr = h_arr[0]
        if h_arr.ndim != 2 or h_arr.shape[0] == 0:
            continue
        _, _, win_mask = locate_latest_user_window(
            probe_ids,
            seq_len=int(h_arr.shape[0]),
            latest_turn_window_tokens=int(atlas.latest_turn_window_tokens),
            skip_prefix_positions=int(atlas.skip_prefix_positions),
            role_ids=role_ids,
            special_token_ids=merged_special,
        )
        if np.any(win_mask):
            win_by_layer[int(lyr)] = np.ascontiguousarray(h_arr[win_mask], dtype=np.float32)

    return router.route_turn(
        probe_ctx["user_text"],
        win_by_layer,
        tokenizer=tokenizer,
        target_split_idx=probe_ctx["split_idx"],
        chat_turn_detected=bool(probe_ctx["chat_detected"]),
        router_mode=getattr(config, "concept_router_mode", None),
        one_hop_mode=getattr(config, "concept_1hop_mode", None),
        active_persona=getattr(config, "concept_persona", None),
        current_stage=getattr(config, "concept_stage", None),
        max_active_capsules=getattr(config, "concept_max_active", None),
        max_total_capsule_tokens=getattr(config, "concept_max_tokens", None),
        update_state=True,
    )


__all__ = [
    "CONCEPT_ATLAS_V2_FORMAT_ID",
    "CONCEPT_ATLAS_V2_PACKED_LAYOUT",
    "DEFAULT_CONCEPT_V2_FUSION_LAYERS",
    "DEFAULT_CONCEPT_V2_PROBE_LAYERS",
    "LEGAL_CONCEPT_V2_ABSORPTION_MODES",
    "LEGAL_CONCEPT_V2_ONE_HOP_MODES",
    "LEGAL_CONCEPT_V2_ROUTER_MODES",
    "LEGAL_CONCEPT_V2_SLOT_FORMATS",
    "UNIVERSAL_GENERIC_SECULAR_NEGATIVES",
    "UNIVERSAL_NEUTRAL_MOOD_PAIRS",
    "AutoTermIndex",
    "CompiledCapsuleMeta",
    "ConceptAtlasV2Config",
    "ConceptAtlasV2Router",
    "DynamicAbsorptionPolicy",
    "DynamicCapsuleAbsorber",
    "FocusSlotV2",
    "MoodCalibrationBank",
    "MultiSlotFocusPolicy",
    "MultiSlotFocusStateMachine",
    "OneHopEntityFollower",
    "OneHopFollowPolicy",
    "ScoredCapsuleCandidate",
    "_AhoCorasickMatcher",
    "default_concept_atlas_telemetry",
    "detect_interrogative_mood",
    "discover_overview_subsumed_children",
    "export_concept_atlas_v2_manifest_section",
    "finalize_concept_atlas_route",
    "fit_woodbury_fisher_direction",
    "format_multicapsule_text",
    "generate_mechanical_title_views",
    "load_concept_atlas_v2_safetensors",
    "merge_concept_atlas_v2_configs",
    "prepare_concept_atlas_probe_context",
    "save_concept_atlas_v2_safetensors",
    "split_capsule_sentences",
    "validate_concept_atlas_v2_charter",
]
