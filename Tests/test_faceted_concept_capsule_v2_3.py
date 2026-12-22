"""
Unit Tests for Cartridge v2.3: Compound Concept Prism Facets & Turn-Local Ephemeral Micro-Capsules (#018).

Covers:
  1. Validation & Guardrails: 4-bit rejection, `apply_b_dec_to_input` branching (`False` vs `True`),
     disjoint `B_j ∩ B_k == ∅` guard across sibling `Type-EF` facets, `Type-EE` alias validation,
     `.safetensors` + `_config.json` + header metadata fallback round-trip, `manifest.json["concepts"]`
     & `export_composed_cartridge` backward compatibility.
  2. Lexical & Sensor Logic: `match_entity_aliases` (`"George"` vs `"Georgia"`/`"Georgetown"`),
     `fit_projected_ista_nonneg` + `compile_faceted_concept_pack` on toy model (`00/10/01` == `0.0000`,
     `11_k` separated), `Type-EE` same-turn (0 forward passes) vs cross-turn dormancy, `stage_range`
     blocking (`stage=4` vs `stage=7`, timeline shield never firing on `10`).
  3. Dual-Backend `< 1e-5` Parity (`TorchBackend` vs `MLXBackend` vs NumPy Attention+KVCache reference):
     - `[Gearbox p_soft (16), Capsule (24 tok)]` joint splice & capsule-only splice,
     - Chunked prefill across the `[p_soft, capsule]` boundary,
     - 4-step `t >= 64` fade over the combined `[Gearbox, Capsule]` span,
     - `fp16` + `torch.bool` mask zero-NaN,
     - 5-slot (`LayerSaeSlice` + `logic_prompt` + `SynapticBridgeItem` + `Gearbox` + `FacetedConcepts`)
       coexistence (zero bridge false-trigger from capsule tokens & single shared partial probe pass).
  4. O(1) Short-Circuit & 3-Turn Zero-Leakage:
     - Non-entity corpus `ppl_ratio == 1.0000` (`max_abs_diff == 0.0`, 0 forward probe passes),
     - 3-turn chat simulation (Turn 1 entity+facet hit -> Turn 2 Python `asyncio` -> Turn 3 weather:
       exact `0.0` diff vs clean baseline on Turns 2 & 3).
  5. `play.py` CLI & `CartridgePlayer` `/concepts` REPL tests.
"""

import importlib.util
import io
import json
import math
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from typing import Dict, List, Tuple
from unittest.mock import patch

import numpy as np

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pipeline.faceted_concepts as faceted_concepts_mod  # noqa: E402
from pipeline.backends import (  # noqa: E402
    FACETED_CONCEPTS_FORMAT_ID,
    GEARBOX_CLUTCH_FORMAT_ID,
    CartridgeRuntimeConfig,
    ConceptEntityCore,
    ConceptFacetItem,
    FacetedConceptConfig,
    GearboxDialSlice,
    GearboxFadeSchedule,
    GearboxGearEntry,
    GearboxRuntimeConfig,
    GearboxTrackConfig,
    LayerSaeSlice,
    SynapticBridgeItem,
    create_backend,
    export_composed_cartridge,
    find_assistant_header_index,
    load_cartridge_bundle,
    load_faceted_concepts_safetensors,
    match_entity_aliases,
    resolve_chat_role_token_ids,
    save_faceted_concepts_safetensors,
)
from pipeline.faceted_concepts import (  # noqa: E402
    FacetProbeRecipe,
    compile_faceted_concept_pack,
    fit_projected_ista_nonneg,
)
from pipeline.libs.sae_loader import PretrainedSAE  # noqa: E402
from play import CartridgePlayer, build_arg_parser  # noqa: E402


GEORGE_WEASLEY_400_CHAR_LOREBOOK = (
    "乔治·韦斯莱生于魔法界纯血韦斯莱家族，与双胞胎兄弟弗雷德红发雀斑、默契十足、性格顽皮。"
    "两人在霍格沃茨格兰芬多担任魁地奇击球手，早年盗走活点地图并在三年级时大方赠予哈利·波特。"
    "五年级时他们发明肉色细线状伸缩耳偷听凤凰社密谈，又研制逃课糖果与各色恶作剧道具，"
    "在乌姆里奇高压统治下骑扫帚冲出城堡礼堂，于对角巷93号创立生意红火的“韦斯莱魔法把戏坊”。"
    "在“七个波特”空中护送战中，斯内普原想击退食死徒追兵却在混乱高空误伤乔治，"
    "西弗勒斯的黑魔法神锋无影（Sectumsempra）削去他的左耳，清醒后乔治仍豁达打趣自己“圣徒般漏风”。"
    "霍格沃茨大战中弗雷德不幸阵亡，痛失双生半身的乔治此后余生再也无法召唤出守护神，"
    "每一面镜子在他眼中都像映出亡弟的厄里斯魔镜。即便如此，他仍独自守着对角巷笑料店继续营业，"
    "将双胞胎昔日的欢笑、勇气与恶作剧火种延续下去，成为魔法世界里令人动容的传奇店主。"
)


def build_george_weasley_poc_spec() -> Tuple[Dict[str, ConceptEntityCore], List[FacetProbeRecipe]]:
    """
    Build the `George Weasley` Compound Concept Prism PoC entity core and 5 facet recipes:
      - 3 L15 Type-EF siblings (`george_joke_shop`, `george_war_grief`, `george_hogwarts_quidditch`)
      - 1 Type-EE dual-entity relation (`george_x_snape_ear`)
      - 1 L12 Type-EF facet (`george_extendable_ears`)
    """
    george_aliases = ["乔治·韦斯莱", "乔治", "George Weasley", "George"]
    entities = {
        "george_weasley": ConceptEntityCore(
            entity_id="george_weasley",
            anchor_aliases=george_aliases,
            core_capsule="乔治·韦斯莱，红发巫师双生子。",
            exclude_aliases=[
                "乔治·华盛顿",
                "George Washington",
                "乔治·奥威尔",
                "George Orwell",
                "King George",
                "乔治王",
            ],
        )
    }

    secular_10 = [
        "乔治·华盛顿在独立战争后主持制定了宪法框架。",
        "会计部门的新同事乔治正在核对第三季度的报销发票。",
        "乔治叔叔周末在自家后院修剪玫瑰花枝与草坪。",
        "Georgia's humid summer weather often brings afternoon thunderstorms.",
        "Georgetown University hosts an international policy symposium every autumn.",
        "Our neighbor George fixed the leaky kitchen faucet before dinner.",
        "King George signed the royal charter in the eighteenth century.",
        "乔治亚州亚特兰大的航班因为暴雨延误了两个小时。",
    ]

    neutral_00 = [
        "请用 Python asyncio 编写一个带超时的并发网页抓取器。",
        "今天北京晴转多云，午后微风，适合去公园散步。",
        "Explain the difference between TCP and UDP congestion control.",
        "番茄炒蛋需要先将鸡蛋滑炒盛出，再下番茄翻炒出汁。",
        "线性代数中正定矩阵的特征值全部严格大于零。",
        "请总结一下面向对象编程中组合优于继承的原因。",
    ]

    recipes = [
        FacetProbeRecipe(
            facet_id="george_joke_shop",
            entity_id="george_weasley",
            facet_type="type_ef",
            src_layer=15,
            anchor_aliases=george_aliases,
            stage_range=(5, 7),
            capsule_text="与弗雷德在对角巷开魔法把戏坊，专研速效逃课糖与搞笑整蛊道具。",
            priority=1.0,
            train_11=[
                "乔治在店里摆满会爆炸的玩具和糖果，准备开张做生意。",
                "乔治和弗雷德打算在对角巷租一间铺面，专门售卖恶作剧发明。",
                "乔治忙着给新研发的逃课糖果和烟花定价装盒。",
                "George spent all afternoon testing exploding candies for his new shop.",
                "乔治向顾客推销能够制造白日梦的魔药和搞笑玩意儿。",
                "George designed prank fireworks and trick wands for the busy storefront.",
                "乔治躲在柜台后面，笑着往糖果盒里塞会变色的金丝雀饼干。",
                "George joked with young customers while demonstrating nosebleed sweets and decoy gadgets.",
                "乔治把招牌挂上商业街九十三号门楣，准备迎接满屋子前来买笑料的学生。",
            ],
            train_01=[
                "街角那家整蛊玩具店里摆满了发条青蛙、假胡子和烟花礼盒。",
                "两个年轻人筹集创业资金，准备在商业街开一家创意礼品店。",
                "The novelty joke shop on the corner sells trick cushions and magic candy.",
                "店老板热情吆喝着各种会发出怪响的恶作剧糖果与整人礼盒。",
                "Customers crowded into the lively prank store to buy fireworks and trick sweets.",
            ],
            secular_10=secular_10,
            neutral_00=neutral_00,
            heldout_11=[
                "如果去参观乔治开的店铺，柜台上最抢手的商品会是什么？",
                "乔治为什么决定自己创业卖那些稀奇古怪的糖果和道具？",
            ],
        ),
        FacetProbeRecipe(
            facet_id="george_war_grief",
            entity_id="george_weasley",
            facet_type="type_ef",
            src_layer=15,
            anchor_aliases=george_aliases,
            stage_range=(7, 7),
            capsule_text="七波特战失左耳；弗雷德阵亡后快乐记忆皆系亡弟，余生无法召守护神。",
            priority=1.0,
            train_11=[
                "大战结束失去双胞胎兄弟后，乔治照镜子时总感到无比空虚。",
                "乔治在战后陷入沉重的丧亲悲痛，再也无法施展明亮的守护神咒。",
                "自那场惨烈战役失去至亲之后，乔治再也找不回往日的欢笑。",
                "After losing his twin brother in the battle, George could never cast a Patronus again.",
                "战后乔治独自守着冷清的屋子，哪怕面对镜子也只觉得缺了一半灵魂。",
                "George grieved quietly after the war, haunted by the empty silence of his twin's absence.",
                "每当试图回忆最幸福的时光，乔治脑海里浮现的却全是已故手足的影子，魔杖再难亮起银光。",
                "Because every joyful memory belonged to his late twin, George lost the power to summon a Patronus.",
                "战争夺走双生兄弟的另一半后，乔治陷入长久的创伤与沉默哀悼。",
                "夜深人静时乔治举起魔杖想念呼神护卫，却因失去手足而召不出银色守护神。",
                "谈及日后巫师大战降临时两兄弟的命运，乔治经历了断耳重伤与痛失手足的惨剧。",
                "战火平息多年后的夜晚，乔治独自拿起魔杖尝试施展守护神魔咒。",
                "倘若问起乔治和弗雷德日后在残酷战争中的命运遭遇，双胞胎终将面临断耳重创与生死永别。",
            ],
            train_01=[
                "战争夺走了无数亲友的生命，幸存者在废墟前久久无法释怀。",
                "痛失挚友的战士夜深人静时望着遗物默默流泪。",
                "The survivor stared into the mirror in deep mourning after the war.",
                "因为最珍贵的快乐回忆都已随亡故的亲人逝去，幸存者再难唤出守护神。",
                "Bereavement hollowed out every happy memory, leaving the mourning wizard unable to conjure light.",
            ],
            secular_10=secular_10,
            neutral_00=neutral_00,
            heldout_11=[
                "大战结束后，乔治面对人生最大的伤口和思念是如何度过的？",
                "经历战火与失去亲人之后，乔治的魔法能力留下了什么永久遗憾？",
            ],
        ),
        FacetProbeRecipe(
            facet_id="george_hogwarts_quidditch",
            entity_id="george_weasley",
            facet_type="type_ef",
            src_layer=15,
            anchor_aliases=george_aliases,
            stage_range=(1, 5),
            capsule_text="霍格沃茨格兰芬多魁地奇击球手，曾将活点地图赠予哈利·波特。",
            priority=0.95,
            train_11=[
                "乔治骑着扫帚挥舞球棒，在球场上拦截飞来的游走球。",
                "乔治偷偷拿出一张能显示城堡所有人行踪的旧羊皮纸地图交给哈利。",
                "在校队训练时，乔治负责挥棒击飞袭向找球手的重球。",
                "George swung his beater bat on the Quidditch pitch to guard the chasers.",
                "乔治在校队比赛前叮嘱队友注意高空风向和对方的犯规战术。",
                "George handed the secret castle parchment map to Harry before the holiday.",
                "红发少年扛着木质球棒飞上学院看台，准备在空中迎击失控的铁球。",
                "乔治在城堡秘道门口小声示范怎么念口令激活那张羊皮纸。",
                "George flew loops above the stadium hoops to protect the team captain from bludgers.",
                "在学院球场上，乔治和弗雷德同为击球手骑着扫帚默契配合拦截游走球。",
            ],
            train_01=[
                "校队比赛哨声响起，击球手骑着飞天扫帚在看台上方高速盘旋。",
                "这张泛黄的羊皮纸地图能实时标出整座城堡走廊里的脚步位置。",
                "The beater swung the wooden bat to deflect a fast iron ball during the match.",
                "骑着扫帚的学院球员在看台高空默契配合，挥棒击开飞袭的游走球。",
                "An enchanted parchment map revealed every secret passageway inside the ancient school.",
            ],
            secular_10=secular_10,
            neutral_00=neutral_00,
            heldout_11=[
                "在学校参加扫帚球赛时，乔治在球队里承担什么职责？",
                "乔治在三年级圣诞节前把哪件秘密探路宝贝送给了哈利？",
            ],
        ),
        FacetProbeRecipe(
            facet_id="george_x_snape_ear",
            entity_id="george_weasley",
            facet_type="type_ee",
            src_layer=15,
            anchor_aliases=george_aliases,
            secondary_aliases=["斯内普", "西弗勒斯", "Snape", "Severus"],
            stage_range=(7, 7),
            capsule_text="七波特战斯内普击偏食死徒时误用神锋无影削掉乔治左耳，醒后自嘲圣洁。",
            priority=1.2,
        ),
        FacetProbeRecipe(
            facet_id="george_extendable_ears",
            entity_id="george_weasley",
            facet_type="type_ef",
            src_layer=12,
            anchor_aliases=george_aliases,
            stage_range=(5, 7),
            capsule_text="发明肉色细线状伸缩耳，可将远端塞入门缝偷听凤凰社密谈。",
            priority=0.9,
            train_11=[
                "乔治把一根长长的肉色细线从门缝塞进去，想偷听楼下大人们的谈话。",
                "乔治用自己发明的窃听细绳沿着楼梯垂下去收集情报。",
                "乔治拿着一卷连接着耳朵形状软管的细线，在门口屏息监听声音。",
                "George dangled the flesh-colored listening cord down the stairwell to eavesdrop.",
                "George slipped the long rubber ear wire under the locked door to hear the secret meeting.",
                "乔治躲在走廊拐角，靠着塞进门底下的那根神奇细线偷听会议内容。",
                "乔治小心卷起那条长长的软管，一端贴着自己耳廓，另一端顺着台阶悄悄垂向厨房门缝。",
                "乔治用门缝里的肉色细绳偷听屋内成员讨论机密消息，还要提防被猫抓走。",
                "George pressed the skin-toned listening string against his ear while lowering the far end past the banister.",
            ],
            train_01=[
                "把一根柔软的细线顺着门缝塞进客厅，就能清晰听到远处的密谈声。",
                "他们趴在楼梯口，将窃听细绳慢慢放进一楼的会议室。",
                "A long flesh-colored eavesdropping string was lowered down the stairs to listen.",
                "只要把肉色软线悄悄塞进锁着的门底缝隙，远处的低语就能传到耳边。",
                "Sneaking a long flexible listening cord past the doorway let the teenagers overhear private adults.",
            ],
            secular_10=secular_10,
            neutral_00=neutral_00,
            heldout_11=[
                "乔治为了偷听楼下秘密会议，发明并使用了什么门缝窃听器？",
            ],
        ),
    ]
    return entities, recipes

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


class ToyChatByteTokenizer:
    """Deterministic ChatML UTF-8 byte tokenizer with special tokens & chat template."""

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
            if tid == self.newline_token_id:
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
    d_model: int = 16, num_layers: int = 3, vocab_size: int = 512, seed: int = 707
):
    rng = np.random.default_rng(seed)
    emb = rng.normal(0.0, 0.04, size=(vocab_size, d_model)).astype(np.float32)
    # Give specific byte markers strong directional signals for synthetic SAE facet compilation:
    # 'A' (65 -> 165): facet 1 signal on dim 0; 'B' (66 -> 166): facet 2 signal on dim 1;
    # 'S' (83 -> 183): secular signal on dim 2; 'N' (78 -> 178): neutral on dim 3.
    emb[100 + ord("A"), :] = 0.0
    emb[100 + ord("A"), 0] = 2.5
    emb[100 + ord("B"), :] = 0.0
    emb[100 + ord("B"), 1] = 2.5
    emb[100 + ord("S"), :] = 0.0
    emb[100 + ord("S"), 2] = 2.5
    emb[100 + ord("N"), :] = 0.0
    emb[100 + ord("N"), 3] = 1.5

    layers_w = []
    for _ in range(num_layers):
        wq = (0.12 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        wk = (0.12 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        wv = (0.12 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        wo = (0.12 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        w_mlp = (0.04 * rng.normal(size=(d_model, d_model))).astype(np.float32)
        layers_w.append({"wq": wq, "wk": wk, "wv": wv, "wo": wo, "w_mlp": w_mlp})
    return emb, layers_w


def _numpy_attn_kv_forward(
    emb: np.ndarray,
    layers_w,
    full_ids,
    *,
    p_soft: np.ndarray = None,
    p_soft_split_idx: int = None,
    ephemeral_kv_start: int = None,
    ephemeral_kv_end: int = None,
    decode_tokens=(),
    fade_schedule: GearboxFadeSchedule = None,
    dtype=np.float32,
):
    """Independent NumPy Attention+KVCache reference with [Gearbox p_soft, Capsule] fade."""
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
        return h @ emb.T

    kv_caches = [None] * len(layers_w)
    h_prefill = emb[full_ids].astype(np.float32)[None, :, :]
    if p_soft is not None and p_soft_split_idx is not None:
        h_prefill[:, p_soft_split_idx : p_soft_split_idx + p_soft.shape[0], :] = p_soft[None, :, :]
    prefill_logits = _run_step(h_prefill, kv_caches, step_attn_bias=None)

    dec_logits_list = []
    for step_idx, tok_id in enumerate(decode_tokens):
        kv_len = kv_caches[0][0].shape[1] + 1
        bias_arr = None
        if (
            ephemeral_kv_start is not None
            and ephemeral_kv_end is not None
            and fade_schedule is not None
        ):
            b_val = fade_schedule.bias_for_step(step_idx)
            if b_val < 0.0 and ephemeral_kv_end <= kv_len:
                bias_arr = np.zeros((1, 1, 1, kv_len), dtype=np.float32)
                bias_arr[..., ephemeral_kv_start:ephemeral_kv_end] = b_val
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

            q_len = q.shape[1]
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
            return self.o_proj(torch.matmul(probs, v_all))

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


def _make_synthetic_faceted_pack(
    *,
    d_model: int = 16,
    src_layer: int = 0,
    apply_b_dec: bool = False,
    fade_start_step: int | None = 64,
    fade_biases=(-2.0, -5.0, -10.0, -10000.0),
) -> FacetedConceptConfig:
    b_dec = np.full((d_model,), 0.2, dtype=np.float32) if apply_b_dec else None
    entities = {
        "george_weasley": ConceptEntityCore(
            entity_id="george_weasley",
            anchor_aliases=["乔治·韦斯莱", "乔治", "George Weasley", "George"],
            core_capsule="乔治·韦斯莱，红发巫师双生子。",
            exclude_aliases=["乔治·华盛顿", "George Washington"],
            core_token_ids=np.array([150, 151], dtype=np.int32),
        )
    }
    w_enc_joke = np.zeros((2, d_model), dtype=np.float32)
    w_enc_joke[0, 0] = 1.0
    w_enc_joke[1, 4] = 1.0

    w_enc_war = np.zeros((2, d_model), dtype=np.float32)
    w_enc_war[0, 1] = 1.0
    w_enc_war[1, 5] = 1.0

    w_enc_neg = np.zeros((1, d_model), dtype=np.float32)
    w_enc_neg[0, 2] = 1.0

    fac_joke = ConceptFacetItem(
        facet_id="george_joke_shop",
        entity_id="george_weasley",
        facet_type="type_ef",
        anchor_aliases=["乔治·韦斯莱", "乔治", "George Weasley", "George"],
        stage_range=(5, 7),
        capsule_text="对角巷93号韦斯莱魔法把戏坊店主。",
        capsule_token_ids=np.array([160, 161, 162], dtype=np.int32),
        src_layer=src_layer,
        pos_indices=np.array([10, 11], dtype=np.int32),
        W_enc_pos=w_enc_joke,
        b_enc_pos=np.zeros((2,), dtype=np.float32),
        theta_pos=np.array([0.2, 0.2], dtype=np.float32),
        ref_levels_p75_pos=np.array([1.0, 1.0], dtype=np.float32),
        w_pos=np.array([2.0, 0.5], dtype=np.float32),
        neg_indices=np.array([90], dtype=np.int32),
        W_enc_neg=w_enc_neg,
        b_enc_neg=np.zeros((1,), dtype=np.float32),
        theta_neg=np.array([0.2], dtype=np.float32),
        ref_levels_p75_neg=np.array([1.0], dtype=np.float32),
        w_neg=np.array([3.0], dtype=np.float32),
        apply_b_dec_to_input=apply_b_dec,
        b_dec=b_dec,
        bias=-0.4,
        temperature=0.6,
        gate_deadzone=0.25,
    )
    fac_war = ConceptFacetItem(
        facet_id="george_war_grief",
        entity_id="george_weasley",
        facet_type="type_ef",
        anchor_aliases=["乔治·韦斯莱", "乔治", "George Weasley", "George"],
        stage_range=(7, 7),
        capsule_text="弗雷德牺牲后痛失双生半身，余生难唤守护神。",
        capsule_token_ids=np.array([170, 171, 172], dtype=np.int32),
        src_layer=src_layer,
        pos_indices=np.array([20, 21], dtype=np.int32),
        W_enc_pos=w_enc_war,
        b_enc_pos=np.zeros((2,), dtype=np.float32),
        theta_pos=np.array([0.2, 0.2], dtype=np.float32),
        ref_levels_p75_pos=np.array([1.0, 1.0], dtype=np.float32),
        w_pos=np.array([2.0, 0.5], dtype=np.float32),
        neg_indices=np.array([90], dtype=np.int32),
        W_enc_neg=w_enc_neg,
        b_enc_neg=np.zeros((1,), dtype=np.float32),
        theta_neg=np.array([0.2], dtype=np.float32),
        ref_levels_p75_neg=np.array([1.0], dtype=np.float32),
        w_neg=np.array([3.0], dtype=np.float32),
        apply_b_dec_to_input=apply_b_dec,
        b_dec=b_dec,
        bias=-0.4,
        temperature=0.6,
        gate_deadzone=0.25,
    )
    fac_ee = ConceptFacetItem(
        facet_id="george_x_snape_ear",
        entity_id="george_weasley",
        facet_type="type_ee",
        anchor_aliases=["乔治·韦斯莱", "乔治", "George Weasley", "George"],
        secondary_aliases=["斯内普", "西弗勒斯", "Snape", "Severus"],
        stage_range=(7, 7),
        capsule_text="七波特之战被斯内普神锋无影误伤削去左耳。",
        capsule_token_ids=np.array([180, 181, 182], dtype=np.int32),
        priority=1.2,
    )
    return FacetedConceptConfig(
        pack_id="george_weasley_poc_v1",
        model_repo="Qwen/Qwen3-8B",
        entities=entities,
        facets=[fac_joke, fac_war, fac_ee],
        top_k=1,
        sibling_competition_ratio=0.75,
        max_capsule_tokens=50,
        fade_start_step=fade_start_step,
        fade_biases=fade_biases,
    )


def _make_synthetic_gearbox(
    *,
    d_model: int = 16,
    dial_layer: int = 0,
    k_soft: int = 16,
    fade_start_step: int | None = 64,
    fade_biases=(-2.0, -5.0, -10.0, -10000.0),
) -> GearboxRuntimeConfig:
    rng = np.random.default_rng(42)
    tracks = {}
    for l_idx, lang in enumerate(("en", "zh")):
        w_enc_prose = np.zeros((2, d_model), dtype=np.float32)
        w_enc_prose[0, 0] = 1.0
        w_enc_prose[1, 3] = 1.0
        w_enc_tech = np.zeros((2, d_model), dtype=np.float32)
        w_enc_tech[0, 6] = 1.0
        w_enc_tech[1, 7] = 1.0
        sp = GearboxDialSlice(
            layer=dial_layer,
            factor_name="A",
            feature_indices=np.array([10 + l_idx * 10, 11 + l_idx * 10], dtype=np.int64),
            W_enc=w_enc_prose,
            b_enc=np.zeros((2,), dtype=np.float32),
            theta=np.array([0.2, 0.2], dtype=np.float32),
            ref_levels_p75=np.array([1.0, 1.0], dtype=np.float32),
            apply_b_dec_to_input=False,
        )
        st = GearboxDialSlice(
            layer=dial_layer,
            factor_name="B",
            feature_indices=np.array([100 + l_idx * 10, 101 + l_idx * 10], dtype=np.int64),
            W_enc=w_enc_tech,
            b_enc=np.zeros((2,), dtype=np.float32),
            theta=np.array([0.2, 0.2], dtype=np.float32),
            ref_levels_p75=np.array([1.0, 1.0], dtype=np.float32),
            apply_b_dec_to_input=False,
        )
        p_raw = rng.normal(0.0, 1.0, size=(k_soft, d_model)).astype(np.float32)
        p_raw /= np.linalg.norm(p_raw, axis=-1, keepdims=True)
        gear_dict = {
            "P_prose": GearboxGearEntry(
                gear_name="P_prose",
                lang=lang,
                p_soft=(p_raw * 0.9).astype(np.float32),
                r0=0.9,
                manifold_band_ratio=0.25,
                k_soft=k_soft,
                system_prompt=f"sys:{lang}:P_prose",
                kl_window_tokens=48,
                slot_mode="turn_local_pre_assistant",
            )
        }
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
            gears=gear_dict,
            default_gear="P_prose",
        )
    return GearboxRuntimeConfig(
        gearbox_id="test_gb_joint",
        format_id=GEARBOX_CLUTCH_FORMAT_ID,
        model_repo="Qwen/Qwen3-8B",
        tracks=tracks,
        fade_schedule=GearboxFadeSchedule(fade_start_step=fade_start_step, fade_biases=fade_biases),
        require_chat_turn=True,
    )


class TestFacetedConceptsValidationAndSerialization(unittest.TestCase):
    def test_validation_guardrails_and_b_dec_branching(self):
        # 1. apply_b_dec_to_input=True requires b_dec; False ignores b_dec
        with self.assertRaisesRegex(ValueError, "b_dec is None"):
            ConceptFacetItem(
                facet_id="bad_bdec",
                entity_id="george_weasley",
                facet_type="type_ef",
                anchor_aliases=["George"],
                capsule_text="cap",
                pos_indices=np.array([0], dtype=np.int32),
                W_enc_pos=np.eye(1, 8, dtype=np.float32),
                b_enc_pos=np.zeros((1,), dtype=np.float32),
                theta_pos=np.zeros((1,), dtype=np.float32),
                ref_levels_p75_pos=np.ones((1,), dtype=np.float32),
                w_pos=np.ones((1,), dtype=np.float32),
                apply_b_dec_to_input=True,
                b_dec=None,
            )

        b_dec = np.full((8,), 0.3, dtype=np.float32)
        x_in = np.ones((2, 8), dtype=np.float32) * 1.0
        fac_false = ConceptFacetItem(
            facet_id="f_false",
            entity_id="george_weasley",
            facet_type="type_ef",
            anchor_aliases=["George"],
            capsule_text="cap",
            pos_indices=np.array([0], dtype=np.int32),
            W_enc_pos=np.eye(1, 8, dtype=np.float32),
            b_enc_pos=np.zeros((1,), dtype=np.float32),
            theta_pos=np.array([0.05], dtype=np.float32),
            ref_levels_p75_pos=np.array([1.0], dtype=np.float32),
            w_pos=np.array([1.0], dtype=np.float32),
            apply_b_dec_to_input=False,
            b_dec=b_dec,
            bias=0.0,
            temperature=1.0,
            gate_deadzone=0.0,
        )
        fac_true = ConceptFacetItem(
            facet_id="f_true",
            entity_id="george_weasley",
            facet_type="type_ef",
            anchor_aliases=["George"],
            capsule_text="cap",
            pos_indices=np.array([0], dtype=np.int32),
            W_enc_pos=np.eye(1, 8, dtype=np.float32),
            b_enc_pos=np.zeros((1,), dtype=np.float32),
            theta_pos=np.array([0.05], dtype=np.float32),
            ref_levels_p75_pos=np.array([1.0], dtype=np.float32),
            w_pos=np.array([1.0], dtype=np.float32),
            apply_b_dec_to_input=True,
            b_dec=b_dec,
            bias=0.0,
            temperature=1.0,
            gate_deadzone=0.0,
        )
        _, det_f = fac_false.score_hidden_window(x_in)
        _, det_t = fac_true.score_hidden_window(x_in)
        self.assertAlmostEqual(det_f["u"], 1.0, places=5)
        self.assertAlmostEqual(det_t["u"], 0.7, places=5)

        # 2. Type-EE alias invariants
        with self.assertRaisesRegex(ValueError, "secondary_aliases"):
            ConceptFacetItem(
                facet_id="bad_ee",
                entity_id="george_weasley",
                facet_type="type_ee",
                anchor_aliases=["George"],
                secondary_aliases=[],
                capsule_text="cap",
            )
        with self.assertRaisesRegex(ValueError, "secondary_aliases"):
            ConceptFacetItem(
                facet_id="bad_ef",
                entity_id="george_weasley",
                facet_type="type_ef",
                anchor_aliases=["George"],
                secondary_aliases=["Snape"],
                capsule_text="cap",
                pos_indices=np.array([0], dtype=np.int32),
                W_enc_pos=np.eye(1, 8, dtype=np.float32),
                b_enc_pos=np.zeros((1,), dtype=np.float32),
                theta_pos=np.zeros((1,), dtype=np.float32),
                ref_levels_p75_pos=np.ones((1,), dtype=np.float32),
                w_pos=np.ones((1,), dtype=np.float32),
            )

        # 3. Disjoint sibling Type-EF pos_indices guard
        ent = {"george_weasley": ConceptEntityCore("george_weasley", ["George"], "核心身份")}
        f1 = ConceptFacetItem(
            facet_id="sib_1",
            entity_id="george_weasley",
            facet_type="type_ef",
            anchor_aliases=["George"],
            capsule_text="c1",
            src_layer=15,
            pos_indices=np.array([10, 11], dtype=np.int32),
            W_enc_pos=np.eye(2, 8, dtype=np.float32),
            b_enc_pos=np.zeros((2,), dtype=np.float32),
            theta_pos=np.zeros((2,), dtype=np.float32),
            ref_levels_p75_pos=np.ones((2,), dtype=np.float32),
            w_pos=np.ones((2,), dtype=np.float32),
        )
        f2 = ConceptFacetItem(
            facet_id="sib_2",
            entity_id="george_weasley",
            facet_type="type_ef",
            anchor_aliases=["George"],
            capsule_text="c2",
            src_layer=15,
            pos_indices=np.array([11, 12], dtype=np.int32),
            W_enc_pos=np.eye(2, 8, dtype=np.float32),
            b_enc_pos=np.zeros((2,), dtype=np.float32),
            theta_pos=np.zeros((2,), dtype=np.float32),
            ref_levels_p75_pos=np.ones((2,), dtype=np.float32),
            w_pos=np.ones((2,), dtype=np.float32),
        )
        with self.assertRaisesRegex(ValueError, "disjoint"):
            FacetedConceptConfig(entities=ent, facets=[f1, f2], enforce_disjoint_siblings=True)

        # 4. Finite fade biases check
        with self.assertRaisesRegex(ValueError, "finite"):
            FacetedConceptConfig(entities=ent, facets=[f1], fade_biases=(-2.0, float("-inf")))

    def test_safetensors_and_manifest_round_trip_and_legacy_compat(self):
        pack = _make_synthetic_faceted_pack(apply_b_dec=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            st_path, cfg_path = save_faceted_concepts_safetensors(
                os.path.join(tmpdir, "george_pack.safetensors"), pack
            )
            self.assertTrue(os.path.isfile(st_path))
            self.assertTrue(os.path.isfile(cfg_path))

            reloaded = load_faceted_concepts_safetensors(st_path)
            self.assertEqual(reloaded.format_id, FACETED_CONCEPTS_FORMAT_ID)
            self.assertEqual(reloaded.pack_id, pack.pack_id)
            self.assertEqual(len(reloaded.facets), 3)
            np.testing.assert_allclose(
                reloaded.facets[0].W_enc_pos, pack.facets[0].W_enc_pos, atol=1e-6
            )
            np.testing.assert_allclose(reloaded.facets[0].b_dec, pack.facets[0].b_dec, atol=1e-6)

            # Delete _config.json -> fallback to safetensors embedded metadata
            os.remove(cfg_path)
            reloaded_meta = load_faceted_concepts_safetensors(st_path)
            self.assertEqual(reloaded_meta.pack_id, pack.pack_id)
            np.testing.assert_array_equal(
                reloaded_meta.facets[1].pos_indices, pack.facets[1].pos_indices
            )

            # Legacy v2.0 manifest without "concepts" loads cleanly
            legacy_dir = os.path.join(tmpdir, "legacy_cart")
            os.makedirs(legacy_dir, exist_ok=True)
            with open(os.path.join(legacy_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"version": "2.0", "name": "Legacy", "base_model": "Qwen/Qwen3-8B"}, f)
            loaded_legacy = load_cartridge_bundle(legacy_dir)
            self.assertIsNone(loaded_legacy.faceted_concepts)

            # export_composed_cartridge with manifest["concepts"]
            comp_dir = os.path.join(tmpdir, "composed_v2_3")
            rt = CartridgeRuntimeConfig(
                name="GeorgeV23",
                version="2.3",
                base_model="Qwen/Qwen3-8B",
                clamp_mode="group_b_threshold_band",
                faceted_concepts=pack,
                faceted_concepts_enabled=True,
                concept_stage=5,
                concept_top_k_override=2,
            )
            export_composed_cartridge(comp_dir, rt)
            with open(os.path.join(comp_dir, "manifest.json"), "r", encoding="utf-8") as f:
                comp_m = json.load(f)
            self.assertIn("concepts", comp_m)
            self.assertEqual(comp_m["concepts"]["type"], "faceted_concept_pack")
            reloaded_bundle = load_cartridge_bundle(comp_dir)
            self.assertIsNotNone(reloaded_bundle.faceted_concepts)
            self.assertEqual(reloaded_bundle.concept_stage, 5)
            self.assertEqual(reloaded_bundle.concept_top_k_override, 2)


class TestFacetedConceptsLexicalAndSensorLogic(unittest.TestCase):
    def test_match_entity_aliases_and_george_poc_spec(self):
        aliases = ["乔治·韦斯莱", "乔治", "George Weasley", "George"]
        excludes = ["George Washington", "乔治·华盛顿"]
        self.assertTrue(match_entity_aliases("What did George invent?", aliases, excludes))
        self.assertTrue(match_entity_aliases("Look at George's joke shop.", aliases, excludes))
        self.assertTrue(match_entity_aliases("乔治为什么无法召唤守护神？", aliases, excludes))
        self.assertFalse(match_entity_aliases("Georgia's humid summer weather", aliases, excludes))
        self.assertFalse(match_entity_aliases("Georgetown University symposium", aliases, excludes))
        self.assertFalse(match_entity_aliases("George Washington signed the charter.", aliases, excludes))

        ents, recs = build_george_weasley_poc_spec()
        self.assertFalse(hasattr(faceted_concepts_mod, "GEORGE_WEASLEY_400_CHAR_LOREBOOK"))
        self.assertFalse(hasattr(faceted_concepts_mod, "build_george_weasley_poc_spec"))
        self.assertGreaterEqual(len(GEORGE_WEASLEY_400_CHAR_LOREBOOK), 370)
        self.assertLessEqual(len(GEORGE_WEASLEY_400_CHAR_LOREBOOK), 430)
        self.assertEqual(len(ents["george_weasley"].core_capsule), 15)
        self.assertEqual(len(recs), 5)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required")
    def test_ista_compile_disjoint_and_stage_shield(self):
        # Verify fit_projected_ista_nonneg learns w >= 0 cleanly
        X = np.array([[2.0, 0.0], [1.8, 0.1], [0.0, 2.0], [0.1, 1.9]], dtype=np.float32)
        y = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float32)
        w = fit_projected_ista_nonneg(X, y, l1=0.01, l2=0.05)
        self.assertTrue(np.all(w >= 0.0))
        self.assertGreater(w[0], w[1])

        # Compile synthetic multi-facet pack with toy model + toy PretrainedSAE (apply_b_dec=False)
        emb, layers_w = _build_attn_toy_weights(d_model=16, num_layers=3, seed=808)
        # Cross-attention conjunction: 'A'/'B' query for entity token 'G' (dim 6) in layer 0
        emb[100 + ord("G"), :] = 0.0
        emb[100 + ord("G"), 6] = 2.5
        layers_w[0]["wq"][:] = 0.0
        layers_w[0]["wq"][0, 0] = 1.0
        layers_w[0]["wq"][0, 1] = 1.0
        layers_w[0]["wk"][:] = 0.0
        layers_w[0]["wk"][0, 6] = 1.0
        layers_w[0]["wv"][:] = np.eye(16, dtype=np.float32) * 0.8
        layers_w[0]["wo"][:] = np.eye(16, dtype=np.float32) * 0.8
        model = _make_torch_attn_toy(emb, layers_w)
        tok = ToyChatByteTokenizer()
        backend = create_backend("torch", precision="fp32", device_map="cpu")

        d_sae = 32
        W_enc = np.zeros((d_sae, 16), dtype=np.float32)
        b_enc = np.zeros((d_sae,), dtype=np.float32)
        # Features 0, 1: conjunctive Entity('G') + Facet1('A'); Feature 5: Facet1('A') domain
        W_enc[0, 0] = 1.0
        W_enc[0, 6] = 1.0
        b_enc[0] = -3.15
        W_enc[1, 0] = 1.0
        W_enc[1, 6] = 1.0
        b_enc[1] = -3.12
        W_enc[5, 0] = 1.0
        b_enc[5] = -1.5
        # Features 2, 3: conjunctive Entity('G') + Facet2('B'); Feature 6: Facet2('B') domain
        W_enc[2, 1] = 1.0
        W_enc[2, 6] = 1.0
        b_enc[2] = -3.40
        W_enc[3, 1] = 1.0
        W_enc[3, 6] = 1.0
        b_enc[3] = -3.38
        W_enc[6, 1] = 1.0
        b_enc[6] = -1.5
        # Feature 4: secular 'S'
        W_enc[4, 2] = 1.0
        W_dec = W_enc.T.copy()
        sae = PretrainedSAE(
            W_enc=W_enc,
            W_dec=W_dec,
            b_enc=b_enc,
            b_dec=np.full((16,), 0.5, dtype=np.float32),
            sae_type="topk",
            top_k=4,
            apply_b_dec_to_input=False,
        )

        ents = {
            "george_weasley": ConceptEntityCore(
                entity_id="george_weasley",
                anchor_aliases=["乔治", "George"],
                core_capsule="乔治·韦斯莱，红发巫师双生子。",
                exclude_aliases=["Georgia"],
            )
        }
        recipes = [
            FacetProbeRecipe(
                facet_id="george_joke_shop",
                entity_id="george_weasley",
                facet_type="type_ef",
                src_layer=0,
                anchor_aliases=["乔治", "George"],
                stage_range=(5, 7),
                capsule_text="对角巷93号把戏坊。",
                top_pos_k=3,
                top_neg_k=2,
                train_11=["George AAAA joke", "George AAA shop"],
                train_01=["Store AAAA joke", "Shop AAA toy"],
                secular_10=["George SSSS charter", "George SSS clerk"],
                neutral_00=["NNNN weather", "NNNN async"],
            ),
            FacetProbeRecipe(
                facet_id="george_war_grief",
                entity_id="george_weasley",
                facet_type="type_ef",
                src_layer=0,
                anchor_aliases=["乔治", "George"],
                stage_range=(7, 7),
                capsule_text="战后痛失双生半身。",
                top_pos_k=3,
                top_neg_k=2,
                train_11=["George BBBB grief", "George BBB mirror"],
                train_01=["Battle BBBB grief", "Soldier BBB war"],
                secular_10=["George SSSS charter", "George SSS clerk"],
                neutral_00=["NNNN weather", "NNNN async"],
            ),
            FacetProbeRecipe(
                facet_id="george_x_snape_ear",
                entity_id="george_weasley",
                facet_type="type_ee",
                anchor_aliases=["乔治", "George"],
                secondary_aliases=["斯内普", "Snape"],
                stage_range=(7, 7),
                capsule_text="被斯内普神锋无影削去左耳。",
            ),
        ]

        pack, report = compile_faceted_concept_pack(
            recipes,
            ents,
            backend=backend,
            model=model,
            tokenizer=tok,
            sae_by_layer={0: sae},
            pack_id="compiled_toy_v1",
        )
        # Disjoint siblings & clean 00/10/01 == 0.0000
        self.assertEqual(
            set(pack.facets[0].pos_indices.tolist()) & set(pack.facets[1].pos_indices.tolist()),
            set(),
        )
        for fid in ("george_joke_shop", "george_war_grief"):
            rep = report["facets"][fid]
            self.assertGreaterEqual(rep["train_11_min_gate"], 0.45)
            self.assertEqual(rep["secular_10_max_gate"], 0.0)
            self.assertEqual(rep["train_01_max_gate"], 0.0)
            self.assertGreater(rep["raw_sensor_01_mean_gate"], 0.0)
            self.assertEqual(rep["neutral_00_max_gate"], 0.0)
            self.assertEqual(rep["sibling_11_max_gate"], 0.0)

        # Past-era stage blocking: stage_range=(1, 5) at concept_stage=7 is excluded WITHOUT triggering stage_blocked_facets or stage_shield_applied
        past_era_facet = ConceptFacetItem(
            facet_id="george_past_quidditch",
            entity_id="george_weasley",
            facet_type="type_ef",
            anchor_aliases=["乔治", "George"],
            stage_range=(1, 5),
            capsule_text="霍格沃茨格兰芬多魁地奇击球手。",
            src_layer=0,
            pos_indices=np.array([25], dtype=np.int32),
            W_enc_pos=pack.facets[0].W_enc_pos[:1],
            b_enc_pos=pack.facets[0].b_enc_pos[:1],
            theta_pos=pack.facets[0].theta_pos[:1],
            ref_levels_p75_pos=pack.facets[0].ref_levels_p75_pos[:1],
            w_pos=pack.facets[0].w_pos[:1],
            bias=pack.facets[0].bias,
            temperature=pack.facets[0].temperature,
            gate_deadzone=pack.facets[0].gate_deadzone,
        )
        past_pack = FacetedConceptConfig(
            entities=ents,
            facets=[past_era_facet],
            enforce_disjoint_siblings=False,
        )
        rt_past_at_s7 = CartridgeRuntimeConfig(
            faceted_concepts=past_pack, faceted_concepts_enabled=True, concept_stage=7
        )
        prompt_joke = tok.apply_chat_template(
            [{"role": "user", "content": "George AAAA joke"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        route_past = backend.probe_faceted_concepts(
            model,
            tok,
            tok.encode(prompt_joke, add_special_tokens=False),
            rt_past_at_s7,
            prompt_text=prompt_joke,
        )
        self.assertGreater(route_past["type_ef_scores"]["george_past_quidditch"], 0.45)
        self.assertEqual(route_past["winning_facets"], [])
        self.assertEqual(route_past["stage_blocked_facets"], [])
        self.assertFalse(route_past["stage_shield_applied"])
        self.assertFalse(route_past["capsule_active"])

        # Cross-layer (L0 vs L1) Type-EF compilation on the same entity_id enforces sibling_11_max_gate == 0.0
        # and treats train_01 positively for sensor mining (raw_sensor_01_mean_gate > 0.0 while train_01_max_gate == 0.0)
        emb_xl = emb.copy()
        layers_w_xl = [dict(lw) for lw in layers_w]
        layers_w_xl[1]["wq"] = layers_w_xl[0]["wq"].copy()
        layers_w_xl[1]["wk"] = layers_w_xl[0]["wk"].copy()
        layers_w_xl[1]["wv"] = np.eye(16, dtype=np.float32) * 0.8
        layers_w_xl[1]["wo"] = np.eye(16, dtype=np.float32) * 0.8
        model_xl = _make_torch_attn_toy(emb_xl, layers_w_xl)
        sae_l1 = PretrainedSAE(
            W_enc=W_enc,
            W_dec=W_dec,
            b_enc=b_enc,
            b_dec=np.full((16,), 0.5, dtype=np.float32),
            sae_type="topk",
            top_k=4,
            apply_b_dec_to_input=False,
        )
        recipes_xl = [
            recipes[0],
            FacetProbeRecipe(
                facet_id="george_war_grief_l1",
                entity_id="george_weasley",
                facet_type="type_ef",
                src_layer=1,
                anchor_aliases=["乔治", "George"],
                stage_range=(7, 7),
                capsule_text="战后痛失双生半身。",
                top_pos_k=3,
                top_neg_k=2,
                train_11=["George BBBB grief", "George BBB mirror"],
                train_01=["Battle BBBB grief", "Soldier BBB war"],
                secular_10=["George SSSS charter", "George SSS clerk"],
                neutral_00=["NNNN weather", "NNNN async"],
            ),
        ]
        pack_xl, report_xl = compile_faceted_concept_pack(
            recipes_xl,
            ents,
            backend=backend,
            model=model_xl,
            tokenizer=tok,
            sae_by_layer={0: sae, 1: sae_l1},
            pack_id="compiled_xl_v1",
        )
        self.assertEqual(len(pack_xl.facets), 2)
        for fid in ("george_joke_shop", "george_war_grief_l1"):
            rep_xl = report_xl["facets"][fid]
            self.assertGreaterEqual(rep_xl["train_11_min_gate"], 0.45)
            self.assertEqual(rep_xl["sibling_11_max_gate"], 0.0)
            self.assertEqual(rep_xl["train_01_max_gate"], 0.0)
            self.assertGreater(rep_xl["raw_sensor_01_mean_gate"], 0.0)

        # Stage locking & Type-EE same-turn vs cross-turn dormancy
        rt_stage4 = CartridgeRuntimeConfig(
            faceted_concepts=pack, faceted_concepts_enabled=True, concept_stage=4
        )
        prompt_war = tok.apply_chat_template(
            [{"role": "user", "content": "George BBBB grief"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        route_s4 = backend.probe_faceted_concepts(
            model, tok, tok.encode(prompt_war, add_special_tokens=False), rt_stage4, prompt_text=prompt_war
        )
        self.assertIn("george_war_grief", route_s4["stage_blocked_facets"])
        self.assertTrue(route_s4["stage_shield_applied"])
        self.assertIn("当前仅至第4阶段", route_s4["capsule_text"])
        self.assertEqual(route_s4["winning_facets"], [])

        # Stage 7 allows george_war_grief
        rt_stage7 = CartridgeRuntimeConfig(
            faceted_concepts=pack, faceted_concepts_enabled=True, concept_stage=7
        )
        route_s7 = backend.probe_faceted_concepts(
            model, tok, tok.encode(prompt_war, add_special_tokens=False), rt_stage7, prompt_text=prompt_war
        )
        self.assertEqual(route_s7["winning_facets"], ["george_war_grief"])
        self.assertFalse(route_s7["stage_shield_applied"])

        # Secular 10 with stage=4 NEVER emits timeline shield!
        prompt_sec = tok.apply_chat_template(
            [{"role": "user", "content": "George SSSS charter"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        route_sec = backend.probe_faceted_concepts(
            model, tok, tok.encode(prompt_sec, add_special_tokens=False), rt_stage4, prompt_text=prompt_sec
        )
        self.assertFalse(route_sec["capsule_active"])
        self.assertFalse(route_sec["stage_shield_applied"])
        self.assertEqual(route_sec["stage_blocked_facets"], [])

        # Type-EE same-turn vs cross-turn dormancy (and 0 forward passes on Type-EE-only pack)
        ee_only_pack = FacetedConceptConfig(
            entities=ents,
            facets=[pack.facets[2]],
        )
        rt_ee = CartridgeRuntimeConfig(
            faceted_concepts=ee_only_pack, faceted_concepts_enabled=True, concept_stage=7
        )
        prompt_ee_same = tok.apply_chat_template(
            [{"role": "user", "content": "乔治和斯内普当年发生了什么？"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        c0 = model.forward_calls
        r_ee_same = backend.probe_faceted_concepts(
            model, tok, tok.encode(prompt_ee_same, add_special_tokens=False), rt_ee, prompt_text=prompt_ee_same
        )
        self.assertEqual(model.forward_calls, c0)  # 0 forward passes!
        self.assertTrue(r_ee_same["capsule_active"])
        self.assertEqual(r_ee_same["type_ee_hits"], ["george_x_snape_ear"])

        # Cross-turn dormancy: Turn 1 mentions Snape, Turn 2 mentions George only -> Type-EE MUST NOT fire!
        prompt_ee_cross = tok.apply_chat_template(
            [
                {"role": "user", "content": "斯内普擅长黑魔法防御术吗？"},
                {"role": "assistant", "content": "是的。"},
                {"role": "user", "content": "那乔治最近怎么样？"},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        r_ee_cross = backend.probe_faceted_concepts(
            model, tok, tok.encode(prompt_ee_cross, add_special_tokens=False), rt_ee, prompt_text=prompt_ee_cross
        )
        self.assertEqual(r_ee_cross["type_ee_hits"], [])
        self.assertFalse(r_ee_cross["capsule_active"])


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestFacetedConceptsTorchRuntimeParityAndLeakage(unittest.TestCase):
    def test_4bit_rejection(self):
        emb, layers_w = _build_attn_toy_weights()
        model = _make_torch_attn_toy(emb, layers_w)
        tok = ToyChatByteTokenizer()
        pack = _make_synthetic_faceted_pack()

        backend_4bit = create_backend("torch", precision="4bit", device_map="cpu")
        rt = CartridgeRuntimeConfig(faceted_concepts=pack, faceted_concepts_enabled=True)
        with self.assertRaisesRegex(ValueError, "4-bit"):
            backend_4bit.attach_cartridge(model, rt, tokenizer=tok)

        with self.assertRaisesRegex(ValueError, "4-bit"):
            CartridgePlayer(
                model=model,
                tokenizer=tok,
                backend="torch",
                precision="4bit",
                faceted_concepts_path=pack,
                quiet=True,
            )

    def test_o1_short_circuit_and_3turn_zero_leakage(self):
        import torch

        emb, layers_w = _build_attn_toy_weights(d_model=16, num_layers=3)
        model = _make_torch_attn_toy(emb, layers_w)
        tok = ToyChatByteTokenizer()
        pack = _make_synthetic_faceted_pack(src_layer=1)
        rt = CartridgeRuntimeConfig(
            faceted_concepts=pack, faceted_concepts_enabled=True, concept_stage=7
        )
        backend = create_backend("torch", precision="fp32", device_map="cpu")

        # 1. Neutral corpus ("WMT21" style non-entity prompts) -> 0 forward probe passes, max_abs_diff == 0.0
        neutral_prompts = [
            "Please explain asynchronous coroutines in Python.",
            "今天北京天气晴朗，微风拂面。",
            "Linear algebra positive definite matrices have strictly positive eigenvalues.",
        ]
        for np_txt in neutral_prompts:
            p_str = tok.apply_chat_template(
                [{"role": "user", "content": np_txt}], tokenize=False, add_generation_prompt=True
            )
            raw_ids = tok.encode(p_str, add_special_tokens=False)
            c_before = model.forward_calls
            route = backend.probe_faceted_concepts(model, tok, raw_ids, rt, prompt_text=p_str)
            self.assertEqual(model.forward_calls, c_before)  # O(1) 0 forward passes
            self.assertTrue(route["short_circuited"])
            self.assertEqual(route["short_circuit_reason"], "no_entity_match")

            with torch.no_grad():
                base_logits = model(torch.tensor([raw_ids], dtype=torch.long)).numpy()
            try:
                backend.attach_cartridge(model, rt, tokenizer=tok, preprobed_concepts=route)
                full_ids = backend.prepare_token_ids_with_prefixes(
                    raw_ids, rt, tokenizer=tok, concept_route=route
                )
                self.assertEqual(full_ids, raw_ids)
                with torch.no_grad():
                    cart_logits = model(torch.tensor([full_ids], dtype=torch.long)).numpy()
            finally:
                backend.remove_hooks(model)
            self.assertEqual(float(np.max(np.abs(cart_logits - base_logits))), 0.0)

        # 2. 3-turn chat simulation:
        #    Turn 1: George + Snape (or George + 'AAAA') -> fires!
        #    Turn 2: Prior turn contains "乔治", latest turn asks Python asyncio -> 0.0 diff vs clean baseline!
        #    Turn 3: Prior turns contain "乔治", latest turn asks weather -> 0.0 diff vs clean baseline!
        turn1_msgs = [{"role": "user", "content": "乔治和斯内普发生了什么？"}]
        turn2_msgs = turn1_msgs + [
            {"role": "assistant", "content": "他被误伤了左耳。"},
            {"role": "user", "content": "请用 Python asyncio 写一个并发请求示例。"},
        ]
        turn3_msgs = turn2_msgs + [
            {"role": "assistant", "content": "可以使用 asyncio.gather。"},
            {"role": "user", "content": "明天上海的天气适合去外滩散步吗？"},
        ]

        # Turn 1 fires
        p1 = tok.apply_chat_template(turn1_msgs, tokenize=False, add_generation_prompt=True)
        out1 = backend.generate(model, tok, p1, cartridge=rt, max_tokens=2, temperature=0.0, add_special_tokens=False)
        self.assertIsInstance(out1, str)
        tel1 = backend.get_last_faceted_concept_telemetry()
        self.assertTrue(tel1["capsule_active"])

        # Turns 2 & 3 must have ZERO probe forward passes and exact 0.0 diff vs clean baseline
        for msgs in (turn2_msgs, turn3_msgs):
            p_turn = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            c0 = model.forward_calls
            out_cart = backend.generate(
                model, tok, p_turn, cartridge=rt, max_tokens=2, temperature=0.0, add_special_tokens=False
            )
            calls_cart = model.forward_calls - c0
            tel = backend.get_last_faceted_concept_telemetry()
            self.assertTrue(tel["short_circuited"])
            self.assertFalse(tel["capsule_active"])
            self.assertEqual(tel["short_circuit_reason"], "no_entity_match")

            c1 = model.forward_calls
            out_base = backend.generate(
                model, tok, p_turn, cartridge=None, max_tokens=2, temperature=0.0, add_special_tokens=False
            )
            calls_base = model.forward_calls - c1
            self.assertEqual(calls_cart, calls_base)  # 0 extra probe calls
            self.assertEqual(out_cart, out_base)

    def test_joint_gearbox_16_plus_capsule_24_chunked_fade64_fp16_and_5slot(self):
        import torch

        d_model = 16
        emb, layers_w = _build_attn_toy_weights(d_model=d_model, num_layers=3, seed=909)
        rng = np.random.default_rng(909)
        q, _ = np.linalg.qr(rng.normal(size=(d_model, 6)).astype(np.float64))
        q = q.astype(np.float32)

        model = _make_torch_attn_toy(emb, layers_w)
        tok = ToyChatByteTokenizer()
        gb = _make_synthetic_gearbox(d_model=d_model, dial_layer=0, k_soft=16, fade_start_step=64)
        pack = _make_synthetic_faceted_pack(d_model=d_model, src_layer=1, fade_start_step=64)

        # Force capsule tokens to be 24 tokens exact (by crafting capsule_text of 24 bytes/tokens)
        cap_24_str = "A" * 16 + "乔治"  # 16 + 6 = 22 bytes; let's verify exact 24 tokens
        cap_24_str = "ABCDEFGHIJKLMNOPQRSTUVWX"  # 24 ASCII bytes = 24 tokens!
        # Let's include it cleanly via a dedicated pack with template "{body}"
        pack_24 = FacetedConceptConfig(
            pack_id="pack_24",
            entities={
                "george_weasley": ConceptEntityCore(
                    "george_weasley", ["George"], "ABCDEFGH"  # 8 tok
                )
            },
            facets=[
                ConceptFacetItem(
                    facet_id="george_joke_shop",
                    entity_id="george_weasley",
                    facet_type="type_ef",
                    anchor_aliases=["George"],
                    stage_range=(5, 7),
                    capsule_text="IJKLMNOPQRSTUV",  # 14 tok; "ABCDEFGH IJKLMNOPQRSTUV" + "\n" -> 24 tok!
                    src_layer=1,
                    pos_indices=np.array([10], dtype=np.int32),
                    W_enc_pos=pack.facets[0].W_enc_pos[:1],
                    b_enc_pos=pack.facets[0].b_enc_pos[:1],
                    theta_pos=pack.facets[0].theta_pos[:1],
                    ref_levels_p75_pos=pack.facets[0].ref_levels_p75_pos[:1],
                    w_pos=pack.facets[0].w_pos[:1],
                    bias=-0.4,
                    temperature=0.6,
                    gate_deadzone=0.25,
                )
            ],
            capsule_prefix_template="{body}\n",
            fade_start_step=64,
        )

        rt_joint = CartridgeRuntimeConfig(
            faceted_concepts=pack_24,
            faceted_concepts_enabled=True,
            concept_stage=7,
            gearbox=gb,
            gearbox_enabled=True,
        )
        backend = create_backend("torch", precision="fp32", device_map="cpu")

        prompt = tok.apply_chat_template(
            [{"role": "user", "content": "George AAAAA joke"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        raw_ids = tok.encode(prompt, add_special_tokens=False)

        # Single shared partial forward pass probes BOTH Gearbox (L0) and FacetedConcepts (L1)!
        c_before = model.forward_calls
        gb_route, fc_route = backend._probe_turn_local_gates(
            model, tok, raw_ids, rt_joint, prompt_text=prompt
        )
        self.assertEqual(model.forward_calls - c_before, 1)  # ONLY 1 partial forward pass!
        self.assertTrue(gb_route["clutch_active"])
        self.assertTrue(fc_route["capsule_active"])
        self.assertEqual(fc_route["k_cap"], 24)
        split_idx = gb_route["target_split_idx"]
        p_soft = gb.resolve_gear("en").p_soft

        # Run prefill + 68 decode steps (covering t=64..67 4-step fade) and compare vs NumPy ref
        decode_toks = [100 + ord("N")] * 68
        try:
            backend.attach_cartridge(
                model,
                rt_joint,
                tokenizer=tok,
                preprobed_gearbox=gb_route,
                preprobed_concepts=fc_route,
            )
            full_ids = backend.prepare_token_ids_with_prefixes(
                raw_ids, rt_joint, tokenizer=tok, gearbox_route=gb_route, concept_route=fc_route
            )
            self.assertEqual(len(full_ids), len(raw_ids) + 16 + 24)

            cache = model.new_cache()
            with torch.no_grad():
                logits_p = model(torch.tensor([full_ids], dtype=torch.long), past_key_value=cache).numpy()
                dec_logits = []
                for dt in decode_toks:
                    dec_logits.append(
                        model(torch.tensor([[dt]], dtype=torch.long), past_key_value=cache).numpy()
                    )
        finally:
            backend.remove_hooks(model)

        gb_tel = backend.get_last_gearbox_telemetry()
        fc_tel = backend.get_last_faceted_concept_telemetry()
        self.assertEqual(gb_tel["clutch_kv_start"], split_idx)
        self.assertEqual(gb_tel["clutch_kv_end"], split_idx + 16)
        self.assertEqual(fc_tel["capsule_kv_start"], split_idx + 16)
        self.assertEqual(fc_tel["capsule_kv_end"], split_idx + 40)
        self.assertEqual(fc_tel["fade_start_step"], 64)
        self.assertEqual(fc_tel["decode_step"], 68)
        self.assertEqual(fc_tel["fade_steps_applied"], 4)
        self.assertEqual(fc_tel["last_fade_bias"], -10000.0)

        prefill_np, dec_np, _ = _numpy_attn_kv_forward(
            emb,
            layers_w,
            full_ids,
            p_soft=p_soft,
            p_soft_split_idx=split_idx,
            ephemeral_kv_start=split_idx,
            ephemeral_kv_end=split_idx + 40,
            decode_tokens=decode_toks,
            fade_schedule=gb.fade_schedule,
        )
        np.testing.assert_allclose(logits_p, prefill_np, atol=1e-5, rtol=1e-5)
        for idx_step in (0, 63, 64, 65, 66, 67):
            np.testing.assert_allclose(dec_logits[idx_step], dec_np[idx_step], atol=1e-5, rtol=1e-5)

        # Case B: Capsule-only (Gearbox disabled) + chunked prefill across capsule boundary + fp16 bool mask
        rt_cap_only = CartridgeRuntimeConfig(
            faceted_concepts=pack_24,
            faceted_concepts_enabled=True,
            concept_stage=7,
            gearbox=None,
        )
        fc_only_route = backend.probe_faceted_concepts(
            model, tok, raw_ids, rt_cap_only, prompt_text=prompt
        )
        full_cap_ids = backend.prepare_token_ids_with_prefixes(
            raw_ids, rt_cap_only, tokenizer=tok, concept_route=fc_only_route
        )
        self.assertEqual(len(full_cap_ids), len(raw_ids) + 24)

        try:
            backend.attach_cartridge(model, rt_cap_only, tokenizer=tok, preprobed_concepts=fc_only_route)
            c_single = model.new_cache()
            with torch.no_grad():
                out_single = model(
                    torch.tensor([full_cap_ids], dtype=torch.long), past_key_value=c_single
                ).numpy()
        finally:
            backend.remove_hooks(model)

        chunk_cut = split_idx + 10
        try:
            backend.attach_cartridge(model, rt_cap_only, tokenizer=tok, preprobed_concepts=fc_only_route)
            c_chunk = model.new_cache()
            with torch.no_grad():
                o1 = model(
                    torch.tensor([full_cap_ids[:chunk_cut]], dtype=torch.long), past_key_value=c_chunk
                ).numpy()
                o2 = model(
                    torch.tensor([full_cap_ids[chunk_cut:]], dtype=torch.long), past_key_value=c_chunk
                ).numpy()
            self.assertTrue(backend._active_state.ephemeral_injected)
            np.testing.assert_allclose(np.concatenate([o1, o2], axis=1), out_single, atol=1e-5, rtol=1e-5)
        finally:
            backend.remove_hooks(model)

        # fp16 + torch.bool mask zero-NaN
        model_16 = _make_torch_attn_toy(emb, layers_w, dtype=torch.float16, use_bool_mask=True)
        try:
            backend.attach_cartridge(model_16, rt_cap_only, tokenizer=tok, preprobed_concepts=fc_only_route)
            c16 = model_16.new_cache()
            with torch.no_grad():
                o16_p = model_16(
                    torch.tensor([full_cap_ids], dtype=torch.long), past_key_value=c16
                ).numpy()
                self.assertTrue(np.all(np.isfinite(o16_p)))
                for dt in decode_toks:
                    o16_d = model_16(
                        torch.tensor([[dt]], dtype=torch.long), past_key_value=c16
                    ).numpy()
                    self.assertTrue(np.all(np.isfinite(o16_d)))
        finally:
            backend.remove_hooks(model_16)

        # Case C: 5-slot coexistence (LayerSaeSlice + logic_prompt + SynapticBridgeItem + Gearbox + FacetedConcepts)
        # Ensure capsule-only token IDs aligned with bridge probes do NOT false-trigger bridge!
        raw_id_set = set(raw_ids)
        emb_br = emb.copy()
        cap_only_tids = [tid for tid in set(fc_route["capsule_token_ids"]) if tid not in raw_id_set]
        self.assertGreater(len(cap_only_tids), 0)
        for tid in cap_only_tids:
            emb_br[tid, :] = (q[:, 2] + q[:, 3]) * 5.0
        model_br = _make_torch_attn_toy(emb_br, layers_w)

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
            bridge_id="b_coex_v23",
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
        rt_5slot = CartridgeRuntimeConfig(
            name="CoexistV23",
            version="2.3",
            clamp_mode="group_b_threshold_band",
            layer_slices={2: [style_slice]},
            logic_prompt=logic_prompt,
            logic_coeff=1.0,
            bridges=[bridge],
            bridges_enabled=True,
            gearbox=gb,
            gearbox_enabled=True,
            faceted_concepts=pack_24,
            faceted_concepts_enabled=True,
            concept_stage=7,
        )
        try:
            backend.attach_cartridge(
                model_br,
                rt_5slot,
                tokenizer=tok,
                preprobed_gearbox=gb_route,
                preprobed_concepts=fc_route,
            )
            full_5 = backend.prepare_token_ids_with_prefixes(
                raw_ids, rt_5slot, tokenizer=tok, gearbox_route=gb_route, concept_route=fc_route
            )
            num_logic = logic_prompt.shape[0]
            eph_s = num_logic + split_idx
            eph_e = eph_s + 16 + 24
            self.assertEqual(len(full_5), num_logic + len(raw_ids) + 40)

            with torch.no_grad():
                logits_5 = model_br(torch.tensor([full_5], dtype=torch.long)).numpy()
            self.assertTrue(np.all(np.isfinite(logits_5)))
            c_mask = backend._active_state.current_clamp_mask.numpy()
            b_mask = backend._active_state.current_bridge_probe_mask.numpy()
            np.testing.assert_array_equal(c_mask[0, eph_s:eph_e, 0], np.zeros((40,), dtype=np.float32))
            np.testing.assert_array_equal(b_mask[0, eph_s:eph_e, 0], np.zeros((40,), dtype=np.float32))
            self.assertFalse(backend.get_last_bridge_telemetry()["b_coex_v23"]["triggered"])
        finally:
            backend.remove_hooks(model_br)


@unittest.skipUnless(HAS_MLX_RUNTIME and HAS_TORCH, "MLX Metal + PyTorch required")
class TestFacetedConceptsMLXParity(unittest.TestCase):
    def test_mlx_vs_torch_vs_numpy_joint_splice_and_fade_parity(self):
        import mlx.core as mx
        import torch

        emb, layers_w = _build_attn_toy_weights(d_model=16, num_layers=3, seed=1010)
        mlx_model = _make_mlx_attn_toy(emb, layers_w)
        pt_model = _make_torch_attn_toy(emb, layers_w)
        tok = ToyChatByteTokenizer()

        gb = _make_synthetic_gearbox(
            d_model=16, dial_layer=0, k_soft=16, fade_start_step=64
        )
        pack_base = _make_synthetic_faceted_pack(d_model=16, src_layer=1, fade_start_step=64)
        pack_24 = FacetedConceptConfig(
            pack_id="pack_24_mlx",
            entities={
                "george_weasley": ConceptEntityCore("george_weasley", ["George"], "ABCDEFGH")
            },
            facets=[
                ConceptFacetItem(
                    facet_id="george_joke_shop",
                    entity_id="george_weasley",
                    facet_type="type_ef",
                    anchor_aliases=["George"],
                    stage_range=(5, 7),
                    capsule_text="IJKLMNOPQRSTUV",
                    src_layer=1,
                    pos_indices=np.array([10], dtype=np.int32),
                    W_enc_pos=pack_base.facets[0].W_enc_pos[:1],
                    b_enc_pos=pack_base.facets[0].b_enc_pos[:1],
                    theta_pos=pack_base.facets[0].theta_pos[:1],
                    ref_levels_p75_pos=pack_base.facets[0].ref_levels_p75_pos[:1],
                    w_pos=pack_base.facets[0].w_pos[:1],
                    bias=-0.4,
                    temperature=0.6,
                    gate_deadzone=0.25,
                )
            ],
            capsule_prefix_template="{body}\n",
            fade_start_step=64,
        )

        rt = CartridgeRuntimeConfig(
            faceted_concepts=pack_24,
            faceted_concepts_enabled=True,
            concept_stage=7,
            gearbox=gb,
            gearbox_enabled=True,
        )
        mlx_be = create_backend("mlx", precision="8bit")
        pt_be = create_backend("torch", precision="fp32", device_map="cpu")

        prompt = tok.apply_chat_template(
            [{"role": "user", "content": "George AAAAA joke"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        raw_ids = tok.encode(prompt, add_special_tokens=False)

        gb_mlx, fc_mlx = mlx_be._probe_turn_local_gates(
            mlx_model, tok, raw_ids, rt, prompt_text=prompt
        )
        gb_pt, fc_pt = pt_be._probe_turn_local_gates(
            pt_model, tok, raw_ids, rt, prompt_text=prompt
        )
        self.assertAlmostEqual(gb_mlx["gate_g"], gb_pt["gate_g"], places=5)
        self.assertEqual(fc_mlx["winning_facets"], fc_pt["winning_facets"])
        self.assertEqual(fc_mlx["capsule_token_ids"], fc_pt["capsule_token_ids"])

        full_ids = mlx_be.prepare_token_ids_with_prefixes(
            raw_ids, rt, tokenizer=tok, gearbox_route=gb_mlx, concept_route=fc_mlx
        )
        decode_toks = [100 + ord("N")] * 68

        try:
            mlx_be.attach_cartridge(
                mlx_model, rt, tokenizer=tok, preprobed_gearbox=gb_mlx, preprobed_concepts=fc_mlx
            )
            pt_be.attach_cartridge(
                pt_model, rt, tokenizer=tok, preprobed_gearbox=gb_pt, preprobed_concepts=fc_pt
            )

            mlx_cache = mlx_model.new_cache()
            pt_cache = pt_model.new_cache()

            out_mlx_p = mlx_model(mx.array([full_ids], dtype=mx.int32), cache=mlx_cache)
            mx.eval(out_mlx_p)
            with torch.no_grad():
                out_pt_p = pt_model(
                    torch.tensor([full_ids], dtype=torch.long), past_key_value=pt_cache
                ).numpy()
            np.testing.assert_allclose(np.array(out_mlx_p, dtype=np.float32), out_pt_p, atol=1e-5)

            for step_i, dt in enumerate(decode_toks):
                out_mlx_d = mlx_model(mx.array([[dt]], dtype=mx.int32), cache=mlx_cache)
                mx.eval(out_mlx_d)
                with torch.no_grad():
                    out_pt_d = pt_model(
                        torch.tensor([[dt]], dtype=torch.long), past_key_value=pt_cache
                    ).numpy()
                if step_i in (0, 63, 64, 65, 66, 67):
                    np.testing.assert_allclose(
                        np.array(out_mlx_d, dtype=np.float32), out_pt_d, atol=1e-5
                    )
        finally:
            mlx_be.remove_hooks(mlx_model)
            pt_be.remove_hooks(pt_model)


@unittest.skipUnless(HAS_TORCH, "PyTorch required")
class TestFacetedConceptsPlayCLIAndREPL(unittest.TestCase):
    def test_cli_parser_and_repl_concepts_commands(self):
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--faceted_concepts",
                "/tmp/george_pack.safetensors",
                "--concept_stage",
                "4",
                "--concept_top_k",
                "2",
            ]
        )
        self.assertEqual(args.faceted_concepts, "/tmp/george_pack.safetensors")
        self.assertEqual(args.concept_stage, 4)
        self.assertEqual(args.concept_top_k, 2)
        self.assertFalse(args.no_faceted_concepts)

        emb, layers_w = _build_attn_toy_weights(d_model=16, num_layers=3)
        model = _make_torch_attn_toy(emb, layers_w)
        tok = ToyChatByteTokenizer()
        pack = _make_synthetic_faceted_pack(d_model=16, src_layer=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            st_path, _ = save_faceted_concepts_safetensors(
                os.path.join(tmpdir, "george_pack.safetensors"), pack
            )
            player = CartridgePlayer(
                model=model,
                tokenizer=tok,
                backend="torch",
                precision="fp32",
                instruct_mode="true",
                faceted_concepts_path=st_path,
                concept_stage=4,
                max_tokens=3,
                temperature=0.0,
                quiet=True,
            )
            self.assertIsNone(player.cartridge)
            self.assertIn("Faceted Concepts v2.3 Standalone Active", player.format_cartridge_info())

            # Stage 4 blocks Type-EE (stage_range=(7,7)) and activates timeline shield
            _ = player.generate("乔治和斯内普当年发生了什么？")
            tel_s4 = player.get_last_faceted_concept_telemetry()
            self.assertTrue(tel_s4["enabled"])
            self.assertIn("george_x_snape_ear", tel_s4["stage_blocked_facets"])
            self.assertTrue(tel_s4["stage_shield_applied"])

            # Raise stage to 7 programmatically -> Type-EE fires cleanly
            player.set_concept_stage(7)
            _ = player.generate("乔治和斯内普当年发生了什么？")
            tel_s7 = player.get_last_faceted_concept_telemetry()
            self.assertEqual(tel_s7["type_ee_hits"], ["george_x_snape_ear"])
            self.assertFalse(tel_s7["stage_shield_applied"])

            # REPL /concepts smoke test
            buf = io.StringIO()
            with patch(
                "builtins.input",
                side_effect=[
                    "/concepts stats",
                    "/concepts explain",
                    "/concepts stage 5",
                    "/concepts topk 2",
                    "/concepts off",
                    "/concepts on",
                    "/concepts stage all",
                    "/exit",
                ],
            ):
                with redirect_stdout(buf):
                    player.chat_loop()
            out_txt = buf.getvalue()
            self.assertIn("Faceted Concepts", out_txt)
            self.assertIn("type_ef_scores=", out_txt)
            self.assertIn("Concept stage set to 5", out_txt)
            self.assertIn("Concept top_k set to 2", out_txt)
            self.assertIn("Faceted Concepts set to OFF", out_txt)
            self.assertIn("Faceted Concepts set to ON", out_txt)
            self.assertIn("Concept stage set to all", out_txt)

            player.unmount_faceted_concepts()
            self.assertIn("No Cartridge currently loaded", player.format_cartridge_info())


if __name__ == "__main__":
    unittest.main()
