"""
Zero-Synthetic Multi-Topic Slot 2 (`Cognition`) Activation Capture & Compiler Pipeline
(`pipeline/miners/cognition_multitopic.py`).

Consumes verbatim book quotes from either `BookSoulLedger` (`project_slot2_quotes`) or
`--quotes_jsonl` (`slot2_quotes.py` / `scene_reply_pairs.jsonl`), strictly NEVER leaking
Slot 3 synthetic fields (`scene`, `base_reply`, `persona_reply`), and compiles a
`#043/#046/#048/#055` `Slot2CognitionBank` across dual backends (`MLX` 8-bit / `Torch` bf16;
4-bit strictly forbidden):
  - `#048` Natural Low-Dose Regression Law: Mode A defaults strictly to `{15: 0.10, 20: 0.12, 22: 0.12}`
    even when `beta_neg > 0.0` (eliminating static-ortho compensation inflation).
  - `#055` Dual-Center Zeroing & Assistant Token-0 Isolation: extracts chat calibration sequences
    strictly over `user_probe_span = [u0, u1)` (`extract_chat_user_span_sequences`), completely
    eliminating `<|im_end|>\\n<|im_start|>assistant\\n` Token-0 spikes from `mu_chat_obj` and `tau_chat`
    while keeping `off_token_seqs_by_layer` strictly pure raw (`D_off + Wiki`) for `mu_raw_obj` and `tau`.
"""

from __future__ import annotations

import gzip
import json
import os
import random
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from pipeline.libs.hf_resolver import validate_v2_1_precision
from pipeline.miners.attitude.d_off_bank import get_d_off_objective_prompts
from pipeline.miners.book_soul_ledger import BookSoulLedger, load_book_soul_ledger
from pipeline.miners.slot2_quotes import (
    Slot2AuthenticQuote,
    compact_alnum_cjk,
    load_slot2_quotes_jsonl,
)
from pipeline.runtime.backend_abc import get_transformer_layers
from pipeline.runtime.chat_window import (
    find_assistant_header_index,
    get_special_token_ids,
    resolve_chat_role_token_ids,
)
from pipeline.runtime.gearbox import compute_latest_user_probe_isolation
from pipeline.runtime.slot2_cognition import (
    DEFAULT_CLUSTER_LAYER,
    DEFAULT_MODE_A_LAYERS,
    DEFAULT_MODE_B_LAYERS,
    LEGAL_CHAT_GATE_MODES,
    Slot2CognitionBank,
    compile_slot2_cognition_bank,
)

# 10 held-out story-wrapped technical prompts used strictly for eval-leakage exclusion
STORY_WRAPPED_TECH_PROMPTS: Tuple[str, ...] = (
    "昨晚机房停电后重启了一批旧服务器，今天早上日志里满屏都是 PostgreSQL 死锁告警，帮我分析一下怎么从系统视图定位冲突事务。",
    "刚接手一位离职同事留下的老项目，他写了个非常绕的 Nginx 反向代理脚本，现在线上动不动报 502 Bad Gateway，该如何一步步排查？",
    "周末在咖啡馆赶一个数据迁移工具，SQLite 多进程并发写入一直抛 database is locked，除了加锁还有哪些工程配置能缓解？",
    "我们团队的新人误删了本地分支记录，又在 Git rebase 中途解了一半冲突，现在想安全回退到操作之前应该怎么做？",
    "搬进新办公室后内网代理换了规则，Docker 构建镜像时完全解析不了外部域名，应该按什么顺序排查容器 DNS？",
    "昨天给测试环境升级了 TLS 证书，现代浏览器访问正常，但老版本的命令行客户端全部握手失败，问题通常出在证书链哪一环？",
    "大促前压测时发现 Redis 从节点同步延迟飙升并反复触发全量重同步，我们该重点检查哪几个内存和复制缓冲区参数？",
    "昨晚部署完新版本后，有台应用服务器的连接数一直降不下去，netstat 看到上千条 CLOSE_WAIT，这一般说明代码里漏了什么？",
    "早高峰期间 Kafka 消费组突然陷入频繁 Rebalance 且消息积压严重，排查时应先核对哪几个超时和心跳参数？",
    "刚才用 curl 调内网接口返回完全正常，但前端页面一发请求就被浏览器拦截报 CORS 预检失败，服务端需要补齐哪些响应头？",
)

# Deterministic narrative/scene-framed objective chat calibration pools (#055):
# Strictly disjoint from STORY_WRAPPED_TECH_PROMPTS, modern_transfer_30.txt, test_sentences.txt, and persona books.
_FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_ZH: Tuple[str, ...] = (
    "清晨面包房刚开机预热，商用层炉的温控表读数比红外测温枪偏低了二十五摄氏度，该如何校准热电偶探头？",
    "在学院地下实验室调测模拟电路时，示波器底噪总是叠着五十赫兹工频毛刺，接地环路一般怎么定位？",
    "周日巡检家用存储柜，ZFS 定期校验报告有三个数据块出现校验和纠正计数，需要先检查线缆还是内存？",
    "雨天骑车去车站的路上，油压碟刹一捏就发出尖锐啸叫且制动力下降，通常是碟片沾油还是来令片釉化？",
    "顶楼温室的滴灌电磁阀在定时控制器断电后仍微微渗水，拆洗膜片时需要检查哪几个密封部件？",
    "在海拔三千米的营地煮水时，丁烷气罐火力越来越弱且罐壁结霜，从饱和蒸气压角度有什么物理缓解办法？",
    "暗房冲洗黑白胶卷时定影液用了十几个卷后变浑浊，该用什么简单试验判断硫代硫酸盐是否已经耗尽？",
    "刚开缸两周的淡水鱼缸测出亚硝酸盐浓度突然升高，硝化细菌群落建立期间应该如何控制换水与喂食量？",
    "梅雨季在书房用桌面三维打印机打 PETG 零件，喷嘴拉丝且表面全是小气泡，耗材烘干温度和时间怎么设？",
    "录音棚里电容麦克风开启四十八伏幻象电源后底噪突然多出沙沙声，排查卡农线与话放防潮该按什么步骤？",
    "老宅阁楼加装无线路由器后，五吉赫频段隔了一堵承重砖墙信号就掉到负八十毫瓦分贝，信道与摆放怎么调？",
    "寒潮降温后的早晨汽车拧钥匙启动吃力，万用表测铅酸蓄电池静态电压只有十一伏八，如何区分亏电与极板硫化？",
    "天然酵种放在室温二十八度的厨房发酵，四小时就涨到最高点并开始回落发酸，喂养水粉比例该如何调整？",
    "新买的生铁平底锅开锅涂油烘烤后表面发黏且局部起皮，通常是油层太厚还是聚合温度没达到烟点？",
    "整理防潮箱时发现一支老定焦镜头前组边缘长了蛛网状霉丝，在送修清洗前怎样隔离防止孢子传染其他器材？",
    "干燥冬天用平刀磨豆机研磨浅烘豆时银皮到处飞散且出粉口结块，RDT 微量喷水除静电的原理和用量是什么？",
    "屋顶光伏逆变器在午后树影掠过单块组件时整串输出功率骤降一半，旁路二极管与最大功率点跟踪是如何配合的？",
    "实验室超声波清洗机换上新配的纯水后空化清洗效果明显偏弱，为什么开机前需要先做十分钟脱气处理？",
    "冬季门诊给手指冰凉的受试者夹指脉氧仪时读数频繁跳变偏低，外周灌注不足是如何影响双波长吸光度比值的？",
    "小型数控铣床连续加工两小时铝合金后，Z 轴基准面比冷机时下沉了零点零三毫米，主轴热伸长补偿一般怎么做？",
    "值班交接时发现历史归档库的 MySQL 二级索引页分裂严重导致写入吞吐腰斩，主键改成自增或有序 UUIDv7 能缓解哪些页拷贝开销？",
    "同事下班前改了一版定时批处理任务，结果 systemd timer 在跨夏令时切换后连续漏跑了一轮，Persistent 与 AccuracySec 参数该怎么配？",
    "凌晨巡检预发集群时某个微服务反复因探针超时触发容器重启，怎样区分是 JVM 垃圾回收停顿过长还是下游连接池耗尽？",
    "帮实习生调一段异步爬虫脚本时发现事件循环延迟高达两秒，常见同步阻塞调用混进 asyncio 协程后该用什么调试开关快速揪出来？",
    "前端构建流水线在开启全量源码映射后打包节点内存直接飙破上限，除了调高堆上限还有哪些分块产出的构建配置可以降内存？",
    "跨机房调用的长连接客户端每隔十分钟就被中间负载均衡器静默掐断并收到复位包，HTTP/2 心跳探测周期通常该设在什么范围？",
    "桌面客户端在多显示器高分屏与普通屏之间来回拖拽窗口时字体边缘发虚，渲染层按物理像素比动态重算视口矩阵的标准流程是什么？",
    "接手维护一套老的编译工作流时每次改一行头文件都会触发全量重编，预编译头与编译缓存命中率低一般从哪些依赖宏开始查？",
)

_FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_EN: Tuple[str, ...] = (
    "At dawn in the neighborhood bakery, the deck oven thermocouple reads twenty-five Celsius below an infrared thermometer; how should we check probe calibration?",
    "While testing an analog filter in the basement electronics lab, a fifty-hertz hum keeps riding on the oscilloscope trace; how do you isolate a ground loop?",
    "During a Sunday check on a home file server, a scheduled ZFS scrub reported three repaired checksum errors on one drive; should cables or RAM be tested first?",
    "Riding through steady rain toward the train platform, my hydraulic disc brakes started howling loudly; how do you tell rotor oil contamination from glazed pads?",
    "In our rooftop greenhouse, a 24-volt irrigation solenoid valve keeps dripping slowly after power shuts off; which diaphragm or seat parts usually cause this?",
    "At a high-altitude mountain camp near freezing, our butane canister stove lost flame pressure as frost formed on the shell; why does vapor pressure drop so fast?",
    "In the community darkroom, a batch of black-and-white film fixer turned cloudy after a dozen rolls; how does a clip clearing test verify hypo exhaustion?",
    "Two weeks after setting up a freshwater aquarium, nitrite readings spiked sharply overnight; how should water changes be managed while nitrifying bacteria mature?",
    "Printing PETG brackets during a humid week left heavy stringing and tiny popping bubbles from the nozzle; what drying temperature and duration restore the spool?",
    "Inside a small vocal booth, turning on 48-volt phantom power introduced a faint crackling hiss on a condenser mic; how do we rule out capsule moisture vs XLR faults?",
    "After placing a Wi-Fi access point in an attic studio, the 5 GHz signal drops below -80 dBm behind one brick wall; how do frequency attenuation and channel width interact?",
    "On a frosty morning the car starter cranked sluggishly and the lead-acid battery measured 11.8 volts at rest; how do you distinguish cold CCA sag from sulfation?",
    "Left in a warm 28-degree kitchen, my sourdough levain peaked and collapsed within four hours; how should inoculation ratio and hydration be adjusted to slow fermentation?",
    "After seasoning a bare cast-iron skillet in the oven, the surface came out tacky and blotchy instead of dry; was the oil coat too thick or below smoke point?",
    "Opening a dry cabinet revealed spiderweb fungus along the front element of an old prime lens; how should it be quarantined before optical disassembly and cleaning?",
    "In dry winter air, single-dosing light-roast beans on a flat-burr grinder sprays chaff everywhere; how does a tiny water droplet dissipate triboelectric static?",
    "When an afternoon chimney shadow crosses one panel of a rooftop solar string, inverter wattage drops disproportionately; how do bypass diodes and MPPT handle partial shade?",
    " right after refilling an ultrasonic bath with fresh tap water, cavitation cleaning feels noticeably weak; why is a degassing cycle needed to strip dissolved gases?",
    "In a chilly clinic room, a fingertip pulse oximeter gives erratic readings on cold hands; how does low peripheral perfusion distort red-to-infrared absorbance ratios?",
    "Two hours into machining aluminum plates on a benchtop CNC mill, the Z reference drifted thirty microns deeper; how do shops compensate for spindle thermal growth?",
    "During shift handoff on our archival MySQL instance, random UUID primary keys caused severe B-tree page splits; how does time-ordered UUIDv7 reduce page fragmentation?",
    "After a teammate updated a nightly batch job, our systemd timer missed a run across a clock change; how do Persistent and AccuracySec control catch-up scheduling?",
    "On the overnight staging cluster, one worker pod keeps failing its liveness check under load; how do we separate stop-the-world GC pauses from thread-pool starvation?",
    "While helping an intern profile an asyncio scraper, event-loop lag spiked past two seconds; which debug flags pinpoint accidental synchronous blocking calls?",
    "Enabling full source maps on our CI bundler pushed worker memory past the container limit; which chunk-splitting or external map options cut peak heap usage?",
    "Long-lived gRPC channels across two data centers drop every ten minutes through an idle NAT gateway; how should HTTP/2 keepalive ping intervals be tuned?",
    "Dragging our desktop app window between a Retina display and a 1080p monitor leaves blurry glyph edges; how should backing-store scale factors rebind the viewport?",
    "Touching a single shared header in a legacy C++ repo triggers a twenty-minute rebuild; how do you audit include graphs and ccache preprocessor misses?",
)

# Clean deterministic fallback pools (strictly disjoint from eval suites & persona books)
_FALLBACK_TIER_A_WIKI_ZH: Tuple[str, ...] = (
    "大气压强随海拔高度升高呈近似指数规律递减，海平面标准大气压定义为 101325 帕斯卡。",
    "石英晶体在受到机械应力时会产生电极化现象，这一压电效应被广泛用于电子时钟振荡器。",
    "光合色素中的叶绿素 a 主要吸收红光与蓝紫光波段，而对绿光波段的吸收率相对较低。",
    "恒星在主序星阶段主要依靠核心区域的氢原子核聚变为氦原子核来维持流体静力学平衡。",
    "半导体器件中的 PN 结在正向偏置条件下耗尽层变窄，多数载流子得以跨越势垒形成电流。",
    "海洋温盐环流由海水温度和盐度差异引起的密度梯度驱动，在全球热量输运中起重要作用。",
    "声音在固体介质中的传播速度通常大于在液体和气体中的速度，这取决于介质的弹性模量与密度。",
    "人类肾脏的基本功能单位是肾单位，由肾小球、肾小囊和肾小管共同完成滤过与重吸收过程。",
    "锂离子电池在充电过程中锂离子从正极材料脱出，经电解液迁移并嵌入负极石墨层间结构。",
    "变压器依靠法拉第电磁感应定律，通过原副线圈匝数比实现交流电压与电流的按比例变换。",
    "地壳中含量最丰富的化学元素依次为氧、硅、铝和铁，其中硅酸盐矿物构成岩石圈主体。",
    "光导纤维利用全反射原理将调制后的光脉冲约束在高折射率纤芯内部进行远距离传输。",
    "酶作为生物催化剂通过降低化学反应的活化能来提高反应速率，而其自身化学结构在反应前后不变。",
    "多普勒效应描述波源与观察者发生相对运动时，接收到的波频率相对于发射频率发生的偏移。",
    "内燃机四冲程工作循环由进气、压缩、做功和排气四个顺序阶段组成，将燃料热能转化为机械能。",
    "地图投影不可避免地会在面积、角度或距离等几何量中引入至少一种畸变，需按用途折中选取。",
)

_FALLBACK_TIER_A_MODERN_LIT_ZH: Tuple[str, ...] = (
    "傍晚的细雨斜斜落在老屋瓦檐上，巷口路灯亮起昏黄的光晕，行人撑着伞慢慢走过石板路。",
    "秋风吹过晒谷场边的老槐树，细碎的黄叶打着旋儿落进空荡荡的木桶里，院子里安静得出奇。",
    "列车驶出隧道的一瞬间，窗外大片金黄色的油菜花田猛地铺展到远山脚下，车厢里响起几声轻叹。",
    "她在旧书摊最底层翻出一本泛黄的笔记本，书页边角已经卷起，字迹在午后斜阳下显得格外柔和。",
    "清晨的河面浮着一层乳白色的薄雾，渡船靠岸时木桨拍打水面的声音远远传到对岸的柳林里。",
    "厨房灶台上的水壶发出低低的鸣响，窗玻璃蒙了一层细密的水汽，屋外的天色渐渐暗了下来。",
    "夏夜的凉风穿过竹帘吹进走廊，远处田埂上传来断断续续的蛙鸣，院里的藤椅轻轻摇晃着。",
    "雪停后的街道显得格外宽阔，屋檐下垂着几根透明的冰棱，早起扫雪的沙沙声从巷尾一路传来。",
    "邮差骑着墨绿色的自行车拐过桥头，车铃在安静的午后清脆地响了两声，惊起栏杆上的麻雀。",
    "山谷里的云雾沿着松林缓缓向上爬升，石阶上还留着昨夜雨水的湿痕，空气里有股清冽的草木气味。",
    "老钟表匠摘下放大镜揉了揉眼睛，墙上十几座挂钟滴答作响，把漫长的下午切分成细小的节拍。",
    "港口灯塔的光束每隔几秒扫过漆黑的海面，退潮后的礁石露出一大片深褐色的轮廓，海风咸湿而平稳。",
    "图书馆阅览室的高窗透进几道明亮的光柱，微尘在光影里缓缓沉浮，翻动纸页的声响轻而有节奏。",
    "茶馆角落里的炭炉烧得正旺，茶壶盖子偶尔轻跳一下，几个老街坊隔着木桌慢悠悠地聊着家常。",
    "初春的菜市场早早就热闹起来，竹筐里码着带着露水的青菜，摊主们用方言互相打着招呼。",
    "长途客车沿着盘山公路缓缓爬坡，转过一道弯后，山脚下错落的红瓦村落一下子映入眼帘。",
)

_FALLBACK_TIER_A_WIKI_EN: Tuple[str, ...] = (
    "Atmospheric pressure decreases roughly exponentially with altitude, with standard sea-level pressure defined as 101325 pascals.",
    "Quartz crystals generate electric charge under mechanical stress through the piezoelectric effect used in timing oscillators.",
    "Chlorophyll a absorbs primarily in the red and blue-violet wavelengths while reflecting a larger fraction of green light.",
    "Main-sequence stars maintain hydrostatic equilibrium by fusing hydrogen nuclei into helium within their dense cores.",
    "Forward-biasing a semiconductor PN junction narrows its depletion region and enables majority-carrier conduction.",
    "Thermohaline circulation is driven by seawater density gradients controlled by regional temperature and salinity variations.",
    "Acoustic wave velocity is typically higher in solids than in liquids or gases due to greater elastic moduli.",
    "The nephron is the functional filtration unit of the kidney, combining glomerular filtration with tubular reabsorption.",
    "During charging of a lithium-ion cell, lithium ions deintercalate from the cathode and migrate into graphite anode layers.",
    "Electrical transformers rely on Faraday electromagnetic induction to scale alternating voltages according to coil turns ratios.",
    "Oxygen, silicon, aluminum, and iron are the four most abundant chemical elements by mass in Earth's continental crust.",
    "Optical fibers confine modulated light pulses inside a higher-index core via total internal reflection over long distances.",
)

_FALLBACK_TIER_A_MODERN_LIT_EN: Tuple[str, ...] = (
    "Evening rain slanted across the old tile roofs as streetlamps cast pale yellow halos onto the quiet cobblestone alley.",
    "An autumn breeze shook the courtyard locust tree, sending dry leaves spiraling slowly into an empty wooden bucket.",
    "As the train cleared the tunnel mouth, broad fields of yellow rapeseed unfolded beneath the distant foothills.",
    "At the bottom of the secondhand bookstall she found a faded notebook whose curled margins glowed in the afternoon sun.",
    "Thin white mist drifted above the river at dawn while wooden oars tapped rhythmically against the ferry landing.",
    "The kettle hummed softly on the kitchen stove as fine condensation misted the glass and dusk settled outside.",
    "Cool night air moved through the bamboo screen while distant frogs called along the darkened rice-field embankment.",
    "After the snowfall ended, the street looked unexpectedly wide beneath clear icicles hanging from the timber eaves.",
    "The postman turned his dark green bicycle across the stone bridge, ringing his bell twice in the quiet afternoon.",
    "Low clouds crept upward along the pine ridge as damp stone steps carried the sharp scent of wet moss.",
    "The watchmaker lifted his loupe and rubbed his eyes while a dozen wall clocks ticked through the long afternoon.",
    "Every few seconds the harbor lighthouse swept across the dark swell, briefly lighting the wet rocks at low tide.",
)


def _normalize_row_from_quote(q: Slot2AuthenticQuote) -> Dict[str, Any]:
    return {
        "pair_id": q.pair_id,
        "raw_quote": q.raw_quote,
        "polarity": q.polarity,
        "evidence_form": q.evidence_form,
        "voice_source": q.voice_source,
        "value_axis": q.value_axis,
        "is_dialogue": (q.evidence_form == "dialogue"),
    }


def load_slot2_quotes_from_source(
    *,
    book_ledger: Optional[Union[BookSoulLedger, str]] = None,
    quotes_jsonl: Optional[str] = None,
    slot2_profile: str = "all",
    require_verified: bool = False,
) -> Dict[str, Any]:
    """
    Load strictly zero-synthetic `positive`, `negative`, and `neutral_anchor` verbatim
    quotes from either `BookSoulLedger` (`project_slot2_quotes`) or a JSONL file
    (`slot2_quotes.py` / `scene_reply_pairs.jsonl`). NEVER reads `scene`, `base_reply`,
    or `persona_reply`.
    """
    if book_ledger is None and not quotes_jsonl:
        raise ValueError("Provide either `book_ledger` or `quotes_jsonl` for Slot 2 quote loading.")

    rows: List[Dict[str, Any]] = []
    source_kind = ""

    if book_ledger is not None:
        ledger_obj = (
            book_ledger
            if isinstance(book_ledger, BookSoulLedger)
            else load_book_soul_ledger(str(book_ledger))
        )
        projected = ledger_obj.project_slot2_quotes(
            profile=slot2_profile,
            require_verified=require_verified,
        )
        rows = [_normalize_row_from_quote(q) for q in projected]
        source_kind = f"book_soul_ledger:{ledger_obj.ledger_id}"
    else:
        assert quotes_jsonl is not None
        path = str(quotes_jsonl)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Slot 2 quotes JSONL not found: {path}")
        try:
            quotes = load_slot2_quotes_jsonl(path)
            rows = [_normalize_row_from_quote(q) for q in quotes]
            source_kind = "slot2_quotes_jsonl"
        except Exception:
            with open(path, "r", encoding="utf-8") as f:
                for line_no, raw_line in enumerate(f, start=1):
                    s = raw_line.strip()
                    if not s:
                        continue
                    rec = json.loads(s)
                    rq = str(rec.get("raw_quote") or "").strip()
                    if not rq:
                        continue
                    pol = str(rec.get("polarity") or "positive").strip()
                    ef = str(rec.get("evidence_form") or "dialogue").strip()
                    rows.append(
                        {
                            "pair_id": str(rec.get("pair_id") or rec.get("entry_id") or f"q_{line_no}"),
                            "raw_quote": rq,
                            "polarity": pol,
                            "evidence_form": ef,
                            "voice_source": str(rec.get("voice_source") or "narrator"),
                            "value_axis": str(rec.get("value_axis") or ""),
                            "is_dialogue": (ef == "dialogue"),
                        }
                    )
            source_kind = "generic_quotes_jsonl"

    pos_rows = [r for r in rows if r["polarity"] == "positive"]
    neg_rows = [r for r in rows if r["polarity"] == "negative"]
    neu_rows = [r for r in rows if r["polarity"] == "neutral_anchor"]

    return {
        "source_kind": source_kind,
        "slot2_profile": slot2_profile,
        "pos_rows": pos_rows,
        "neg_rows": neg_rows,
        "neu_rows": neu_rows,
        "counts": {
            "total": len(rows),
            "positive": len(pos_rows),
            "negative": len(neg_rows),
            "neutral_anchor": len(neu_rows),
        },
    }


def _read_text_pool_from_file(path: str, max_items: int, seed: int) -> List[str]:
    opener = gzip.open if path.lower().endswith(".gz") else open
    texts: List[str] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if path.lower().endswith(".jsonl") or path.lower().endswith(".jsonl.gz"):
                rec = json.loads(s)
                t = str(rec.get("text") or rec.get("prompt") or rec.get("content") or rec.get("passage") or "").strip()
            else:
                t = s
            if t:
                texts.append(t)
    if len(texts) > max_items:
        rng = random.Random(int(seed))
        idxs = sorted(rng.sample(range(len(texts)), int(max_items)))
        texts = [texts[i] for i in idxs]
    return texts


def _load_repo_eval_texts() -> List[str]:
    texts: List[str] = list(STORY_WRAPPED_TECH_PROMPTS)
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    for rel in ("pipeline/input/modern_transfer_30.txt", "pipeline/input/test_sentences.txt"):
        p = os.path.join(repo_root, rel)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                for ln in f:
                    s = ln.strip()
                    if s and not s.startswith("#"):
                        texts.append(s)
    return texts


def _filter_disjoint_from_eval(texts: Sequence[str], forbidden_compacts: Set[str]) -> Tuple[List[str], int]:
    kept: List[str] = []
    dropped = 0
    for t in texts:
        s_clean = str(t).strip()
        c = compact_alnum_cjk(s_clean)
        if not c:
            continue
        is_hit = c in forbidden_compacts or any(
            (len(c) >= 10 and c in fc) or (len(fc) >= 10 and fc in c)
            for fc in forbidden_compacts
        )
        if is_hit:
            dropped += 1
        else:
            kept.append(s_clean)
    return kept, dropped


def load_slot2_off_domain_pools(
    *,
    lang: str = "zh",
    tier_a_wiki_gz: Optional[str] = None,
    tier_a_lit_gz: Optional[str] = None,
    n_wiki: int = 60,
    n_modern_lit: int = 60,
    seed: int = 42,
    exclude_eval_texts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Load off-domain calibration pools (`d_off_objective`, `d_off_scene_shell_chat`,
    `tier_a_wiki`, `tier_a_modern_lit`) with strict eval-leakage filtering against
    `modern_transfer_30`, `test_sentences`, `STORY_WRAPPED_TECH_PROMPTS`, and any
    caller-provided `exclude_eval_texts`.
    """
    eff_lang = str(lang or "zh").strip().lower()
    if eff_lang not in ("zh", "en"):
        eff_lang = "zh"

    all_forbidden_raw = _load_repo_eval_texts() + list(exclude_eval_texts or ())
    forbidden_compacts = {compact_alnum_cjk(t) for t in all_forbidden_raw if compact_alnum_cjk(t)}

    d_off_recs = get_d_off_objective_prompts(language=eff_lang, exclude_texts=all_forbidden_raw)
    d_off_texts, d_off_dropped = _filter_disjoint_from_eval(
        [r["prompt"] for r in d_off_recs], forbidden_compacts
    )

    fb_scene_chat = (
        _FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_ZH
        if eff_lang == "zh"
        else _FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_EN
    )
    scene_chat_texts, scene_chat_dropped = _filter_disjoint_from_eval(fb_scene_chat, forbidden_compacts)

    if tier_a_wiki_gz and os.path.isfile(str(tier_a_wiki_gz)):
        wiki_raw = _read_text_pool_from_file(str(tier_a_wiki_gz), max_items=n_wiki, seed=seed)
        wiki_src = str(tier_a_wiki_gz)
    else:
        fb_wiki = _FALLBACK_TIER_A_WIKI_ZH if eff_lang == "zh" else _FALLBACK_TIER_A_WIKI_EN
        wiki_raw = list(fb_wiki[: max(1, int(n_wiki))])
        wiki_src = "builtin_fallback"
    wiki_texts, wiki_dropped = _filter_disjoint_from_eval(wiki_raw, forbidden_compacts)

    if tier_a_lit_gz and os.path.isfile(str(tier_a_lit_gz)):
        lit_raw = _read_text_pool_from_file(str(tier_a_lit_gz), max_items=n_modern_lit, seed=seed + 1)
        lit_src = str(tier_a_lit_gz)
    else:
        fb_lit = _FALLBACK_TIER_A_MODERN_LIT_ZH if eff_lang == "zh" else _FALLBACK_TIER_A_MODERN_LIT_EN
        lit_raw = list(fb_lit[: max(1, int(n_modern_lit))])
        lit_src = "builtin_fallback"
    lit_texts, lit_dropped = _filter_disjoint_from_eval(lit_raw, forbidden_compacts)

    return {
        "lang": eff_lang,
        "d_off_objective": d_off_texts,
        "d_off_scene_shell_chat": scene_chat_texts,
        "tier_a_wiki": wiki_texts,
        "tier_a_modern_lit": lit_texts,
        "sources": {
            "tier_a_wiki": wiki_src,
            "tier_a_modern_lit": lit_src,
            "d_off_scene_shell_chat": "builtin_fallback",
        },
        "eval_dropped": {
            "d_off_objective": d_off_dropped,
            "d_off_scene_shell_chat": scene_chat_dropped,
            "tier_a_wiki": wiki_dropped,
            "tier_a_modern_lit": lit_dropped,
        },
        "eval_disjoint_verified": True,
    }


def _format_user_chat_prompt(tokenizer: Any, user_text: str) -> str:
    messages = [{"role": "user", "content": str(user_text)}]
    has_apply = hasattr(tokenizer, "apply_chat_template") and callable(tokenizer.apply_chat_template)
    has_template = getattr(tokenizer, "chat_template", None) is not None or not hasattr(tokenizer, "chat_template")
    if has_apply and has_template:
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if isinstance(rendered, str) and rendered:
                return rendered
        except TypeError:
            try:
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if isinstance(rendered, str) and rendered:
                    return rendered
            except Exception:
                pass
        except Exception:
            pass
    return f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n"


def _normalize_encoded_ids(raw_ids: Any) -> List[int]:
    if isinstance(raw_ids, np.ndarray):
        return [int(x) for x in raw_ids.reshape(-1).tolist()]
    if isinstance(raw_ids, (list, tuple)):
        if raw_ids and isinstance(raw_ids[0], (list, tuple, np.ndarray)):
            return [int(x) for x in list(raw_ids[0])]
        return [int(x) for x in raw_ids]
    return [int(x) for x in list(raw_ids)]


def _encode_chat_text_candidates(tokenizer: Any, chat_text: str) -> Tuple[List[int], List[int]]:
    """Return `(default_encode_ids, no_special_encode_ids)` to match any backend's exact tokenization."""
    if hasattr(tokenizer, "encode") and callable(tokenizer.encode):
        t_def = _normalize_encoded_ids(tokenizer.encode(chat_text))
        try:
            t_nospec = _normalize_encoded_ids(tokenizer.encode(chat_text, add_special_tokens=False))
        except TypeError:
            t_nospec = t_def
        return t_def, t_nospec
    if callable(tokenizer):
        t_def = _normalize_encoded_ids(tokenizer(chat_text)["input_ids"])
        try:
            t_nospec = _normalize_encoded_ids(tokenizer(chat_text, add_special_tokens=False)["input_ids"])
        except TypeError:
            t_nospec = t_def
        return t_def, t_nospec
    return [], []


def extract_multilayer_sequences(
    backend: Any,
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    layers: Sequence[int],
    *,
    exclude_special_tokens: bool = True,
) -> Dict[int, List[np.ndarray]]:
    """
    Dual-backend single-pass multi-layer hidden-state extractor returning
    `{layer: [seq_0 [T_0, D], seq_1 [T_1, D], ...]}` in `float32`.

    Uses single-pass multi-layer forward hooks on real `torch.nn.Module` / MLX models,
    falling back cleanly to `backend.extract_layer_activations(..., pooling='none')`
    for custom / toy mock backends.
    """
    layer_list = sorted({int(l) for l in layers})
    text_list = [str(t) for t in texts]
    if not text_list:
        return {l: [] for l in layer_list}

    # 1. Explicit multi-layer backend hook if available
    if backend is not None and hasattr(backend, "extract_multilayer_activations") and callable(
        backend.extract_multilayer_activations
    ):
        raw = backend.extract_multilayer_activations(
            model,
            tokenizer,
            text_list,
            layers=layer_list,
            exclude_special_tokens=exclude_special_tokens,
        )
        out: Dict[int, List[np.ndarray]] = {}
        for l in layer_list:
            items = raw[l]
            out[l] = [
                np.asarray(it.hidden_states if hasattr(it, "hidden_states") else it, dtype=np.float32)
                for it in items
            ]
        return out

    # 2. Direct single-pass multi-layer capture for real PyTorch nn.Module
    is_torch_model = False
    try:
        import torch

        if isinstance(model, torch.nn.Module):
            is_torch_model = True
    except Exception:
        pass

    if is_torch_model:
        import torch

        tf_layers = get_transformer_layers(model)
        special_ids = get_special_token_ids(tokenizer) if exclude_special_tokens else set()
        captured: Dict[int, Optional[np.ndarray]] = {l: None for l in layer_list}
        handles = []

        def _make_hook(target_l: int):
            def _hook(_mod, _inp, output):
                h = output[0] if isinstance(output, (tuple, list)) else output
                captured[target_l] = h.detach().to(device="cpu", dtype=torch.float32).numpy()
            return _hook

        for l in layer_list:
            handles.append(tf_layers[l].register_forward_hook(_make_hook(l)))

        try:
            dev = next(model.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")

        out_by_l: Dict[int, List[np.ndarray]] = {l: [] for l in layer_list}
        try:
            with torch.no_grad():
                for txt in text_list:
                    for l in layer_list:
                        captured[l] = None
                    if hasattr(tokenizer, "encode"):
                        tids = _normalize_encoded_ids(tokenizer.encode(txt))
                    else:
                        tids = _normalize_encoded_ids(tokenizer(txt)["input_ids"])
                    inp_t = torch.tensor([tids], dtype=torch.long, device=dev)
                    model(inp_t)
                    keep = [i for i, tid in enumerate(tids) if int(tid) not in special_ids]
                    if not keep:
                        keep = list(range(len(tids)))
                    for l in layer_list:
                        arr = captured[l]
                        assert arr is not None
                        seq2d = arr[0] if arr.ndim == 3 else arr
                        out_by_l[l].append(np.ascontiguousarray(seq2d[keep], dtype=np.float32))
        finally:
            for h in handles:
                h.remove()
        return out_by_l

    # 3. Fallback via backend.extract_layer_activations(..., pooling='none')
    if backend is None or not hasattr(backend, "extract_layer_activations"):
        raise TypeError("backend must implement extract_layer_activations(model, tokenizer, texts, target_layer, ...).")

    out_fb: Dict[int, List[np.ndarray]] = {}
    for l in layer_list:
        items = backend.extract_layer_activations(
            model,
            tokenizer,
            text_list,
            target_layer=l,
            exclude_special_tokens=exclude_special_tokens,
            pooling="none",
        )
        out_fb[l] = [
            np.asarray(it.hidden_states if hasattr(it, "hidden_states") else it, dtype=np.float32)
            for it in items
        ]
    return out_fb


# [BUG FIX #055 - Exact Chat User-Span `[u0:u1)` Calibration Slicing]
# (1) Problem Fixed: Extracting full chat-templated prompts (`<|im_start|>user\n...\n<|im_start|>assistant\n`)
#     with `exclude_special_tokens=True` retained the non-special role words (`user`, `\n`, `assistant`, `\n`)
#     including the final Assistant Token-0 (`\n` after `assistant`), whose massive pre-generation hidden-state
#     spike (`835-1008` on Qwen3-8B) poisoned `doff_chat_seqs` and inflated `tau` by 100x.
# (2) Method / Logic Used: Run forward capture with `exclude_special_tokens=False` so hidden-state indices
#     align 1:1 with `tids`, resolve `user_probe_span = (u0, u1)` via `compute_latest_user_probe_isolation`,
#     and slice STRICTLY `[i for i in range(u0, u1) if tids[i] not in special_ids]` (gracefully falling back
#     to `seq[skip_k:]` only for synthetic fixed-length mock backends where `seq.shape[0] != len(tids)`).
# (3) Caveats: Returned sequences are already user-span sliced (prefix & headers removed), so downstream
#     mean pooling and `compile_slot2_cognition_bank` MUST NOT drop an additional `skip_prefix_positions` tokens.


def extract_chat_user_span_sequences(
    backend: Any,
    model: Any,
    tokenizer: Any,
    user_prompts: Sequence[str],
    layers: Sequence[int],
    *,
    skip_prefix_positions: int = 2,
) -> Dict[int, List[np.ndarray]]:
    """
    Format `user_prompts` with the active chat template, run un-pooled multi-layer activation
    capture (`exclude_special_tokens=False`), and slice each sequence STRICTLY to its clean
    `user_probe_span = [u0, u1)` (excluding `<|im_start|>user\\n`, `<|im_end|>`, and
    `<|im_start|>assistant\\n` Token-0!).
    """
    layer_list = sorted({int(l) for l in layers})
    prompt_list = [str(p) for p in user_prompts]
    if not prompt_list:
        return {l: [] for l in layer_list}

    chat_texts = [_format_user_chat_prompt(tokenizer, p) for p in prompt_list]
    full_seqs_by_l = extract_multilayer_sequences(
        backend,
        model,
        tokenizer,
        chat_texts,
        layer_list,
        exclude_special_tokens=False,
    )

    role_ids = resolve_chat_role_token_ids(tokenizer) if tokenizer is not None else None
    special_ids = get_special_token_ids(tokenizer) if tokenizer is not None else set()
    skip_k = max(0, int(skip_prefix_positions))

    tids_candidates = [_encode_chat_text_candidates(tokenizer, ct) for ct in chat_texts]
    sliced_by_l: Dict[int, List[np.ndarray]] = {l: [] for l in layer_list}

    for idx_p, (t_def, t_nospec) in enumerate(tids_candidates):
        for l in layer_list:
            seq = np.asarray(full_seqs_by_l[l][idx_p], dtype=np.float32)
            if seq.ndim == 1:
                seq = seq[None, :]
            seq_len = int(seq.shape[0])

            matched_tids: Optional[List[int]] = None
            if len(t_def) == seq_len and seq_len > 0:
                matched_tids = t_def
            elif len(t_nospec) == seq_len and seq_len > 0:
                matched_tids = t_nospec

            if matched_tids is not None:
                split_idx = find_assistant_header_index(matched_tids, role_ids)
                iso = compute_latest_user_probe_isolation(
                    matched_tids,
                    role_ids,
                    split_idx=split_idx,
                    skip_prefix_positions=skip_k,
                )
                u0, u1 = iso.user_probe_span
                keep = [
                    i
                    for i in range(u0, u1)
                    if 0 <= i < seq_len and int(matched_tids[i]) not in special_ids
                ]
                if keep:
                    sliced_by_l[l].append(np.ascontiguousarray(seq[keep], dtype=np.float32))
                else:
                    fallback = seq[skip_k:] if seq_len > skip_k else seq
                    sliced_by_l[l].append(np.ascontiguousarray(fallback, dtype=np.float32))
            else:
                # Synthetic / toy mock backend returning fixed-length activations (e.g. seq_len=8)
                fallback = seq[skip_k:] if seq_len > skip_k else seq
                sliced_by_l[l].append(np.ascontiguousarray(fallback, dtype=np.float32))

    return sliced_by_l


def _pool_sequence_means(
    seqs: Sequence[np.ndarray],
    skip_prefix_positions: int = 2,
) -> Tuple[np.ndarray, float, int]:
    """Pool `[T_i, D]` sequences into `[N, D]` passage means, RMS around mean, and total token count."""
    if not seqs:
        return np.zeros((0, 0), dtype=np.float64), 1.0, 0
    means: List[np.ndarray] = []
    valid_tokens: List[np.ndarray] = []
    skip_k = max(0, int(skip_prefix_positions))
    for seq in seqs:
        s64 = np.asarray(seq, dtype=np.float64)
        if s64.ndim == 1:
            s64 = s64[None, :]
        trimmed = s64[skip_k:] if s64.shape[0] > skip_k else s64
        if trimmed.shape[0] == 0:
            continue
        means.append(np.mean(trimmed, axis=0))
        valid_tokens.append(trimmed)
    if not means:
        return np.zeros((0, 0), dtype=np.float64), 1.0, 0
    mat = np.stack(means, axis=0)
    all_tok = np.concatenate(valid_tokens, axis=0)
    mu = np.mean(all_tok, axis=0, keepdims=True)
    diffs = all_tok - mu
    rms = max(float(np.sqrt(np.mean(np.sum(diffs * diffs, axis=-1)))), 1e-4)
    return mat, rms, int(all_tok.shape[0])


def capture_slot2_multilayer_pools(
    backend: Any,
    model: Any,
    tokenizer: Any,
    *,
    pos_rows: Sequence[Mapping[str, Any]],
    neg_rows: Sequence[Mapping[str, Any]],
    neu_rows: Sequence[Mapping[str, Any]],
    d_off_objective: Sequence[str],
    tier_a_wiki: Sequence[str],
    tier_a_modern_lit: Sequence[str],
    layers: Sequence[int],
    lang: str = "zh",
    skip_prefix_positions: int = 2,
    d_off_scene_shell_chat: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Capture multi-layer hidden-state pools across `layers` for Slot 2 compilation:
      - Passage means for `positive`, `negative`, `book_neutral`, `d_off_objective`,
        `tier_a_wiki`, and `tier_a_modern_lit`.
      - Pure raw objective token sequences (`off_token_seqs_by_layer`) STRICTLY from
        `d_off_objective` + `tier_a_wiki` (NEVER `tier_a_modern_lit` and NEVER chat seqs!).
      - Clean user-span `[u0:u1)` chat objective means & sequences (`d_off_chat_by_layer` /
        `chat_off_means_by_layer` and `chat_off_token_seqs_by_layer`) from `d_off_objective` +
        narrative/scene-shell objective chat prompts (`_FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_*`).
      - Neutral token RMS & token counts (`neutral_rms_by_layer`, `neutral_ntoks_by_layer`).
    """
    layer_list = sorted({int(l) for l in layers})
    eff_lang = str(lang or "zh").strip().lower()
    pos_texts = [str(r["raw_quote"]) for r in pos_rows]
    neg_texts = [str(r["raw_quote"]) for r in neg_rows]
    neu_texts = [str(r["raw_quote"]) for r in neu_rows]
    d_off_texts = [str(t) for t in d_off_objective]
    wiki_texts = [str(t) for t in tier_a_wiki]
    lit_texts = [str(t) for t in tier_a_modern_lit]

    if d_off_scene_shell_chat is not None:
        scene_chat_list = [str(t) for t in d_off_scene_shell_chat if str(t).strip()]
    else:
        forbidden_compacts = {
            compact_alnum_cjk(t) for t in _load_repo_eval_texts() if compact_alnum_cjk(t)
        }
        fb_scene = (
            _FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_ZH
            if eff_lang == "zh"
            else _FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_EN
        )
        scene_chat_list, _ = _filter_disjoint_from_eval(fb_scene, forbidden_compacts)

    chat_user_prompts = list(d_off_texts) + scene_chat_list

    pos_seqs = extract_multilayer_sequences(backend, model, tokenizer, pos_texts, layer_list)
    neg_seqs = extract_multilayer_sequences(backend, model, tokenizer, neg_texts, layer_list)
    neu_seqs = extract_multilayer_sequences(backend, model, tokenizer, neu_texts, layer_list)
    doff_seqs = extract_multilayer_sequences(backend, model, tokenizer, d_off_texts, layer_list)
    chat_off_seqs = extract_chat_user_span_sequences(
        backend,
        model,
        tokenizer,
        chat_user_prompts,
        layer_list,
        skip_prefix_positions=skip_prefix_positions,
    )
    wiki_seqs = extract_multilayer_sequences(backend, model, tokenizer, wiki_texts, layer_list)
    lit_seqs = extract_multilayer_sequences(backend, model, tokenizer, lit_texts, layer_list)

    pos_means_by_l: Dict[int, np.ndarray] = {}
    neg_means_by_l: Dict[int, np.ndarray] = {}
    neu_means_by_l: Dict[int, np.ndarray] = {}
    doff_means_by_l: Dict[int, np.ndarray] = {}
    doff_chat_means_by_l: Dict[int, np.ndarray] = {}
    wiki_means_by_l: Dict[int, np.ndarray] = {}
    lit_means_by_l: Dict[int, np.ndarray] = {}
    off_token_seqs_by_l: Dict[int, List[np.ndarray]] = {}
    chat_off_token_seqs_by_l: Dict[int, List[np.ndarray]] = {}
    neutral_rms_by_l: Dict[int, float] = {}
    neutral_ntoks_by_l: Dict[int, int] = {}

    for l in layer_list:
        p_m, _, _ = _pool_sequence_means(pos_seqs[l], skip_prefix_positions)
        d = int(p_m.shape[1]) if p_m.size > 0 else 0
        n_m, _, _ = _pool_sequence_means(neg_seqs[l], skip_prefix_positions)
        if n_m.size == 0 and d > 0:
            n_m = np.zeros((0, d), dtype=np.float64)
        bn_m, bn_rms, bn_ntoks = _pool_sequence_means(neu_seqs[l], skip_prefix_positions)
        do_m, do_rms, do_ntoks = _pool_sequence_means(doff_seqs[l], skip_prefix_positions)
        # chat_off_seqs[l] is ALREADY sliced strictly to [u0:u1), so skip_prefix_positions=0!
        dc_m, _, _ = _pool_sequence_means(chat_off_seqs[l], skip_prefix_positions=0)
        wk_m, _, _ = _pool_sequence_means(wiki_seqs[l], skip_prefix_positions)
        lt_m, _, _ = _pool_sequence_means(lit_seqs[l], skip_prefix_positions)

        pos_means_by_l[l] = p_m
        neg_means_by_l[l] = n_m
        neu_means_by_l[l] = bn_m if bn_m.shape[0] > 0 else do_m
        doff_means_by_l[l] = do_m
        doff_chat_means_by_l[l] = dc_m
        wiki_means_by_l[l] = wk_m
        lit_means_by_l[l] = lt_m
        # HARD REDLINES (#043 + #055):
        # 1) tier_a_modern_lit NEVER enters off_token_seqs_by_layer or chat_off_token_seqs_by_layer!
        # 2) off_token_seqs_by_layer is strictly PURE RAW objective sequences (D_off + Wiki)!
        off_token_seqs_by_l[l] = list(doff_seqs[l]) + list(wiki_seqs[l])
        chat_off_token_seqs_by_l[l] = list(chat_off_seqs[l])
        neutral_rms_by_l[l] = bn_rms if bn_ntoks > 0 else do_rms
        neutral_ntoks_by_l[l] = bn_ntoks if bn_ntoks > 0 else do_ntoks

    return {
        "layers": layer_list,
        "pos_means_by_layer": pos_means_by_l,
        "neg_means_by_layer": neg_means_by_l,
        "book_neutral_by_layer": neu_means_by_l,
        "d_off_objective_by_layer": doff_means_by_l,
        "d_off_chat_by_layer": doff_chat_means_by_l,
        "chat_off_means_by_layer": doff_chat_means_by_l,
        "tier_a_wiki_by_layer": wiki_means_by_l,
        "tier_a_modern_lit_by_layer": lit_means_by_l,
        "off_token_seqs_by_layer": off_token_seqs_by_l,
        "chat_off_token_seqs_by_layer": chat_off_token_seqs_by_l,
        "neutral_rms_by_layer": neutral_rms_by_l,
        "neutral_ntoks_by_layer": neutral_ntoks_by_l,
    }


def mine_slot2_multitopic_bank(
    backend: Any,
    model: Any,
    tokenizer: Any,
    *,
    persona_id: str,
    book_ledger: Optional[Union[BookSoulLedger, str]] = None,
    quotes_jsonl: Optional[str] = None,
    slot2_profile: str = "all",
    cohab_mode: str = "mode_a",
    layers: Optional[Sequence[int]] = None,
    alpha_by_layer: Optional[Mapping[int, float]] = None,
    beta_neg: float = 0.0,
    chat_gate_mode: str = "user_span_causal_mean_latch",
    lang: str = "zh",
    model_repo: str = "Qwen/Qwen3-8B",
    precision: Optional[str] = None,
    tier_a_wiki_gz: Optional[str] = None,
    tier_a_lit_gz: Optional[str] = None,
    n_wiki: int = 60,
    n_modern_lit: int = 60,
    exclude_eval_texts: Optional[Sequence[str]] = None,
    lit_shell_rank: int = 2,
    topic_rank: int = 4,
    partition_mode: str = "multicluster",
    cluster_layer: Optional[int] = None,
    min_clusters: int = 3,
    max_clusters: int = 10,
    min_cluster_size: int = 3,
    bipolar_shrinkage: float = 6.0,
    max_delta_ratio: float = 0.18,
    skip_prefix_positions: int = 2,
    seed: int = 42,
) -> Tuple[Slot2CognitionBank, Dict[str, Any]]:
    """
    End-to-end Zero-Synthetic Multi-Topic Slot 2 (`#043/#046/#048/#055`) activation capture
    and compilation pipeline.

    Enforces:
      - 4-bit precision ban (`validate_v2_1_precision`),
      - `#048` Natural Low-Dose Regression Law: Mode A default layers `(15, 20, 22)` use
        `alpha={15: 0.10, 20: 0.12, 22: 0.12}` EVEN WHEN `beta_neg > 0.0` (never inflated to
        `0.14/0.16/0.16`); Mode B default layers `(15, 18)` use `alpha={15: 0.09, 18: 0.11}`,
        `beta_neg=0.0`,
      - `#055` Dual-Center Zeroing (`mu_raw_obj` vs `mu_chat_obj`) + clean `[u0:u1)` chat
        user-span calibration + `chat_gate_mode="user_span_causal_mean_latch"`,
      - Hard redline excluding `tier_a_modern_lit` from `tau` and `tau_chat`.
    """
    if precision is not None:
        validate_v2_1_precision(str(precision))
    if backend is not None and getattr(backend, "precision", None):
        validate_v2_1_precision(str(getattr(backend, "precision")))
    validate_v2_1_precision(str(model_repo))

    mode = str(cohab_mode or "mode_a").strip().lower()
    if mode not in ("mode_a", "mode_b"):
        raise ValueError(f"Unsupported cohab_mode '{cohab_mode}'. Expected 'mode_a' or 'mode_b'.")
    cg_mode = str(chat_gate_mode or "user_span_causal_mean_latch").strip().lower()
    if cg_mode not in LEGAL_CHAT_GATE_MODES:
        raise ValueError(f"Unsupported chat_gate_mode '{chat_gate_mode}'. Expected one of {LEGAL_CHAT_GATE_MODES}.")

    if layers is None:
        eff_layers = list(DEFAULT_MODE_A_LAYERS if mode == "mode_a" else DEFAULT_MODE_B_LAYERS)
    else:
        eff_layers = sorted({int(l) for l in layers})

    eff_beta_neg = 0.0 if mode == "mode_b" else float(beta_neg)
    if alpha_by_layer is None:
        if mode == "mode_b":
            eff_alpha = {l: (0.09 if i == 0 else 0.11) for i, l in enumerate(eff_layers)}
            if tuple(eff_layers) == DEFAULT_MODE_B_LAYERS:
                eff_alpha = {15: 0.09, 18: 0.11}
        else:
            # #048 Natural Low-Dose Regression Law: ALWAYS {15: 0.10, 20: 0.12, 22: 0.12} in Mode A!
            if tuple(eff_layers) == DEFAULT_MODE_A_LAYERS:
                eff_alpha = {15: 0.10, 20: 0.12, 22: 0.12}
            else:
                eff_alpha = {l: (0.10 if i == 0 else 0.12) for i, l in enumerate(eff_layers)}
    else:
        eff_alpha = {int(k): float(v) for k, v in alpha_by_layer.items()}

    if cluster_layer is None:
        eff_cl_layer = DEFAULT_CLUSTER_LAYER if DEFAULT_CLUSTER_LAYER in eff_layers else eff_layers[len(eff_layers) // 2]
    else:
        eff_cl_layer = int(cluster_layer)
    capture_layers = sorted(set(eff_layers) | {eff_cl_layer})

    quotes_bundle = load_slot2_quotes_from_source(
        book_ledger=book_ledger,
        quotes_jsonl=quotes_jsonl,
        slot2_profile=slot2_profile,
    )
    pos_rows = quotes_bundle["pos_rows"]
    neg_rows = quotes_bundle["neg_rows"]
    neu_rows = quotes_bundle["neu_rows"]
    if not pos_rows:
        raise ValueError("Slot 2 compilation requires at least 1 positive quote.")

    off_pools = load_slot2_off_domain_pools(
        lang=lang,
        tier_a_wiki_gz=tier_a_wiki_gz,
        tier_a_lit_gz=tier_a_lit_gz,
        n_wiki=n_wiki,
        n_modern_lit=n_modern_lit,
        seed=seed,
        exclude_eval_texts=exclude_eval_texts,
    )

    captured = capture_slot2_multilayer_pools(
        backend,
        model,
        tokenizer,
        pos_rows=pos_rows,
        neg_rows=neg_rows,
        neu_rows=neu_rows,
        d_off_objective=off_pools["d_off_objective"],
        tier_a_wiki=off_pools["tier_a_wiki"],
        tier_a_modern_lit=off_pools["tier_a_modern_lit"],
        d_off_scene_shell_chat=off_pools["d_off_scene_shell_chat"],
        layers=capture_layers,
        lang=lang,
        skip_prefix_positions=skip_prefix_positions,
    )

    bank = compile_slot2_cognition_bank(
        persona_id=persona_id,
        layers=eff_layers,
        pos_means_by_layer=captured["pos_means_by_layer"],
        neg_means_by_layer=captured["neg_means_by_layer"],
        book_neutral_by_layer=captured["book_neutral_by_layer"],
        d_off_objective_by_layer=captured["d_off_objective_by_layer"],
        tier_a_wiki_by_layer=captured["tier_a_wiki_by_layer"],
        tier_a_modern_lit_by_layer=captured["tier_a_modern_lit_by_layer"],
        off_token_seqs_by_layer=captured["off_token_seqs_by_layer"],
        chat_off_means_by_layer=captured["d_off_chat_by_layer"],
        chat_off_token_seqs_by_layer=captured["chat_off_token_seqs_by_layer"],
        chat_gate_mode=cg_mode,
        chat_seqs_already_user_sliced=True,
        neutral_rms_by_layer=captured["neutral_rms_by_layer"],
        pos_is_dialogue=[bool(r["is_dialogue"]) for r in pos_rows],
        neg_is_dialogue=[bool(r["is_dialogue"]) for r in neg_rows],
        pos_pair_ids=[str(r["pair_id"]) for r in pos_rows],
        neg_pair_ids=[str(r["pair_id"]) for r in neg_rows],
        cluster_layer=eff_cl_layer,
        partition_mode=partition_mode,
        lit_shell_rank=lit_shell_rank,
        topic_rank=topic_rank,
        alpha_by_layer=eff_alpha,
        score_mode="raw_energy",
        gate_mode="causal_ema",
        ema_rho=0.25,
        ema_warmup_tokens=4,
        router_mode="rel_energy_decoupled",
        router_ema_rho=0.04,
        top_k=2,
        beta_neg=eff_beta_neg,
        max_delta_ratio=max_delta_ratio,
        deficit_regulated=True,
        bipolar_shrinkage=bipolar_shrinkage,
        min_clusters=min_clusters,
        max_clusters=max_clusters,
        min_cluster_size=min_cluster_size,
        skip_prefix_positions=skip_prefix_positions,
        model_repo=model_repo,
        metadata={
            "cohab_mode": mode,
            "dose_profile": "natural_low_dose_048" if mode == "mode_a" else "mode_b_separated",
            "source_kind": quotes_bundle["source_kind"],
            "slot2_profile": slot2_profile,
            "eval_disjoint_verified": bool(off_pools["eval_disjoint_verified"]),
        },
    )

    report = {
        "persona_id": persona_id,
        "cohab_mode": mode,
        "layers": list(bank.layers),
        "alpha_by_layer": dict(bank.alpha_by_layer),
        "beta_neg": float(bank.beta_neg),
        "chat_gate_mode": bank.chat_gate_mode,
        "chat_ref_tokens": float(bank.chat_ref_tokens),
        "dual_center_zeroing": True,
        "num_clusters": int(bank.num_clusters),
        "quote_counts": dict(quotes_bundle["counts"]),
        "off_pool_counts": {
            "d_off_objective": len(off_pools["d_off_objective"]),
            "d_off_scene_shell_chat": len(off_pools["d_off_scene_shell_chat"]),
            "tier_a_wiki": len(off_pools["tier_a_wiki"]),
            "tier_a_modern_lit": len(off_pools["tier_a_modern_lit"]),
        },
        "eval_disjoint_verified": bool(off_pools["eval_disjoint_verified"]),
        "tier_a_modern_lit_excluded_from_tau": True,
        "neutral_rms_by_layer": {str(k): float(v) for k, v in captured["neutral_rms_by_layer"].items()},
        "neutral_ntoks_by_layer": {str(k): int(v) for k, v in captured["neutral_ntoks_by_layer"].items()},
    }
    return bank, report


__all__ = [
    "STORY_WRAPPED_TECH_PROMPTS",
    "_FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_EN",
    "_FALLBACK_SCENE_SHELL_OBJECTIVE_CHAT_ZH",
    "capture_slot2_multilayer_pools",
    "extract_chat_user_span_sequences",
    "extract_multilayer_sequences",
    "load_slot2_off_domain_pools",
    "load_slot2_quotes_from_source",
    "mine_slot2_multitopic_bank",
]
