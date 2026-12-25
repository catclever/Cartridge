"""
Book-Agnostic, Language-Aware Literary Style Miner (`pipeline/miners/style_miner.py`).

Supports:
  1. Arbitrary book file paths (`os.path.isfile(path)` or `pipeline/input/<filename>`) and
     language-agnostic overlapping chunking via `_chunk_book_text` (no `第X章` lock-in).
  2. Clean, book-agnostic, language-aware (`auto | zh | en`) style sentence selection &
     neutralization prompts using `load_pipeline_config` + `LLMClient` (zero raw YAML key leaks).
  3. Built-in anti-cliché negative-register banks (`DEFAULT_CLICHE_REGISTER_ZH` / `_EN`) and
     neutral factual baselines (`DEFAULT_PLAIN_NEG_ZH` / `_EN`) for suppressing generic
     sentimental/motivational/RLHF-comforting register leakage during Slot 1 Style mining.
  4. Reusable library functions:
     - `mine_style_pairs_from_book(...) -> {"pairs", "entity_terms", "language", "stats"}`
     - `mine_style_slices_from_pairs(...) -> (style_slices_by_layer, report)` routing
       automatically between `mine_pp_msae_style_slice` (`B_delta` when `0 < d_content < d_sae`)
       and `mine_bidirectional_slot_slice(..., role="style", num_neg=0)` (`d_content == 0`).
"""

import argparse
import asyncio
import json
import logging
import os
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

if not __package__:
    _REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from pipeline.runtime.backend_abc import CartridgeBackend
from pipeline.runtime.slices import LayerActivationItem
from pipeline.libs.config_loader import load_pipeline_config
from pipeline.libs.llm_client import (
    LLMClient,
    call_chat_maybe_async,
    parse_llm_json_dict,
    run_coro_sync,
    strip_json_fences,
)
from pipeline.libs.sae_loader import PretrainedSAE
from pipeline.libs.text_utils import (
    chunk_book_text,
    dedup_terms,
    resolve_book_language,
    resolve_book_path,
)
from pipeline.miners.attitude.d_off_bank import get_d_off_objective_prompts
from pipeline.miners.soul_assembler import (
    find_entity_contaminated_features,
    find_punctuation_dominated_features,
    mine_bidirectional_slot_slice,
    mine_pp_msae_style_slice,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("style_miner")

# Curated anti-cliché negative-register corpora (32 ZH / 24 EN): generic sentimental,
# motivational, chicken-soup, and RLHF-comforting prose used to suppress non-specific
# "warm/lyrical" SAE features during Slot 1 Style mining.
DEFAULT_CLICHE_REGISTER_ZH: Tuple[str, ...] = (
    "其实，幸福不在远方，而在你自己的心里，只要静下心来就能感受到它的温度。",
    "你已经做得很好了，不必对自己太苛刻，允许自己偶尔停下来喘口气吧。",
    "夜色温柔地包裹着这座城市，我们不过是红尘中的一粒微尘，却都在努力发光。",
    "人生就像一场漫长的旅行，重要的不是终点，而是沿途看过的风景与陪你走过的人。",
    "每一次跌倒都是成长的礼物，那些杀不死你的，终究会让你变得更加强大。",
    "别怕前路漫漫，只要心中有光，哪怕身处黑夜也能找到属于自己的方向。",
    "时间是最好的疗愈师，它会悄悄抚平所有的伤痛，只留下温柔的印记。",
    "我完全理解你此刻的感受，面对这样的处境，任何人都会觉得迷茫和疲惫。",
    "慢慢来，一切都会好起来的，生活总会在不经意间给你意想不到的惊喜。",
    "在职场上适当低头并不是妥协，而是一种高情商的生存智慧与分寸感。",
    "愿你历尽千帆，归来仍是少年，永远保持对世界的好奇与热爱。",
    "风吹过窗台，带走了白日的喧嚣，留下一室静谧与淡淡的思念。",
    "每个人都有自己的花期，不必羡慕别人提前绽放，你只需静待属于自己的春天。",
    "放下过去的执念，拥抱当下的每一个瞬间，你会发现生活其实处处充满美好。",
    "在纷繁复杂的世界里，守住内心的那一份宁静与纯粹，是最难能可贵的勇气。",
    "你的情绪是完全正常的，试着接纳自己的脆弱，这恰恰是内心强大的开始。",
    "岁月静好，浅笑安然，把所有的不如意都交给时间去慢慢沉淀吧。",
    "星光不问赶路人，时光不负有心人，你所有的坚持最终都会开花结果。",
    "有时候，转身离开并不是放弃，而是为了遇见更好的自己和更广阔的天地。",
    "人与人之间的相遇都是久别重逢，珍惜眼前的缘分，才不会在未来留下遗憾。",
    "这确实是一个很值得深思的问题，从不同角度看，我们都能获得新的启发。",
    "别让外界的喧嚣打乱了你自己的节奏，倾听内心的声音才是最重要的事。",
    "黑夜再漫长，黎明终究会到来，请相信你值得世间所有的温柔与善意。",
    "生活中的每一次告别，其实都是为了下一次更美好的重逢而做的铺垫。",
    "我们总是在追逐远方的星辰，却常常忽略了脚下正在盛开的野花。",
    "如果觉得累了，就给自己一个温暖的拥抱，告诉自己明天依然充满希望。",
    "心若向阳，无畏悲伤；把焦虑化作前行的动力，你定能走出属于自己的精彩。",
    "繁华落尽之后，真正陪伴在你身边的，往往是那些最平凡却最真挚的温暖。",
    "或许这就是成长的代价吧，学会在孤独中与自己和解，在风雨中微笑前行。",
    "请记住，你并不是一个人在面对这些困难，很多时候换个思路就会豁然开朗。",
    "生命的意义不在于拥有多少物质，而在于你用真心感受过多少爱与感动。",
    "微风拂过脸庞，阳光洒满肩头，这一刻仿佛整个世界都变得柔软而明朗。",
)

DEFAULT_CLICHE_REGISTER_EN: Tuple[str, ...] = (
    "In the quiet tapestry of life, happiness is never far away—it lives patiently inside your own heart.",
    "You are already doing better than you think, so please be gentle with yourself and allow room to breathe.",
    "Sometimes the greatest journey begins within, when we finally pause and listen to our inner voice.",
    "Every setback is merely a stepping stone, quietly shaping you into a stronger and wiser version of yourself.",
    "No matter how dark the night may feel, remember that dawn always arrives with fresh hope and light.",
    "I completely understand why you feel overwhelmed right now; anyone in your position would feel the same way.",
    "Life is not about reaching a destination quickly, but about cherishing the small moments along the road.",
    "Time has a gentle way of healing old wounds and turning our hardest chapters into quiet wisdom.",
    "Hold onto the light inside you, and even the longest storm will eventually give way to clear skies.",
    "True beauty is rarely measured by what we own, but by the kindness and warmth we share with others.",
    "Everyone blooms on their own timeline, so there is no need to compare your chapter to someone else's.",
    "Letting go of yesterday's regrets opens your hands to receive the quiet blessings of today.",
    "In a busy and noisy world, protecting your inner peace is one of the bravest choices you can make.",
    "Your feelings are completely valid, and acknowledging your vulnerability is often the first step toward strength.",
    "Even the smallest spark of courage can illuminate a path that once seemed impossible to walk.",
    "The gentle evening breeze reminds us that we are all travelers searching for warmth beneath the same sky.",
    "Trust the process, stay true to yourself, and everything meant for you will unfold in due time.",
    "Sometimes walking away is not giving up—it is making space for a brighter and kinder beginning.",
    "We spend so much time chasing distant horizons that we forget to notice the quiet miracles at our feet.",
    "That is a deeply thoughtful question, and looking at it from multiple perspectives can bring real clarity.",
    "Remember that you are never truly alone on this path; taking one small step at a time is more than enough.",
    "Every goodbye carries the silent promise of growth and the possibility of a more meaningful tomorrow.",
    "When you choose gratitude over worry, ordinary days begin to shine with unexpected grace.",
    "Warm sunlight spills across the windowpane, softening the hurried edges of the world outside.",
)

# Neutral factual modern baselines (24 ZH / 24 EN) for zero-LLM ledger-grounded Style mining.
DEFAULT_PLAIN_NEG_ZH: Tuple[str, ...] = (
    "会议安排在周三上午十点，参会人员需要提前十分钟进入三楼会议室签到。",
    "该型号路由器支持双频无线传输，机身背面配备四个千兆以太网接口。",
    "根据气象台发布的预报，明天气温在十二度到十九度之间，偏北风三级。",
    "图书馆二楼的期刊阅览区每天早上八点开放，晚上九点半停止借阅服务。",
    "这份季度报表汇总了华东和华南两个大区的库存周转率与出货总量。",
    "安装新版本软件之前，建议先将配置文件复制到本地备份目录中保存。",
    "地铁二号线早高峰期间的发车间隔约为三分钟，末班车时间为二十三点。",
    "实验记录显示，样品在恒温四十度条件下放置两小时后重量没有明显变化。",
    "财务部门将在每月十五日之前完成上月差旅报销单据的审核与打款。",
    "这款显示器采用二十七英寸面板，默认刷新率为六十赫兹，支持高度调节。",
    "社区服务中心周六上午照常办理居住证续签和社保卡补办等常规业务。",
    "数据库迁移脚本执行完成后，需要逐项核对主表与索引表的记录条数。",
    "本次采购清单共包含十二箱打印纸、二十盒中性笔以及五台条码扫描枪。",
    "列车将在前方站点停靠四分钟，需要下车的旅客请提前整理随身行李。",
    "系统日志保留周期默认设为三十天，超过期限的归档文件会被自动清理。",
    "这份合同的有效期为两年，双方如需续约应当在到期前三十日书面通知。",
    "园区地下车库共有三个出入口，新能源车辆充电桩集中在负二层东侧区域。",
    "接口文档已经更新到第二版，请求头中新增了时间戳和签名校验两个字段。",
    "食堂午餐供应时间从十一点半持续到一点半，支持刷卡和扫码两种结算方式。",
    "测试环境已经部署了最新构建的镜像，常规回归用例全部通过没有报错。",
    "邮寄包裹的运单号已录入后台系统，预计三个工作日内送达收件地址。",
    "这批零件出厂前经过了尺寸抽检与耐压测试，各项指标均符合行业标准。",
    "课程表上的周五下午第三节由原来的高等数学调整为大学物理实验课。",
    "公司内网将在周日凌晨两点进行例行维护，预计中断时间为四十五分钟。",
)

DEFAULT_PLAIN_NEG_EN: Tuple[str, ...] = (
    "The weekly status meeting is scheduled for Wednesday at ten o'clock in conference room B.",
    "This router model supports dual-band wireless transmission and includes four gigabit ethernet ports.",
    "According to the weather report, temperatures tomorrow will range between twelve and nineteen degrees.",
    "The second-floor periodicals section opens at eight in the morning and closes at nine-thirty at night.",
    "The quarterly report summarizes inventory turnover and total shipment volume across both regional hubs.",
    "Before installing the updated software package, copy the existing configuration file into a backup folder.",
    "Train intervals during morning peak hours average three minutes, with final departure at eleven o'clock.",
    "Laboratory logs indicate that the sample weight remained constant after two hours at forty degrees.",
    "The accounting team processes reimbursement receipts from the previous month before the fifteenth.",
    "This monitor uses a twenty-seven-inch display panel with a standard sixty-hertz refresh rate.",
    "The municipal office handles permit renewals and address updates on Saturday mornings until noon.",
    "After running the database migration script, verify row counts across the primary and indexed tables.",
    "The supply order lists twelve boxes of printer paper, twenty packs of pens, and five barcode scanners.",
    "The train will stop at the next station for four minutes before continuing along the main corridor.",
    "System logs are retained for thirty days by default, after which archived files are removed automatically.",
    "The service agreement remains valid for two years unless either party submits written notice in advance.",
    "The underground garage has three entrances, and electric vehicle chargers are located on level two.",
    "The API specification has been updated to version two with required timestamp and signature headers.",
    "Cafeteria lunch service runs from eleven-thirty to one-thirty and accepts both badge and card payment.",
    "The staging environment is running the latest build image, and all automated regression checks passed.",
    "The tracking number has been logged in the dispatch portal with delivery expected within three workdays.",
    "Each batch of components passed dimensional inspection and pressure testing prior to warehouse release.",
    "Friday afternoon laboratory sessions have been moved from building four to the north science wing.",
    "Internal network maintenance will begin Sunday at two in the morning and last roughly forty-five minutes.",
)


# Multi-sentence technical, code, and science explanation guard corpora (24 ZH / 18 EN)
# used alongside `D_off` prompts to keep generic modern explanation features OUT of Slot 1
# `W_enc_neg` (zero overlap with Go `sync.Mutex`/`RWMutex` or atmospheric scattering/sky/sunset).
DEFAULT_TECH_EXPLAIN_GUARD_ZH: Tuple[str, ...] = (
    "TCP 协议在建立连接时需要经过三次握手，先由客户端发送带有初始序列号的 `SYN` 报文，服务端回复 `SYN-ACK`，最后客户端再确认 `ACK`。进入数据传输阶段后，拥塞控制通过慢启动、拥塞避免和快速重传动态调整拥塞窗口 `cwnd`，避免网络链路因突发流量发生持续丢包。",
    "相比 HTTP/1.1 容易在单条连接上触发队头阻塞，HTTP/2 引入了二进制分帧层与多路复用机制。多个请求与响应被拆分为带有 `stream_id` 的独立帧，可以在同一条 TCP 连接上交错收发，同时借助 HPACK 头部压缩显著降低重复传输开销。",
    "在关系型数据库中，B+ 树索引将所有完整数据行或主键值保存在叶子节点，并通过双向链表串联叶子页以加速范围扫描。查询优化器在生成执行计划时会结合索引选择性与基数估算，决定走索引查找还是全表扫描；如果过滤条件破坏了联合索引的最左前缀顺序，索引往往无法直接命中。",
    "Linux 操作系统通过虚拟内存子系统为每个进程提供独立的地址空间，CPU 内的 MMU 借助多级页表和 TLB 缓存完成虚拟页号到物理页帧的映射。当进程访问尚未加载到物理内存的页面时会触发缺页中断，内核随后按需分配内存页或从磁盘交换区读入数据。",
    "Python 的 `asyncio` 基于单线程事件循环调度协程，适用于高并发网络 I/O 场景。当某个协程执行 `await sock.recv(4096)` 遇到等待时，它会主动让出控制权给事件循环，由底层 `epoll` 或 `kqueue` 通知就绪描述符后再恢复执行；但若在协程中直接运行耗时 CPU 计算，则会阻塞整个循环。",
    "二分查找要求输入序列严格保持有序，每次迭代通过比较中间元素 `arr[mid]` 与目标值，将搜索区间缩小一半，因此时间复杂度为 `O(log n)`。实际编码中建议使用 `mid = left + (right - left) // 2` 防止整型溢出，并明确闭区间或左闭右开的不变式以避免边界死循环。",
    "与适合随机点查的 B+ 树不同，LSM-Tree 先把写入顺序追加到预写日志 WAL 与内存中的 MemTable，待容量达阈值后再刷盘生成不可变的 SSTable 文件。后台 Compaction 进程会定期归并多层 SSTable、清理过期覆盖版本，从而在写密集型存储引擎中换取更高的磁盘顺序吞吐。",
    "绿色植物的光合作用发生在叶绿体中，可分为光反应与碳反应两个阶段。光反应在类囊体膜上吸收光能，将水分子裂解并生成 ATP、NADPH 和氧气；随后的卡尔文循环在叶绿体基质中利用这些高能载体固定二氧化碳，最终合成三碳糖等有机物。",
    "板块构造理论认为，地球岩石圈由若干刚性板块组成，它们漂浮在塑性较强的软流圈之上缓慢移动。当密度较大的大洋板块在聚合边界向大陆板块下方俯冲时，不仅会形成深海海沟，还会因含水矿物脱水降低地幔熔点而诱发岛弧岩浆活动。",
    "热力学第二定律指出，孤立系统的总熵不会自发减少，热量只能自发从高温热源流向低温热源。理想卡诺热机的最高热效率由公式 `eta = 1 - T_c / T_h` 决定，其中 `T_c` 与 `T_h` 均须采用开尔文绝对温标，因此任何实际热机都无法将吸收的热量百分之百转化为机械功。",
    "在现代密码学应用中，SHA-256 属于不可逆的密码学哈希函数，主要用于数据完整性校验和数字签名摘要；而 AES-GCM 属于带认证的对称分组加密模式，可同时提供机密性与防篡改校验。部署 AES-GCM 时必须确保同一密钥下 `nonce` 绝不重复，否则会直接破坏密文安全性。",
    "Docker 容器并非完整的硬件虚拟机，而是借助 Linux 内核的 `namespace` 实现进程树、网络栈与挂载点隔离，再配合 `cgroups` 限制 CPU 配额和内存上限。镜像采用只读联合文件系统分层存储，启动容器时只需在顶部叠加一层可写层，因此启动延迟通常在毫秒级。",
    "下面用表格对比常见配置格式的核心特性：\n| 格式 | 支持注释 | 原生数据类型 | 典型适用场景 |\n| --- | --- | --- | --- |\n| `JSON` | 否 | 字符串/数值/布尔/数组/对象 | API 报文与机器交换 |\n| `YAML` | 是 | 含日期与锚点引用 | 容器编排与服务配置 |\n| `TOML` | 是 | 强类型标量与表 | 包管理与项目清单 |",
    "Git 的底层对象模型是一个内容寻址的有向无环图（DAG），每个 `commit` 对象都记录了父提交哈希、根树 `tree` 哈希以及作者元数据。执行三方合并时，Git 会先定位两条分支的最近公共祖先，再分别比对各自变更并尝试自动整合。",
    "当主机发起一次域名解析时，本地递归解析器会先检查内存缓存及 `TTL` 是否过期。若未命中缓存，它将依次向根域名服务器、顶级域服务器和权威域名服务器发起迭代查询，最终获取 `A` 或 `AAAA` 记录并返回给调用方。",
    "自动垃圾回收器主要分为引用计数、标记清除与分代回收三类策略。分代回收基于“大多数对象朝生夕死”的弱分代假说，将堆空间划分为新生代和老年代，对新生代采用高频复制算法，对老年代则按需触发标记整理，以平衡吞吐量与停顿时间。",
    "现代超标量处理器通过流水线与乱序执行提升指令级并行度，同时依赖硬件分支预测器提前取指译码。一旦发生分支预测失败，处理器必须清空流水线中的投机执行指令，带来十余个时钟周期的惩罚；此外，尽量保证内存访问具备空间局部性可显著提高 L1/L2 缓存命中率。",
    "数据库多版本并发控制（MVCC）通过为每行记录维护创建事务号与删除事务号，使读操作在快照视图下无需阻塞写操作。在 `READ COMMITTED` 与 `REPEATABLE READ` 隔离级别之间，核心区别在于事务内每次语句执行是否重新生成一致性读视图。",
    "训练深度神经网络时，反向传播算法依据微积分链式法则从输出层逐层计算损失函数对各参数的梯度。针对深层网络常见的梯度爆炸或消失问题，工程上常结合残差连接、层归一化 `LayerNorm` 以及梯度范数裁剪 `clip_grad_norm_` 来稳定优化轨迹。",
    "远距离交流输电普遍采用升压变压器将电压提升至数百千伏，因为传输相同有功功率 `P = U * I` 时，提高电压可以成倍减小线路电流 `I`。由于导线发热损耗与电流平方成正比（`P_loss = I^2 * R`），高压输电能够大幅降低长距离线路能量损失。",
    "人体适应性免疫系统由 T 淋巴细胞和 B 淋巴细胞协同构成，前者主要负责识别被感染细胞并执行细胞免疫，后者在抗原刺激下分化为浆细胞分泌特异性抗体。初次免疫应答结束后保留下来的记忆细胞，能在同一病原体再次入侵时迅速启动更强、更快的二次应答。",
    "分布式一致性算法 Raft 将节点划分为 Leader、Follower 与 Candidate 三种角色，所有日志写入必须先由 Leader 追加并复制到多数派节点后才能提交。如果 Follower 在选举超时时间内未收到心跳，它会递增任期号 `term` 并发起新一轮投票选举。",
    "Web 缓存体系依赖 HTTP 响应头中的 `Cache-Control` 和校验字段 `ETag` 协同工作。当强缓存的 `max-age` 过期后，浏览器会携带 `If-None-Match` 向源站发起条件请求；若资源未发生变化，服务端只需返回 `304 Not Modified` 而不必重传响应体。",
    "现代编译器的前端先将源码词法分析与语法解析为抽象语法树（AST），随后在中间表示阶段转换为静态单赋值形式（SSA）。在 SSA 形式下每个变量仅被赋值一次，数据流依赖清晰明确，从而极大简化了常量传播、死代码消除与寄存器分配等优化通道。",
)

DEFAULT_TECH_EXPLAIN_GUARD_EN: Tuple[str, ...] = (
    "A TCP connection opens with a three-way handshake: the client sends a `SYN` segment with its initial sequence number, the server replies with `SYN-ACK`, and the client completes setup with `ACK`. Once established, congestion control dynamically adjusts `cwnd` through slow start, congestion avoidance, and fast retransmit to keep packet loss bounded.",
    "Unlike HTTP/1.1, which can suffer from application-level head-of-line blocking on a single socket, HTTP/2 introduces a binary framing layer and stream multiplexing. Multiple requests and responses are split into frames tagged by `stream_id` over one TCP connection while HPACK compresses repeated headers.",
    "Relational databases typically organize secondary indexes as B+ trees where all row pointers reside in linked leaf pages for efficient range scans. The query planner estimates selectivity and cardinality to pick between an index lookup and a sequential scan, and skipping the leading column of a composite index usually prevents an index seek.",
    "Linux provides each process with an isolated virtual address space mapped onto physical frames through multi-level page tables cached in the CPU TLB. Accessing an unmapped page triggers a page fault interrupt, allowing the kernel to allocate zeroed memory lazily or read backed pages from storage.",
    "Python `asyncio` schedules coroutines cooperatively on a single-threaded event loop suited for high-concurrency network I/O. When a coroutine awaits non-blocking socket readability, control yields back to `epoll` or `kqueue`, whereas running heavy CPU-bound loops directly inside a coroutine stalls every pending task.",
    "Binary search requires a strictly sorted sequence and halves the candidate interval on every iteration, yielding `O(log n)` worst-case comparisons. Computing `mid = left + (right - left) // 2` avoids integer overflow in fixed-width languages, and maintaining a clear loop invariant prevents off-by-one termination bugs.",
    "Write-heavy storage engines often adopt LSM-Trees instead of in-place B+ tree updates by appending writes to a WAL and an in-memory MemTable before flushing immutable SSTables. Background compaction merges sorted runs across levels and reclaims shadowed keys, trading extra read amplification for sequential disk throughput.",
    "Photosynthesis inside plant chloroplasts consists of light-dependent reactions on thylakoid membranes and the Calvin cycle in the stroma. Light energy splits water to release oxygen and synthesize ATP and NADPH, which then drive carbon fixation into three-carbon sugars.",
    "According to plate tectonics, rigid lithospheric plates move slowly atop the ductile asthenosphere. Where dense oceanic crust subducts beneath a continental margin, dehydration of the descending slab lowers mantle melting temperatures, generating deep trenches and volcanic arcs.",
    "The second law of thermodynamics states that total entropy in an isolated system never decreases spontaneously. An ideal Carnot engine operating between absolute Kelvin reservoirs `T_h` and `T_c` has maximum efficiency `eta = 1 - T_c / T_h`, setting a strict physical upper bound on heat-to-work conversion.",
    "SHA-256 is an irreversible cryptographic hash function suited for integrity verification and digital signatures, whereas AES-GCM provides authenticated symmetric encryption covering both confidentiality and tamper detection. Reusing a `nonce` under the same AES-GCM key breaks authenticity and leaks plaintext XORs.",
    "Linux containers isolate workloads using kernel `namespace` boundaries for PIDs, mounts, and networking while enforcing CPU and memory quotas via `cgroups`. Container images stack read-only filesystem layers beneath a thin writable layer, enabling sub-second startup without hypervisor overhead.",
    "Key tradeoffs across common configuration formats:\n| Format | Comments | Native Types | Typical Use |\n| --- | --- | --- | --- |\n| `JSON` | No | Strings/Numbers/Arrays/Objects | API payloads |\n| `YAML` | Yes | Rich scalars and anchors | Orchestration manifests |\n| `TOML` | Yes | Strict scalars and tables | Package metadata |",
    "Git stores repository history as a content-addressed DAG where each `commit` references its parent hashes and root `tree` snapshot. During a three-way merge, Git locates the merge base and applies diffs from both branches relative to that common ancestor.",
    "When a host queries a hostname, the local recursive resolver first checks cached records against their `TTL`. On a cache miss, it performs iterative lookups across root, TLD, and authoritative nameservers until retrieving the matching `A` or `AAAA` record.",
    "Generational garbage collectors exploit the weak generational hypothesis that most allocated objects become unreachable quickly. Separating the heap into young and old generations allows fast copying sweeps for short-lived objects while reserving mark-compact pauses for long-lived data.",
    "Database MVCC assigns transaction timestamps to row versions so readers inspect a consistent snapshot without blocking concurrent writers. The primary difference between `READ COMMITTED` and `REPEATABLE READ` lies in whether each statement refreshes its snapshot or reuses the transaction-start view.",
    "Compiler frontends parse source code into an AST and lower it into Static Single Assignment (SSA) intermediate representation. Because every SSA variable has exactly one definition site, passes such as constant propagation, dead-code elimination, and register allocation become straightforward dataflow analyses.",
)


def get_default_tech_explain_guard_texts(language: str = "zh") -> List[str]:
    """Return built-in multi-sentence technical/code/science explanation guard paragraphs."""
    lang = str(language or "zh").strip().lower()
    if lang == "en":
        return list(DEFAULT_TECH_EXPLAIN_GUARD_EN)
    return list(DEFAULT_TECH_EXPLAIN_GUARD_ZH)


def build_style_off_guard_texts(lang: str = "zh") -> List[str]:
    """
    Build the `D_off` + technical/code/science explanation guard corpus used to keep generic
    modern explanation features out of Slot 1 `W_enc_neg`.
    """
    eff_lang = "en" if str(lang or "zh").strip().lower() == "en" else "zh"
    d_off_prompts = [
        str(rec.get("prompt") or "").strip()
        for rec in get_d_off_objective_prompts(language=eff_lang)
        if str(rec.get("prompt") or "").strip()
    ]
    tech_explain = get_default_tech_explain_guard_texts(eff_lang)
    return list(dict.fromkeys(d_off_prompts + tech_explain))


def get_default_cliche_register_texts(language: str = "zh") -> List[str]:
    """Return built-in anti-cliché negative-register sentences for `'zh'` or `'en'`."""
    lang = str(language or "zh").strip().lower()
    if lang == "en":
        return list(DEFAULT_CLICHE_REGISTER_EN)
    return list(DEFAULT_CLICHE_REGISTER_ZH)


def get_default_plain_neg_texts(language: str = "zh") -> List[str]:
    """Return built-in neutral factual baseline sentences for `'zh'` or `'en'`."""
    lang = str(language or "zh").strip().lower()
    if lang == "en":
        return list(DEFAULT_PLAIN_NEG_EN)
    return list(DEFAULT_PLAIN_NEG_ZH)


_STYLE_SELECTION_SYSTEM_ZH = (
    "你是一位文学文体学分析专家。请从给定文本片段中筛选最能体现作者独特句法节奏、"
    "修辞质感与叙事腔调的代表性句子，并列出文本中出现的专有名词（人名、地名、书名或特定设定名）。"
    "严格输出 JSON。"
)

_STYLE_SELECTION_USER_ZH = """请阅读以下文本片段，完成两项提取：
1. `selected_sentences`：挑选 3 到 6 句最能体现作者独特句法节奏、简洁留白、断句方式与具象措辞质感的原句（保持原文，不要改写；明确避开泛泛的抒情鸡汤、人生格言或廉价煽情句，也避免纯粹的动作流水账）。
2. `entity_terms`：提取本片段中出现的专有名词或虚构设定词（人名、地名、作品独有物件等），供后续去专名化黑名单使用。

文本片段：
{text}

严格按以下 JSON 格式输出：
{{
  "selected_sentences": ["原句1", "原句2"],
  "entity_terms": ["专有名词1"]
}}"""

_STYLE_SELECTION_SYSTEM_EN = (
    "You are an expert literary stylistician. Extract representative sentences that best exemplify "
    "the author's distinctive syntactic rhythm, rhetorical texture, and narrative cadence, along with "
    "proper nouns/book-specific entity terms appearing in the excerpt. Output strict JSON only."
)

_STYLE_SELECTION_USER_EN = """Read the following excerpt and extract:
1. `selected_sentences`: 3 to 6 verbatim sentences that best capture the author's concrete syntactic cadence, brevity, sentence pacing, and phrasing texture (explicitly avoid generic sentimental aphorisms, inspirational clichés, or bare plot summaries).
2. `entity_terms`: proper nouns, character names, place names, or lore-specific terms appearing in the excerpt (for entity-contamination blacklisting).

Excerpt:
{text}

Output strict JSON only:
{{
  "selected_sentences": ["verbatim sentence 1", "verbatim sentence 2"],
  "entity_terms": ["ProperNoun1"]
}}"""

_STYLE_NEGATIVE_SYSTEM_ZH = (
    "你是一位语言风格改写专家。请将一句带有文学风格的原句改写为语义等价、长度相近、"
    "但文风完全中性平实的标准现代汉语表达，剥离作者特有的修辞与句法腔调。严格输出 JSON。"
)

_STYLE_NEGATIVE_USER_ZH = """请将下面这句话改写为语域中性、平实直白的同义表达：
- 保留核心意思与话题，长度与原句大致相当；
- 去除诗意修饰、特殊倒装、独白感叹等作者个人文风，改用平铺直叙的日常书面语。

原句：{sentence}

严格按以下 JSON 格式输出：
{{
  "negative": "改写后的中性平实句子",
  "reason": "简短说明剥离了哪些风格特征"
}}"""

_STYLE_NEGATIVE_SYSTEM_EN = (
    "You are an expert stylistic neutralizer. Rewrite a literary sentence into a plain, neutral, "
    "matter-of-fact standard English sentence of comparable length that preserves the literal meaning "
    "while stripping the author's distinctive cadence and rhetorical flourishes. Output strict JSON only."
)

_STYLE_NEGATIVE_USER_EN = """Rewrite the following sentence into plain, neutral, everyday standard English:
- Preserve the literal meaning and topic with comparable length;
- Strip poetic cadence, rhetorical inversion, and idiosyncratic voice into straightforward prose.

Original sentence: {sentence}

Output strict JSON only:
{{
  "negative": "neutral plain rewrite",
  "reason": "brief note on removed stylistic markers"
}}"""


_chunk_book_text = chunk_book_text
_resolve_book_path = resolve_book_path
_strip_json_fences = strip_json_fences
_parse_json_dict = parse_llm_json_dict
_dedup_terms = dedup_terms
_call_chat_maybe_async = call_chat_maybe_async
_run_coro_sync = run_coro_sync


def _trim_seq_prefix(arr: np.ndarray, skip_prefix: int) -> np.ndarray:
    h = np.asarray(arr, dtype=np.float32)
    n_skip = max(0, int(skip_prefix))
    if n_skip > 0 and h.shape[0] > n_skip:
        return h[n_skip:]
    return h


def _extract_pair_texts(pair: Any) -> Optional[Tuple[str, str]]:
    if isinstance(pair, Mapping):
        pos = str(pair.get("positive") or pair.get("pos") or "").strip()
        neg = str(pair.get("negative") or pair.get("neg") or "").strip()
    elif isinstance(pair, (tuple, list)) and len(pair) >= 2:
        pos = str(pair[0] or "").strip()
        neg = str(pair[1] or "").strip()
    else:
        return None
    if not pos or not neg:
        return None
    return pos, neg


async def _mine_style_pairs_async(
    book_text: str,
    llm_client: Any,
    *,
    language: str = "auto",
    chunk_chars: int = 4500,
    chunk_overlap: int = 250,
    max_chunks: Optional[int] = None,
    max_pairs: int = 100,
    concurrency: int = 4,
) -> Dict[str, Any]:
    lang = resolve_book_language(book_text, language)
    chunks = _chunk_book_text(
        book_text,
        chunk_chars=int(chunk_chars),
        chunk_overlap=int(chunk_overlap),
    )
    if max_chunks is not None and int(max_chunks) > 0:
        chunks = chunks[: int(max_chunks)]

    sem = asyncio.Semaphore(max(1, int(concurrency)))
    sys_sel = _STYLE_SELECTION_SYSTEM_ZH if lang == "zh" else _STYLE_SELECTION_SYSTEM_EN
    usr_sel_tmpl = _STYLE_SELECTION_USER_ZH if lang == "zh" else _STYLE_SELECTION_USER_EN

    async def _select_chunk(chunk_text: str) -> Tuple[List[str], List[str]]:
        if not chunk_text.strip():
            return [], []
        async with sem:
            try:
                raw = await _call_chat_maybe_async(
                    llm_client,
                    [
                        {"role": "system", "content": sys_sel},
                        {"role": "user", "content": usr_sel_tmpl.format(text=chunk_text)},
                    ],
                    temperature=0.2,
                    json_mode=True,
                )
                data = _parse_json_dict(raw)
                sents = data.get("selected_sentences") or data.get("sentences") or []
                ents = data.get("entity_terms") or data.get("entities") or []
                return (
                    [str(s).strip() for s in sents if str(s).strip()],
                    [str(e).strip() for e in ents if str(e).strip()],
                )
            except Exception as exc:
                logger.warning(f"Style chunk selection failed: {exc}")
                return [], []

    sel_results = await asyncio.gather(*(_select_chunk(ch) for ch in chunks))

    candidates: List[str] = []
    seen_sents: Set[str] = set()
    raw_entities: List[str] = []
    min_len = 8 if lang == "zh" else 16
    for sents, ents in sel_results:
        raw_entities.extend(ents)
        for s in sents:
            if len(s) >= min_len and s not in seen_sents:
                seen_sents.add(s)
                candidates.append(s)

    target_cap = max(1, int(max_pairs)) if (max_pairs is not None and int(max_pairs) > 0) else len(candidates)
    target_candidates = candidates[:target_cap]

    sys_neg = _STYLE_NEGATIVE_SYSTEM_ZH if lang == "zh" else _STYLE_NEGATIVE_SYSTEM_EN
    usr_neg_tmpl = _STYLE_NEGATIVE_USER_ZH if lang == "zh" else _STYLE_NEGATIVE_USER_EN

    async def _neutralize(sentence: str) -> Optional[Dict[str, str]]:
        async with sem:
            try:
                raw = await _call_chat_maybe_async(
                    llm_client,
                    [
                        {"role": "system", "content": sys_neg},
                        {"role": "user", "content": usr_neg_tmpl.format(sentence=sentence)},
                    ],
                    temperature=0.2,
                    json_mode=True,
                )
                data = _parse_json_dict(raw)
                neg = str(data.get("negative") or data.get("neutral") or data.get("neg") or "").strip()
                if not neg or neg == sentence:
                    return None
                return {
                    "positive": sentence,
                    "negative": neg,
                    "reason": str(data.get("reason", "")).strip(),
                }
            except Exception as exc:
                logger.warning(f"Style neutralization failed for '{sentence[:24]}...': {exc}")
                return None

    neg_results = await asyncio.gather(*(_neutralize(s) for s in target_candidates))
    pairs = [item for item in neg_results if item is not None]
    entity_terms = _dedup_terms(raw_entities)

    return {
        "pairs": pairs,
        "entity_terms": entity_terms,
        "language": lang,
        "stats": {
            "num_chunks": len(chunks),
            "num_candidates": len(candidates),
            "num_targeted": len(target_candidates),
            "num_pairs": len(pairs),
            "num_entity_terms": len(entity_terms),
        },
    }


def mine_style_pairs_from_book(
    book_text: str,
    llm_client: Any,
    *,
    language: str = "auto",
    chunk_chars: int = 4500,
    chunk_overlap: int = 250,
    max_chunks: Optional[int] = None,
    max_pairs: int = 100,
    concurrency: int = 4,
) -> Dict[str, Any]:
    """
    Mine book-grounded contrastive `(positive, negative)` style pairs and entity terms
    from arbitrary `book_text` using `_chunk_book_text` and `llm_client`.
    """
    if llm_client is None:
        raise ValueError("llm_client must be provided for mine_style_pairs_from_book.")
    return _run_coro_sync(
        _mine_style_pairs_async(
            book_text,
            llm_client,
            language=language,
            chunk_chars=chunk_chars,
            chunk_overlap=chunk_overlap,
            max_chunks=max_chunks,
            max_pairs=max_pairs,
            concurrency=concurrency,
        )
    )


def mine_style_slices_from_pairs(
    backend: CartridgeBackend,
    model: Any,
    tokenizer: Any,
    pairs: Sequence[Any],
    sae_by_layer: Mapping[int, PretrainedSAE],
    *,
    entity_terms: Sequence[str] = (),
    layer_roles: Optional[Mapping[int, str]] = None,
    num_features: int = 12,
    num_neg_features: int = 12,
    alpha_neg: float = 0.75,
    band_sigma: float = 0.50,
    min_pos_rate: float = 0.03,
    max_pos_rate: float = 0.12,
    max_neg_rate: float = 0.25,
    max_punct_hit_ratio: float = 0.45,
    skip_prefix: int = 2,
    language: str = "zh",
    cliche_texts: Optional[Sequence[str]] = None,
    cliche_filter_enabled: bool = True,
    max_cliche_rate: float = 0.035,
    max_cliche_ratio: float = 0.40,
    cliche_penalty: float = 3.0,
    off_guard_texts: Optional[Sequence[str]] = None,
    max_neg_off_rate: float = 0.02,
    max_neg_plain_rate: float = 0.03,
    min_neg_cliche_rate: float = 0.02,
    neg_selectivity_min: float = 2.5,
    target_quantile: float = 0.65,
    max_target_median_ratio: float = 1.65,
    max_target_theta_ratio: float = 3.5,
    max_band_theta_ratio: float = 0.45,
) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[str, Any]]:
    """
    Extract hidden activations on `backend` for contrastive style `pairs`, blacklist
    entity-contaminated and punctuation-dominated features, optionally extract anti-cliché
    negative-register activations, and mine per-layer bidirectional (`+k_pos / -k_neg`)
    Style SAE slices:
      - Partitioned SAEs (`0 < sae.d_content < sae.d_sae`, e.g. PP-MSAE `B_delta`):
        calls `mine_pp_msae_style_slice`.
      - Full-partition SAEs (`sae.d_content == 0`, e.g. English `Qwen-Scope`):
        calls `mine_bidirectional_slot_slice(..., role="style", num_pos=num_features, num_neg=num_neg_features, include_sensitivity_G=False)`.
    """
    if not sae_by_layer:
        raise ValueError("sae_by_layer must be non-empty for mine_style_slices_from_pairs.")

    clean_pairs: List[Tuple[str, str]] = []
    for p in pairs:
        extracted = _extract_pair_texts(p)
        if extracted is not None:
            clean_pairs.append(extracted)
    if not clean_pairs:
        raise ValueError("No valid (positive, negative) style pairs provided.")

    pos_texts = [p[0] for p in clean_pairs]
    neg_texts = list(dict.fromkeys(p[1] for p in clean_pairs))
    clean_entities = _dedup_terms(entity_terms)
    roles_cfg = {int(k): str(v).strip().lower() for k, v in (layer_roles or {}).items()}

    eff_cliche_texts: List[str] = []
    if cliche_filter_enabled:
        raw_cliche = (
            list(cliche_texts)
            if cliche_texts is not None
            else get_default_cliche_register_texts(language)
        )
        eff_cliche_texts = [str(t).strip() for t in raw_cliche if str(t or "").strip()]

    eff_off_guard_texts: List[str] = []
    if int(num_neg_features) > 0 and eff_cliche_texts:
        raw_off = (
            list(off_guard_texts)
            if off_guard_texts is not None
            else build_style_off_guard_texts(language)
        )
        eff_off_guard_texts = [str(t).strip() for t in raw_off if str(t or "").strip()]

    backend.remove_hooks(model)
    slices_by_layer: Dict[int, Dict[str, np.ndarray]] = {}
    layer_reports: Dict[str, Any] = {}

    for layer_idx in sorted(int(k) for k in sae_by_layer.keys()):
        sae = sae_by_layer[layer_idx]
        pos_items = backend.extract_layer_activations(
            model=model,
            tokenizer=tokenizer,
            texts=pos_texts,
            target_layer=layer_idx,
            exclude_special_tokens=True,
            pooling="none",
        )
        neg_items = backend.extract_layer_activations(
            model=model,
            tokenizer=tokenizer,
            texts=neg_texts,
            target_layer=layer_idx,
            exclude_special_tokens=True,
            pooling="none",
        )
        if not isinstance(pos_items, list) or not isinstance(neg_items, list):
            raise TypeError("extract_layer_activations(..., pooling='none') must return List[LayerActivationItem].")

        pos_seqs = [
            _trim_seq_prefix(it.hidden_states, skip_prefix)
            for it in pos_items
            if it.hidden_states.shape[0] > 0
        ]
        neg_seqs = [
            _trim_seq_prefix(it.hidden_states, skip_prefix)
            for it in neg_items
            if it.hidden_states.shape[0] > 0
        ]
        pos_seqs = [s for s in pos_seqs if s.shape[0] > 0]
        neg_seqs = [s for s in neg_seqs if s.shape[0] > 0]
        if not pos_seqs or not neg_seqs:
            raise ValueError(f"Layer {layer_idx} produced zero valid non-prefix style activations.")

        pos_acts = np.concatenate(pos_seqs, axis=0)
        neg_acts = np.concatenate(neg_seqs, axis=0)

        cliche_acts: Optional[np.ndarray] = None
        cliche_items_list: List[LayerActivationItem] = []
        if eff_cliche_texts:
            cliche_items = backend.extract_layer_activations(
                model=model,
                tokenizer=tokenizer,
                texts=eff_cliche_texts,
                target_layer=layer_idx,
                exclude_special_tokens=True,
                pooling="none",
            )
            if isinstance(cliche_items, list):
                cliche_items_list = list(cliche_items)
                cliche_seqs = [
                    _trim_seq_prefix(it.hidden_states, skip_prefix)
                    for it in cliche_items_list
                    if it.hidden_states.shape[0] > 0
                ]
                cliche_seqs = [s for s in cliche_seqs if s.shape[0] > 0]
                if cliche_seqs:
                    cliche_acts = np.concatenate(cliche_seqs, axis=0)

        off_guard_acts: Optional[np.ndarray] = None
        off_guard_items_list: List[LayerActivationItem] = []
        if eff_off_guard_texts:
            off_guard_items = backend.extract_layer_activations(
                model=model,
                tokenizer=tokenizer,
                texts=eff_off_guard_texts,
                target_layer=layer_idx,
                exclude_special_tokens=True,
                pooling="none",
            )
            if isinstance(off_guard_items, list):
                off_guard_items_list = list(off_guard_items)
                off_seqs = [
                    _trim_seq_prefix(it.hidden_states, skip_prefix)
                    for it in off_guard_items_list
                    if it.hidden_states.shape[0] > 0
                ]
                off_seqs = [s for s in off_seqs if s.shape[0] > 0]
                if off_seqs:
                    off_guard_acts = np.concatenate(off_seqs, axis=0)

        is_partitioned = 0 < int(sae.d_content) < int(sae.d_sae)
        part_range = (int(sae.d_content), int(sae.d_sae)) if is_partitioned else (0, int(sae.d_sae))
        forbidden: Set[int] = set()
        if clean_entities:
            forbidden |= find_entity_contaminated_features(
                sae,
                list(pos_items) + list(neg_items) + cliche_items_list,
                tokenizer,
                clean_entities,
                skip_prefix=skip_prefix,
                partition_range=part_range,
            )
        punct_forbidden: Set[int] = set()
        if float(max_punct_hit_ratio) > 0.0:
            punct_forbidden = find_punctuation_dominated_features(
                sae,
                list(pos_items) + cliche_items_list + off_guard_items_list,
                tokenizer,
                skip_prefix=skip_prefix,
                max_punct_hit_ratio=float(max_punct_hit_ratio),
                partition_range=part_range,
            )
            forbidden |= punct_forbidden

        if is_partitioned:
            slice_tensors, rep = mine_pp_msae_style_slice(
                sae,
                pos_acts,
                neg_acts,
                num_features=int(num_features),
                num_neg_features=int(num_neg_features),
                alpha_neg=float(alpha_neg),
                band_sigma=float(band_sigma),
                min_pos_rate=float(min_pos_rate),
                max_pos_rate=float(max_pos_rate),
                max_neg_rate=float(max_neg_rate),
                forbidden_indices=forbidden,
                cliche_acts=cliche_acts,
                off_guard_acts=off_guard_acts,
                max_cliche_rate=float(max_cliche_rate),
                max_cliche_ratio=float(max_cliche_ratio),
                cliche_penalty=float(cliche_penalty),
                max_neg_off_rate=float(max_neg_off_rate),
                max_neg_plain_rate=float(max_neg_plain_rate),
                min_neg_cliche_rate=float(min_neg_cliche_rate),
                neg_selectivity_min=float(neg_selectivity_min),
                target_quantile=float(target_quantile),
                max_target_median_ratio=float(max_target_median_ratio),
                max_target_theta_ratio=float(max_target_theta_ratio),
                max_band_theta_ratio=float(max_band_theta_ratio),
            )
            rep["miner_path"] = "mine_pp_msae_style_slice"
        else:
            slice_tensors, rep = mine_bidirectional_slot_slice(
                sae,
                pos_acts,
                neg_acts,
                layer=layer_idx,
                role="style",
                num_pos=int(num_features),
                num_neg=int(num_neg_features),
                alpha_neg=float(alpha_neg),
                band_sigma=float(band_sigma),
                include_sensitivity_G=False,
                min_pos_rate=float(min_pos_rate),
                max_pos_rate=float(max_pos_rate),
                max_neg_rate=float(max_neg_rate),
                forbidden_indices=forbidden,
                cliche_acts=cliche_acts,
                off_guard_acts=off_guard_acts,
                max_cliche_rate=float(max_cliche_rate),
                max_cliche_ratio=float(max_cliche_ratio),
                cliche_penalty=float(cliche_penalty),
                max_neg_off_rate=float(max_neg_off_rate),
                max_neg_plain_rate=float(max_neg_plain_rate),
                min_neg_cliche_rate=float(min_neg_cliche_rate),
                neg_selectivity_min=float(neg_selectivity_min),
                target_quantile=float(target_quantile),
                max_target_median_ratio=float(max_target_median_ratio),
                max_target_theta_ratio=float(max_target_theta_ratio),
                max_band_theta_ratio=float(max_band_theta_ratio),
            )
            rep["miner_path"] = "mine_bidirectional_slot_slice"

        rep["layer"] = int(layer_idx)
        rep["layer_role"] = roles_cfg.get(layer_idx, "style")
        rep["entity_terms_checked"] = len(clean_entities)
        rep["punct_blacklisted_count"] = len(punct_forbidden)
        rep["blacklisted_count"] = len(forbidden)
        rep["cliche_texts_count"] = len(eff_cliche_texts)
        rep["off_guard_texts_count"] = len(eff_off_guard_texts)
        slices_by_layer[layer_idx] = slice_tensors
        layer_reports[str(layer_idx)] = rep

    summary_report: Dict[str, Any] = {
        "slot": "style",
        "num_pairs": len(clean_pairs),
        "layers": sorted(slices_by_layer.keys()),
        "entity_terms": clean_entities,
        "cliche_filter_enabled": bool(cliche_filter_enabled),
        "cliche_texts_count": len(eff_cliche_texts),
        "off_guard_texts_count": len(eff_off_guard_texts),
        "num_neg_features": int(num_neg_features),
        "alpha_neg": float(alpha_neg),
        "max_neg_off_rate": float(max_neg_off_rate),
        "by_layer": layer_reports,
    }
    return slices_by_layer, summary_report


class StyleMiner:
    def __init__(
        self,
        config_path: str = "pipeline/config.yaml",
        *,
        output_dir: str = "pipeline/output",
        language: str = "auto",
        chunk_chars: int = 4500,
        chunk_overlap: int = 250,
        max_chunks: Optional[int] = None,
        max_pairs: int = 100,
        llm_client: Optional[Any] = None,
    ):
        self.config = load_pipeline_config(config_path)
        self.llm = llm_client if llm_client is not None else LLMClient(self.config.get("llm") or {})
        self.output_dir = output_dir
        self.language = language
        self.chunk_chars = int(chunk_chars)
        self.chunk_overlap = int(chunk_overlap)
        self.max_chunks = max_chunks
        self.max_pairs = int(max_pairs)
        os.makedirs(self.output_dir, exist_ok=True)

    async def select_from_chapter(
        self,
        chapter_text: str,
        sem: asyncio.Semaphore,
        *,
        language: str = "zh",
    ) -> list:
        """Ask LLM to select top style sentences from a text chunk."""
        if not chapter_text.strip():
            return []
        sys_prompt = _STYLE_SELECTION_SYSTEM_ZH if language == "zh" else _STYLE_SELECTION_SYSTEM_EN
        usr_tmpl = _STYLE_SELECTION_USER_ZH if language == "zh" else _STYLE_SELECTION_USER_EN
        async with sem:
            try:
                content = await _call_chat_maybe_async(
                    self.llm,
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": usr_tmpl.format(text=chapter_text[:5000])},
                    ],
                    temperature=0.2,
                    json_mode=True,
                )
                data = _parse_json_dict(content)
                return data.get("selected_sentences", [])
            except Exception as exc:
                logger.error(f"Error extracting from chunk: {exc}")
                return []

    async def generate_negative(
        self,
        sentence: str,
        sem: asyncio.Semaphore,
        *,
        language: str = "zh",
    ) -> Optional[dict]:
        """Generate negative sample (neutralized version)."""
        sys_prompt = _STYLE_NEGATIVE_SYSTEM_ZH if language == "zh" else _STYLE_NEGATIVE_SYSTEM_EN
        usr_tmpl = _STYLE_NEGATIVE_USER_ZH if language == "zh" else _STYLE_NEGATIVE_USER_EN
        async with sem:
            try:
                content = await _call_chat_maybe_async(
                    self.llm,
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": usr_tmpl.format(sentence=sentence)},
                    ],
                    temperature=0.2,
                    json_mode=True,
                )
                data = _parse_json_dict(content)
                neg = str(data.get("negative") or data.get("neutral") or "").strip()
                if not neg:
                    return None
                return {
                    "positive": sentence,
                    "negative": neg,
                    "reason": str(data.get("reason", "")).strip(),
                }
            except Exception as exc:
                logger.error(f"Error generating negative for '{sentence[:20]}...': {exc}")
                return None

    async def run_selection(self, filename: str) -> str:
        """Step 1: Select candidates and save to intermediate file."""
        filepath = _resolve_book_path(filename)
        logger.info(f"Loading book: {filepath}")
        with open(filepath, "r", encoding="utf-8") as f:
            raw_text = f.read()

        lang = resolve_book_language(raw_text, self.language)
        chunks = _chunk_book_text(
            raw_text,
            chunk_chars=self.chunk_chars,
            chunk_overlap=self.chunk_overlap,
        )
        if self.max_chunks is not None and int(self.max_chunks) > 0:
            chunks = chunks[: int(self.max_chunks)]

        logger.info(f"Selecting sentences from {len(chunks)} chunks (language={lang})...")
        sem = asyncio.Semaphore(4)
        sys_sel = _STYLE_SELECTION_SYSTEM_ZH if lang == "zh" else _STYLE_SELECTION_SYSTEM_EN
        usr_sel = _STYLE_SELECTION_USER_ZH if lang == "zh" else _STYLE_SELECTION_USER_EN

        async def _sel_with_entities(ch: str) -> Tuple[List[str], List[str]]:
            if not ch.strip():
                return [], []
            async with sem:
                try:
                    raw = await _call_chat_maybe_async(
                        self.llm,
                        [
                            {"role": "system", "content": sys_sel},
                            {"role": "user", "content": usr_sel.format(text=ch)},
                        ],
                        temperature=0.2,
                        json_mode=True,
                    )
                    data = _parse_json_dict(raw)
                    sents = data.get("selected_sentences") or data.get("sentences") or []
                    ents = data.get("entity_terms") or data.get("entities") or []
                    return (
                        [str(s).strip() for s in sents if str(s).strip()],
                        [str(e).strip() for e in ents if str(e).strip()],
                    )
                except Exception as exc:
                    logger.error(f"Error selecting from chunk: {exc}")
                    return [], []

        results = await asyncio.gather(*(_sel_with_entities(ch) for ch in chunks))

        all_candidates: List[str] = []
        seen: Set[str] = set()
        raw_entities: List[str] = []
        min_len = 8 if lang == "zh" else 16
        for sents, ents in results:
            raw_entities.extend(ents)
            for s in sents:
                if len(s) >= min_len and s not in seen:
                    seen.add(s)
                    all_candidates.append(s)

        entity_terms = _dedup_terms(raw_entities)
        base_name = os.path.splitext(os.path.basename(filename))[0]
        content_out_dir = os.path.join(self.output_dir, base_name)
        os.makedirs(content_out_dir, exist_ok=True)
        candidate_file = os.path.join(content_out_dir, "candidates.json")

        with open(candidate_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "source": filepath,
                    "language": lang,
                    "count": len(all_candidates),
                    "candidates": all_candidates,
                    "entity_terms": entity_terms,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

        logger.info(f"Selection Complete. Saved {len(all_candidates)} candidates to {candidate_file}")
        return candidate_file

    async def run_generation(self, candidate_file: str) -> str:
        """Step 2: Load candidates and generate negative samples."""
        if not os.path.exists(candidate_file):
            raise FileNotFoundError(f"Candidate file not found: {candidate_file}")

        with open(candidate_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        candidates = data.get("candidates", [])
        source_name = data.get("source", "unknown")
        lang = str(data.get("language") or resolve_book_language("\n".join(candidates[:10]), self.language))
        entity_terms = _dedup_terms(data.get("entity_terms") or [])
        cap = int(self.max_pairs) if (self.max_pairs is not None and int(self.max_pairs) > 0) else len(candidates)
        target_list = candidates[:cap]

        logger.info(f"Generating negative samples for {len(target_list)} sentences (language={lang})...")
        sem_gen = asyncio.Semaphore(5)
        gen_results = await asyncio.gather(
            *(self.generate_negative(s, sem_gen, language=lang) for s in target_list)
        )
        final_data = [x for x in gen_results if x and x.get("negative") and x["negative"] != x["positive"]]

        base_name = os.path.splitext(os.path.basename(source_name))[0]
        content_out_dir = os.path.join(self.output_dir, base_name)
        os.makedirs(content_out_dir, exist_ok=True)
        output_file = os.path.join(content_out_dir, "style_data.json")

        output_data = {
            "meta": {
                "source": source_name,
                "language": lang,
                "count": len(final_data),
                "entity_terms": entity_terms,
            },
            "data": final_data,
        }
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        logger.info(f"Generation Complete. Saved {len(final_data)} items to {output_file}")
        return output_file

    async def run(self, filename: str, step: str = "all") -> None:
        candidate_file = ""
        if step in ("selection", "all"):
            candidate_file = await self.run_selection(filename)

        if step in ("generation", "all"):
            if step == "generation":
                base_name = os.path.splitext(os.path.basename(filename))[0]
                content_out_dir = os.path.join(self.output_dir, base_name)
                os.makedirs(content_out_dir, exist_ok=True)
                candidate_file = os.path.join(content_out_dir, "candidates.json")
            await self.run_generation(candidate_file)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Book-Agnostic Literary Style Miner")
    parser.add_argument("filename", help="Book file path or filename under pipeline/input/")
    parser.add_argument(
        "--step",
        choices=["selection", "generation", "all"],
        default="all",
        help="Pipeline step to run (default: all)",
    )
    parser.add_argument(
        "--language",
        choices=["auto", "zh", "en"],
        default="auto",
        help="Book language ('auto', 'zh', or 'en', default: auto)",
    )
    parser.add_argument(
        "--config",
        default="pipeline/config.yaml",
        help="Path to pipeline YAML config (default: pipeline/config.yaml)",
    )
    parser.add_argument(
        "--output_dir",
        default="pipeline/output",
        help="Base directory for style mining outputs (default: pipeline/output)",
    )
    parser.add_argument("--chunk_chars", type=int, default=4500, help="Chunk size in chars (default: 4500)")
    parser.add_argument("--chunk_overlap", type=int, default=250, help="Chunk overlap in chars (default: 250)")
    parser.add_argument("--max_chunks", type=int, default=None, help="Optional cap on number of chunks")
    parser.add_argument("--max_pairs", type=int, default=100, help="Maximum style pairs to generate (default: 100)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    miner = StyleMiner(
        args.config,
        output_dir=args.output_dir,
        language=args.language,
        chunk_chars=args.chunk_chars,
        chunk_overlap=args.chunk_overlap,
        max_chunks=args.max_chunks,
        max_pairs=args.max_pairs,
    )
    asyncio.run(miner.run(args.filename, args.step))


__all__ = [
    "DEFAULT_CLICHE_REGISTER_EN",
    "DEFAULT_CLICHE_REGISTER_ZH",
    "DEFAULT_PLAIN_NEG_EN",
    "DEFAULT_PLAIN_NEG_ZH",
    "DEFAULT_TECH_EXPLAIN_GUARD_EN",
    "DEFAULT_TECH_EXPLAIN_GUARD_ZH",
    "StyleMiner",
    "build_arg_parser",
    "build_style_off_guard_texts",
    "get_default_cliche_register_texts",
    "get_default_plain_neg_texts",
    "get_default_tech_explain_guard_texts",
    "main",
    "mine_style_pairs_from_book",
    "mine_style_slices_from_pairs",
    "resolve_book_language",
]

if __name__ == "__main__":
    main()
