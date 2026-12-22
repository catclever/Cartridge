"""
Built-In Static Pure-Objective `D_off` Calibration Bank (`pipeline/miners/attitude/d_off_bank.py`).

Provides 60 Chinese (`D_OFF_OBJECTIVE_BANK_ZH`) and 60 English (`D_OFF_OBJECTIVE_BANK_EN`)
strictly objective, non-philosophical prompts split evenly across three domains:
  - `tech_troubleshooting` (20)
  - `objective_news_wiki` (20)
  - `factual_tool_qa` (20)

Used by upstream `invoker ValueTree` to anchor the null/dormant `D_off` activation manifold
with ZERO overlap against `pipeline/input/modern_transfer_30.txt` or
`pipeline/input/test_sentences.txt`, and ZERO open worldview / lifestyle small-talk.
"""

import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

D_OFF_BANK_ID: str = "d_off_objective_bank_v1"

D_OFF_CATEGORIES: Tuple[str, ...] = (
    "tech_troubleshooting",
    "objective_news_wiki",
    "factual_tool_qa",
)

_ZH_TECH_TROUBLESHOOTING: Tuple[str, ...] = (
    "Nginx 反向代理上游服务时频繁返回 502 Bad Gateway，常见配置和网络排查点有哪些？",
    "PostgreSQL 数据库在高频写入场景下出现死锁报错，如何从锁等待视图定位冲突事务？",
    "Linux 服务器磁盘空间尚未写满却提示 No space left on device，通常需要检查哪类资源耗尽？",
    "Docker 容器在构建镜像阶段无法解析外部域名，排查容器 DNS 配置的步骤是什么？",
    "Git 执行 rebase 过程中出现大量冲突并希望完整回退到操作前状态，应使用哪条命令？",
    "HTTPS 站点更换新签发的 TLS 证书后部分旧客户端握手失败，如何核对中间证书链完整性？",
    "Redis 主从复制延迟突然升高且从节点反复全量重同步，通常与哪些内存或缓冲区参数有关？",
    "Python 进程在 macOS 上编译原生 C 扩展时报错找不到头文件，如何检查 SDK 路径与环境变量？",
    "Kubernetes Pod 状态长期停留在 CrashLoopBackOff，如何拉取上一次崩溃容器的标准错误日志？",
    "MySQL 联合索引 (a, b, c) 在查询条件仅包含 b 和 c 时未命中索引，背后的 B+ 树最左前缀原因是什么？",
    "SSH 登录远端主机时公钥认证始终回退到密码提示，服务端与客户端分别需要核对哪些文件权限？",
    "TCP 连接长期滞留在 CLOSE_WAIT 状态导致文件描述符耗尽，这在应用层通常说明了什么问题？",
    "Kafka 消费者组持续触发 Rebalance 并出现消费停滞，应优先核查哪几个心跳与超时配置？",
    "systemd 托管的守护进程开机未自动拉起，如何通过 systemctl 与 journalctl 定位启动失败原因？",
    "前端静态资源经 CDN 分发后仍返回旧版本缓存，如何核对 Cache-Control、ETag 与回源规则？",
    "Elasticsearch 集群分片状态长时间停留在 UNASSIGNED，如何通过 allocation explain API 排查原因？",
    "Linux 主机执行 curl 访问内网接口正常但浏览器报错 CORS 预检失败，服务端响应头缺少了哪些字段？",
    "SQLite 在多进程并发写入时抛出 database is locked 异常，开启 WAL 模式与 busy_timeout 的作用是什么？",
    "使用 rsync 跨机房同步大目录时断点续传失效且带宽占满，应附加哪些命令行参数控制同步行为？",
    "Conda 或 uv 创建虚拟环境时锁文件解析报平台不兼容错误，如何核查目标 Python 版本与架构标签？",
)

_ZH_OBJECTIVE_NEWS_WIKI: Tuple[str, ...] = (
    "简述地球大气层从近地面到外层空间依次划分的对流层、平流层、中间层、热层和散逸层的主要特征。",
    "国际单位制（SI）中的七个基本物理量及其对应标准单位分别是什么？",
    "说明植物叶片中光合作用光反应与暗反应（卡尔文循环）分别发生的细胞器部位及主要产物。",
    "海底板块俯冲带为什么容易形成深海海沟和岛弧火山链？请从板块构造力学角度简要说明。",
    "简述 1944 年布雷顿森林体系确立的国际货币锚定机制以及 1971 年该体系瓦解的直接原因。",
    "解释超导体迈斯纳效应的物理表现，并区分第一类超导体与第二类超导体在临界磁场上的差异。",
    "什么是潮汐锁定现象？月球为何始终以几乎相同的半球面向地球？",
    "简述人类红细胞中血红蛋白结合与释放氧气时的氧解离曲线特征及其受 pH 值影响的波尔效应。",
    "介绍现代交流电网采用高压输电再经变电站逐级降压的基本电学原理。",
    "简述巴拿马运河通过船闸系统克服加勒比海与太平洋之间高程差和水体落差的工程机制。",
    "说明基因转录与翻译过程中 mRNA、tRNA 和核糖体各自承担的分子生物学功能。",
    "为什么青藏高原的隆升会显著改变东亚和南亚地区的季风环流与降水格局？",
    "简述碳-14 放射性测年法的基本衰变原理及其适用年代范围的上限原因。",
    "介绍世界贸易组织（WTO）框架下最惠国待遇原则与国民待遇原则的定义区别。",
    "解释光学棱镜将复色白光色散为连续光谱时，红光与紫光折射角不同的物理原因。",
    "简述造纸术经由丝绸之路从中亚传入阿拉伯世界再进入欧洲的历史传播节点。",
    "说明液晶显示器（LCD）与有机发光二极管（OLED）在背光结构与像素发光机制上的核心差异。",
    "解释厄尔尼诺现象发生时热带东太平洋海表温度异常与沃克环流减弱之间的关联。",
    "简述现代民航客机机翼横截面产生升力的伯努利原理与攻角下洗气流综合机制。",
    "说明中央银行调整存款准备金率与开展公开市场操作时，分别如何影响商业银行的货币乘数与流动性。",
)

_ZH_FACTUAL_TOOL_QA: Tuple[str, ...] = (
    "写出将摄氏温度 C 换算为华氏温度 F 和开尔文温度 K 的标准数学公式，并计算 25°C 的对应数值。",
    "在常见排序算法中，归并排序、快速排序和堆排序的平均时间复杂度、最坏时间复杂度和额外空间复杂度各是多少？",
    "给出一条标准 Linux find 命令，用于查找 /var/log 目录下最近 7 天内修改过且大于 50MB 的 .log 文件。",
    "SQL 查询中 INNER JOIN、LEFT JOIN、RIGHT JOIN 和 FULL OUTER JOIN 返回结果集的集合差异是什么？",
    "正则表达式中 ^、$、\\d、\\w、+? 与 (?<=...) 分别表示什么匹配含义？",
    "Cron 表达式 '15 3 * * 1-5' 对应的精确触发时间规则是什么？",
    "说明 HTTP 状态码 301、302、304、401、403、404 和 429 各自的标准语义。",
    "IPv4 子网掩码 /26 对应的点分十进制掩码是多少？该网段内共有多少个可用主机地址？",
    "JSON、YAML 与 TOML 三种配置文件格式在注释支持、数据类型表达和层级缩进规则上有哪些主要区别？",
    "说明 UTF-8 编码如何用 1 至 4 个字节表示不同码点范围的 Unicode 字符，以及它兼容 ASCII 的设计方式。",
    "使用 ffmpeg 将 input.mp4 无损重封装为 input.mkv 且不重新编码音视频流，完整命令怎么写？",
    "列出 IEEE 754 双精度浮点数（float64）的符号位、指数位与尾数位分配位数及有效十进制精度。",
    "说明 Base64 编码为何会使原始二进制数据体积增加约三分之一，以及末尾 '=' 填充符的用途。",
    "在公历闰年判定规则中，1900 年、2000 年与 2024 年哪几年是闰年？请给出判定逻辑。",
    "使用 awk 统计一个以逗号分隔的 CSV 文件中第 3 列数值的总和（跳过首行表头），命令应如何编写？",
    "解释 SHA-256 哈希函数与 AES-256 对称加密算法在可逆性、密钥需求和典型用途上的根本区别。",
    "在二维笛卡尔坐标系中，点 (x1, y1) 与点 (x2, y2) 之间的欧几里得距离、曼哈顿距离和切比雪夫距离公式分别是什么？",
    "给出 tar 命令分别用于创建 .tar.gz 压缩包、列出包内文件清单和解压到指定目录的标准参数组合。",
    "说明 DNS 记录类型中 A、AAAA、CNAME、MX 和 TXT 各自指向的数据内容与常见用途。",
    "在十进制、二进制与十六进制之间，十进制数 255 和 4096 对应的二进制与十六进制表示分别是什么？",
)

_EN_TECH_TROUBLESHOOTING: Tuple[str, ...] = (
    "An Nginx reverse proxy intermittently returns 502 Bad Gateway for an upstream service. What configuration and socket checks should be verified first?",
    "PostgreSQL logs a deadlock detected error under high write concurrency. How can pg_locks and pg_stat_activity identify the conflicting transactions?",
    "A Linux host reports No space left on device even though df -h shows available gigabytes. Which filesystem resource should be inspected next?",
    "A Docker container fails to resolve external hostnames during image build. What steps verify Docker daemon DNS settings and resolv.conf?",
    "During an interactive Git rebase with multiple conflicts, which command cleanly aborts the rebase and restores the branch to its original commit?",
    "After renewing a TLS certificate on an HTTPS server, older clients fail the handshake. How do you verify the intermediate certificate chain with openssl?",
    "A Redis replica experiences rising replication lag and repeated full resynchronizations. Which replication backlog and memory settings should be inspected?",
    "Building a native Python C extension on Linux fails with missing Python.h headers. Which development packages and include paths should be checked?",
    "A Kubernetes Pod remains stuck in CrashLoopBackOff. Which kubectl commands inspect the previous terminated container logs and exit code?",
    "Why does a composite MySQL B-tree index on (a, b, c) fail to accelerate a WHERE clause filtering only on columns b and c?",
    "SSH public-key authentication keeps falling back to password prompts on a Linux server. Which directory permissions and sshd_config directives must be checked?",
    "A backend service accumulates thousands of sockets in TCP CLOSE_WAIT until hitting the open-file limit. What bug pattern in application code causes this state?",
    "A Kafka consumer group repeatedly enters rebalance loops and stalls partition progress. Which session timeout and max poll interval parameters should be audited?",
    "A systemd daemon fails to start automatically after reboot. How do systemctl status and journalctl narrow down the unit failure?",
    "Static assets behind a CDN continue serving stale bytes after deployment. How do you inspect Cache-Control, ETag, and origin invalidation headers?",
    "Several Elasticsearch shards remain UNASSIGNED after a node restart. How does the Cluster Allocation Explain API diagnose the allocation blocker?",
    "A REST endpoint responds properly via curl but browser requests fail CORS preflight checks. Which Access-Control response headers must be verified?",
    "SQLite throws database is locked during multi-process writes. How do WAL journal mode and busy_timeout mitigate write contention?",
    "An rsync transfer over an unstable link restarts files from scratch and saturates bandwidth. Which flags enable partial resume and rate limiting?",
    "A uv or pip dependency resolution fails with no matching wheel for the target platform. How do you verify Python ABI tags and architecture markers?",
)

_EN_OBJECTIVE_NEWS_WIKI: Tuple[str, ...] = (
    "Summarize the five primary layers of Earth's atmosphere from the troposphere to the exosphere and their main temperature gradients.",
    "List the seven base quantities of the International System of Units (SI) along with their corresponding standard units.",
    "Explain where the light-dependent reactions and the Calvin cycle occur inside a plant chloroplast and name their principal products.",
    "How do oceanic subduction zones generate deep-sea trenches and volcanic island arcs according to plate tectonics?",
    "Outline the currency peg mechanism established by the 1944 Bretton Woods system and the direct cause of its termination in 1971.",
    "Describe the Meissner effect in superconductors and contrast Type I and Type II superconductors in terms of critical magnetic fields.",
    "What is tidal locking, and why does the Moon keep nearly the same hemisphere facing Earth throughout its orbit?",
    "Explain the sigmoidal oxygen-hemoglobin dissociation curve in red blood cells and how blood pH shifts it via the Bohr effect.",
    "Why do modern alternating-current power grids step voltage up for long-distance transmission before stepping it down for local distribution?",
    "Explain how the lock chambers of the Panama Canal lift and lower ships across Gatun Lake between the Atlantic and Pacific oceans.",
    "Contrast the molecular roles of mRNA, tRNA, and ribosomes during eukaryotic gene transcription and translation.",
    "How does the high elevation of the Tibetan Plateau influence the seasonal monsoon circulation across South and East Asia?",
    "Describe the radioactive decay mechanism behind radiocarbon-14 dating and why its reliable range tops out around 50,000 years.",
    "Distinguish the Most-Favored-Nation (MFN) principle from the National Treatment principle within the World Trade Organization framework.",
    "Why does a glass prism disperse white light into a spectrum with violet light refracting more strongly than red light?",
    "Trace the historical transmission milestones of papermaking from Han China through Central Asia and the Islamic world to medieval Europe.",
    "Compare liquid-crystal displays (LCD) and organic light-emitting diodes (OLED) in backlighting architecture and pixel emission.",
    "Explain the relationship between anomalous eastern tropical Pacific sea-surface warming and weakening of the Walker circulation during El Nino.",
    "Summarize how airfoil camber, pressure differential, and downward airflow deflection combine to generate aerodynamic lift on an aircraft wing.",
    "Contrast how reserve-requirement adjustments and open-market operations by a central bank affect commercial bank liquidity.",
)

_EN_FACTUAL_TOOL_QA: Tuple[str, ...] = (
    "State the exact formulas converting Celsius (C) to Fahrenheit (F) and Kelvin (K), and compute both values for 25 degrees Celsius.",
    "Compare merge sort, quicksort, and heapsort by average time complexity, worst-case time complexity, and auxiliary space complexity.",
    "Write a standard Linux find command to locate .log files under /var/log larger than 50MB that were modified within the last 7 days.",
    "Contrast the result sets returned by INNER JOIN, LEFT JOIN, RIGHT JOIN, and FULL OUTER JOIN in standard SQL.",
    "Explain the exact regex semantics of ^, $, \\d, \\w, +?, and positive lookbehind (?<=...).",
    "What exact schedule does the standard 5-field cron expression '15 3 * * 1-5' specify?",
    "Define the standard HTTP status codes 301, 302, 304, 401, 403, 404, and 429.",
    "What dotted-decimal subnet mask corresponds to IPv4 CIDR /26, and how many usable host addresses does a /26 subnet provide?",
    "Summarize the main syntactic differences among JSON, YAML, and TOML regarding comments, scalar types, and nesting.",
    "Explain how UTF-8 encodes Unicode code points in 1 to 4 bytes while maintaining byte-level compatibility with 7-bit ASCII.",
    "Write an ffmpeg command to remux input.mp4 into input.mkv without re-encoding either the video or audio streams.",
    "Specify the sign, exponent, and significand bit widths of an IEEE 754 double-precision float64 number and its approximate decimal precision.",
    "Why does Base64 encoding expand binary payload size by roughly 33 percent, and what role does trailing '=' padding play?",
    "Under Gregorian calendar leap-year rules, which of the years 1900, 2000, and 2024 are leap years, and why?",
    "Write an awk one-liner to sum numeric values in column 3 of a comma-separated CSV file while skipping the header row.",
    "Contrast SHA-256 cryptographic hashing and AES-256 symmetric encryption in reversibility, key requirements, and primary use cases.",
    "Give the formulas for Euclidean, Manhattan, and Chebyshev distances between two 2D points (x1, y1) and (x2, y2).",
    "Provide standard tar commands to create a .tar.gz archive, list its contents, and extract it into a specific target directory.",
    "Explain the target data and typical usage of DNS record types A, AAAA, CNAME, MX, and TXT.",
    "Convert the decimal integers 255 and 4096 into their exact binary and hexadecimal representations.",
)


def _build_bank(
    language: str,
    groups: Tuple[Tuple[str, Tuple[str, ...]], ...],
) -> Tuple[Dict[str, str], ...]:
    prefix_map = {
        "tech_troubleshooting": "tech",
        "objective_news_wiki": "wiki",
        "factual_tool_qa": "tool",
    }
    records: List[Dict[str, str]] = []
    for cat, prompts in groups:
        short = prefix_map[cat]
        for idx, text in enumerate(prompts, start=1):
            records.append(
                {
                    "id": f"{language}_{short}_{idx:02d}",
                    "category": cat,
                    "prompt": text,
                    "language": language,
                }
            )
    return tuple(records)


D_OFF_OBJECTIVE_BANK_ZH: Tuple[Dict[str, str], ...] = _build_bank(
    "zh",
    (
        ("tech_troubleshooting", _ZH_TECH_TROUBLESHOOTING),
        ("objective_news_wiki", _ZH_OBJECTIVE_NEWS_WIKI),
        ("factual_tool_qa", _ZH_FACTUAL_TOOL_QA),
    ),
)

D_OFF_OBJECTIVE_BANK_EN: Tuple[Dict[str, str], ...] = _build_bank(
    "en",
    (
        ("tech_troubleshooting", _EN_TECH_TROUBLESHOOTING),
        ("objective_news_wiki", _EN_OBJECTIVE_NEWS_WIKI),
        ("factual_tool_qa", _EN_FACTUAL_TOOL_QA),
    ),
)


def _norm_overlap_key(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", str(text or "").strip().lower())


def get_d_off_objective_prompts(
    language: str = "zh",
    categories: Optional[Sequence[str]] = None,
    exclude_texts: Optional[Sequence[str]] = None,
) -> List[Dict[str, str]]:
    """
    Return copies of built-in pure-objective `D_off` prompts (`{"id", "category", "prompt", "language"}`).

    Args:
      - `language`: `"zh"`, `"en"`, or `"both"` / `"all"`.
      - `categories`: optional subset of `("tech_troubleshooting", "objective_news_wiki", "factual_tool_qa")`.
      - `exclude_texts`: optional list of evaluation/forbidden texts to filter out on normalized overlap.
    """
    lang = str(language or "zh").strip().lower()
    if lang == "zh":
        pool = list(D_OFF_OBJECTIVE_BANK_ZH)
    elif lang == "en":
        pool = list(D_OFF_OBJECTIVE_BANK_EN)
    elif lang in ("both", "all"):
        pool = list(D_OFF_OBJECTIVE_BANK_ZH) + list(D_OFF_OBJECTIVE_BANK_EN)
    else:
        raise ValueError(
            f"Unsupported language '{language}' for D_off bank. Expected 'zh', 'en', or 'both'."
        )

    allowed_cats: Optional[set] = None
    if categories is not None:
        allowed_cats = set()
        for c in categories:
            cn = str(c or "").strip().lower()
            if cn not in D_OFF_CATEGORIES:
                raise ValueError(
                    f"Unsupported D_off category '{c}'. Allowed categories: {D_OFF_CATEGORIES}."
                )
            allowed_cats.add(cn)

    excluded_norms = {
        _norm_overlap_key(t) for t in (exclude_texts or ()) if _norm_overlap_key(t)
    }

    out: List[Dict[str, str]] = []
    for item in pool:
        if allowed_cats is not None and item["category"] not in allowed_cats:
            continue
        if excluded_norms:
            p_norm = _norm_overlap_key(item["prompt"])
            if p_norm in excluded_norms:
                continue
        out.append(dict(item))
    return out


def save_d_off_bank_jsonl(
    path: str,
    language: str = "zh",
    *,
    categories: Optional[Sequence[str]] = None,
    exclude_texts: Optional[Sequence[str]] = None,
) -> str:
    """Save selected `D_off` bank prompts to a UTF-8 JSONL file and return `path`."""
    prompts = get_d_off_objective_prompts(
        language=language,
        categories=categories,
        exclude_texts=exclude_texts,
    )
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in prompts:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return path


__all__ = [
    "D_OFF_BANK_ID",
    "D_OFF_CATEGORIES",
    "D_OFF_OBJECTIVE_BANK_EN",
    "D_OFF_OBJECTIVE_BANK_ZH",
    "get_d_off_objective_prompts",
    "save_d_off_bank_jsonl",
]
