# Cartridge v2.7 制卡机制技术白皮书（Card-Forging Guide）

> **边界说明**  
> 1. 本文档聚焦 **Cartridge v2.7 卡带侧四真槽制卡全链路机制**（总控编排、`BookSoulLedger` 双槽母库、槽 1 单 `L24` 低冲突 `Style`、槽 2 零摘要整书 `BookActivator` / 零合成多话题 `Cognition`、槽 3 零-SAE `Value Forest` + 自动寻层与 `c2a_tapa_bal` 标定及 Mode A 1D 动态正交 / Mode B 错层共栖、槽 4 解耦炼囊与 `ConceptAtlas v2` 编译、Bundle 打包与出厂门禁）。  
> 2. 对话器**通用机身层**（`chassis/` 与 `pipeline/runtime/` 中的 `Gearbox v2` 纯格式差值离合器、`0p_crisp_terse_t84` / `0p_crisp_balanced_t144`、`anti_warmth` 与 `EarlyVoiceProjector`）由机身侧独立维护（原 `#046` 实验性 `ISM` 视角阀已于 `#048` 彻底剥离），本文暂不展开机身内部实现。  
> 3. 旧版 `v2.1` 静态 `Logic/Concept` 槽、`v2.2` 第 5 槽 `bridges` 及 `v2.3` `faceted_concepts` PoC 已退居历史兼容层，不再属于现行 `v2.7` 制卡体系。

---

## 1. 四真槽卡带正交架构（`v2.7`）

LSA-Cartridge v2.7 将一部文学作品或角色世界观的正交人格资产拆分至四个互不干扰的卡带槽位，统一由 [`pipeline/forge.py`](pipeline/forge.py) 编排锻造，产出跨平台（Apple MLX / PyTorch CUDA）`manifest.json`（`"version": "2.7"` 或 `"2.6"`）+ `.safetensors` + `.jsonl` 卡带包：

| 槽位 | 名称 | 核心职责 | 现行实现模块 | 核心载体与编译规范 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **槽 1** | **`Style`**（语言风格） | **怎么说话**：修辞质感、句法节奏、用词惯性 | `pipeline/miners/style_miner.py` + `soul_assembler.py` | **单 `L24` 双向 `B_delta` 低冲突反鸡汤 SAE 切片 + `D_off` 技术守卫**（`#037 / #042`：退出 `L18`、`group_a_active_only`, `alpha_pos=0.85, alpha_neg=0.75, max_delta_ratio=0.11`, `num_features=12, num_neg_features=12`；中文 `PP-MSAE B_delta`，英文 `Qwen-Scope W64K`） | ✅ 已升级 v2.7 |
| **槽 2** | **`Cognition`**（日常认知透镜） | **平时怎么看世界**：日常观察视角、隐喻直觉与归因习惯 | `pipeline/miners/cognition_book_activator.py` + `pipeline/runtime/book_activator.py`（及 `cognition_multitopic.py` / `slot2_cognition.py`） | **`v2.7` 零摘要整书 `BookActivator`**（`#046`，`--slot2_source book_activator`：零 LLM 滑窗聚类 + 认知/情节切面分流，仅认知切面入 `L18/20/22`）或 `BookSoulLedger` 零合成多话题引擎；双中心归零 + `Chat User-Span` 因果均值锁存（`#045`） | ✅ 已升级 v2.7 |
| **槽 3** | **`Attitude`**（条件价值态度） | **遇事怎么选、爱憎什么**：冲突与价值张力下的因果立场与抗妥协 | `pipeline/miners/attitude/`（含 `layer_finder.py`）+ `pipeline/runtime/slot3_attitude.py` + `cohab_decoupling.py` | **零-SAE `Value Forest + Lead-Anti + Token-0`**（`WTM-sum` 锁定、`full-D Woodbury-Fisher c2a_tapa_bal` 标定 `#044`、支持跨模型零生成自动寻层；`Mode A` 1D `active_delta` 动态正交 `#045` / `Mode B` 错层热插拔） | ✅ 已升级 v2.7 |
| **槽 4** | **`Concepts v2`**（原子概念胶囊与图谱） | **知道什么**：时间线锁定的全书世界观底包与角色限知主观覆写 | `pipeline/miners/capsules/` + `pipeline/runtime/concept_atlas_v2.py` | 两阶段解耦炼囊（`world_base` + `persona_overlay`，8 维 Linter 单句单事拆句）+ **`concept_atlas_v2_4`**（Aho-Corasick + `packed_csr_v1` BLAS GEMM + 自动子词/IDF + MMR 覆盖豁免 + `hard_gate` & `strict_no_write` `#047`） | ✅ 已升级 v2.7 |

---

## 2. 制卡全链路总览（`pipeline/forge.py`）

```mermaid
flowchart TD
    Book["原著文本 (.txt)"] --> P0["前置校验: validate_v2_1_precision (禁 4-bit) / 解析原著、--book_ledger 与 --base_card"]
    P0 --> P1["Phase 1: 数据挖掘 / 母库投影与 _work/ 断点缓存"]

    P1 --> S1["槽 1 Style: 金句与专名采掘 -> 同义去风格化对照"]
    P1 --> Ledger["BookSoulLedger 统一母库: 一次摘录 100% 原著真迹"]
    Ledger --> S2["槽 2 投影: 纯原句真迹 (零合成, profile=all/high_density)"]
    Ledger --> S3["槽 3 投影: 四体裁正反双极 + 零剧透 scene + 8-bit 盲答 + 6 维 Linter"]
    P1 --> S4A["槽 4 Step 1: split_book_into_stages -> 全书 world_base 胶囊"]
    S4A --> S4B["槽 4 Step 2: mine_persona_overlay -> 角色限知主观覆写 (按需)"]
    S4B --> Lint["CapsuleDataLinter 8 维质检 + 定向 LLM 修复"]

    S1 & S2 & S3 & Lint --> ExtractGate{"是否 --extract_only ?"}
    ExtractGate -->|"是"| OutWork["写出 _work/extraction_summary.json 后退出 (零 GPU 开销)"]
    ExtractGate -->|"否"| P2["Phase 2-3: 语种嗅探 -> 按需加载 SAE 与冻结基座 (8-bit MLX / bf16 Torch)"]

    P2 --> P4["Phase 4: 单 L24 Style SAE / Slot 2 BookActivator 或多话题残差 / Slot 3 Value Forest + 自动寻层"]
    P4 --> P4B["Phase 4b: Slot 2 x Slot 3 解耦共栖 (Mode A 运行时 1D active_delta 动态正交 / Mode B L15/18 错层)"]
    P4B --> P4C["Phase 4c: Slot 4 ConceptAtlas v2 零 FAQ 自索引编译 (packed_csr_v1 + hard_gate)"]
    P4C --> P5["Phase 5: bundle_io 写出 manifest v2.7/v2.6、各槽 .safetensors 与原始数据快照"]
    P5 --> P6["Phase 6: 出厂门禁 (零专名泄漏 / rep4 <= 0.02 / 通用 PPL & Pre-Assistant 胶囊防误触 <= 1.25)"]
```

### 六阶段执行契约与核心特性
1. **精度红线（`validate_v2_1_precision`）**：严格拒绝 `4bit`、`4-bit`、`int4`、`nf4`、`fp4`，仅允许 `8bit` MLX 或 `bf16`/`fp16`/`8bit` PyTorch。
2. **两级离线/按需计算分离**：
   - `--extract_only`：在 Phase 1 结束后立即退出，零模型权重与 SAE 加载；
   - `--skip_attitude_compile` / `--skip_concept_compile`：可只导出质检过的数据包（`compiled: false`），零模型加载。
3. **跨卡槽位继承（`--base_card`）**：可局部重炼指定槽位（如继承既有 `Style`，重编 `cognition,attitude,concepts`），未重炼槽位无损继承。*(注：若在 `Mode A` 下重编，建议同时纳入 `cognition,attitude` 以确保共享层正交与 `res_scale=0.75` 仅施加一次。)*
4. **遗留静态槽清零**：`forge.py` 始终传入 `concept_slices=None`（`manifest["concept"]["mode"] = "disabled"`）与 `logic_slices=None`。

---

## 3. 公共预处理、母库与物理红线

### 3.1 公共文本设施（`pipeline/libs/text_utils.py`）
- **`chunk_book_text`**：按 `chunk_chars=4500`、`chunk_overlap=250` 滑动切块，优先对齐段落与句末标点边界。
- **`detect_book_language`**：统计前 `16,000` 字符中 CJK 与英文字母占比；`cjk_count >= alpha_count` 或 CJK 占比 `>= 0.15` 判定 `"zh"`，否则 `"en"`。
- **`match_entity_aliases`**：拉丁词条采用大小写不敏感词边界正则，非拉丁词条采用精确子串匹配。

### 3.2 `BookSoulLedger` 统一书魂母库（「读一遍书填满两个槽」，`pipeline/miners/book_soul_ledger.py`）
同一部原著仅需核验摘录一次 **100% 连续原著真迹**（`canonical_book_soul_ledger_v1`），即可零重挖同步投影至两个槽位：
- **投影至槽 2 `Cognition`**：保留纯原文真迹及极性/体裁标注，彻底剥离反推的 `scene` 与 `base_reply`（支持 `profile="all"` 默认全量或 `high_density`）；
- **投影至槽 3 `Attitude`**：保留全书四类价值体裁（`narrator_commentary` / `dialogue` / `inner_thought` / `decisive_action`）与 `neutral_daily`，严格将 `negative` 极性隔离至 `-V_suppress` 对立箔集（`negative_foils.jsonl`），配合 [`ledger_deriver.py`](pipeline/miners/attitude/ledger_deriver.py) 批量反推零剧透日常处境 `scene` 并由冻结 8-bit 基座生成纯散文盲答 `base_reply`。

### 3.3 全局物理铁律
1. **`apply_b_dec_to_input` 按炉分流**：`PP-MSAE` 与 `Qwen-Scope W64K` 均为 `False`（`pre = x @ W_enc.T + b_enc`）；仅当元数据显式为 `True` 时才将 `-W_enc_slice @ b_dec` 折叠进 `b_enc_slice`。
2. **严禁全局 `softplus_floor`**：全槽统一禁用零门限下方全域偏置噪声（`softplus_floor == 0.0`）。
3. **探针隔离与共拼护栏**：`forbid_pre_user_soft_tokens == True`、`steer_prefill_mask_mode == "exclude_spliced"`、保留首尾 Attention Sinks `[0, 1]`，并统一归一化 `TurnProbeIsolationSpec`（兼容 `dict` 序列化形态）以保证分块前填严格不变。

---

## 4. 分槽机制详解

### 4.1 槽 1：`Style`（单 `L24` 双向 `B_delta` 低冲突与 `D_off` 技术守卫，`#037 / #042`）
- **文件**：`pipeline/miners/style_miner.py`、`pipeline/miners/soul_assembler.py`
- **默认母炉与层位收口（`pipeline/config.yaml` `forge.slot1_style`）**：
  - 彻底退出 `L18 thought`（避免与 Slot 2/3/4 撞车），中英文统一收口至单高层 **`L24`**（中文 `PP-MSAE B_delta [d_content, d_sae)`；英文 `Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50` 全分区）；
  - 出厂默认门控与双向增益：`clamp_mode = "group_a_active_only"`（杜绝亚阈值渗透与隐性 `softplus_floor`）、`alpha_pos = 0.85`、`alpha_neg = 0.75`、`max_delta_ratio = 0.11`、`num_features = 12`、`num_neg_features = 12`、`target_quantile = 0.65`；并内置 `D_off` 技术守卫（`max_neg_off_rate = 0.02`, `max_neg_plain_rate = 0.03`, `min_neg_cliche_rate = 0.02`, `neg_selectivity_min = 2.5`）及 `L24 cap shadowing` 修复。
- **五重筛选与卫生护栏**：
  1. 正则化池化 SNR（`sqrt(std_fn^2 + 0.25 * std_fp^2) + 0.5`）消除稀疏 JumpReLU 零方差奇点；
  2. **反鸡汤负语域过滤**：硬剔除现代鸡汤语料及 `BookSoulLedger` 底座 `base_reply` 高激活轴（`cliche_rate > 0.035` 或 `cliche_ratio > 0.40`），并施加 `1 / (1 + 3.0 * cliche_ratio)` 排序惩罚；
  3. **标点与高频吸引子隔离**：`find_punctuation_dominated_features`（`max_punct_hit_ratio = 0.45`）与 `max_pos_rate = 0.08` 彻底根除长生成复读回环；
  4. **离群目标截断与中位数温缩**：剔除 `q_active / max(theta, 0.5) > 3.5` 尖峰特征，并对 `target_levels` 做 `<= 1.65 * median` 封顶；
  5. **零隐性托底带宽**：`band_sigma = 0.50` 且 `bw <= 0.45 * max(theta, 1e-3)`，保证 `theta - bw > 0`。

### 4.2 槽 2：`Cognition`（`v2.7` 零摘要整书 `BookActivator` 与零合成多话题双通路，`#045 / #046`）
- **通路 A（`v2.7` 推荐 · `--slot2_source book_activator`）**：
  - **文件**：`pipeline/miners/cognition_book_activator.py`、`pipeline/runtime/book_activator.py`
  - **格式**：`cartridge_v2_7_book_activator_slot2_v1`（`cognition/slot2_book_activator.safetensors` + `_config.json`，无损兼容上游 `invoker #055` `book_activator_stage2_steer_bank_v1`）；
  - **核心机制**：**零 LLM 调用、零推理 SAE**——整章滑窗目标句池化（`window_tokens=1024, min_left_tokens=256`, `outlier_multiplier=5.0`）、拟合期前景单位归一化 + 推理期原生 `subspace_energy`、`K=32` 自动剪枝（`dead / single_chapter_local / duplicate`）并按 `cog_score = chapter_entropy_norm * pn_invariance_cos` 分流——**仅将认知切面编入深承诺层 `L18/20/22`（`alpha={18:0.14, 20:0.16, 22:0.16}`, `max_delta_ratio=0.14`）**，单章剧情/设定切面隔离于 `pruning_audit["plot_or_local_facets"]`；
  - 配备双中心归零 + **`Chat User-Span` 因果均值锁存**（`[0, max(u1, s1))` 零增量，进入 `Token-0` 与 decode 冻结锁存，休眠轮 `O(1)` 短路）。
- **通路 B（`--slot2_source book_ledger`，默认 `auto` 向后兼容）**：
  - **文件**：`pipeline/miners/cognition_multitopic.py`、`pipeline/runtime/slot2_cognition.py`（`cartridge_v2_7_slot2_multitopic_cognition_v1`）；
  - 直接消费 `BookSoulLedger` 或 `--quotes_jsonl` 原著真迹，零 `y_base` 合成，剥离 `V_lit`，同样支持双中心归零 + `Chat User-Span` 因果均值锁存。*(旧版 `Qwen-Scope W64K` 双向 SAE 仅留 `--legacy_sae_cognition` 回退。)*

### 4.3 槽 3：`Attitude`（零-SAE `Value Forest` + 自动寻层 + `c2a_tapa_bal` 标定）与 Slot 2×3 1D 动态正交共栖（`#044 / #045`）
- **文件**：`pipeline/miners/attitude/{schema,d_off_bank,prompts,linter,book_miner,ledger_deriver,layer_finder,value_forest_compiler}.py`、`pipeline/runtime/slot3_attitude.py`、`pipeline/runtime/cohab_decoupling.py`
- **数据层与 6 维门禁（Route 1 全书四体裁 × 正反双极）**：
  - 通吃 `narrator_commentary` / `dialogue` / `inner_thought` / `decisive_action` + `neutral_daily`；保留原著专名，通过 `verify_quote_in_book` 与 `compute_verbatim_fidelity` 锁定 100% 原文真迹；内置 `builtin:d_off_objective_bank_v1` 纯客观对照库。
- **跨模型零生成自动寻层与硬护栏（`#044`）**：
  - `layer_finder.py` 通过零标签泄漏 V3 公式 + Lance-Williams $O(N^2)$ 聚类自动搜索黄金层位（`--slot3_auto_layers` + `.npz` 磁盘缓存）；
  - 硬性拦截 `linear_attention`（如 Qwen3.5 Gated DeltaNet），兼容 Qwen/Gemma 3&4/Llama 3 模板与 `system` 折叠，并在上游钩子内置 `outlier_multiplier = 5.0` 免疫 Massive Activation 尖峰。
- **编译器与 `c2a_tapa_bal` 标定（`cartridge_v2_5_multilayer_value_tree_v1`）**：
  - 默认探针 `L20`、操纵 `L20/22/24`，**强制默认 `cross_tree_mode = "winner_take_most"`（`WTM-sum`，`#053`）**；
  - 切换至全维（`full_d`）Woodbury-Fisher 多原型探针 + `tanh` 激活 + `style_balanced_off=True` + `shell_mode="c2a"` + `deadzone_extra_margin >= 0.08`（`sieved_neutral` 严禁进入硬死区），配套 `Lead-Window Anti-Capitulation` 与 `Token-0` 激活。
- **Slot 2 × Slot 3 解耦共栖双模式（`cohab_decoupling.py`，`#045`）**：
  - **Mode A（精装默认 · 运行时 1D `active_delta` 动态正交）**：在共享层（`BookActivator` 与 Slot 3 共享 `L20/22`）执行**同层并行干净读出**，在运行时对活跃 `delta` 做 1D 按需正交投影（不静态截肢，休眠轮 100% 保留完整范数，共激活保留率达 **`99.01%`**），配联合限幅（稳态 `0.18` / lead 窗 `0.28`）。
  - **Mode B（热插拔零耦合）**：Slot 2 仅驻 `L15/18`、`shared_layers = []`、`Slot 3 res_scale = 1.0`，无需知晓对方权重即可任意跨书/跨角色混搭。
  - 双后端固定层执行序：`("slot2", "style", "slot3")`（`L24` 严格满足 `style_before_attitude`）。

### 4.4 槽 4：`Concepts v2`（解耦炼囊 + `concept_atlas_v2_4` 万胶囊图谱引擎，`#035 / #038 / #039 / #047`）
- **数据层模块（`pipeline/miners/capsules/`）**：`schema.py`（11 字段 `AtomicCapsuleSpec` 与三包热拼 `character_private > world_base > community_addon`）、`linter.py`（`CapsuleDataLinter` 含多实体超长复合句告警 `COMPOUND_MULTI_ENTITY_SENTENCE_ADVISORY`）、`stage_splitter.py`、`world_miner.py`、`overlay_miner.py`。
  - **四项构造硬红线**：零手工触发/FAQ 字段、零排除词黑名单（`exclude_aliases == ()`）、零第四面墙元禁令、零 Markdown 列表/标题。
  - **两阶段解耦炼囊与单句单事约束**：Step 1 分期隔离挖掘全书 `world_base`（含跨期 `max_stage` 封顶与 Known-IP SVO 因果锁）；Step 2 直接消费 `world_base`（无需重读原著）提取角色限知 `persona_overlay`（纯正向受限信念，杜绝粉红大象剧透），`auto_repair=True` 时自动拆句修复超长复合句。
- **万胶囊图谱编译与运行时（`atlas_assembler.py` + `pipeline/runtime/concept_atlas_v2.py`）**：
  - **零 FAQ 自索引编译与自动子词/IDF**：单前向捕获 `probe_layers = [12, 15, 18, 20, 22, 24]`，以 `packed_csr_v1` 连续张量落盘至 `concepts/concept_atlas_v2.safetensors`；加载期 `AutoTermIndex` 自动提取 4~6 字中文复合标题的 2~3 字实词子串并按语料 IDF 对非重叠字符覆盖加权。
  - **在线五项运行时定案（`#035 / #038 / #047`）**：
    1. **硬门控与焦点隔离铁律（`#047` 承接 `invoker #054`）**：永久维持 `gray_zone_policy = {"curve_mode": "hard_gate", "length_norm_eta": 0.0}`（零注意力偏置 hook、休眠 `WMT21 = 1.000`、`100%` 陷阱洁净）与 `focus_policy.gray_zone_isolation_mode = "strict_no_write"`（拒绝/灰区轮严禁写焦点槽），无词面命中全局兜底死守 `world_prob >= 0.65`；
    2. **联合硬上限与 MMR 新词覆盖豁免**：Primary + 1-Hop 联合不超过 `max_active_capsules = 3` 且总 token `<= 240`；Stage 3b Greedy MMR 对覆盖未覆盖低频查询词的候选卡豁免同场景冗余扣分；
    3. **检索排序与 1-Hop 限知防漏泄**：规范标题精确命中施加有界提权；`OneHopEntityFollower` 计入主卡主观 `perspective_topic_key` 并排除被覆写的客观真相卡；
    4. **同主题 Co-Pull & `/concepts explain`**：客观卡进池且激活 `active_persona` 时自动拉入同阶段主观覆写卡；`format_concept_explain_panel()` 透出 `idf_boosted_ids` 与 `mmr_coverage_exempt_ids` 溯源诊断；
    5. **单次共拼、零退火与共激活回退（`coact backoff`）**：与机身离合器合并单次前向捕获并接入 `TurnProbeIsolationSpec.splice_span`，默认 `fade_start_step = None`、`fade_capsule = False`，内置 `tech_veto` 保护代码/技术题零误触；当 Slot 4 激活时按 `coact_slot2_scale = 0.55`、`coact_early_voice_scale = 0.60` 自动温和回退 Slot 2 与 EarlyVoice 增益，并修复 `AutoTermIndex` 与 Stage 2/3b 排序边界。

---

## 5. 常用制卡与质检 CLI 速查

```bash
# 1. 基于 BookSoulLedger + 胶囊包，一键锻造 v2.7 四槽完全体 Mode A 卡带（零摘要 BookActivator Slot 2）
uv run --no-sync python pipeline/forge.py \
  --book 小王子/小王子.txt \
  --book_ledger pipeline/output/LittlePrince_book_soul_ledger_v2 \
  --capsule_pack pipeline/output/LittlePrince_v24_merged_all_v2 \
  --slots style,cognition,attitude,concepts \
  --slot2_source book_activator \
  --cohab_mode mode_a \
  --backend auto \
  --precision auto \
  --model Qwen/Qwen3-8B \
  --ppl_texts_file pipeline/input/modern_transfer_30.txt \
  --output_dir cartridges/Qwen3-8B_小王子_v2_7_book_act_mode_a

# 2. 零 LLM 增量热换 Slot 2 为 v2.7 BookActivator（无损复用既有卡带 Slot 1/3/4）
uv run --no-sync python pipeline/forge.py \
  --book 小王子/小王子.txt \
  --base_card cartridges/Qwen3-8B_小王子_v2_6_full_mode_a \
  --slots cognition \
  --slot2_source book_activator \
  --cohab_mode mode_a \
  --backend auto --precision auto --model Qwen/Qwen3-8B \
  --output_dir cartridges/Qwen3-8B_小王子_v2_7_book_act_mode_a

# 3. 仅运行离线 LLM 挖掘与胶囊 Linter 质检（零 GPU 开销）
uv run python pipeline/forge.py \
  --book 小王子/小王子.txt \
  --slots style,cognition,concepts \
  --output_dir cartridges/Qwen3-8B_小王子_extract \
  --extract_only

# 4. 单独两阶段炼制第 4 槽胶囊（Step 1 全书底包 -> Step 2 角色主观覆写）
uv run python -m pipeline.miners.capsules.overlay_miner \
  --book 小王子/小王子.txt \
  --output_dir pipeline/output/LittlePrince_world_base \
  --strict

uv run python -m pipeline.miners.capsules.overlay_miner \
  --world_base_pack pipeline/output/LittlePrince_world_base \
  --persona_overlay "小王子" \
  --output_dir pipeline/output/LittlePrince_overlay_prince \
  --merged_output_dir pipeline/output/LittlePrince_merged_prince \
  --strict
```

---

## 6. 出厂文件布局与质量门禁（`v2.7`）

### 6.1 四槽完全体卡带目录结构
```text
<output_dir>/
├── manifest.json                         # version: "2.7"，含四槽契约与 1D active_delta cohab_contract
├── assembly_report.json                  # 各槽编译诊断、剪枝审计与 factory_gate 评测
├── style_L24_sae_slice.safetensors       # 槽 1 单 L24 低冲突轻增益反鸡汤 SAE 子字典 (#037)
├── cognition/                            # 槽 2 零摘要 BookActivator（或 slot2_cognition 多话题引擎）
│   ├── slot2_book_activator.safetensors
│   └── slot2_book_activator_config.json
├── attitude/                             # 槽 3 零-SAE Value Forest + Lead-Anti (#044 c2a_tapa_bal)
│   ├── value_forest.safetensors
│   ├── value_forest_config.json
│   ├── value_forest_lead_anti.safetensors
│   ├── value_forest_lead_anti_config.json
│   ├── scene_reply_pairs.jsonl
│   └── attitude_pack_manifest.json
└── concepts/                             # 槽 4 原子胶囊包 + 万胶囊图谱引擎 (#035/#038/#047)
    ├── concept_atlas_v2.safetensors      # packed_csr_v1 连续张量布局 (hard_gate + strict_no_write)
    ├── concept_atlas_v2_config.json
    ├── capsules.jsonl
    └── capsule_pack_manifest.json
```

### 6.2 Phase 6 出厂门禁指标（`assembly_report.json["factory_gate"]`）
| 门禁维度 | 默认阈值 | 计算来源 (`pipeline/evaluate.py`) |
| :--- | :---: | :--- |
| **专名跨界泄漏率 (`topic_leakage`)** | `response_leakage_rate <= 0.0` | 在现代迁移题上检测是否泄漏原著 `merged_entities` |
| **4-gram 复读崩溃率 (`repetition_4gram`)** | `repetition_rate <= 0.02` | 统计生成文本字符与 Token 级 4-gram 复读比率 |
| **通用困惑度门禁 (`perplexity_gate`)** | `ppl_ratio <= 1.25` | 挂载 `--ppl_texts_file` 时对比注入前后在通用文本上的 PPL 比值 |
| **Pre-Assistant 胶囊防误触门禁 (`pre_assistant_concept_gate`)** | `false_triggers == 0` 且 `ppl_ratio <= 1.25` | 严格在 `<|im_start|>assistant\n` 边界检验休眠态零误触发与共拼流畅度 |
