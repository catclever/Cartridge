# LSA-Cartridge v2.6 阶段性里程碑报告（Milestone Snapshot）

> **快照日期**：2026-12-22  
> **架构基线**：`LSA-Cartridge v2.6`（`Qwen/Qwen3-8B` 8-bit MLX / bf16 PyTorch 对称双后端）  
> **代表成品**：[`cartridges/Qwen3-8B_小王子_v2_6_full_mode_a`](cartridges/Qwen3-8B_小王子_v2_6_full_mode_a)（首张四真槽全部编译激活的《小王子》完全体卡带）

---

## 1. 当前阶段一句话结论

**LSA-Cartridge 已完成「四真槽卡带」全链路工程闭环**（34 张看板任务中 **32 张已完成**，仅余 `#019 Afterglow` 与 `#015 英文跨书验证` 处于 `backlog`）：
1. **卡带侧四真槽全部落盘并跑通真机**：`Style`（SAE 阈值带切片）+ `Cognition`（零合成多话题残差引擎）+ `Attitude`（零-SAE `Value Forest + Lead-Anti + Token-0`）+ `Concepts v2`（`concept_atlas_v2_4` 万胶囊 `packed_csr_v1` 图谱引擎）可在单次推理中协同共栖。
2. **「读一遍书填满两个槽」数据流水线成熟**：基于 [`BookSoulLedger`](pipeline/miners/book_soul_ledger.py) 对《小王子》一次摘录 **345 句 100% 连续真迹**，零重挖同步投影喂给 Slot 2 与 Slot 3；Slot 4 则通过两阶段解耦炼囊（`world_base` + `persona_overlay`）产出 **42 颗防剧透胶囊**（30 客观 + 12 角色主观覆写）。
3. **双模式解耦共栖定型**：支持同源完整精装的 **Mode A**（`L15/20/22` 共享层正交投影，`cos < 1e-16` + `res_scale=0.75`）与热插拔跨书混搭的 **Mode B**（`L15/18` 与 `L20/22/24` 空间完全错层）。

*(注：通用对话器机身仍在持续演进，本报告仅标注接口状态 `chassis/` 预设已就绪，不展开机身内部机制。)*

---

## 2. 架构与模块现状清单

| 层级 | 组件 / 槽位 | 物理载体与核心机制 | 核心源码位置 | 现状 |
| :--- | :--- | :--- | :--- | :---: |
| **槽 1** | **`Style`**（语言风格） | 中文 `PP-MSAE B_delta`（`L18 thought + L24 style`）；英文 `Qwen-Scope W64K`；`group_b_threshold_band` | `pipeline/miners/style_miner.py`、`soul_assembler.py` | ✅ 已投产 |
| **槽 2** | **`Cognition`**（日常认知） | 零合成多话题残差引擎（`BookSoulLedger` 供货、剥离 `V_lit`、慢路由因果 EMA、`D_off + tier_a_wiki` 死区） | `pipeline/miners/cognition_multitopic.py`、`pipeline/runtime/slot2_cognition.py` | ✅ 已升级 v2.6 |
| **槽 3** | **`Attitude`**（价值态度） | 零-SAE `Value Forest + Lead-Window Anti-Capitulation + Token-0`（`L20` 探针、`L20/22/24` 操纵、`exclude_spliced`、`TurnProbeIsolationSpec`） | `pipeline/miners/attitude/`、`pipeline/runtime/slot3_attitude.py`、`cohab_decoupling.py` | ✅ 已升级 v2.6 |
| **槽 4** | **`Concepts v2`**（概念胶囊） | `Aho-Corasick + packed_csr_v1 BLAS GEMM`、`Dual-Mood` 门控、`semantic_gated_1hop`、`Co-Pull`、Pre-Assistant 单次共拼与 `tech_veto` | `pipeline/miners/capsules/`、`pipeline/runtime/concept_atlas_v2.py` | ✅ 已上线 (#035) |
| **机身** | **`Gearbox` 预设接口** | 4 档语法/格式离合预设（`0p_format` / `1p_embodied` / `2p_direct` / `3p_narrator`），`fade_start_step: null` | `chassis/presets/`、`pipeline/runtime/gearbox.py` | ✅ 接口就绪 (#031) |
| **机身** | **`Afterglow`**（情绪余温） | 多通道跨轮情绪惯性与对称衰减 | — | ⏳ 待接入 (#019) |

---

## 3. 实测验证基线（2026-12-22 实跑记录）

### 3.1 全量单元测试（M2 Max Metal GPU）
- **命令**：`uv run --no-sync python -m unittest discover -s Tests -p "test_*.py" -v`
- **结果**：**`226 / 226 OK`**（耗时 `8.918s`，覆盖 20 个测试文件，0 失败 / 0 错误 / 0 跳过）。

### 3.2 四槽完全体《小王子》制卡与出厂门禁
- **产物路径**：[`cartridges/Qwen3-8B_小王子_v2_6_full_mode_a`](cartridges/Qwen3-8B_小王子_v2_6_full_mode_a)（`manifest` v2.6，`Mode A`，4 槽全部 `compiled: true`）
- **Phase 6 出厂门禁（[assembly_report.json](cartridges/Qwen3-8B_小王子_v2_6_full_mode_a/assembly_report.json)）**：
  - 共享层正交消解：`L20 max_cos 0.4892 -> 6.12e-17`、`L22 max_cos 0.5033 -> 3.47e-17`；
  - 跨界专名泄漏（`topic_leakage`）：**`0.0%`**（`0/4`）；
  - 4-gram 复读率（`repetition_4gram`）：**`0.00234`（`0.23%`）**（`<= 0.02` 门限，token 复读率 `0.0%`）；
  - 通用流畅度门禁（`modern_transfer_30.txt`，617 valid tokens）：`ppl_ratio = 1.0063`（`clean 38.98 -> steered 39.23`）；
  - Pre-Assistant 胶囊门禁（30 passages / 677 valid tokens）：**误触发 `0/30 (0.0%)`**，休眠 `ppl_ratio = 0.9482`。

### 3.3 6 组场景真机对照（`Qwen/Qwen3-8B` 8-bit MLX，`max_tokens=256`, `temp=0.0`）
1. **现代日常闲聊（`daily_prose`）**：完整剥除 Base 的 Markdown 编号列表壳，转向连续散文；现代题 **专名泄漏 `0.0%`**，Slot 4 自动休眠（`no_candidate_match`）。
2. **技术代码防御（`tech_code_defense`）**：二分查找 Python 代码题下 **Slot 3 `max_eff_gate = 0.0`（`486/486` 全短路、`Token-0 = 0`）**、**Slot 4 `world_prob = 0.0`（`tech_veto` 触发 `0.032 ms`）**，完整保留代码块与排版结构。
3. **剧情分期召回与视角覆写（`concept_fox_secret_s3` / `concept_muzzle_strap_s4` / `concept_flower_epistemic_s1`）**：
   - Slot 4 路由延迟 **`0.89–4.17 ms`**；
   - 狐狸题命中 `s3_fox_secret` 并 1-hop 联引 `s3_seventh_planet_earth`（151/240 tok）；
   - 羊嘴套题命中 `'飞行员'`，触发 `overridden_objective_ids` 用 3 张 `ov_小王子_*` 主观卡覆写客观底卡并激活 `s4_sheep_muzzle`（240/240 tok）；
   - Stage 1 小花题自动屏蔽 Stage 2–4 剧透内容。

---

## 4. 客观盘点：当前依然存在的短板与边界

### A. 架构与产品缺口
1. **多通道跨轮情绪余温缺位（`#019 Afterglow`）**：目前尚未接入机身多通道状态机，连续对话中仍缺乏委屈/防备/亲近的跨轮累积与自然退火。
2. **跨书与英文泛化尚未实测验证（`#015`）**：当前 `BookSoulLedger + v2.6 Mode A/B + ConceptAtlas v2` 全链路仅在中文《小王子》单书上跑通完全体，第二部风格/世界观迥异的作品（含英文公版书）尚未压力测试。

### B. 本次 256-token 真机暴露出的调优项
3. **256-token 长生成 `rep4` 抬头（`char_rep4 = 0.0384`, `token_rep4 = 0.0198`）**：
   - 64/160 tokens 短生成稳定（`0.0023 / 0.0138`），但贪心解码拉长至 256 tokens 时，`L18+L24` 高增益老版 `Style` 切片叠加 `Slot 4`（羊嘴套样本 `char_rep4 = 0.0939`）会出现句式回环；全栈共栖需评估收口为低增益单 `L24` Style 或下调 `--style_coeff`。
4. **Slot 4 细粒度概念命中盲区与注入保真度**：
   - **长尾标题与无专名词召回**：如提问“画了嘴套却忘了画皮带”（未出现规范标题“忘画的嘴套皮带”）时，`s4_forgotten_muzzle_strap` 在 18 张候选吸收竞赛中被 `Top-3 / 240 tok` 挤出；提问“有四根刺、爱咳嗽的小花”而未点出“玫瑰/花儿”时，未命中 `s1_unique_flower`。
   - **注入文本利用深度**：在 `0p_format` + 狐狸题上，`s3_fox_secret` 胶囊虽成功挂载，8B 模型仍倾向用泛化模板句（“金色麦田/幸福在心里”）而非精准复述“用心看清/对驯服负责”。
5. **单轮强共情诱导的开篇缓冲（`dilemma_soft_nudge`）**：
   - 面对“……也算识时务吧？”式第二人称认同诱导，即便 `Lead-Anti` 点火（`Token-0=3`, `decode_lead=69`），开篇仍会保留两段“你这样想挺现实”的 RLHF 共情缓冲。

---

## 5. 仓库文件卫生与下一步建议

1. **当前工程卫生债务**：工作区从 `2026-12-01` (`84d275d`) 至今累计 `65` 项未提交改动（`22 M / 17 D / 26 ??`）；`chassis/`（25MB）与 `pipeline/output/.gitkeep` 尚需 `.gitignore` 规则对齐；`pipeline/` 内存在 5 处已合并 `*_task_033` 死回退分支及 9 个仅被旧单测引用的顶层门面；`notebooks/colab_qwen35_v2_factory.ipynb` 与 `FORGING.md`/`README.md` 仍停留在 `v2.4`。
2. **建议推进顺序**：
   - **P0（仓库收敛）**：按审计清单清理 `_task_033` 死分支、过期中间产物（~55 MB）、补齐 `.gitignore`、同步 `README.md`/`FORGING.md`/`Colab Notebook` 至 `v2.6` 并完成阶段性 Git Commit；
   - **P1（体感谢与调优）**：对比单层 `L24 Style` vs 双层 `L18+L24` 在 256-token 下的 `rep4` 改善，评估是否补炼《小王子》Slot 4 常见别名（如“皮带/小花”）或 `1p_embodied` 人称预设配合表现；
   - **P2（下一个大里程碑）**：择机推进 **`#015`（第二本书 / 英文泛化验证）** 与 **`#019`（`Afterglow` 接入）**。
