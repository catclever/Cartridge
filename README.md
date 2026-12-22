# LSA-Cartridge v2.6 (Latent Space Augmented Cartridges)

**LSA-Cartridge v2.6** 是一个对称支持 **Apple Silicon (MLX)** 与 **PyTorch / CUDA** 双后端的轻量级潜空间书魂卡带框架：在不微调大模型底座权重的前提下，通过四真槽正交潜空间资产，为冻结基座热插拔一部文学作品或角色的语言风格、日常认知视角、条件价值态度与分阶段世界观记忆。

> **文档导航**  
> - **制卡机制全链路白皮书**：详见 [FORGING.md](FORGING.md)（覆盖 `BookSoulLedger` 统一母库、四真槽炼制与编译算法、Mode A/B 解耦共栖、8 维胶囊 Linter 与 CLI 速查）。  
> - **v2.6 阶段性里程碑报告**：详见 [MILESTONE_v2_6.md](MILESTONE_v2_6.md)（含首张四槽全活体《小王子》卡带验收指标、226 项全量单测基线、真机压测边界与后续路线）。  
> - **对话器机身（Chassis）**：通用机身能力仍在持续演进升级中，代码与预设接口归位至 `chassis/` 与 `pipeline/runtime/`，暂不展开机身内部文档。

---

## 卡带四真槽架构概览（`v2.6`）

| 槽位 | 名称 | 核心职责 | 核心实现模块 | 载体与编译机制 | 状态 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **槽 1** | **`Style`** | **怎么说话**：修辞质感、句法节奏与行文惯性 | [`pipeline/miners/style_miner.py`](pipeline/miners/style_miner.py)、`soul_assembler.py` | 中文 `PP-MSAE B_delta`（`L18+L24`）；英文 `Qwen-Scope W64K`；`group_b_threshold_band` | ✅ 已投产 |
| **槽 2** | **`Cognition`** | **平时怎么看世界**：日常观察视角、隐喻直觉与归因习惯 | [`pipeline/miners/cognition_multitopic.py`](pipeline/miners/cognition_multitopic.py)、[`pipeline/runtime/slot2_cognition.py`](pipeline/runtime/slot2_cognition.py) | **零合成多话题残差引擎**（`BookSoulLedger` 直供、剥离 `V_lit`、慢路由因果 EMA、`D_off + tier_a_wiki` 死区） | ✅ 已升级 v2.6 |
| **槽 3** | **`Attitude`** | **遇事怎么选、爱憎什么**：冲突与价值张力下的条件立场抉择 | [`pipeline/miners/attitude/`](pipeline/miners/attitude/)、[`pipeline/runtime/slot3_attitude.py`](pipeline/runtime/slot3_attitude.py)、[`cohab_decoupling.py`](pipeline/runtime/cohab_decoupling.py) | **零-SAE `Value Forest + Lead-Anti + Token-0`**（`L20` 探针、`L20/22/24` 操纵；支持 **Mode A** 正交精装与 **Mode B** 错层热插拔） | ✅ 已升级 v2.6 |
| **槽 4** | **`Concepts v2`** | **知道什么**：分阶段世界观底包（`world_base`）与角色限知主观覆写（`persona_overlay`） | [`pipeline/miners/capsules/`](pipeline/miners/capsules/)、[`pipeline/runtime/concept_atlas_v2.py`](pipeline/runtime/concept_atlas_v2.py) | **`concept_atlas_v2_4` 万胶囊图谱引擎**（Aho-Corasick + `packed_csr_v1` BLAS GEMM、`Dual-Mood`、`semantic_gated_1hop`、`Co-Pull` 与 `tech_veto`） | ✅ 已投产 (#035) |

> **关键物理红线**：`Qwen/Qwen3-8B` 仅支持 `8bit` MLX 与 `bf16`/`fp16`/`8bit` PyTorch（**严禁 `4bit`**）；编码偏置严格按母炉 `apply_b_dec_to_input` 元数据分流；禁用全局 `softplus_floor`；Slot 2/3 共栖严格隔离在 `TurnProbeIsolationSpec` 与 `exclude_spliced` 契约内。

---

## 代码目录结构

```text
Cartridge/
├── FORGING.md                         # v2.6 四真槽制卡机制技术白皮书
├── MILESTONE_v2_6.md                  # v2.6 阶段性里程碑报告与实机体检基线
├── chassis/                           # 通用对话器机身资产（默认 gitignore，持续演进中）
├── cartridges/                        # 已锻造卡带产物包 (.safetensors + manifest.json + concepts/)
├── notebooks/
│   └── colab_qwen35_v2_factory.ipynb  # Google Colab CUDA 云端制卡与评测工坊
├── pipeline/
│   ├── config.yaml                    # LLM、母炉映射、四槽默认超参与机身预设注册表
│   ├── forge.py                       # 统一四真槽制卡总控 CLI (cartridge-forge)
│   ├── evaluate.py                    # 量化基准评测 (泄漏率 / 4-gram 复读 / PPL / Pre-Assistant 门禁)
│   ├── libs/                          # 基础设施层 (config_loader, llm_client, sae_loader, text_utils, hf_resolver)
│   ├── miners/                        # 离线制卡与编译层
│   │   ├── book_soul_ledger.py        # 「读一遍书填满两个槽」统一书魂母库与双投影器
│   │   ├── style_miner.py             # 槽 1 Style 挖掘
│   │   ├── soul_assembler.py          # SAE 子字典切片组装器
│   │   ├── cognition_multitopic.py    # 槽 2 零合成多话题残差编译器（默认）
│   │   ├── slot2_quotes.py            # 槽 2 原著真迹语录加载与防泄漏校验
│   │   ├── attitude/                  # 槽 3 Attitude（schema, d_off_bank, linter, book_miner, ledger_deriver, value_forest_compiler）
│   │   ├── capsules/                  # 槽 4 Concepts v2（schema, linter, prompts, stage_splitter, world_miner, overlay_miner, atlas_assembler）
│   │   ├── cognition_miner.py         # 槽 2 旧版 SAE 回退矿机 (--legacy_sae_cognition)
│   │   ├── bridges/                   # v2.2 历史休眠突触桥兼容模块
│   │   └── faceted_concepts.py        # v2.3 PoC 历史切面概念兼容模块
│   ├── runtime/                       # 在线运行时引擎与数据契约层
│   │   ├── slot2_cognition.py         # 槽 2 多话题残差运行时 Hook
│   │   ├── slot3_attitude.py          # 槽 3 Value Forest + Lead-Anti 运行时 Hook
│   │   ├── cohab_decoupling.py        # 槽 2 × 槽 3 Mode A/B 解耦共栖原语
│   │   ├── concept_atlas_v2.py        # 槽 4 万胶囊图谱检索与共拼运行时引擎
│   │   ├── gearbox.py / plasticity.py / bundle_io.py / backend_abc.py / player.py / slices.py / chat_window.py
│   └── backends/                      # 对称双后端执行引擎 (mlx_backend.py, torch_backend.py, base.py 兼容门面)
├── play.py                            # 交互式双后端对话 CLI (cartridge-play)
├── compare.py                         # 2/3 路同台对比 CLI (Base vs Card A vs Card B)
└── Tests/                             # 20 套正规单元测试文件（共 226 项）
```

*(注：`pipeline/*.py` 与 `pipeline/backends/base.py` 保留轻量向后兼容导入门面，既有 `v2.1 / v2.2 / v2.3` 卡带可无损加载运行。)*

---

## 环境安装与凭证配置

本项目使用 **[uv](https://github.com/astral-sh/uv)** 管理虚拟环境：

```bash
# 本地 Apple Silicon Mac (MLX + PyTorch)
uv sync --extra mlx

# Linux / Google Colab CUDA 环境
uv pip install --system -e ".[cuda]"
```

API 密钥**严禁**写入 `pipeline/config.yaml`，请通过 `.env` 或环境变量配置：

```bash
cp .env.example .env
export CARTRIDGE_LLM_API_KEY="your_llm_api_key_here"
```

---

## 快速上手

### 1. 制卡：一键锻造完整四真槽卡带（`pipeline/forge.py`）

```bash
# 基于 BookSoulLedger + 胶囊包，一键编译四槽 Mode A 精装共栖卡带并跑出厂门禁
uv run --no-sync python pipeline/forge.py \
  --book 小王子/小王子.txt \
  --book_ledger pipeline/output/LittlePrince_book_soul_ledger_v2 \
  --capsule_pack pipeline/output/LittlePrince_v24_merged_all_v2 \
  --slots style,cognition,attitude,concepts \
  --cohab_mode mode_a \
  --backend auto \
  --precision auto \
  --model Qwen/Qwen3-8B \
  --ppl_texts_file pipeline/input/modern_transfer_30.txt \
  --output_dir cartridges/Qwen3-8B_小王子_v2_6_full_mode_a
```

更多 `--extract_only` 离线挖掘、两阶段胶囊炼制（`world_base` + `persona_overlay`）、`--base_card` 热替换与 `mode_b` 跨书混搭命令，请参阅 [FORGING.md](FORGING.md)。

### 2. 评测：量化基准与门禁测试（`pipeline/evaluate.py`）

```bash
uv run --no-sync python pipeline/evaluate.py \
  --backend auto \
  --model_path Qwen/Qwen3-8B \
  --cartridges cartridges/Qwen3-8B_小王子_v2_6_full_mode_a \
  --cohab_mode mode_a \
  --input_file pipeline/input/modern_transfer_30.txt \
  --ppl_texts_file pipeline/input/test_sentences.txt \
  --report_json benchmark_report.json \
  --report_md benchmark_report.md
```

### 3. 运行与同台对比（`play.py` / `compare.py`）

```bash
# 交互式加载四槽完全体卡带（支持 /concepts explain、/slot2 stats、/slot3 stats、--gearbox_preset 等）
uv run --no-sync python play.py \
  --backend auto \
  --model_path Qwen/Qwen3-8B \
  --cartridge cartridges/Qwen3-8B_小王子_v2_6_full_mode_a \
  --concept_persona 小王子

# 同台对比（Base Model vs Cartridge A vs Cartridge B）
uv run --no-sync python compare.py \
  --backend auto \
  --model_path Qwen/Qwen3-8B \
  --cartridge cartridges/Qwen3-8B_小王子_v2_6_full_mode_a \
  --cartridge_b cartridges/Qwen3-8B_小王子_v2_6_mode_b
```

---

## 单元测试

```bash
uv run --no-sync python -m unittest discover -s Tests -p "test_*.py" -v
```
