<div align="center">

# LSA-Cartridge v2.7

**Latent Space Augmented Cartridges — 潜空间书魂卡带框架**

简体中文 | [English](README_EN.md)

[![Version](https://img.shields.io/badge/version-2.7.0-blue.svg)](pyproject.toml)
[![Python](https://img.shields.io/badge/python-3.10%2B-green.svg)](pyproject.toml)
[![Backends](https://img.shields.io/badge/backends-Apple%20MLX%20%7C%20PyTorch%20CUDA-orange.svg)](#硬件与双后端支持)
[![License](https://img.shields.io/badge/license-MIT--NC-lightgrey.svg)](LICENSE)

</div>

---

**LSA-Cartridge v2.7** 是一个对称支持 **Apple Silicon (MLX)** 与 **PyTorch / CUDA** 双后端的轻量级潜空间卡带框架。在不微调大模型底座权重的前提下，通过**通用对话机身（Chassis）**与**四真槽正交潜空间资产（Cartridge）**，为冻结基座毫秒级热插拔一部文学作品或角色的语言风格、日常认知视角、条件价值态度与分阶段世界观记忆。

### 为什么选择 LSA-Cartridge？

| 维度 | 传统 Prompt 扮演 | LoRA / 全量微调 | **LSA-Cartridge v2.7** |
| :--- | :--- | :--- | :--- |
| **基座权重** | 冻结 | 修改/合并权重 | **完全冻结**，零通用能力遗忘 |
| **资产形态** | 长系统提示词（吃上下文） | 数百 MB~GB 权重 | **轻量 `.safetensors` + `.jsonl` 卡带包** |
| **解耦与混搭** | 风格/立场/记忆强耦合 | 难以拆分重组 | **四槽正交解耦**，支持热换单槽与跨书混搭（Mode B） |
| **通用与代码保护** | 易受人设污染 | 易退化 | 内置 `D_off` 技术守卫、`tech_veto` 与 `hard_gate` 零误触 |

---

## 整体架构：通用机身 × 四真槽卡带

```mermaid
flowchart LR
    Input["用户输入 / 对话上下文"] --> Chassis["通用机身层 (Chassis)"]
    subgraph Chassis["通用机身层 (Chassis)"]
        GB["Gearbox v2 纯格式离合器<br/>(6 档人称与节奏预设)"]
        AW["Anti-Warmth<br/>(反讨好/反共情偏置)"]
        EV["EarlyVoiceProjector<br/>(浅层语态锚定)"]
    end

    Chassis --> Base["冻结大语言模型基座<br/>(Apple MLX 8-bit / PyTorch CUDA)"]

    subgraph Card["四真槽正交卡带 (Cartridge v2.7)"]
        S1["槽 1 · Style<br/>单 L24 双向 B_delta SAE"]
        S2["槽 2 · Cognition<br/>零摘要 BookActivator / 多话题残差"]
        S3["槽 3 · Attitude<br/>零-SAE Value Forest + Lead-Anti"]
        S4["槽 4 · Concepts v2<br/>ConceptAtlas v2 万胶囊图谱"]
    end

    Card <-->|"Mode A 1D 动态正交 / Mode B 错层热插拔<br/>+ Coact Backoff 协同限幅"| Base
    Base --> Output["风格·认知·立场·记忆一致的输出"]
```

### 四真槽与机身组件一览

| 层级 | 组件 / 槽位 | 核心职责 | 核心载体与机制 | 核心模块 |
| :--- | :--- | :--- | :--- | :--- |
| **槽 1** | **`Style`** | **怎么说话**：修辞质感、句法节奏与行文惯性 | **单 `L24` 双向 `B_delta` 低冲突反鸡汤 SAE 切片 + `D_off` 技术守卫**（`group_a_active_only`, `alpha_pos=0.85`, `alpha_neg=0.75`, `max_delta_ratio=0.11`；中文 `PP-MSAE B_delta`，英文 `Qwen-Scope W64K`） | [`pipeline/miners/style_miner.py`](pipeline/miners/style_miner.py)<br/>[`pipeline/miners/soul_assembler.py`](pipeline/miners/soul_assembler.py) |
| **槽 2** | **`Cognition`** | **平时怎么看世界**：日常观察视角、隐喻直觉与归因习惯 | **`v2.7` 零摘要整书 `BookActivator`**（零 LLM 滑窗聚类 + 认知/情节切面分流，仅认知切面入 `L18/20/22`）或 `BookSoulLedger` 零合成多话题残差引擎；双中心归零 + `Chat User-Span` 因果锁存 | [`pipeline/miners/cognition_book_activator.py`](pipeline/miners/cognition_book_activator.py)<br/>[`pipeline/runtime/book_activator.py`](pipeline/runtime/book_activator.py) |
| **槽 3** | **`Attitude`** | **遇事怎么选、爱憎什么**：冲突与价值张力下的条件立场抉择 | **零-SAE `Value Forest + Lead-Anti + Token-0`**（`WTM-sum`、全维 Woodbury-Fisher `c2a_tapa_bal` 标定、跨模型零生成自动寻层；**Mode A** 1D `active_delta` 动态正交 / **Mode B** 错层热插拔） | [`pipeline/miners/attitude/`](pipeline/miners/attitude/)<br/>[`pipeline/runtime/slot3_attitude.py`](pipeline/runtime/slot3_attitude.py)<br/>[`pipeline/runtime/cohab_decoupling.py`](pipeline/runtime/cohab_decoupling.py) |
| **槽 4** | **`Concepts v2`** | **知道什么**：分阶段世界观底包（`world_base`）与角色限知主观覆写（`persona_overlay`） | **`concept_atlas_v2_4` 万胶囊图谱引擎**（`Aho-Corasick` + `packed_csr_v1` BLAS GEMM、`AutoTermIndex` 自动子词/IDF、MMR 覆盖豁免、`semantic_gated_1hop`、`hard_gate` & `strict_no_write`、`tech_veto` 及激活态 `coact backoff`） | [`pipeline/miners/capsules/`](pipeline/miners/capsules/)<br/>[`pipeline/runtime/concept_atlas_v2.py`](pipeline/runtime/concept_atlas_v2.py) |
| **机身** | **`Chassis`** | **通用对话器底座**：去模板壳、语态与节奏控制 | **`Gearbox v2`** 纯格式差值离合器（含 `0p_format` / `0p_crisp_terse_t84` / `0p_crisp_balanced_t144` / `1p_embodied` / `2p_direct` / `3p_narrator` 6 档预设）、`Anti-Warmth` 与 **`EarlyVoiceProjector`** | [`pipeline/runtime/gearbox.py`](pipeline/runtime/gearbox.py)<br/>[`pipeline/runtime/early_voice.py`](pipeline/runtime/early_voice.py) |

---

## 硬件与双后端支持

| 运行平台 | 后端引擎 | 支持精度 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **Apple Silicon Mac** | `MLX` (`--backend mlx`) | **`8bit`**（推荐）/ `fp16` | 本地制卡、低延迟交互对话、多卡同台对比 |
| **Linux / Colab GPU** | `PyTorch / CUDA` (`--backend torch`) | **`bf16`** / `fp16` / `8bit` | 云端批量制卡、大模型（如 27B）编译与评测 |

> **关键物理约束**
> 1. **严禁 `4-bit` 量化**：`Qwen/Qwen3-8B` 等基座仅支持 `8bit` MLX 或 `bf16` / `fp16` / `8bit` PyTorch，低比特量化会破坏残差流几何结构。
> 2. **层位与偏置约束**：严禁挂接 `linear_attention` 层；SAE 编码偏置严格按母炉 `apply_b_dec_to_input` 元数据分流；全槽禁用全局 `softplus_floor`；Slot 2/3/4 共栖遵循 `TurnProbeIsolationSpec`、`outlier_multiplier=5.0` 与 `exclude_spliced` 契约。

---

## 快速上手

### 1. 环境安装与凭证配置

本项目使用 **[uv](https://github.com/astral-sh/uv)** 管理虚拟环境（要求 Python `>= 3.10`）：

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

*(如需覆盖本地 HuggingFace 缓存、中文 `PP-MSAE L24` 权重或可选 Tier-A 对照语料路径，可在 `.env` 中配置 `CARTRIDGE_HF_CACHE_DIRS`、`CARTRIDGE_ZH_STYLE_SAE_L24` 等变量，详见 [.env.example](.env.example)。)*

> **资产提示**：为保持仓库轻量化，`cartridges/`、`chassis/` 与原著文本目录默认处于 `.gitignore` 中。首次克隆后，请先使用 `pipeline/forge.py` 锻造自己的卡带包（或放入已编译的卡带与机身资产），再执行交互对话与评测命令。

### 2. 制卡：一键锻造四真槽卡带（`pipeline/forge.py`）

```bash
# 基于 BookSoulLedger + 胶囊包，一键编译 v2.7 四槽 Mode A 精装共栖卡带（含零摘要 BookActivator Slot 2）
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
```

更多离线挖掘（`--extract_only`）、两阶段胶囊炼制（`world_base` + `persona_overlay`）、零 LLM 热换单槽（`--base_card`）及跨书混搭（`mode_b`）命令，请参阅制卡技术白皮书 **[FORGING.md](FORGING.md)**。

### 3. 运行对话与多卡同台对比（`play.py` / `compare.py`）

```bash
# 交互式加载 v2.7 四槽卡带（支持 --concept_persona 开启角色限知、--gearbox_preset 切换机身档位，以及 /concepts explain、/slot2 stats、/slot3 stats 等诊断命令）
uv run --no-sync python play.py \
  --backend auto \
  --model_path Qwen/Qwen3-8B \
  --cartridge cartridges/Qwen3-8B_小王子_v2_7_book_act_mode_a

# 同台对比（Base Model vs Cartridge A vs Cartridge B）
uv run --no-sync python compare.py \
  --backend auto \
  --model_path Qwen/Qwen3-8B \
  --cartridge cartridges/Qwen3-8B_小王子_v2_7_book_act_mode_a \
  --cartridge_b cartridges/Qwen3-8B_小王子_v2_6_mode_b
```

### 4. 量化基准与门禁评测（`pipeline/evaluate.py`）

```bash
uv run --no-sync python pipeline/evaluate.py \
  --backend auto \
  --model_path Qwen/Qwen3-8B \
  --cartridges cartridges/Qwen3-8B_小王子_v2_7_book_act_mode_a \
  --cohab_mode mode_a \
  --input_file pipeline/input/modern_transfer_30.txt \
  --ppl_texts_file pipeline/input/test_sentences.txt \
  --report_json benchmark_report.json \
  --report_md benchmark_report.md
```

---

## 目录结构与文档导航

```text
Cartridge/
├── README.md                          # 中文主说明文档
├── README_EN.md                       # English documentation
├── FORGING.md                         # v2.7 四真槽制卡机制技术白皮书
├── MILESTONE_v2_6.md                  # v2.6 历史里程碑与实机体检基线
├── notebooks/
│   └── colab_qwen35_v2_factory.ipynb  # Google Colab CUDA 云端制卡与评测工坊
├── chassis/                           # 通用对话器机身资产（默认 gitignore）
├── cartridges/                        # 已锻造卡带产物包（默认 gitignore）
├── pipeline/
│   ├── config.yaml                    # LLM、母炉映射、四槽超参与机身预设注册表
│   ├── forge.py                       # 统一四真槽制卡总控 CLI (cartridge-forge)
│   ├── evaluate.py                    # 量化基准评测 CLI (cartridge-eval)
│   ├── libs/                          # 基础设施层 (config_loader, llm_client, sae_loader, text_utils, hf_resolver)
│   ├── miners/                        # 离线制卡与编译层
│   │   ├── book_soul_ledger.py        # 统一书魂母库与双槽投影器
│   │   ├── style_miner.py             # 槽 1 双向 B_delta Style 挖掘
│   │   ├── soul_assembler.py          # SAE 子字典切片组装器
│   │   ├── cognition_book_activator.py# 槽 2 零摘要整书 BookActivator 编译器
│   │   ├── cognition_multitopic.py    # 槽 2 零合成多话题残差编译器
│   │   ├── attitude/                  # 槽 3 Value Forest、自动寻层与标定模块
│   │   └── capsules/                  # 槽 4 两阶段解耦炼囊与 ConceptAtlas 汇编器
│   ├── runtime/                       # 在线运行时引擎与数据契约层
│   │   ├── book_activator.py          # 槽 2 BookActivator 运行时 Hook
│   │   ├── slot2_cognition.py         # 槽 2 多话题残差运行时 Hook
│   │   ├── slot3_attitude.py          # 槽 3 Value Forest + Lead-Anti 运行时 Hook
│   │   ├── cohab_decoupling.py        # 槽 2 × 槽 3 Mode A 1D 动态正交 / Mode B 错层共栖
│   │   ├── concept_atlas_v2.py        # 槽 4 万胶囊图谱检索、共拼与 coact backoff 引擎
│   │   ├── gearbox.py                 # 机身 Gearbox v2 纯格式差值离合器
│   │   ├── early_voice.py             # 机身 EarlyVoiceProjector 浅层语态锚定
│   │   └── player.py / bundle_io.py / backend_abc.py / slices.py / chat_window.py
│   └── backends/                      # 对称双后端执行引擎 (mlx_backend.py, torch_backend.py)
├── play.py                            # 交互式双后端对话 CLI (cartridge-play)
├── compare.py                         # 2/3 路同台对比 CLI (cartridge-compare)
└── Tests/                             # 29 套正规单元测试（共 333 项测试）
```

*(注：`pipeline/*.py` 与 `pipeline/backends/base.py` 保留轻量向后兼容导入门面，既有历史版本卡带可平滑加载运行。)*

---

## 单元测试

```bash
uv run --no-sync python -m unittest discover -s Tests -p "test_*.py" -v
```

---

## 开源协议

本项目采用 **[MIT Non-Commercial License (MIT-NC)](LICENSE)** 协议开源：欢迎学习、研究与非商业用途使用；如需商业使用，请联系版权持有人获得书面授权。
