<div align="center">

# LSA-Cartridge v2.7

**Latent Space Augmented Cartridges — Hot-Swappable Literary & Persona Cartridges for Frozen LLMs**

[简体中文](README.md) | English

[![Version](https://img.shields.io/badge/version-2.7.0-blue.svg)](pyproject.toml)
[![Python](https://img.shields.io/badge/python-3.10%2B-green.svg)](pyproject.toml)
[![Backends](https://img.shields.io/badge/backends-Apple%20MLX%20%7C%20PyTorch%20CUDA-orange.svg)](#hardware--dual-backend-support)
[![License](https://img.shields.io/badge/license-MIT--NC-lightgrey.svg)](LICENSE)

</div>

---

**LSA-Cartridge v2.7** is a lightweight latent-space cartridge framework with symmetric **Apple Silicon (MLX)** and **PyTorch / CUDA** backends. Without fine-tuning base model weights, it hot-swaps a literary work's or character's **language style**, **everyday cognitive lens**, **conditional value attitude**, and **stage-locked worldview memory** onto a frozen LLM via a unified **Dialogue Chassis** and **four orthogonal latent slots**.

### Why LSA-Cartridge?

| Dimension | System Prompt Roleplay | LoRA / Full Fine-Tuning | **LSA-Cartridge v2.7** |
| :--- | :--- | :--- | :--- |
| **Base Weights** | Frozen | Modified / merged | **Strictly frozen**, zero general capability drift |
| **Artifact Footprint** | Long prompt (consumes context) | Hundreds of MBs to GBs | **Compact `.safetensors` + `.jsonl` cartridge bundles** |
| **Modularity & Mixing** | Tightly coupled | Hard to recombine | **4 orthogonal slots**, single-slot hot-swap & cross-book mixing (`Mode B`) |
| **Coding & Tech Safety** | Easily polluted by persona | Prone to degradation | Built-in `D_off` tech guard, `tech_veto`, and `hard_gate` zero false-trigger |

---

## Architecture: Unified Chassis × Four-Slot Cartridge

```mermaid
flowchart LR
    Input["User Input / Dialogue Context"] --> Chassis["Unified Chassis"]
    subgraph Chassis["Unified Chassis"]
        GB["Gearbox v2 Format Clutch<br/>(6 Perspective & Cadence Presets)"]
        AW["Anti-Warmth<br/>(Anti-Sycophancy Steering)"]
        EV["EarlyVoiceProjector<br/>(Early-Layer Voice Grounding)"]
    end

    Chassis --> Base["Frozen Base LLM<br/>(Apple MLX 8-bit / PyTorch CUDA)"]

    subgraph Card["Four-Slot Orthogonal Cartridge (v2.7)"]
        S1["Slot 1 · Style<br/>Single-L24 Bidirectional B_delta SAE"]
        S2["Slot 2 · Cognition<br/>Zero-Summary BookActivator / Multi-Topic"]
        S3["Slot 3 · Attitude<br/>Zero-SAE Value Forest + Lead-Anti"]
        S4["Slot 4 · Concepts v2<br/>ConceptAtlas v2 Capsule Graph"]
    end

    Card <-->|"Mode A 1D Dynamic Ortho / Mode B Staggered Swap<br/>+ Coact Backoff Scaling"| Base
    Base --> Output["Style-, Cognition-, Attitude- & Memory-Aligned Output"]
```

### Four-Slot & Chassis Component Overview

| Layer | Component / Slot | Responsibility | Mechanism & Carrier | Core Modules |
| :--- | :--- | :--- | :--- | :--- |
| **Slot 1** | **`Style`** | **How it speaks**: rhetorical texture, syntactic rhythm, lexical habits | **Single-`L24` bidirectional `B_delta` low-conflict anti-cliché SAE slice + `D_off` tech guard** (`group_a_active_only`, `alpha_pos=0.85`, `alpha_neg=0.75`, `max_delta_ratio=0.11`; Chinese `PP-MSAE B_delta`, English `Qwen-Scope W64K`) | [`pipeline/miners/style_miner.py`](pipeline/miners/style_miner.py)<br/>[`pipeline/miners/soul_assembler.py`](pipeline/miners/soul_assembler.py) |
| **Slot 2** | **`Cognition`** | **How it views the world**: everyday framing, metaphoric intuition, attribution habits | **`v2.7` zero-summary full-book `BookActivator`** (zero-LLM sliding-window clustering + cognition/plot facet split into `L18/20/22`) or `BookSoulLedger` zero-synthetic multi-topic residual engine; dual-centered + `Chat User-Span` causal latch | [`pipeline/miners/cognition_book_activator.py`](pipeline/miners/cognition_book_activator.py)<br/>[`pipeline/runtime/book_activator.py`](pipeline/runtime/book_activator.py) |
| **Slot 3** | **`Attitude`** | **How it chooses under tension**: conditional value stances and anti-capitulation | **Zero-SAE `Value Forest + Lead-Anti + Token-0`** (`WTM-sum`, full-D Woodbury-Fisher `c2a_tapa_bal` calibration, cross-model zero-generation auto layer finder; **Mode A** runtime 1D `active_delta` dynamic orthogonalization / **Mode B** staggered-layer hot-swap) | [`pipeline/miners/attitude/`](pipeline/miners/attitude/)<br/>[`pipeline/runtime/slot3_attitude.py`](pipeline/runtime/slot3_attitude.py)<br/>[`pipeline/runtime/cohab_decoupling.py`](pipeline/runtime/cohab_decoupling.py) |
| **Slot 4** | **`Concepts v2`** | **What it knows**: stage-locked world lore (`world_base`) & character-limited subjective beliefs (`persona_overlay`) | **`concept_atlas_v2_4` capsule graph engine** (`Aho-Corasick` + `packed_csr_v1` BLAS GEMM, `AutoTermIndex` subword/IDF weighting, MMR coverage exemption, `semantic_gated_1hop`, `hard_gate` & `strict_no_write`, `tech_veto`, and active `coact backoff`) | [`pipeline/miners/capsules/`](pipeline/miners/capsules/)<br/>[`pipeline/runtime/concept_atlas_v2.py`](pipeline/runtime/concept_atlas_v2.py) |
| **Chassis** | **`Chassis`** | **General dialogue body**: de-templating, cadence & early voice grounding | **`Gearbox v2`** pure-structure delta clutch (`0p_format`, `0p_crisp_terse_t84`, `0p_crisp_balanced_t144`, `1p_embodied`, `2p_direct`, `3p_narrator`), `Anti-Warmth`, and **`EarlyVoiceProjector`** | [`pipeline/runtime/gearbox.py`](pipeline/runtime/gearbox.py)<br/>[`pipeline/runtime/early_voice.py`](pipeline/runtime/early_voice.py) |

---

## Hardware & Dual-Backend Support

| Platform | Backend | Supported Precision | Typical Use Case |
| :--- | :--- | :--- | :--- |
| **Apple Silicon Mac** | `MLX` (`--backend mlx`) | **`8bit`** (recommended) / `fp16` | Local forging, low-latency interactive chat, side-by-side comparison |
| **Linux / Colab GPU** | `PyTorch / CUDA` (`--backend torch`) | **`bf16`** / `fp16` / `8bit` | Cloud batch forging, larger base models (e.g., 27B) & evaluation |

> **Physical Guardrails**
> 1. **No `4-bit` quantization**: `Qwen/Qwen3-8B` and peer models strictly require `8bit` MLX or `bf16` / `fp16` / `8bit` PyTorch; 4-bit quantization degrades residual-stream geometry.
> 2. **Layer & Bias Contracts**: Never hook `linear_attention` layers; follow mother-furnace `apply_b_dec_to_input` metadata; disable global `softplus_floor` across all slots; enforce `TurnProbeIsolationSpec`, `outlier_multiplier=5.0`, and `exclude_spliced` during multi-slot cohabitation.

---

## Quick Start

### 1. Installation & Credentials

This project uses **[uv](https://github.com/astral-sh/uv)** for environment management (Python `>= 3.10`):

```bash
# Local Apple Silicon Mac (MLX + PyTorch)
uv sync --extra mlx

# Linux / Google Colab CUDA environment
uv pip install --system -e ".[cuda]"
```

**Never** hardcode API keys in `pipeline/config.yaml`. Configure credentials via `.env` or environment variables:

```bash
cp .env.example .env
export CARTRIDGE_LLM_API_KEY="your_llm_api_key_here"
```

*(Optional overrides for local HuggingFace cache roots, Chinese `PP-MSAE L24` weights, or Tier-A control corpora can also be set via `CARTRIDGE_HF_CACHE_DIRS`, `CARTRIDGE_ZH_STYLE_SAE_L24`, etc. — see [.env.example](.env.example).)*

> **Asset Note**: To keep the repository lightweight, `cartridges/`, `chassis/`, and source book texts are git-ignored by default. After cloning, forge a cartridge with `pipeline/forge.py` (or place pre-compiled cartridge/chassis assets) before running `play.py` or `compare.py`.

### 2. Forge a Full Four-Slot Cartridge (`pipeline/forge.py`)

```bash
# Compile a v2.7 four-slot Mode A cartridge (with zero-summary BookActivator Slot 2)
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

For offline extraction (`--extract_only`), two-stage capsule mining (`world_base` + `persona_overlay`), zero-LLM single-slot hot-swapping (`--base_card`), and cross-book `mode_b` mixing, see the technical forging guide **[FORGING.md](FORGING.md)** *(Chinese)*.

### 3. Interactive Chat & Side-by-Side Comparison (`play.py` / `compare.py`)

```bash
# Interactive chat with a v2.7 cartridge (supports --concept_persona, --gearbox_preset, and /concepts explain, /slot2 stats, /slot3 stats)
uv run --no-sync python play.py \
  --backend auto \
  --model_path Qwen/Qwen3-8B \
  --cartridge cartridges/Qwen3-8B_小王子_v2_7_book_act_mode_a

# Side-by-side comparison (Base Model vs Cartridge A vs Cartridge B)
uv run --no-sync python compare.py \
  --backend auto \
  --model_path Qwen/Qwen3-8B \
  --cartridge cartridges/Qwen3-8B_小王子_v2_7_book_act_mode_a \
  --cartridge_b cartridges/Qwen3-8B_小王子_v2_6_mode_b
```

### 4. Quantitative Benchmark & Factory Gates (`pipeline/evaluate.py`)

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

## Repository Layout & Documentation

```text
Cartridge/
├── README.md                          # Primary documentation (Chinese)
├── README_EN.md                       # English documentation
├── FORGING.md                         # v2.7 four-slot forging technical whitepaper (Chinese)
├── MILESTONE_v2_6.md                  # v2.6 milestone snapshot & baseline evaluation (Chinese)
├── notebooks/
│   └── colab_qwen35_v2_factory.ipynb  # Google Colab CUDA cloud forging & evaluation notebook
├── chassis/                           # Dialogue chassis assets (git-ignored by default)
├── cartridges/                        # Compiled cartridge bundles (git-ignored by default)
├── pipeline/
│   ├── config.yaml                    # LLM, SAE map, four-slot defaults & chassis preset registry
│   ├── forge.py                       # Unified four-slot forging CLI (cartridge-forge)
│   ├── evaluate.py                    # Quantitative benchmark & gate CLI (cartridge-eval)
│   ├── libs/                          # Core utilities (config_loader, llm_client, sae_loader, text_utils, hf_resolver)
│   ├── miners/                        # Offline extraction & compilation
│   │   ├── book_soul_ledger.py        # Unified BookSoulLedger & dual-slot projector
│   │   ├── style_miner.py             # Slot 1 bidirectional B_delta style mining
│   │   ├── soul_assembler.py          # SAE sub-dictionary slice assembler
│   │   ├── cognition_book_activator.py# Slot 2 zero-summary BookActivator compiler
│   │   ├── cognition_multitopic.py    # Slot 2 zero-synthetic multi-topic compiler
│   │   ├── attitude/                  # Slot 3 Value Forest, auto layer finder & calibration
│   │   └── capsules/                  # Slot 4 two-stage capsule mining & ConceptAtlas assembler
│   ├── runtime/                       # Online runtime engines & contracts
│   │   ├── book_activator.py          # Slot 2 BookActivator runtime hook
│   │   ├── slot2_cognition.py         # Slot 2 multi-topic residual runtime hook
│   │   ├── slot3_attitude.py          # Slot 3 Value Forest + Lead-Anti runtime hook
│   │   ├── cohab_decoupling.py        # Slot 2 × Slot 3 Mode A 1D dynamic ortho / Mode B swap
│   │   ├── concept_atlas_v2.py        # Slot 4 capsule retrieval, splicing & coact backoff engine
│   │   ├── gearbox.py                 # Chassis Gearbox v2 pure-structure delta clutch
│   │   ├── early_voice.py             # Chassis EarlyVoiceProjector
│   │   └── player.py / bundle_io.py / backend_abc.py / slices.py / chat_window.py
│   └── backends/                      # Symmetric dual backends (mlx_backend.py, torch_backend.py)
├── play.py                            # Interactive dual-backend chat CLI (cartridge-play)
├── compare.py                         # 2/3-way side-by-side comparison CLI (cartridge-compare)
└── Tests/                             # 29 unit test suites (333 tests total)
```

*(Note: `pipeline/*.py` and `pipeline/backends/base.py` retain lightweight backward-compatible import facades so legacy cartridges continue to load smoothly.)*

---

## Unit Tests

```bash
uv run --no-sync python -m unittest discover -s Tests -p "test_*.py" -v
```

---

## License

This project is licensed under the **[MIT Non-Commercial License (MIT-NC)](LICENSE)**. Free for personal, academic, and non-commercial use; commercial use requires explicit written permission from the copyright holder.
