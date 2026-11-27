# LSA-Cartridge v2.0 (Latent Space Augmented Cartridges)

**LSA-Cartridge v2.0** is a symmetric **Apple MLX + PyTorch/CUDA** framework for manufacturing, distilling, benchmarking, and playing plug-and-play **Style**, **Concept**, and **Logic** cartridges (`< 1 MB` `.safetensors`) directly inside a frozen Large Language Model's latent space.

Manufacture a Cartridge once in full precision on a cloud CUDA GPU (`Qwen/Qwen3.5-27B` + off-the-shelf `Qwen-Scope` Pretrained SAE), download a ~500 KB `.safetensors` bundle, and plug it directly into your local Apple Silicon Mac (`mlx-community/Qwen3.5-27B-4bit`) at runtime—with **zero base-weight modification**, **zero cross-domain entity leakage**, and **zero repetition collapse**.

---

## Architecture Overview: From v1 to v2.0

Legacy `v1` cartridges relied on dense RepE mean-difference vectors (`style_vector`), unconditional global concept shifts (`global_concept1_vector`), and out-of-manifold hard Cross-Entropy soft prompts. On unrelated modern topics (e.g., debugging Python code or brewing coffee), `v1` routinely leaked source-book nouns (*"rose"*, *"fox"*, *"desert"*, *"planet"*) and suffered severe repetition loops when steering coefficients increased.

**LSA-Cartridge v2.0** replaces all three subsystems with mechanistic, geometry-respecting primitives:

| Subsystem | Legacy Cartridge v1 | LSA-Cartridge v2.0 |
| :--- | :--- | :--- |
| **1. Style (Atmosphere)** | Dense RepE mean-difference vector (`s_coeff * v_style`) added unconditionally at every token step | **Pretrained `Qwen-Scope` SAE 3-Stage Sieve + Sub-Dictionary Slicing (`M=32`) + Residual-Preserving Soft Clamping** (`sae_soft_clamp`) |
| **2. Concept (Cognition)** | Unconditional `global_concept1_vector` active on every prompt | **`lexical_match_only` (`keyword_patch.safetensors`)** scoped strictly to concept terms present in the user's current prompt |
| **3. Logic (Worldview)** | Hard Cross-Entropy on book-entity `Premise -> Conclusion` snippets with `N(0, 0.02)` init | **De-Named Daily Dilemmas + Two-Stage Top-128 Forward KL Distillation** anchored on the base model's lexical L2 sphere (`r_0`) |
| **4. Runtime Backends** | Split MLX vs legacy `.pt` PyTorch scripts | **Symmetric Dual-Backend (`--backend auto\|mlx\|torch`)** + universal `.safetensors` `manifest.json` (`version: "2.0"`) |
| **5. Evaluation** | Qualitative console inspection + manual duplicate-line truncation | **Three-Dimensional Quantitative Benchmark** (Topic Leakage Rate + 4-gram Repetition Collapse + Position-Debiased Blind LLM Judge) |

### 1. Style v2: Pretrained SAE Sieve & Residual-Preserving Soft Clamping
Instead of training custom SAEs from scratch, `pipeline/assembler.py` loads official **Instruct-native `Qwen-Scope` Pretrained SAEs** (e.g., `Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50`) over all non-special token activations and filters candidate features through a **Three-Stage Debiasing Sieve**:
1. **Filter 1 — Paired Same-Topic Differential Hedging**: Contrasts `(positive, neutralized_negative)` sentence pairs on identical book content so shared topic/entity features cancel out.
2. **Filter 2 — Cross-Sample Consistency (`>= 25%`)**: Eliminates single-sentence memorization outliers via document-level activation frequency.
3. **Filter 3 — Batched LLM Semantic Audit**: Audits peak-highlighted snippets (`«token»`) to retain pure `COGNITION_RHETORIC_SYNTAX` features while hard-rejecting `CONCRETE_ENTITY_TOPIC` features.

The surviving `M = 32` features are sliced into a tiny `< 700 KB` `style_sae_slice.safetensors` sub-dictionary (with unit-L2 decoder columns and `-W_enc_slice @ b_dec` folded offline into `b_enc_slice`). At inference time, **Residual-Preserving Soft Clamping** nudges under-active style features smoothly toward their 75th-percentile target level `c`:
$$\Delta f = \alpha \cdot \frac{\text{softplus}(\beta (c - f))}{\beta} \cdot m_{\text{non-special}}, \qquad \Delta x = \Delta f \, W_{\text{dec,slice}}^{\top}$$
Once $f \ge c$, $\Delta f \to 0$ automatically (preventing saturation blow-up), special/chat-template control tokens (`<|im_start|>`, `<|im_end|>`, `<eos>`) are masked to exact `0.0`, and $\|\Delta x\|_2$ is bounded by `max_delta_ratio * ||x||_2` (`0.25`).

### 2. Concept v2: `lexical_match_only` Patching
`global_concept1_vector` is retired in v2.0. `keyword_patch.safetensors` injects localized semantic definitions **only** when a matching keyword literally appears in the user's current turn (`concept_text`), eliminating cross-domain entity contamination on modern everyday queries.

### 3. Logic v2: De-Named Daily Dilemmas & Two-Stage Top-128 KL Distillation
- **De-Named Worldview Augmentation (`pipeline/logic_miner.py`)**: Distills proper-noun-free worldview principles from extracted book chains and synthesizes 150 modern everyday dilemma questions (`daily_questions`) verified against a source-entity blocklist.
- **Stage A — Frozen Teacher Top-128 Caching (`pipeline/logic_trainer.py --stage cache`)**: Generates grounded modern answers under a proper-noun-free worldview System Prompt and caches shifted answer-token Top-128 `float16` logits + `int32` token IDs into a compact cross-platform `teacher_topk_cache.npz`.
- **Stage B — In-Manifold KL Student (`pipeline/logic_trainer.py --stage train`)**: Initializes 20 prefix soft tokens directly on the base model's vocabulary embedding sphere ($r_0 = \mathbb{E}[\|W_{\text{emb}}[i]\|_2]$) and minimizes temperature-scaled Forward KL plus norm anchor regularization:
  $$\mathcal{L} = \tau^2 \, D_{\text{KL}}\!\left(P_{\text{Teacher}}^{(K)}(\tau) \,\|\, P_{\text{Student}}^{(K)}(\tau)\right) + \lambda_{\text{norm}} \frac{1}{L_p}\sum_{t=1}^{L_p}\left(\|p_t\|_2 - r_0\right)^2$$

---

## Project Structure

```text
├── cartridges/                                  # Assembled v1 & v2.0 Cartridge bundles (.safetensors + manifest.json)
├── notebooks/
│   └── colab_qwen35_v2_factory.ipynb            # End-to-end Google Colab Cloud Factory (Qwen3.5-27B + SAE + KL)
├── pipeline/
│   ├── backends/                                # Symmetric Dual-Backend Core (MLXBackend & TorchBackend)
│   │   ├── base.py                              # Structural resolvers (CausalLM & multimodal Qwen3.5) + Cartridge loader
│   │   ├── mlx_backend.py                       # Apple Silicon MLX backend (class-level hook patching)
│   │   └── torch_backend.py                     # PyTorch / CUDA / MPS / CPU backend (bf16 / fp16 / 8bit / 4bit)
│   ├── libs/
│   │   ├── config_loader.py                     # Zero-dependency .env + CARTRIDGE_LLM_API_KEY secret resolver
│   │   ├── llm_client.py                        # Async OpenAI / Anthropic / Gemini client
│   │   └── sae_loader.py                        # Lightweight Qwen-Scope / JumpReLU / TopK SAE loader & slicer
│   ├── input/
│   │   └── modern_transfer_30.txt               # 30 modern cross-domain benchmark prompts (zero book entities)
│   ├── style_miner.py                           # Miner 1: Paired positive / neutralized-negative style corpus
│   ├── keyword_miner.py                         # Miner 2: Symbolic concept definitions
│   ├── logic_miner.py                           # Miner 3: Worldview laws + 150 de-named daily dilemmas
│   ├── assembler.py                             # Unified v2 SAE / v1 RepE Cartridge Assembler
│   ├── logic_trainer.py                         # Unified Two-Stage Top-128 KL Soft Prompt Trainer
│   └── evaluate.py                              # Unified Three-Dimensional Quantitative Benchmark Pipeline
├── play.py                                      # Interactive Dual-Backend Cartridge Player
├── compare.py                                   # Side-by-side 2-way / 3-way Comparator (Base vs v1 vs v2.0)
├── *_pt.py                                      # Legacy PyTorch compatibility wrappers (--backend torch default)
└── Tests/                                       # Unit test suite covering dual-backend parity, SAE, KL, & metrics
```

---

## Setup & Credential Hygiene

This repository uses **[uv](https://github.com/astral-sh/uv)** for reproducible dependency management.

```bash
# 1. Local Apple Silicon Mac setup (MLX + PyTorch CPU/MPS)
uv sync --extra mlx

# (On Linux / Google Colab CUDA GPU)
uv pip install --system -e ".[cuda]"
```

### API Key Configuration (`.env` / Environment Variables)
API keys are **never** stored in `pipeline/config.yaml`. Configure credentials for mining, Filter 3 SAE semantic auditing, and the Blind LLM Judge via `.env` (git-ignored) or shell export:

```bash
cp .env.example .env
# Edit .env or export in your shell:
export CARTRIDGE_LLM_API_KEY="your_llm_api_key_here"
```

*(Note: Both `assembler.py --skip_llm_audit` and `evaluate.py --skip_llm_judge` support 100% offline deterministic execution when no API key is configured.)*

---

## Standard v2.0 Workflow (Symmetric `--backend auto|mlx|torch`)

### 1. Mine & Augment Source Corpus (Optional if `pipeline/output/<name>/` already exists)

```bash
uv run python pipeline/style_miner.py 小王子/小王子.txt --step all
uv run python pipeline/keyword_miner.py 小王子/小王子.txt
uv run python pipeline/logic_miner.py 小王子/小王子.txt --step all --num_questions 150
```

### 2. Assemble Style v2 & Lexical Concept Cartridge (`assembler.py`)

```bash
uv run python pipeline/assembler.py \
  --backend auto \
  --model_path Qwen/Qwen3.5-27B \
  --sae_repo Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50 \
  --style_mode sae \
  --style_layer 42 \
  --concept_layer 10 \
  --num_style_features 32 \
  --content_name 小王子 \
  --output_dir cartridges/Qwen3.5-27B_小王子_v2
```

Inspect `<output_dir>/style_features_report.json` to review retained `COGNITION_RHETORIC_SYNTAX` features and rejected `CONCRETE_ENTITY_TOPIC` features.

### 3. Distill Logic v2 Soft Prompt (`logic_trainer.py`)

```bash
uv run python pipeline/logic_trainer.py \
  --backend auto \
  --stage all \
  --loss_type kl \
  --model_path Qwen/Qwen3.5-27B \
  --logic_data pipeline/output/小王子/logic_data.json \
  --output_dir cartridges/Qwen3.5-27B_小王子_v2 \
  --num_soft_tokens 20 \
  --top_k_logits 128 \
  --kl_temp 2.0 \
  --lambda_norm 0.01
```

### 4. Three-Dimensional Quantitative Benchmark (`evaluate.py`)

Evaluate `Baseline` vs `Cartridge v1` vs `Cartridge v2.0` across the 30 modern everyday prompts (`pipeline/input/modern_transfer_30.txt`, 256 tokens, zero artificial duplicate-line truncation):

```bash
uv run python pipeline/evaluate.py \
  --backend auto \
  --model_path Qwen/Qwen3.5-27B \
  --cartridges cartridges/Qwen3.5-27B_小王子_v1_repe cartridges/Qwen3.5-27B_小王子_v2 \
  --input_file pipeline/input/modern_transfer_30.txt \
  --max_tokens 256 \
  --report_json benchmark_report.json \
  --report_md benchmark_report.md
```

**Three Hard Metrics Reported**:
1. **Topic Leakage Rate**: Percentage of modern cross-domain responses leaking concrete source-book entities (excluding any entity literally mentioned in the test prompt) + entity hits per 1,000 characters.
2. **4-gram Repetition Collapse Rate**: `1 - (unique_4grams / total_4grams)` (surface character/word 4-grams + tokenizer token-ID 4-grams) and collapse incidence rate (`> 35%`).
3. **Position-Debiased Pairwise Blind LLM Judge**: Anonymous `Candidate A` vs `Candidate B` evaluation with deterministic 50% A/B order swapping, reporting Win / Tie / Loss rates and `1–10` Style & Logic scores (`Cartridge vs Baseline` and head-to-head `v2.0 vs v1`).

---

## Hybrid Cloud-to-Mac Workflow (Colab CUDA Factory -> Local Mac MLX Player)

1. **Manufacture on Cloud GPU**: Open `notebooks/colab_qwen35_v2_factory.ipynb` in Google Colab (A100 80GB runs `Qwen/Qwen3.5-27B` in full `bf16`; A100 40GB automatically selects `8bit`; L4 24GB runs `Qwen/Qwen3.5-9B` smoke mode) and download the packaged `< 1 MB` `.zip` Cartridge.
2. **Play Locally on Apple Silicon Mac**: Unzip into `cartridges/` and launch interactive `play.py` or 3-way `compare.py` against a quantized 4-bit MLX checkpoint:

```bash
# Interactive v2.0 REPL on Apple Silicon MLX
uv run python play.py \
  --backend mlx \
  --model_path mlx-community/Qwen3.5-27B-4bit \
  --cartridge cartridges/Qwen3.5-27B_小王子_v2

# Side-by-side 3-way comparison (Base vs v1 vs v2.0)
uv run python compare.py \
  --backend mlx \
  --model_path mlx-community/Qwen3.5-27B-4bit \
  --cartridge cartridges/Qwen3.5-27B_小王子_v1_repe \
  --cartridge_b cartridges/Qwen3.5-27B_小王子_v2
```

### Interactive Player Slash Commands (`play.py`)
- `/style <alpha>`: Dynamically scale Style steering (`1.0` calibrated default for v2.0 `sae_soft_clamp`; `0.0` disables Style).
- `/concept <val>`: Scale `lexical_match_only` Concept patch strength (default `0.5`).
- `/logic <val>`: Scale or toggle Logic Soft Tokens (default `1.0`).
- `/temp <val>`: Update sampling temperature (default `0.7`).
- `/info`: Inspect active Cartridge v1/v2.0 architecture, layers, SAE slice dimensions, and safety caps.
- `/mode`: Toggle Single-turn vs Multi-turn chat context.
- `/step`: Toggle Full smooth output (v2.0 default) vs Step-by-step line pause.
- `/clear` / `/exit`: Reset conversation history or quit.

---

## Running Unit Tests

```bash
uv run pytest Tests/ -q
# or via standard library unittest:
uv run --no-sync python -m unittest discover -s Tests -v
```
