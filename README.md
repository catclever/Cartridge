# LSA-Cartridge (Latent Space Augmented)

A "Plug-and-Play" system for injecting style, concepts, and logic into LLMs without fine-tuning.

## 📂 Project Structure

```
├── cartridges/                  # STORAGE: Generated Cartridges
│   └── Qwen2.5-7B_LittlePrince/ # Example Cartridge
│       ├── style_vector.pt      # Style Steering Vector
│       ├── keyword_patch.pt     # Concept Definition Patches
│       ├── logic_store.json     # Logic/Reasoning Data
│       └── manifest.json        # Metadata
│
├── play.py                      # PLAYER: Interactive Inference CLI
│
├── pipeline/                    # FACTORY: Data Mining & Assembly
│   ├── input/                   # Raw Text (e.g., 小王子.txt)
│   ├── output/                  # Mined JSON Data
│   ├── assembler.py             # Builder: JSON -> Vectors (.pt)
│   ├── style_miner.py           # Miner 1: Atmosphere
│   ├── keyword_miner.py         # Miner 2: Concepts
│   └── logic_miner.py           # Miner 3: Logic
│
└── config.yaml                  # Configuration
```

## 🚀 Quick Start

### 1. Build a Cartridge

First, mine the data (see `pipeline/` scripts), then assemble:

```bash
# Easy assembly with default layers (Style=15, Concept=10)
conda run -n ml python pipeline/assembler.py --model_path /path/to/model

# Advanced: Specify multiple layers to maximize impact
conda run -n ml python pipeline/assembler.py \
    --model_path /path/to/model \
    --style_layer 15,16,17 \
    --concept_layer 10-15
```

This creates `cartridges/{ModelName}_{ContentName}/`.

### 2. Play (Inference)

Load a cartridge and chat with the steered model (Model path auto-detected):

```bash
conda run -n ml python play.py --cartridge cartridges/Qwen2.5-7B_小王子
```

## 🎮 Player Commands

- `/style on/off`: Toggle style steering.
- `/coeff <float>`: Adjust injection strength (Default 0.5-1.5).
- `/layer <range>`: Set Style Layers (e.g., `15`, `15-20`, `15,18,20`).
- `/clayer <range>`: Set Concept Layers (e.g., `10`, `5-10`).
