import os
import json
import torch
import argparse
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("validator")

def resolve_model_path(path):
    """
    Resolve the actual model path if it's a HF cache directory.
    """
    if os.path.exists(os.path.join(path, "config.json")):
        return path
    
    # Check for snapshots
    snapshots_dir = os.path.join(path, "snapshots")
    if os.path.exists(snapshots_dir):
        # Taking the most recent snapshot (usually just one, or sort by name)
        snapshots = sorted(os.listdir(snapshots_dir))
        for snap in snapshots:
             # Skip .DS_Store or hidden files
             if snap.startswith('.'): continue
             snap_path = os.path.join(snapshots_dir, snap)
             if os.path.exists(os.path.join(snap_path, "config.json")):
                 logger.info(f"Resolved HF Cache path to snapshot: {snap_path}")
                 return snap_path
                 
    return path 

def main():
    parser = argparse.ArgumentParser(description="Cartridge Validator (Steering Test)")
    parser.add_argument("--model_path", type=str, required=True, help="Path to HF model")
    parser.add_argument("--cartridge_dir", type=str, default="pipeline/cartridge_build")
    parser.add_argument("--prompt", type=str, default="你好，请问这朵玫瑰花多少钱？", help="Test prompt")
    parser.add_argument("--coeff", type=float, default=2.0, help="Steering coefficient (Strength)")
    
    args = parser.parse_args()
    
    # 1. Load Metadata
    manifest_path = os.path.join(args.cartridge_dir, "manifest.json")
    if not os.path.exists(manifest_path):
        logger.error(f"Manifest not found at {manifest_path}")
        return
        
    with open(manifest_path, 'r') as f:
        manifest = json.load(f)
        
    style_layer = manifest['layers']['style']
    logger.info(f"Targeting Style Layer: {style_layer}")
    
    # 2. Load Vectors
    style_vec_path = os.path.join(args.cartridge_dir, "style_vector.pt")
    style_vector = torch.load(style_vec_path)
    # Ensure vector is on correct device/dtype later
    
    # 3. Load Model
    model_path = resolve_model_path(args.model_path)
    logger.info(f"Loading Model: {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        torch_dtype=torch.float16, 
        trust_remote_code=True,
        device_map="auto"
    )
    
    style_vector = style_vector.to(model.device).to(model.dtype)
    
    # Load Concept Patches
    patch_path = os.path.join(args.cartridge_dir, "keyword_patch.pt")
    concept_patches = torch.load(patch_path)
    # Pre-tokenize keys: {term: (token_ids_tuple, vector)}
    # We ignore single-char or short keywords usually, but here we trust the miner.
    # We need to match token sequences.
    concept_map = {}
    for term, vec in concept_patches.items():
        ids = tokenizer.encode(term, add_special_tokens=False)
        if len(ids) > 0:
            vec = vec.to(model.device).to(model.dtype)
            concept_map[tuple(ids)] = vec
            
    concept_layer = manifest['layers']['concept']
    logger.info(f"Concept Layer: {concept_layer}, Loaded {len(concept_map)} patches.")

    # Shared State for Hooks
    # We need to know the 'input_ids' being processed to match concepts.
    # Since hooks don't get input_ids, we will capture them from the outer scope or set them before/during generation.
    # But generation is autoregressive.
    # SIMPLIFICATION: We only patch the PROMPT (Context). We do not patch generated tokens dynamically in this MVP.
    # This sets the "Definition" in the past context.
    
    current_input_ids = None

    def style_hook(module, args, output):
        # output[0]: (batch, seq, dim)
        hidden_states = output[0] 
        # Add Style Vector to ALL tokens
        hidden_states += args_coeff * style_vector
        return (hidden_states,) + output[1:]

    def concept_hook(module, args, output):
        hidden_states = output[0] # (batch, seq, dim)
        
        if current_input_ids is None:
            return output
            
        # We need to iterate over the batch.
        input_seq = current_input_ids[0].tolist() # Assume batch_size=1 for validation
        seq_len = len(input_seq)
        
        # Scan for concepts
        # This is a naive O(N*M) scan, acceptable for short prompts.
        for ids_tuple, vec in concept_map.items():
            pattern_len = len(ids_tuple)
            for i in range(seq_len - pattern_len + 1):
                window = tuple(input_seq[i : i + pattern_len])
                if window == ids_tuple:
                    # Match found at [i : i+pattern_len]
                    # Inject vector at the LAST token of the phrase
                    target_idx = i + pattern_len - 1
                    
                    # Check if hidden_states covers this index (it should for prompt processing)
                    if target_idx < hidden_states.size(1):
                        # print(f"Patching concept at index {target_idx}")
                        hidden_states[0, target_idx, :] += vec * 1.5 # 1.5x strength for concepts
                        
        return (hidden_states,) + output[1:]

    # 5. Generate Baseline (No Steering)
    logger.info("--- Baseline Generation (No Hook) ---")
    inputs = tokenizer(args.prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=50, do_sample=True, temperature=0.7)
    print(f"\n[Baseline]: {tokenizer.decode(outputs[0], skip_special_tokens=True)}\n")
    
    # 6. Generate Steered
    logger.info(f"--- Steered Generation (Coeff: {args.coeff}) ---")
    
    args_coeff = args.coeff 
    
    if hasattr(model, "model"):
        layers = model.model.layers
    elif hasattr(model, "transformer"):
        layers = model.transformer.h
    else:
        logger.error("Unknown model architecture.")
        return

    # Register Hooks
    h1 = layers[style_layer].register_forward_hook(style_hook)
    h2 = layers[concept_layer].register_forward_hook(concept_hook)
    
    # Set context for concept hook
    current_input_ids = inputs.input_ids
    
    try:
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=50, do_sample=True, temperature=0.7)
        print(f"\n[Steered]: {tokenizer.decode(outputs[0], skip_special_tokens=True)}\n")
    finally:
        h1.remove()
        h2.remove()
        
    logger.info("Validation Complete.")

if __name__ == "__main__":
    main()
