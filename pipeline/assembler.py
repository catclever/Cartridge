import os
import json
import torch
import argparse
import logging
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("assembler")

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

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

def get_hidden_states(model, tokenizer, texts, layer_idx=-1, batch_size=4):
    """
    Get hidden states for a list of texts.
    Returns: Tensor of shape (num_texts, hidden_dim)
    Using the LAST token's hidden state to represent the sentence.
    """
    model.eval()
    all_states = []
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(model.device)
        
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
            
        # Get hidden states from specific layer
        # outputs.hidden_states is a tuple of (layer_0, ..., layer_N)
        # layer_idx can be negative (e.g., -1 for last layer)
        hidden_states = outputs.hidden_states[layer_idx] # Shape: (batch, seq_len, dim)
        
        # Extract last token state for each sequence (ignoring padding)
        # Attention mask: 1 for real, 0 for pad
        attention_mask = inputs.attention_mask
        last_token_indices = attention_mask.sum(dim=1) - 1 # (batch,)
        
        # Gather last token states
        batch_last_states = hidden_states[torch.arange(hidden_states.size(0)), last_token_indices]
        all_states.append(batch_last_states.cpu())
        
    return torch.cat(all_states, dim=0)

def compute_style_vector(model, tokenizer, style_data, target_layer):
    logger.info(f"Computing Style Vector at Layer {target_layer}...")
    
    # Update: style_data['data'] is a list of dicts with 'positive' and 'negative' keys
    pos_texts = [item['positive'] for item in style_data['data']]
    neg_texts = [item['negative'] for item in style_data['data']]
    
    # Limit samples for speed if too many (e.g. max 200)
    limit = 200
    pos_texts = pos_texts[:limit]
    neg_texts = neg_texts[:limit]
    
    logger.info(f"Processing {len(pos_texts)} positive and {len(neg_texts)} negative samples...")
    
    pos_states = get_hidden_states(model, tokenizer, pos_texts, layer_idx=target_layer)
    neg_states = get_hidden_states(model, tokenizer, neg_texts, layer_idx=target_layer)
    
    # Mean Difference
    mean_pos = pos_states.mean(dim=0)
    mean_neg = neg_states.mean(dim=0)
    style_vector = mean_pos - mean_neg
    
    return style_vector

def compute_concept_vectors(model, tokenizer, keyword_data, target_layer):
    logger.info(f"Computing Concept Vectors (Delta) at Layer {target_layer}...")
    
    concept_patches = {}
    
    for item in tqdm(keyword_data['data']):
        term = item['term']
        book_desc = item.get('book_style', '')
        dict_desc = item.get('dictionary_style', '')
        
        if not book_desc or not dict_desc:
            continue
            
        # We compute the representation of the DEFINITION/CONTEXT
        # This captures the "Meaning in Context"
        # Delta = Meaning(Book) - Meaning(Dictionary)
        
        # Wrap in a simple template to ensure consistent activation
        # "The definition of [Term] is [Desc]"
        book_text = f"The definition of {term} is: {book_desc}"
        dict_text = f"The definition of {term} is: {dict_desc}"
        
        start_states = get_hidden_states(model, tokenizer, [book_text], layer_idx=target_layer)
        end_states = get_hidden_states(model, tokenizer, [dict_text], layer_idx=target_layer)
        
        delta = start_states[0] - end_states[0]
        concept_patches[term] = delta
        
    return concept_patches

def parse_layers(input_str, max_layers=32):
    """Parse layer string: '15', '15,16', '15-20', '20+'"""
    # Handle int input just in case
    if isinstance(input_str, int):
        return [input_str]
        
    selected = set()
    parts = str(input_str).split(',')
    
    for part in parts:
        part = part.strip()
        if '-' in part:
            start, end = map(int, part.split('-'))
            selected.update(range(start, end + 1))
        elif part.endswith('+'):
            start = int(part[:-1])
            selected.update(range(start, max_layers))
        else:
            selected.add(int(part))
            
    return sorted(list(selected))

def main():
    parser = argparse.ArgumentParser(description="Cartridge Assembler")
    parser.add_argument("--model_path", type=str, required=True, help="Path to HF model")
    parser.add_argument("--output_dir", type=str, default="pipeline/cartridge_build")
    parser.add_argument("--style_layer", type=str, default="15", help="Target layer(s) for Style (e.g. '15' or '15-18')")
    parser.add_argument("--concept_layer", type=str, default="10", help="Target layer(s) for Concepts (e.g. '10' or '10,12')")
    parser.add_argument("--content_name", type=str, default="小王子", help="Content name prefix for data files (e.g. '小王子')")
    
    args = parser.parse_args()
    
    # 1. Load Data
    style_path = f"pipeline/output/{args.content_name}_style_data.json"
    keyword_path = f"pipeline/output/{args.content_name}_keyword_data.json"
    logic_path = f"pipeline/output/{args.content_name}_logic_data.json"
    
    if not os.path.exists(style_path):
        logger.error(f"Data file not found: {style_path}")
        return

    style_data = load_json(style_path)
    keyword_data = load_json(keyword_path)
    logic_data = load_json(logic_path)
    
    # 2. Load Model
    model_path = resolve_model_path(args.model_path)
    logger.info(f"Loading Model: {model_path}")
    
    # Extract names for path construction
    base_model_name = os.path.basename(args.model_path)
    if "models--" in base_model_name:
        parts = base_model_name.split("--")
        if len(parts) >= 3:
            base_model_name = parts[-1]
            
    content_name = style_data.get('meta', {}).get('source', 'Unknown').replace('.txt', '')
    if content_name == "Unknown":
        content_name = "Generic"
        

    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            torch_dtype=torch.float16, 
            trust_remote_code=True,
            device_map="auto"
        )
        tokenizer.pad_token = tokenizer.eos_token
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return

    # Parse Layers
    max_layers = getattr(model.config, 'num_hidden_layers', 32)
    style_layers = parse_layers(args.style_layer, max_layers)
    concept_layers = parse_layers(args.concept_layer, max_layers)
    
    logger.info(f"Target Style Layers: {style_layers}")
    logger.info(f"Target Concept Layers: {concept_layers}")

    # Construct Structured Output Path (Moved after layer parsing)
    # Format: cartridges/{ModelName}_{ContentName}_S{StyleLayers}_C{ConceptLayers}
    def fmt_layers(layers):
        if not layers: return "None"
        if len(layers) == 1: return str(layers[0])
        # Check if continuous range
        if layers == list(range(layers[0], layers[-1] + 1)):
            return f"{layers[0]}-{layers[-1]}"
        return f"{layers[0]}..{layers[-1]}"

    style_suffix = fmt_layers(style_layers)
    concept_suffix = fmt_layers(concept_layers)
    
    dir_name = f"{base_model_name}_{content_name}_S{style_suffix}_C{concept_suffix}"
    final_output_dir = os.path.join("cartridges", dir_name)
    os.makedirs(final_output_dir, exist_ok=True)
    logger.info(f"Output Directory: {final_output_dir}")

    # 3. Compute Style Vector (Use FIRST layer as reference for computation)
    # Refinement: We compute at the primary (first) layer and broadcast it.
    anchor_style_layer = style_layers[0]
    style_vec = compute_style_vector(model, tokenizer, style_data, target_layer=anchor_style_layer)
    torch.save(style_vec, os.path.join(final_output_dir, "style_vector.pt"))
    logger.info(f"Saved style_vector.pt (Computed at L{anchor_style_layer})")
    
    # 4. Compute Concept Patches (Use FIRST layer as reference)
    anchor_concept_layer = concept_layers[0]
    concept_patches = compute_concept_vectors(model, tokenizer, keyword_data, target_layer=anchor_concept_layer)
    torch.save(concept_patches, os.path.join(final_output_dir, "keyword_patch.pt"))
    logger.info(f"Saved keyword_patch.pt (Computed at L{anchor_concept_layer})")

    # [NEW] Compute Global Concept Vector (Mean of all concept deltas)
    # This represents the "Worldview Bias" - indiscriminate semantic shift
    if concept_patches:
        global_concept_vec = torch.stack(list(concept_patches.values())).mean(dim=0)
        torch.save(global_concept_vec, os.path.join(final_output_dir, "global_concept1_vector.pt"))
        logger.info(f"Saved global_concept1_vector.pt (Mean of {len(concept_patches)} terms)")
    
    # 5. Package Logic
    with open(os.path.join(final_output_dir, "logic_store.json"), 'w', encoding='utf-8') as f:
        json.dump(logic_data, f, indent=2, ensure_ascii=False)
    logger.info("Saved logic_store.json")
    
    # 6. Create Manifest (Save LIST of layers)
    manifest = {
        "name": content_name,
        "base_model": base_model_name,
        "layers": {
            "style": style_layers,   # Now a list
            "concept": concept_layers # Now a list
        },
        "files": ["style_vector.pt", "keyword_patch.pt", "global_concept1_vector.pt", "logic_store.json"]
    }
    with open(os.path.join(final_output_dir, "manifest.json"), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
        
    logger.info("Cartridge Assembly Complete! 💾")

if __name__ == "__main__":
    main()
