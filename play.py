import os
import json
import torch
import argparse
import logging
import sys
import readline # For better input handling
import traceback
from transformers import AutoTokenizer, AutoModelForCausalLM

# Force unbuffered stdout
sys.stdout.reconfigure(line_buffering=True)

# Configure simple logging
logging.basicConfig(level=logging.ERROR) # Only show errors by default, use print for UI
logger = logging.getLogger("player")

class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def resolve_model_path(path):
    if os.path.exists(os.path.join(path, "config.json")):
        return path
    snapshots_dir = os.path.join(path, "snapshots")
    if os.path.exists(snapshots_dir):
        snapshots = sorted(os.listdir(snapshots_dir))
        for snap in snapshots:
             if snap.startswith('.'): continue
             snap_path = os.path.join(snapshots_dir, snap)
             if os.path.exists(os.path.join(snap_path, "config.json")):
                 return snap_path
    return path 

class CartridgePlayer:
    def __init__(self, model_path, device_map="auto"):
        self.model_path = resolve_model_path(model_path)
        print(f"{Colors.BLUE}Loading Base Model: {os.path.basename(self.model_path)}...{Colors.ENDC}", flush=True)
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path, 
            torch_dtype=torch.float16, 
            trust_remote_code=True,
            device_map=device_map
        )
        
        # State
        self.style_vector = None
        self.style_layers = [15]
        self.style_coeff = 1.0
        
        self.concept_map = {}
        self.global_concept_vector = None # [NEW]
        self.concept_layers = [10]
        self.concept_coeff = 1.5
        
        self.active_hooks = []
        self.metadata = {}

    def load_cartridge(self, cartridge_dir):
        manifest_path = os.path.join(cartridge_dir, "manifest.json")
        if os.path.exists(manifest_path):
            with open(manifest_path, 'r') as f:
                self.metadata = json.load(f)
                
            # Check Compatibility
            base_model_name = self.metadata.get('base_model', '')
            if base_model_name and base_model_name not in self.model_path:
                print(f"{Colors.WARNING}⚠️  WARNING: Cartridge built for '{base_model_name}', but running on '{os.path.basename(self.model_path)}'. Results may be garbage.{Colors.ENDC}")
            
            # Auto-set layers
            if 'layers' in self.metadata:
                params = self.metadata['layers']
                if 'style' in params:
                    val = params['style']
                    self.style_layers = val if isinstance(val, list) else [val]
                if 'concept' in params:
                    val = params['concept']
                    self.concept_layers = val if isinstance(val, list) else [val]
                print(f"{Colors.GREEN}Loaded Config: Style {self.style_layers}, Concept {self.concept_layers}{Colors.ENDC}")

        # Load Style
        style_path = os.path.join(cartridge_dir, "style_vector.pt")
        if os.path.exists(style_path):
            self.style_vector = torch.load(style_path).to(self.model.device).to(self.model.dtype)
            print(f"{Colors.GREEN}✔ Style Vector Loaded{Colors.ENDC}")
            
        # Load Concepts
        kp_path = os.path.join(cartridge_dir, "keyword_patch.pt")
        if os.path.exists(kp_path):
            raw_patches = torch.load(kp_path)
            self.concept_map = {}
            for term, vec in raw_patches.items():
                ids = self.tokenizer.encode(term, add_special_tokens=False)
                if ids:
                    self.concept_map[tuple(ids)] = vec.to(self.model.device).to(self.model.dtype)
            print(f"{Colors.GREEN}✔ Concept Patches Loaded ({len(self.concept_map)} terms){Colors.ENDC}")

        # [NEW] Load Global Concept Vector
        gc_path = os.path.join(cartridge_dir, "global_concept1_vector.pt")
        if os.path.exists(gc_path):
             self.global_concept_vector = torch.load(gc_path).to(self.model.device).to(self.model.dtype)
             print(f"{Colors.GREEN}✔ Global Concept Vector Loaded (Indiscriminate Mode){Colors.ENDC}")

    def _register_hooks(self, input_ids_context=None):
        # Clear old hooks
        for h in self.active_hooks: h.remove()
        self.active_hooks = []
        
        if hasattr(self.model, "model"): layers = self.model.model.layers
        elif hasattr(self.model, "transformer"): layers = self.model.transformer.h
        else: return

        # Style Hook
        if self.style_vector is not None:
            def style_hook(module, args, output):
                # print(f"DEBUG: Output type {type(output)}")
                if isinstance(output, tuple):
                    hidden_states = output[0]
                    hidden_states += self.style_coeff * self.style_vector
                    return (hidden_states,) + output[1:]
                else:
                    return output + self.style_coeff * self.style_vector
            
            for layer_idx in self.style_layers:
                if 0 <= layer_idx < len(layers):
                    h = layers[layer_idx].register_forward_hook(style_hook)
                    self.active_hooks.append(h)

        # Concept Hook
        if self.concept_map:
            def concept_hook(module, args, output):
                is_tuple = isinstance(output, tuple)
                if is_tuple:
                    hidden_states = output[0]
                else:
                    hidden_states = output

                if input_ids_context is None: return output
                
                input_seq = input_ids_context[0].tolist()
                seq_len = len(input_seq)

                # Handle both 3D (batch, seq, dim) and 2D (seq, dim) cases
                if len(hidden_states.shape) == 3:
                     # Standard case
                     batch_idx = 0 
                else:
                     # Squeezed case
                     batch_idx = Ellipsis

                for ids_tuple, vec in self.concept_map.items():
                    pattern_len = len(ids_tuple)
                    for i in range(seq_len - pattern_len + 1):
                        valid_window = (i + pattern_len - 1) < hidden_states.size(1 if batch_idx == 0 else 0)
                        if valid_window and tuple(input_seq[i : i + pattern_len]) == ids_tuple:
                            target_idx = i + pattern_len - 1
                            if batch_idx == 0:
                                hidden_states[0, target_idx, :] += vec * self.concept_coeff
                            else:
                                hidden_states[target_idx, :] += vec * self.concept_coeff
                
                if is_tuple:
                    return (hidden_states,) + output[1:]
                else:
                    return hidden_states
            
                    h = layers[layer_idx].register_forward_hook(concept_hook)
                    self.active_hooks.append(h)

        # [NEW] Global Concept Hook (Indiscriminate)
        if self.global_concept_vector is not None:
             def global_concept_hook(module, args, output):
                if isinstance(output, tuple):
                    hidden_states = output[0]
                    # Broadcast add: (batch, seq, dim) + (dim,)
                    hidden_states += self.concept_coeff * self.global_concept_vector
                    return (hidden_states,) + output[1:]
                else:
                    return output + self.concept_coeff * self.global_concept_vector

             for layer_idx in self.concept_layers:
                if 0 <= layer_idx < len(layers):
                    h = layers[layer_idx].register_forward_hook(global_concept_hook)
                    self.active_hooks.append(h)

    def generate(self, prompt, max_new_tokens=100, temp=0.7, hooks=True):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        # Register hooks with current context
        if hooks:
            self._register_hooks(input_ids_context=inputs.input_ids)
        
        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs, 
                    max_new_tokens=max_new_tokens, 
                    do_sample=True, 
                    temperature=temp,
                    pad_token_id=self.tokenizer.eos_token_id
                )
        finally:
            for h in self.active_hooks: h.remove()
            self.active_hooks = []
            
        response = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return response

def find_model_from_cache(base_model_name):
    """Try to locate the model in common HF cache locations."""
    # Prioritize user's workbench
    search_roots = [
        "/Users/kael/workbench/HF/hub",
        os.path.expanduser("~/.cache/huggingface/hub")
    ]
    
    print(f"{Colors.BLUE}Searching for model '{base_model_name}' in cache...{Colors.ENDC}", flush=True)
    
    for root in search_roots:
        if not os.path.exists(root): continue
        
        # Look for directory matching models--*--{base_model_name}
        # e.g. models--Qwen--Qwen2.5-7B
        for dirname in os.listdir(root):
            if base_model_name in dirname and os.path.isdir(os.path.join(root, dirname)):
                found_path = os.path.join(root, dirname)
                print(f"{Colors.BLUE}Found candidate: {found_path}{Colors.ENDC}", flush=True)
                return resolve_model_path(found_path)
    return None

def parse_layers(input_str, max_layers=32):
    """Parse layer string: '15', '15,16', '15-20', '20+'"""
    selected = set()
    parts = input_str.split(',')
    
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=None, help="Path to base model (Optional if found in cache)")
    parser.add_argument("--cartridge", default="cartridges", help="Path to cartridge directory")
    args = parser.parse_args()
    
    # 1. Resolve Cartridge Path (If generic 'cartridges' dir, ask or pick one? No, arg usually points to specific)
    # If args.cartridge is just "cartridges", we can't infer much. 
    # But usually user might run: python play.py --cartridge cartridges/Qwen_Prince
    
    model_path = args.model_path
    manifest_path = os.path.join(args.cartridge, "manifest.json")
    
    if not model_path:
        # Try to infer from manifest
        if os.path.exists(manifest_path):
            with open(manifest_path, 'r') as f:
                meta = json.load(f)
                base_model = meta.get('base_model')
                if base_model:
                    print(f"{Colors.BLUE}Cartridge requires: {base_model}. Searching...{Colors.ENDC}")
                    model_path = find_model_from_cache(base_model)
                    if model_path:
                        print(f"{Colors.GREEN}✔ Found model at: {model_path}{Colors.ENDC}")
                    else:
                        print(f"{Colors.FAIL}✘ Could not find '{base_model}' in HF hub. Please specify --model_path.{Colors.ENDC}")
                        return
                else:
                    print(f"{Colors.FAIL}Manifest missing 'base_model'. Cannot auto-load.{Colors.ENDC}")
                    return
        else:
             print(f"{Colors.FAIL}No manifest found at {manifest_path}. Cannot infer model.{Colors.ENDC}")
             # Only error if model path also missing
             if not model_path: return

    if not model_path:
        print("Please provide --model_path")
        return

    player = CartridgePlayer(model_path)
    player.load_cartridge(args.cartridge)
    
    print(f"\n{Colors.BOLD}--- Cartridge Player Ready ---{Colors.ENDC}")
    print("Type your message. Commands: /coeff <val>, /layer <val>, /clayer <val>, /exit")
    
    while True:
        try:
            user_input = input(f"\n{Colors.CYAN}User > {Colors.ENDC}").strip()
            if not user_input: continue
            
            if user_input.lower() in ["/exit", "/quit"]:
                break
            
            if user_input.startswith("/coeff"):
                try:
                    val = float(user_input.split()[1])
                    player.style_coeff = val
                    player.concept_coeff = val 
                    print(f"{Colors.WARNING}Coeff set to {val}{Colors.ENDC}")
                except: print("Usage: /coeff 1.5")
                continue
                
            if user_input.startswith("/layer"):
                try:
                    val_str = user_input.split()[1]
                    # Estimate max layers from model config if available, else default 32
                    max_l = getattr(player.model.config, 'num_hidden_layers', 32)
                    player.style_layers = parse_layers(val_str, max_l)
                    print(f"{Colors.WARNING}Style Layers set to {player.style_layers}{Colors.ENDC}")
                except: print("Usage: /layer 15, /layer 15-20, /layer 20+")
                continue

            if user_input.startswith("/clayer"):
                try:
                    val_str = user_input.split()[1]
                    max_l = getattr(player.model.config, 'num_hidden_layers', 32)
                    player.concept_layers = parse_layers(val_str, max_l)
                    print(f"{Colors.WARNING}Concept Layers set to {player.concept_layers}{Colors.ENDC}")
                except: print("Usage: /clayer 10, /clayer 5-10")
                continue

            # Check for generic "Instruct" in name or simple heuristic
            is_instruct = "instruct" in player.model_path.lower() or "chat" in player.model_path.lower()
            
            prompt_text = user_input
            
            if is_instruct:
                # Apply Chat Template
                messages = [{"role": "user", "content": user_input}]
                try:
                    prompt_text = player.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                except Exception as e:
                    # Fallback if no template
                    prompt_text = f"<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"
            
            print(f"{Colors.BLUE}AI (Thinking...){Colors.ENDC}")
            response = player.generate(prompt_text)
            
            # Clean up response for display (remove prompt)
            # The generate function returns the full text including prompt
            if response.startswith(prompt_text):
                clean_response = response[len(prompt_text):].strip()
            else:
                clean_response = response

            print(f"{Colors.GREEN}AI > {clean_response}{Colors.ENDC}")
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"{Colors.FAIL}Error: {e}{Colors.ENDC}")
            print(traceback.format_exc())

if __name__ == "__main__":
    main()
