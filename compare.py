import sys
import argparse
from play import CartridgePlayer, Colors, find_model_from_cache

# Force unbuffered stdout
sys.stdout.reconfigure(line_buffering=True)

def main():
    parser = argparse.ArgumentParser(description="Cartridge Comparison Tool (Base vs Steered)")
    parser.add_argument("--model_path", default=None, help="Path to base model (Optional if found in cache)")
    parser.add_argument("--cartridge", required=True, help="Path to cartridge directory")
    args = parser.parse_args()

    # Reuse play.py logic to find model if needed
    model_path = args.model_path
    if not model_path:
        # Determine base model from cartridge manifest
        import os, json
        manifest_path = os.path.join(args.cartridge, "manifest.json")
        if os.path.exists(manifest_path):
            with open(manifest_path, 'r') as f:
                meta = json.load(f)
                base_model = meta.get('base_model')
                if base_model:
                     print(f"{Colors.BLUE}Autodetect: Cartridge needs {base_model}...{Colors.ENDC}")
                     model_path = find_model_from_cache(base_model)
    
    if not model_path:
        print(f"{Colors.FAIL}Could not determine model path. Please use --model_path.{Colors.ENDC}")
        return

    # Initialize Player
    player = CartridgePlayer(model_path)
    player.load_cartridge(args.cartridge)
    
    print(f"\n{Colors.BOLD}=== Cartridge Comparator ==={Colors.ENDC}")
    print(f"Comparison: {Colors.CYAN}Base Model{Colors.ENDC} vs {Colors.GREEN}Cartridge (Steered){Colors.ENDC}")
    print("Type your prompt to compare outputs. Type /exit to quit.\n")

    while True:
        try:
            user_input = input(f"{Colors.BOLD}Prompt > {Colors.ENDC}").strip()
            if not user_input: continue
            if user_input.lower() in ["/exit", "/quit"]: break
            
            print("-" * 50)
            
            # Run Base
            print(f"{Colors.CYAN}[Base Model] Thinking...{Colors.ENDC}")
            resp_base = player.generate(user_input, hooks=False)
            print(f"{Colors.CYAN}{resp_base}{Colors.ENDC}\n")
            
            # Run Steered
            print(f"{Colors.GREEN}[Cartridge] Thinking...{Colors.ENDC}")
            resp_steered = player.generate(user_input, hooks=True)
            print(f"{Colors.GREEN}{resp_steered}{Colors.ENDC}\n")
            
            print("-" * 50)

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"{Colors.FAIL}Error: {e}{Colors.ENDC}")

if __name__ == "__main__":
    main()
