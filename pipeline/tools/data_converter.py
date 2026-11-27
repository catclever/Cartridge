"""
Generic Data Converter for Cartridge Training Pipeline

Currently Supported Input Data Formats:
---------------------------------------
1. 'dialogue_list' (Default)
   Description: A JSONL file where each line is a JSON array of strings representing a multi-turn dialogue.
   Example: ["What is the capital of France?", "Paris.", "Thanks!"]
   Behavior: Extracts the first element as the User prompt, and the second as the Assistant target.

2. 'qa_json'
   Description: A JSONL file where each line is a JSON dictionary containing specific keys for question and answer.
   Example: {"question": "What is the capital of France?", "answer": "Paris."}
   Behavior: Extracts the prompt and target based on --q_key and --a_key arguments (default: 'question' and 'answer').

3. 'logic_json'
   Description: A JSONL file where each line is a JSON dictionary containing a logical premise and conclusion.
   Example: {"premise": "All men are mortal. Socrates is a man.", "conclusion": "Socrates is mortal.", "reason": "Syllogism"}
   Behavior: Extracts the premise, conclusion, and optionally reason based on --premise_key, --conclusion_key, and --reason_key.
"""

import os
import sys
import json
import argparse
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("data_converter")

def parse_dialogue_list(line, max_turns=1):
    """Parses an array of strings into user/assistant prompt and target."""
    try:
        dialogue = json.loads(line)
        if not isinstance(dialogue, list) or len(dialogue) < 2:
            return None
            
        user_msg = dialogue[0]
        assistant_msg = dialogue[1]
        
        prompt = f"User: {user_msg}\nAssistant: "
        target = f"{assistant_msg}"
        return {"prompt": prompt, "target": target}
    except Exception:
        return None

def parse_qa_json(line, q_key, a_key):
    """Parses a dictionary JSON containing question and answer keys."""
    try:
        data = json.loads(line)
        if not isinstance(data, dict):
            return None
            
        q = data.get(q_key)
        a = data.get(a_key)
        
        if not q or not a:
            return None
            
        prompt = f"User: {q}\nAssistant: "
        target = f"{a}"
        return {"prompt": prompt, "target": target}
    except Exception:
        return None

def parse_logic_json(line, premise_key, conclusion_key, reason_key=None):
    """Parses a dictionary JSON into the legacy Premise/Conclusion format."""
    try:
        data = json.loads(line)
        if not isinstance(data, dict):
            return None
            
        premise = data.get(premise_key)
        conclusion = data.get(conclusion_key)
        reason = data.get(reason_key, "") if reason_key else ""
        
        if not premise or not conclusion:
            return None
            
        return {
            "premise": premise,
            "conclusion": conclusion,
            "reason": reason
        }
    except Exception:
        return None

def convert_data(args):
    # Determine data_name
    data_name = args.data_name
    if not data_name:
        base_filename = os.path.basename(args.input)
        data_name = os.path.splitext(base_filename)[0]

    # Determine final output path
    output_dir = os.path.join("output", data_name)
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = args.output_file
    if not output_file.endswith(".json"):
        output_file += ".json"
        
    final_output_path = os.path.join(output_dir, output_file)
    
    logger.info(f"Starting conversion of {args.input}")
    logger.info(f"Format: {args.format}")
    logger.info(f"Outputting to: {final_output_path}")
    
    output_data = {"data": []}
    count = 0
    
    if not os.path.exists(args.input):
        logger.error(f"Input file not found: {args.input}")
        sys.exit(1)
        
    with open(args.input, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            
            if args.max_samples and count >= args.max_samples:
                break
                
            parsed = None
            if args.format == "dialogue_list":
                parsed = parse_dialogue_list(line, max_turns=1)
            elif args.format == "qa_json":
                parsed = parse_qa_json(line, args.q_key, args.a_key)
            elif args.format == "logic_json":
                parsed = parse_logic_json(line, args.premise_key, args.conclusion_key, args.reason_key)
                
            if parsed is not None:
                output_data["data"].append(parsed)
                count += 1

    with open(final_output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
        
    logger.info(f"Successfully processed {count} samples.")
    logger.info(f"Saved to: {final_output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generic Data Converter for Cartridge Training Pipeline")
    parser.add_argument("-i", "--input", type=str, required=True, help="Input file path (.jsonl or line-by-line json)")
    
    # Output Control
    parser.add_argument("--data_name", type=str, default=None, help="Name of the data group. Defaults to input file basename.")
    parser.add_argument("-o", "--output_file", type=str, default="logic_data.json", help="Output file name. Defaults to 'logic_data.json'.")
    
    # Process Control
    parser.add_argument("-f", "--format", type=str, choices=["dialogue_list", "qa_json", "logic_json"], default="dialogue_list", help="Format of the input lines")
    parser.add_argument("--max_samples", type=int, default=None, help="Maximum number of samples to extract. Default is all (None).")
    
    # Format-specific Keys
    parser.add_argument("--q_key", type=str, default="question", help="Key for the question/prompt (if format=qa_json)")
    parser.add_argument("--a_key", type=str, default="answer", help="Key for the answer/target (if format=qa_json)")
    parser.add_argument("--premise_key", type=str, default="premise", help="Key for premise (if format=logic_json)")
    parser.add_argument("--conclusion_key", type=str, default="conclusion", help="Key for conclusion (if format=logic_json)")
    parser.add_argument("--reason_key", type=str, default="reason", help="Key for reason (if format=logic_json)")

    args = parser.parse_args()
    convert_data(args)
