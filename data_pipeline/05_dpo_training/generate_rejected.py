"""
Generate 'Rejected' variants for DPO training.
Input: JSONL file with 'prompt' and 'chosen' (User Feedback)
Output: JSONL file with 'prompt', 'chosen', and 'rejected' (Model Generation)
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import json
from tqdm import tqdm
import argparse
from pathlib import Path

class RejectedGenerator:
    def __init__(self, base_model_path: str, adapter_path: str):
        print(f"Loading model from {base_model_path} with adapter {adapter_path}...")

        # Device setup
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("🚀 Using MPS (Metal Performance Shaders)")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("🚀 Using CUDA GPU")
        else:
            self.device = torch.device("cpu")
            print("⚠️  Using CPU (slow)")

        # Load model
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True
        )
        self.model = PeftModel.from_pretrained(self.base_model, adapter_path)
        self.model = self.model.to(self.device)
        self.model.eval()

        print("✅ Model loaded successfully")

    def generate_response(self, prompt: str) -> str:
        """Generate a response from the model (to be used as 'rejected')"""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=1.0, # Higher temp for diversity/potential errors (good for rejected)
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.convert_tokens_to_ids("<|im_end|>")
            )

        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=False)

        if "<|im_start|>assistant" in full_response:
            assistant_response = full_response.split("<|im_start|>assistant")[-1]
            assistant_response = assistant_response.replace("<|im_end|>", "").strip()
            return assistant_response

        return full_response

    def process_file(self, input_file: str, output_file: str):
        """Process input file and generate rejected variants"""
        print(f"Reading from {input_file}...")
        
        with open(input_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        results = []
        print(f"Generating rejected variants for {len(lines)} samples...")

        for line in tqdm(lines):
            data = json.loads(line)
            prompt = data['prompt']
            
            # Generate 'rejected' variant (current model output)
            # We assume user's 'chosen' is better than this generated one
            rejected = self.generate_response(prompt)
            
            # Create DPO pair
            dpo_pair = {
                "prompt": prompt,
                "chosen": data['chosen'],
                "rejected": rejected,
                "metadata": {
                    "source": "user_feedback_vs_model"
                }
            }
            results.append(dpo_pair)

        # Save results
        with open(output_file, 'w', encoding='utf-8') as f:
            for item in results:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        print(f"✅ Saved {len(results)} DPO pairs to {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Generate rejected variants for DPO")
    parser.add_argument("--input_file", required=True, help="Input JSONL file with 'prompt' and 'chosen'")
    parser.add_argument("--output_file", required=True, help="Output JSONL file for DPO training")
    parser.add_argument("--base_model", default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--adapter", default="../../models/llama3b_lambda_lora")
    
    args = parser.parse_args()

    generator = RejectedGenerator(args.base_model, args.adapter)
    generator.process_file(args.input_file, args.output_file)

if __name__ == "__main__":
    main()
