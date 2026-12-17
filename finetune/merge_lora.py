"""Merge the LoRA adapter into the base model, so it can be converted to GGUF and served by Ollama.

    python finetune/merge_lora.py --base-model meta-llama/Llama-3.2-3B-Instruct \
        --adapter finetune/output/lora-adapter --output finetune/output/merged
"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--base-model", required=True)
p.add_argument("--adapter", default="finetune/output/lora-adapter")
p.add_argument("--output", default="finetune/output/merged")
args = p.parse_args()

base = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.float16)
merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
merged.save_pretrained(args.output, safe_serialization=True)
AutoTokenizer.from_pretrained(args.adapter).save_pretrained(args.output)
print(f"Merged model saved to {args.output}")
