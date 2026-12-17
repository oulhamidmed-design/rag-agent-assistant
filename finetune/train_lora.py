"""Fine-tune a Llama model with LoRA (or QLoRA on a CUDA GPU) on question/answer pairs.

GPU (Colab T4 / L4, or a GCP VM), QLoRA 4-bit:
    python finetune/train_lora.py --base-model meta-llama/Llama-3.2-3B-Instruct --qlora --epochs 3

CPU smoke test with a tiny model (checks the pipeline end to end in a few minutes):
    python finetune/train_lora.py --base-model HuggingFaceTB/SmolLM2-135M-Instruct --max-steps 5

Only the assistant's answer is used in the loss: the system prompt and the question are masked
(label -100), so the model learns to answer, not to repeat the question.
"""

import argparse
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)


def load_pairs(paths: list[str]) -> list[dict]:
    rows = []
    for path in paths:
        if Path(path).exists():
            rows += [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def tokenize(example: dict, tokenizer, max_len: int) -> dict:
    messages = example["messages"]
    prompt = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=False)
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    full_ids = full_ids[:max_len]
    labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids) :]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="meta-llama/Llama-3.2-3B-Instruct")
    p.add_argument("--data", nargs="+", default=["finetune/data/qa_pairs.jsonl", "finetune/data/qa_synthetic.jsonl"])
    p.add_argument("--output", default="finetune/output/lora-adapter")
    p.add_argument("--qlora", action="store_true", help="load the base model in 4-bit (needs CUDA + bitsandbytes)")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--eval-ratio", type=float, default=0.1)
    args = p.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant = None
    if args.qlora:
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quant,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if args.qlora:
        model = prepare_model_for_kbit_training(model)

    # LoRA: freeze the base model, train small rank-r matrices added to the attention and MLP projections
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    rows = load_pairs(args.data)
    random.Random(42).shuffle(rows)
    n_eval = max(1, int(len(rows) * args.eval_ratio))
    train = [tokenize(r, tokenizer, args.max_len) for r in rows[n_eval:]]
    evals = [tokenize(r, tokenizer, args.max_len) for r in rows[:n_eval]]
    print(f"{len(train)} training pairs, {len(evals)} evaluation pairs")

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.output,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=0.05,  # float < 1 = ratio of the total steps
            logging_steps=5,
            eval_strategy="epoch" if args.max_steps < 0 else "no",
            save_strategy="no",
            bf16=torch.cuda.is_available(),
            report_to="none",
        ),
        train_dataset=train,
        eval_dataset=evals,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    if evals:
        print("eval:", trainer.evaluate())
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"LoRA adapter saved to {args.output}")


if __name__ == "__main__":
    main()
