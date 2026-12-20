"""
3. LoRA Fine-Tuning Script (scripts/train_lora.py)

Save this file inside scripts/train_lora.py.
You can run it in two modes (--mode derivation vs. --mode intuitive)
to directly reproduce your paper's core experimental comparison:
"""

import argparse
import json
from pathlib import Path
import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

def load_formatted_dataset(jsonl_path: str, tokenizer, max_len: int) -> Dataset:
    """Tokenizes instruction-output pairs while masking loss on prompt tokens."""
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    def tokenize_fn(example):
        prompt_text = f"### Engineering Problem:\n{example['instruction']}\n\n### Solution:\n"
        full_text = f"{prompt_text}{example['output']}{tokenizer.eos_token}"

        prompt_ids = tokenizer(prompt_text, add_special_tokens=True)["input_ids"]
        full_tokens = tokenizer(
            full_text,
            truncation=True,
            max_length=max_len,
            add_special_tokens=True,
        )

        input_ids = full_tokens["input_ids"]
        # Mask prompt tokens with -100 so loss is computed ONLY on the derivation/output
        prompt_len = min(len(prompt_ids), len(input_ids))
        labels = [-100] * prompt_len + input_ids[prompt_len:]

        return {
            "input_ids": input_ids,
            "attention_mask": full_tokens["attention_mask"],
            "labels": labels,
        }

    raw_ds = Dataset.from_list(records)
    return raw_ds.map(tokenize_fn, remove_columns=raw_ds.column_names)

def main():
    parser = argparse.ArgumentParser(description="Fine-tune Transformer with LoRA.")
    parser.add_argument("--config", default="configs/benchmark_config.yaml")
    parser.add_argument(
        "--mode",
        choices=["derivation", "intuitive"],
        default="derivation",
        help="Train on step-by-step derivations or direct intuitive pairs",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["dataset"]
    train_cfg = cfg["training"]

    dataset_path = (
        data_cfg["derivation_output_path"]
        if args.mode == "derivation"
        else data_cfg["intuitive_output_path"]
    )
    save_dir = str(Path(train_cfg["output_dir"]) / args.mode)

    print(f"Loading base model: {train_cfg['base_model']} | Mode: {args.mode}")
    tokenizer = AutoTokenizer.from_pretrained(train_cfg["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        train_cfg["base_model"],
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=train_cfg["lora_r"],
        lora_alpha=train_cfg["lora_alpha"],
        lora_dropout=train_cfg["lora_dropout"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_dataset = load_formatted_dataset(
        jsonl_path=dataset_path,
        tokenizer=tokenizer,
        max_len=train_cfg["max_seq_length"],
    )

    training_args = TrainingArguments(
        output_dir=save_dir,
        per_device_train_batch_size=train_cfg["batch_size"],
        gradient_accumulation_steps=train_cfg["grad_accum_steps"],
        learning_rate=train_cfg["learning_rate"],
        num_train_epochs=train_cfg["num_epochs"],
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, pad_to_multiple_of=8),
    )

    trainer.train()
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Saved LoRA adapter and tokenizer to: {save_dir}")

if __name__ == "__main__":
    main()
