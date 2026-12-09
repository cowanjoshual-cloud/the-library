#!/usr/bin/env python3
"""
LoRA Fine-Tuning Script — The Library Memory LoRA
Topic: master_library
Generated: 2026-12-02 17:11:58

Usage:
    pip install unsloth trl transformers datasets peft bitsandbytes
    python train_lora_master_library.py

This script trains a LoRA adapter on The Library's distilled memory dataset.
The resulting adapter embeds the agent's accumulated knowledge into the base model,
allowing it to recall patterns from its episodic folios natively without retrieval.

After training, register with Ollama:
    ollama create library-master-library -f loras/Modelfile.master_library
"""

import json
import os
import sys

DATASET_PATH = "/home/josh/library_project/loras/datasets/master_library_instruct.jsonl"
ADAPTER_OUTPUT = "/home/josh/library_project/loras/weights/master_library_lora"
CONFIG_PATH = "/home/josh/library_project/loras/lora_config_master_library.json"
BASE_MODEL = "None"
MAX_SEQ_LEN = 2048

# ------------------------------------------------------------------
# Load config
# ------------------------------------------------------------------
with open(CONFIG_PATH) as f:
    config = json.load(f)

lora_params = config["lora_parameters"]
train_params = config["training_parameters"]

print(f"[LoRA Trainer] Dataset: {DATASET_PATH}")
print(f"[LoRA Trainer] Base model: {BASE_MODEL}")
print(f"[LoRA Trainer] Output adapter: {ADAPTER_OUTPUT}")
print(f"[LoRA Trainer] Samples: {train_params['dataset_samples']}")
print(f"[LoRA Trainer] Epochs: {train_params['num_train_epochs']}")

# ------------------------------------------------------------------
# Load dataset
# ------------------------------------------------------------------
from datasets import Dataset

rows = []
with open(DATASET_PATH) as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))

if not rows:
    print("[LoRA Trainer] ERROR: No training data found. Run /lora first.")
    sys.exit(1)

print(f"[LoRA Trainer] Loaded {len(rows)} training examples.")

# ------------------------------------------------------------------
# Format as ChatML text
# ------------------------------------------------------------------
def format_chatml(example):
    parts = []
    for msg in example["messages"]:
        role = msg["role"]
        content = msg["content"]
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return {"text": "\n".join(parts)}

raw_dataset = Dataset.from_list(rows)
dataset = raw_dataset.map(format_chatml, remove_columns=["messages", "metadata"])
print(f"[LoRA Trainer] Dataset formatted.")

# ------------------------------------------------------------------
# Try unsloth first; fall back to standard transformers + peft
# ------------------------------------------------------------------
try:
    from unsloth import FastLanguageModel
    import torch

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,      # auto-detect bf16 / fp16
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_params["r"],
        lora_alpha=lora_params["lora_alpha"],
        target_modules=lora_params["target_modules"],
        lora_dropout=lora_params["lora_dropout"],
        bias=lora_params["bias"],
        use_rslora=lora_params.get("use_rslora", True),
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    from trl import SFTTrainer
    from transformers import TrainingArguments

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
        args=TrainingArguments(
            output_dir=ADAPTER_OUTPUT,
            num_train_epochs=train_params["num_train_epochs"],
            per_device_train_batch_size=train_params["per_device_train_batch_size"],
            gradient_accumulation_steps=train_params["gradient_accumulation_steps"],
            warmup_ratio=train_params.get("warmup_ratio", 0.05),
            learning_rate=train_params["learning_rate"],
            lr_scheduler_type=train_params.get("lr_scheduler_type", "cosine"),
            bf16=train_params.get("bf16", True),
            fp16=train_params.get("fp16", False),
            optim=train_params.get("optim", "adamw_8bit"),
            logging_steps=10,
            save_strategy="epoch",
            report_to="none",
        ),
    )

    print("[LoRA Trainer] Starting unsloth training...")
    trainer.train()
    model.save_pretrained(ADAPTER_OUTPUT)
    tokenizer.save_pretrained(ADAPTER_OUTPUT)
    print(f"[LoRA Trainer] Training complete. Adapter saved to: {ADAPTER_OUTPUT}")

except ImportError:
    # ---- Standard transformers + peft fallback ----
    print("[LoRA Trainer] unsloth not available, falling back to transformers + peft...")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
    from transformers import DataCollatorForSeq2Seq
    from peft import get_peft_model, LoraConfig, TaskType

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_params["r"],
        lora_alpha=lora_params["lora_alpha"],
        target_modules=lora_params["target_modules"],
        lora_dropout=lora_params["lora_dropout"],
        bias=lora_params["bias"],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    def tokenize(example):
        return tokenizer(
            example["text"],
            truncation=True,
            max_length=MAX_SEQ_LEN,
            padding=False,
        )

    tokenized = dataset.map(tokenize, remove_columns=["text"])

    args = TrainingArguments(
        output_dir=ADAPTER_OUTPUT,
        num_train_epochs=train_params["num_train_epochs"],
        per_device_train_batch_size=train_params["per_device_train_batch_size"],
        gradient_accumulation_steps=train_params["gradient_accumulation_steps"],
        learning_rate=train_params["learning_rate"],
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt"),
    )

    print("[LoRA Trainer] Starting standard peft training...")
    trainer.train()
    model.save_pretrained(ADAPTER_OUTPUT)
    tokenizer.save_pretrained(ADAPTER_OUTPUT)
    print(f"[LoRA Trainer] Training complete. Adapter saved to: {ADAPTER_OUTPUT}")


print("\n[LoRA Trainer] Done! Register with Ollama:")
print(f"  ollama create library-master-library -f loras/Modelfile.master_library")
