#!/usr/bin/env python
# coding=utf-8

"""
@author: zgw
@date: 2025/9/24 10:24
@source from: 这个是自己写的微调大模型的代码，仅使用0.5b来进行测试；
"""
#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json, math, os
from dataclasses import dataclass
from typing import Dict, List
from datasets import load_dataset
import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    TrainingArguments, DataCollatorForLanguageModeling, Trainer
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ==== 需要你修改 ====
MODEL_NAME = "/Volumes/mac_win/models/Qwen/Qwen2___5-0___5B-Instruct"   # 或本地路径
TRAIN_FILE = "/Volumes/PSSD/NetThink/pythonProject/GITHUB/Hate_Speech_Quadruple_Extraction/sft_data/sft_train.jsonl"
DEV_FILE   = "/Volumes/PSSD/NetThink/pythonProject/GITHUB/Hate_Speech_Quadruple_Extraction/sft_data/sft_dev.jsonl"
OUTPUT_DIR = "./qwen2.5-sft-lora"

USE_4BIT = True    # 显存吃紧可开4bit
MAX_INPUT_LEN = 1024
MAX_TARGET_LEN = 1024

PROMPT_TPL = (
    "指令：{instruction}\n\n"
    "文本：{input}\n\n"
    "请按指定格式抽取并输出："
)

def format_example(ex):
    prompt = PROMPT_TPL.format(instruction=ex["instruction"], input=ex["input"])
    return {"prompt": prompt, "output": ex["output"]}

def tokenize(tokenizer, example):
    text = example["prompt"]
    out  = example["output"]
    prompt_ids = tokenizer(text, truncation=True, max_length=MAX_INPUT_LEN, add_special_tokens=True)
    target_ids = tokenizer(out, truncation=True, max_length=MAX_TARGET_LEN, add_special_tokens=False)
    # 构造全监督（仅让 loss 作用于 output 段）
    input_ids = prompt_ids["input_ids"] + target_ids["input_ids"] + [tokenizer.eos_token_id]
    labels    = [-100]*len(prompt_ids["input_ids"]) + target_ids["input_ids"] + [tokenizer.eos_token_id]
    return {"input_ids": input_ids, "labels": labels}

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    ds_train = load_dataset("json", data_files=TRAIN_FILE, split="train").map(format_example)
    ds_dev   = load_dataset("json", data_files=DEV_FILE,   split="train").map(format_example)

    if USE_4BIT:
        from transformers import BitsAndBytesConfig
        quant_cfg = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_use_double_quant=True,
                                       bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, trust_remote_code=True,
                                                    quantization_config=quant_cfg, device_map="auto")
        base = prepare_model_for_kbit_training(base)
    else:
        base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, trust_remote_code=True).cuda()

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(base, lora_cfg)

    ds_train = ds_train.map(lambda ex: tokenize(tokenizer, ex), remove_columns=ds_train.column_names, num_proc=4)
    ds_dev   = ds_dev.map(lambda ex: tokenize(tokenizer, ex), remove_columns=ds_dev.column_names, num_proc=4)

    args = TrainingArguments(
        output_dir=OUTPUT_DIR, per_device_train_batch_size=4, per_device_eval_batch_size=4,
        gradient_accumulation_steps=8, num_train_epochs=2, learning_rate=2e-4, bf16=True,
        logging_steps=20, save_steps=1000, evaluation_strategy="steps", eval_steps=500,
        lr_scheduler_type="cosine", warmup_ratio=0.03, save_total_limit=2, report_to="none"
    )

    collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
    trainer = Trainer(
        model=model, tokenizer=tokenizer, args=args, data_collator=collator,
        train_dataset=ds_train, eval_dataset=ds_dev
    )
    trainer.train()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"[OK] LoRA adapter saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()