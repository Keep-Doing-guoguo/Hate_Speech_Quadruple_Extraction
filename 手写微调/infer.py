#!/usr/bin/env python
# coding=utf-8

"""
@author: zgw
@date: 2025/9/24 10:25
@source from: 这个就是finetune.py文件的结果测试。
"""
#!/usr/bin/env python
# -*- coding: utf-8 -*-
import re, json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"     # 基座
ADAPTER_DIR = "./qwen2.5-sft-lora"          # 训练产物

PROMPT_TPL = (
    "指令：从给定中文文本中抽取所有四元组，顺序为："
    "评论对象（Target）| 论点（Argument）| 目标群体（Targeted Group）| 是否仇恨（Hateful）。\n"
    "若无则填 non-hate 或 NULL，多个四元组用 [SEP] 分隔，末尾加 [END]。\n"
    "目标群体仅限于：地域、种族、性别、LGBTQ、其他、non-hate；是否仇恨：hate 或 non-hate。\n"
    "务必严格按格式输出，不要多余空格或注释。\n\n"
    "文本：{text}\n\n"
    "请按指定格式抽取并输出："
)

def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, use_fast=True)
    tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda()
    model = PeftModel.from_pretrained(base, ADAPTER_DIR).eval()
    return tok, model

def postprocess(s):
    # 只保留允许字符
    s = s.strip()
    # 确保以 [END] 结束
    if "[END]" not in s:
        # 截断到最后一个 "]" 或加 [END]
        s = s.splitlines()[0]
        s += " [END]"
    # 规范空格
    s = re.sub(r"\s*\|\s*", " | ", s)
    s = re.sub(r"\s*\[\s*SEP\s*\]\s*", " [SEP] ", s)
    s = re.sub(r"\s*\[\s*END\s*\]\s*", " [END]", s)
    # 清理多余空格
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s

def infer_one(text, tok, model, max_new_tokens=256):
    prompt = PROMPT_TPL.format(text=text)
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=0.1)
    gen = tok.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return postprocess(gen)

if __name__ == "__main__":
    tok, model = load_model()
    demo = "老黑我是真的讨厌，媚黑的还倒贴。"
    print(infer_one(demo, tok, model))