#!/usr/bin/env python
# coding=utf-8

"""
@author: zgw
@date: 2025/9/24 10:13
@source from: 
"""
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将单一 train.json（[{id, content, output}, ...]）切分成 train/dev，并转为 SFT 监督格式：
- sft_train.jsonl
- sft_dev.jsonl

支持按是否仇恨(hate / non-hate)分层抽样，保持分布稳定。
"""

import json
import os
import argparse
import random
from collections import defaultdict

INSTRUCTION = (
    "从给定中文文本中抽取所有四元组，顺序为："
    "评论对象（Target） | 论点（Argument） | 目标群体（Targeted Group） | 是否仇恨（Hateful）。\n"
    "若无则填 non-hate 或 NULL，多个四元组用 [SEP] 分隔，末尾加 [END]。\n"
    "目标群体仅限：地域、种族、性别、LGBTQ、其他、non-hate；是否仇恨：hate 或 non-hate。\n"
    "务必严格按格式输出，不要多余空格或注释。"
)

def load_list(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def normalize_output(s: str) -> str:
    s = (s or "").strip()
    # 末尾确保 [END]
    if not s.endswith("[END]"):
        s = s.rstrip()
        if s.endswith("[SEP]"):
            s = s[:-5].strip()
        s = (s + " [END]").strip()
    # 统一 [SEP] 两侧空格
    s = s.replace("[SEP]", " [SEP] ")
    # 多空格压缩（简单处理两次）
    s = " ".join(s.split())
    # 恢复分隔符两侧空格
    s = s.replace("|", " | ")
    s = " ".join(s.split())
    return s

def is_hate_from_output(s: str) -> int:
    """
    只要任一四元组的 Hateful 是 'hate'，这里就标 1；全是 'non-hate' 标 0。
    仅用于分层划分，与你的最终评测无关。
    """
    s = (s or "").lower()
    # 粗略规则：存在 " | hate [END]" 或 " | hate [SEP]" 即判为 hate
    if " | hate [end]" in s or " | hate [sep]" in s or " | hate " in s:
        return 1
    return 0

def to_sft_lines(data):
    """转为 SFT jsonl 每行 dict"""
    out = []
    for ex in data:
        content = (ex.get("content") or "").strip()
        if not content:
            continue
        output = normalize_output(ex.get("output") or "")
        out.append({
            "instruction": INSTRUCTION,
            "input": content,
            "output": output
        })
    return out

def stratified_split(examples, dev_ratio=0.1, seed=42):
    """
    按是否仇恨做分层切分，保证 dev 的 hate/non-hate 占比与总体接近。
    """
    buckets = defaultdict(list)
    for ex in examples:
        y = is_hate_from_output(ex.get("output", ""))
        buckets[y].append(ex)

    random.seed(seed)
    train, dev = [], []
    for y, lst in buckets.items():
        random.shuffle(lst)
        k = max(1, int(round(len(lst) * dev_ratio))) if len(lst) > 10 else max(1, len(lst)//10 or 1)
        dev.extend(lst[:k])
        train.extend(lst[k:])
    # 打乱整体顺序
    random.shuffle(train)
    random.shuffle(dev)
    return train, dev

def save_jsonl(recs, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as w:
        for r in recs:
            w.write(json.dumps(r, ensure_ascii=False) + "\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_train_json", type=str, required=True,default='/Volumes/PSSD/sources/03细粒度中文仇恨识别评测/train.json', help="单一训练文件，数组格式：[{id, content, output}, ...]")
    ap.add_argument("--out_dir", type=str, default="./sft_data")
    ap.add_argument("--dev_ratio", type=float, default=0.1, help="验证集占比，默认0.1")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data = load_list(args.in_train_json)
    # 去重（按 id），可选
    seen, uniq = set(), []
    for ex in data:
        ex_id = ex.get("id")
        if ex_id in seen:
            continue
        seen.add(ex_id)
        uniq.append(ex)

    train_raw, dev_raw = stratified_split(uniq, dev_ratio=args.dev_ratio, seed=args.seed)
    print(f"[Split] total={len(uniq)}  train={len(train_raw)}  dev={len(dev_raw)}")

    sft_train = to_sft_lines(train_raw)
    sft_dev = to_sft_lines(dev_raw)

    out_train = os.path.join(args.out_dir, "sft_train.jsonl")
    out_dev   = os.path.join(args.out_dir, "sft_dev.jsonl")
    save_jsonl(sft_train, out_train)
    save_jsonl(sft_dev, out_dev)
    print(f"[OK] write SFT train -> {out_train}")
    print(f"[OK] write SFT dev   -> {out_dev}")

if __name__ == "__main__":
    main()

'''
该文件是准备微调大模型的数据部分。
训练数据只有：3600条
测试数据只有：400条
总共的数据集只有：4000条
python prep_sft_from_ready_output.py \
  --in_train_json /Volumes/PSSD/sources/03细粒度中文仇恨识别评测/train.json \
  --out_dir ./sft_data \
  --dev_ratio 0.1 \
  --seed 42
'''