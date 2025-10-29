# !/usr/bin/env python
# coding=utf-8

"""
@author: zgw
@date: 2025/9/24 14:13
@source from: 该文件是调用微调好后的qwen2.5-32b模型来进行推理的。
"""
#!/usr/bin/env python
# coding=utf-8
import json
from openai import OpenAI

# ==== 你提供的预测函数 ====
def model(prompt: str) -> str:
    client = OpenAI(api_key="0", base_url="http://127.0.0.1:8000/v1")
    messages = [{"role": "user", "content": f"{prompt}"}]
    result = client.chat.completions.create(messages=messages, model="Qwen-32B-Chat")
    return result.choices[0].message.content


# ==== 文件路径 ====
in_path = "data.json"            # 输入文件
out_path = "predictions.jsonl"   # 输出结果（jsonl）

# ==== 加载输入数据 ====
with open(in_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# ==== 执行推理 ====
results = []
for ex in data:
    content = ex["content"]
    pred = model(content)   # 调用模型推理
    results.append({
        "id": ex["id"],
        "content": content,
        "output": pred
    })

# ==== 保存为 jsonl 格式 ====
with open(out_path, "w", encoding="utf-8") as f:
    for r in results:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"[OK] 推理完成，结果已保存到 {out_path}")