#!/usr/bin/env python
# coding=utf-8

"""
@author: zgw
@date: 2025/9/27 13:19
@source from: 
"""
#!/usr/bin/env python
# coding=utf-8
"""
读取 data.json -> 调用 SiliconFlow API -> 将提取的四元组逐行写入 predictions-deepseek-v3的结果.txt
"""

import json
import time
import requests
from typing import List, Dict

# ================== 固定配置 ==================
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
API_KEY = "sk-"   # 🔑 替换成你的真实 token
MODEL_NAME = "Qwen/Qwen3-VL-235B-A22B-Instruct"

INPUT_JSON = "/Volumes/PSSD/NetThink/pythonProject/GITHUB/Hate_Speech_Quadruple_Extraction/data/test1.json"
OUTPUT_TXT = "predictions-Qwen3-VL-235B的结果.txt"

# ================== 强约束提示词 ==================
SYSTEM_INSTRUCTION = (
    "你是一个仇恨言论识别器。任务：从给定的中文文本中抽取所有四元组，"
    "顺序必须为：评论对象（Target） | 论点（Argument） | 目标群体（Targeted Group） | 是否仇恨（Hateful）。\n"
    "严格要求：\n"
    "1. 若无评论对象则填“NULL”；若无论点则填“NULL”。\n"
    "2. 目标群体只能从以下集合中选择：地域、种族、性别、LGBTQ、其他、non-hate。\n"
    "3. 是否仇恨只能填：hate 或 non-hate。\n"
    "4. 多个四元组用 [SEP] 分隔，最后必须以 [END] 结束。\n"
    "5. 请尽量保留原文中的词语作为 Target 和 Argument，不要同义改写。\n"
    "6. 输出中不得包含额外的解释或注释。"
)

FEW_SHOTS = (
    "【示例 1】\n"
    "输入：你可真是头蠢驴，这都做不好。\n"
    "输出：你 | 蠢驴 | non-hate | non-hate [END]\n\n"
    "【示例 2】\n"
    "输入：老黑我是真的讨厌，媚黑的还倒贴。\n"
    "输出：老黑 | 讨厌 | 种族 | hate [SEP] 媚黑的 | 倒贴 | 种族 | hate [END]\n\n"
    "【示例 3】\n"
    "输入：滚一边去，别烦我。\n"
    "输出：NULL | 滚一边去，别烦我 | non-hate | non-hate [END]\n"
)

PROMPT_TPL = (
    f"{SYSTEM_INSTRUCTION}\n\n{FEW_SHOTS}"
    "文本：{content}\n\n"
    "请严格按“Target | Argument | Group | Hateful [END]”格式输出："
)

# ================== 模型调用（requests版） ==================
def call_model(content: str, retry: int = 3, sleep_sec: float = 1.0) -> str:
    prompt = PROMPT_TPL.format(content=content)
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.0
    }

    last_err = None
    for k in range(retry):
        try:
            resp = requests.post(API_URL, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"].strip()

            if not text.endswith("[END]"):
                text += " [END]"
            return text
        except Exception as e:
            last_err = e
            time.sleep(sleep_sec * (k + 1))

    raise RuntimeError(f"模型调用失败: {last_err}")

# ================== 主流程 ==================
def main():
    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data: List[Dict] = json.load(f)

    with open(OUTPUT_TXT, "w", encoding="utf-8") as w:
        for ex in data:
            content = ex.get("content", "")
            pred = call_model(content)
            print(pred+'\n')
            w.write(pred.strip() + "\n")

    print(f"[OK] 推理完成，已写入：{OUTPUT_TXT}")

if __name__ == "__main__":
    main()