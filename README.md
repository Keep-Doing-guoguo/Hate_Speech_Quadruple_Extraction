# Hate_Speech_Quadruple_Extraction
Hate_Speech_Quadruple_Extraction
https://tianchi.aliyun.com/competition/entrance/532298

### 1.📌 任务目标

给定一条社交媒体文本（比如贴吧、知乎评论），模型需要抽取出 仇恨言论四元组，格式为：


```python

Target | Argument | Targeted Group | Hateful
```

	•	Target（评论对象）：

            评论针对的对象，可以是人或群体。如果没有具体对象，就填 NULL。
	•	Argument（论点）：

            对该对象的具体评价/攻击片段。
	•	Targeted Group（目标群体）：
                                    Racism / Sexism / LGBTQ / Region / Other 五类之一，表示
            指涉的群体类别（5个固定标签：地域 / 种族 / 性别 / LGBTQ / 其他）。如果不是仇恨言论，则标注为 non-hate。
	•	Hateful（是否仇恨）：

            二分类，hate 或 non-hate。

⚠️ 注意：一条文本可能对应多个四元组，用 [SEP] 分隔；结尾用 [END]。

📊 数据特点

	•	共 8000 条文本
	•	四元组总数 9405
	•	仇恨四元组：5949
	•	非仇恨四元组：3456
	•	每条文本可能有多个四元组

📖 示例

输入：

你可真是头蠢驴，这都做不好。

输出：

你 | 蠢驴 | non-hate | non-hate [END]

（这里是攻击，但不涉及群体 → non-hate）

输入：

老黑我是真的讨厌，媚黑的还倒贴。

输出：

老黑 | 讨厌 | Racism | hate [SEP] 媚黑的 | 倒贴 | Racism | hate [END]

（这里涉及“种族”，属于 Racism，判定为 hate）


🧮 评价指标

F1-score（精确率 P 和召回率 R 结合）：

	1.	硬匹配：四个元素完全一致才算正确。
	2.	软匹配：放宽标准：
	•	Targeted Group + Hateful 必须完全一致
	•	Target + Argument 要和标准答案有 字符串相似度 ≥50%（用 difflib.SequenceMatcher 算）。

最终得分 = (硬匹配F1 + 软匹配F1) / 2。


### 2.思路

#### 2.1.多任务建模（序列标注 + 分类）

其实是一个 多任务联合建模问题：

	1.	Target/Argument 抽取 → 类似 序列标注 (NER) / Span抽取。
	2.	Targeted Group 分类 → 5个类别 + non-hate。
	3.	Hateful 分类 → hate / non-hate 二分类。

所以可以设计为：

	•	子任务 A：序列标注 (BIO 标签)，识别 Target 和 Argument 片段。
	•	子任务 B：句子级分类，预测 Group 和 Hateful。
	•	子任务 C：拼接 A 和 B 的结果，组合成四元组。



#### 2.2.大模型 + Prompt（直接生成四元组）

使用deepseek-v3模型的结果为0.035左右，效果不理想。可能是提示词调整的问题；

#### 2.3.大模型 + 指令微调(已经实现，准确率可以达到30%。)

可以把 四元组标注数据 转换成 Instruction 格式，微调大模型
```python

输入: 你可真是头蠢驴，这都做不好。
输出: 你 | 蠢驴 | non-hate | non-hate [END]

"content": "国男的包容大度一直都是这么无私，eg使劲浪，反正有老实巴交的国男兜底囧",
"output": "eg | 使劲浪 | Sexism, Racism | hate [SEP] 老实巴交的国男 | 兜底 | Sexism | hate [END]"
```

