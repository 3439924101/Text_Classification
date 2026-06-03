# Text Classification 综合实验

本项目用于中文新闻文本分类综合实验，数据集采用 cnews 新闻语料，实验包括传统机器学习、深度神经网络、预训练模型和大模型扩展方法。

## 实验方法

- 传统机器学习：TF-IDF / TextRank + 朴素贝叶斯 / 决策树
- 深度神经网络：TextCNN、BiLSTM
- 预训练模型：BERT-base-Chinese
- 大模型扩展：Qwen2.5-1.5B-Instruct 零样本分类与 LoRA 微调

## 目录说明

- `src/`：实验代码
- `scripts/`：论文生成与论文插图辅助脚本
- `outputs/`：已保存的轻量实验结果、图表和论文
- `requirements.txt`：Python 依赖

大型文件未提交到仓库，包括：

- `.venv/` 虚拟环境
- `models/` 模型缓存
- cnews 原始数据集目录和压缩包
- 训练得到的模型权重

## 运行示例

传统机器学习全量实验：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_traditional --full-data
```

TextCNN 全量实验：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_deep --model textcnn --full-data
```

BiLSTM 全量实验：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_deep --model bilstm --full-data
```

BERT 全量实验：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_bert --local-files-only --full-data
```

Qwen 零样本抽样实验：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_qwen --mode zero_shot --local-files-only --max-test-per-class 20
```

Qwen LoRA 抽样实验：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_qwen --mode lora --local-files-only --max-train-per-class 100 --max-val-per-class 50 --max-test-per-class 100
```

## 论文

论文文件位于：

```text
outputs/paper/文本分类综合论文.docx
```

