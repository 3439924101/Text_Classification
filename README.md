# Text Classification 综合实验

本项目是一个中文文本分类综合实验项目，使用 cnews 中文新闻分类数据集，完成了传统机器学习、深度神经网络、预训练模型以及大模型扩展实验。

项目已经包含实验代码、部分已运行结果、图表和论文文件。由于数据集、虚拟环境、模型缓存和训练权重体积较大，这些文件没有上传到 GitHub，需要使用者在本地自行准备。

## 1. 项目结构

```text
Text_Classification/
├── src/
│   ├── experiment_traditional.py   # TF-IDF/TextRank + 朴素贝叶斯/决策树
│   ├── experiment_deep.py          # TextCNN / BiLSTM
│   ├── experiment_bert.py          # BERT-base-Chinese 微调
│   └── experiment_qwen.py          # Qwen 零样本分类与 LoRA 微调
├── scripts/
│   ├── build_paper.py              # 生成论文初稿
│   └── insert_curve_figures.py     # 向论文插入 P-R / ROC 曲线图
├── outputs/                        # 轻量实验结果、图表、论文
├── requirements.txt                # Python 依赖
├── .gitignore
└── README.md
```

## 2. 未上传的大文件

下面这些内容没有提交到 GitHub：

```text
.venv/                         # 本地虚拟环境
models/                        # Hugging Face 模型缓存
文本分类/                       # 另一个原始数据集
文本分类（新闻语料）/            # cnews 原始数据集
*.rar                          # 数据集压缩包
outputs/**/models/             # 训练得到的模型权重
outputs/**/predictions/        # 逐条预测明细
```

如果别人要重新运行实验，需要自行准备 cnews 数据集，并按下面的目录结构放到项目根目录：

```text
Text_Classification/
└── 文本分类（新闻语料）/
    ├── cnews.train.txt
    ├── cnews.val.txt
    ├── cnews.test.txt
    └── cnews.vocab.txt
```

本项目代码实际使用的是：

```text
cnews.train.txt
cnews.val.txt
cnews.test.txt
```

`cnews.vocab.txt` 是数据集自带词表，本项目代码没有直接依赖它。

## 3. 环境准备

建议使用 Python 3.10。

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果已经在 PyCharm 中配置好解释器，也可以直接使用 PyCharm 的虚拟环境运行。

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 4. 实验运行方式

以下命令默认在项目根目录下执行。

### 4.1 传统机器学习实验

运行 TF-IDF / TextRank + 朴素贝叶斯 / 决策树四组实验：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_traditional --full-data
```

输出目录：

```text
outputs/traditional_full
```

如果只想快速测试，可以不加 `--full-data`，使用默认抽样规模：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_traditional
```

### 4.2 TextCNN 实验

```powershell
.\.venv\Scripts\python.exe -m src.experiment_deep --model textcnn --full-data
```

输出目录：

```text
outputs/textcnn_full
```

快速抽样测试：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_deep --model textcnn
```

### 4.3 BiLSTM 实验

```powershell
.\.venv\Scripts\python.exe -m src.experiment_deep --model bilstm --full-data
```

输出目录：

```text
outputs/bilstm_full
```

快速抽样测试：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_deep --model bilstm
```

### 4.4 BERT 实验

BERT 使用 Hugging Face 的 `bert-base-chinese`。首次运行时需要联网下载模型。

如果本地已经缓存好模型，可以使用：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_bert --local-files-only --full-data
```

如果本地还没有缓存，首次运行去掉 `--local-files-only`：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_bert --full-data
```

输出目录：

```text
outputs/bert_bert-base-chinese_full
```

快速抽样测试：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_bert --max-train-per-class 500 --max-val-per-class 100 --max-test-per-class 200
```

## 5. Qwen 大模型实验

Qwen 实验使用 `Qwen/Qwen2.5-1.5B-Instruct`。首次运行需要联网下载模型，模型体积较大。

如果显存较小，建议先运行抽样实验，不建议直接全量运行 Qwen。

### 5.1 Qwen 零样本分类

零样本分类不训练模型参数，只通过提示词让 Qwen 输出类别。

首次运行，如果本地没有模型缓存：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_qwen --mode zero_shot --max-test-per-class 20
```

如果模型已经缓存好：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_qwen --mode zero_shot --local-files-only --max-test-per-class 20
```

输出目录：

```text
outputs/qwen_zero_shot_Qwen_Qwen2.5-1.5B-Instruct_sample_20_test
```

### 5.2 Qwen LoRA 微调

LoRA 微调只训练少量适配参数，适合 8GB 显存环境小样本尝试。

推荐先运行当前论文使用的抽样配置：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_qwen --mode lora --local-files-only --max-train-per-class 100 --max-val-per-class 50 --max-test-per-class 100 --epochs 2 --max-len 128 --batch-size 1 --eval-batch-size 1 --gradient-accumulation-steps 8 --lr 1e-4 --patience 1
```

输出目录：

```text
outputs/qwen_lora_Qwen_Qwen2.5-1.5B-Instruct_sample_100_train_50_val_100_test
```

说明：

```text
max-train-per-class 100 表示每个类别抽取 100 条训练样本
max-val-per-class 50 表示每个类别抽取 50 条验证样本
max-test-per-class 100 表示每个类别抽取 100 条测试样本
```

## 6. 结果文件说明

每个实验输出目录通常包含：

```text
summary.md / summary.csv                 # 总体指标
training_history.md / training_history.csv # 训练过程，传统方法可能没有
reports/                                 # classification report 等报告
figures/                                 # P-R 曲线、ROC 曲线、混淆矩阵等图
config.json                              # 实验参数
```

例如：

```text
outputs/bert_bert-base-chinese_full/summary.md
outputs/textcnn_full/figures/textcnn_pr_curve.png
outputs/qwen_lora_Qwen_Qwen2.5-1.5B-Instruct_sample_100_train_50_val_100_test/summary.md
```

## 7. 已得到的主要结果

| 方法 | 数据规模 | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: |
| TF-IDF + 朴素贝叶斯 | full | 0.9132 | 0.9082 |
| TextRank + 朴素贝叶斯 | full | 0.9058 | 0.9013 |
| TF-IDF + 决策树 | full | 0.8759 | 0.8730 |
| TextRank + 决策树 | full | 0.8149 | 0.8173 |
| TextCNN | full | 0.9525 | 0.9521 |
| BiLSTM | full | 0.9063 | 0.9045 |
| BERT-base-Chinese | full | 0.9651 | 0.9649 |
| Qwen2.5-1.5B 零样本 | test 20/class | 0.7000 | 0.6685 |
| Qwen2.5-1.5B LoRA | train 100/class | 0.9390 | 0.9390 |

## 8. 论文文件

论文位于：

```text
outputs/paper/文本分类综合论文.docx
```

论文中已经包含：

```text
数据集说明
实验方法
实验设置
结果对比表
Macro-F1 对比图
BERT/TextCNN/Qwen LoRA 的 P-R 曲线与 ROC 曲线
结论与参考文献
```

如果需要重新生成论文初稿：

```powershell
.\.venv\Scripts\python.exe scripts\build_paper.py
```

如果需要向论文中插入曲线图：

```powershell
.\.venv\Scripts\python.exe scripts\insert_curve_figures.py
```

注意：重新生成论文可能覆盖手动修改过的格式，建议先备份。

## 9. 常见问题

### 9.1 为什么仓库里没有数据集？

数据集文件较大，不适合直接放入 GitHub。请自行下载或从课程资料中取得 cnews 数据集，并放到项目根目录的 `文本分类（新闻语料）/` 文件夹中。

### 9.2 为什么仓库里没有模型权重？

BERT 和 Qwen 模型权重体积较大，训练后的权重也较大。仓库只保存代码和轻量结果，模型权重需要本地下载或重新训练。

### 9.3 BERT / Qwen 下载失败怎么办？

如果无法访问 Hugging Face，可以尝试：

```text
1. 检查网络或代理设置
2. 手动提前下载模型
3. 下载后使用 --local-files-only 从本地缓存加载
```

### 9.4 Windows PowerShell 不能激活虚拟环境怎么办？

可以不激活环境，直接使用：

```powershell
.\.venv\Scripts\python.exe -m src.experiment_traditional --full-data
```

也就是说，用 `.venv\Scripts\python.exe` 直接运行即可。

