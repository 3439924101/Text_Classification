from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "outputs" / "paper"
DOCX_PATH = OUT_DIR / "文本分类综合论文.docx"
CHART_PATH = OUT_DIR / "model_comparison.png"
CHINESE_FONT_PATHS = [
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("C:/Windows/Fonts/simsun.ttc"),
    Path("C:/Windows/Fonts/Deng.ttf"),
]


RESULTS = [
    ("TF-IDF + 朴素贝叶斯", "传统机器学习", "full", 0.9132, 0.9224, 0.9132, 0.9082),
    ("TextRank + 朴素贝叶斯", "传统机器学习", "full", 0.9058, 0.9126, 0.9058, 0.9013),
    ("TF-IDF + 决策树", "传统机器学习", "full", 0.8759, 0.8739, 0.8759, 0.8730),
    ("TextRank + 决策树", "传统机器学习", "full", 0.8149, 0.8216, 0.8149, 0.8173),
    ("TextCNN", "深度神经网络", "full", 0.9525, 0.9529, 0.9525, 0.9521),
    ("BiLSTM", "深度神经网络", "full", 0.9063, 0.9070, 0.9063, 0.9045),
    ("BERT-base-Chinese", "预训练模型", "full", 0.9651, 0.9656, 0.9651, 0.9649),
    ("Qwen2.5-1.5B 零样本", "大模型扩展", "test 20/class", 0.7000, 0.7280, 0.7000, 0.6685),
    ("Qwen2.5-1.5B LoRA", "大模型扩展", "train 100/class", 0.9390, 0.9432, 0.9390, 0.9390),
]


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_text(cell, text, bold=False):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(str(text))
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(9)
    run.bold = bold


def set_table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "D9E2EC")


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = False
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], header, bold=True)
        set_cell_shading(table.rows[0].cells[i], "F2F4F7")
        if widths:
            table.rows[0].cells[i].width = widths[i]
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell_text(cells[i], value)
            if widths:
                cells[i].width = widths[i]
    set_table_borders(table)
    return table


def add_paragraph(doc, text="", style=None, bold_prefix=None):
    paragraph = doc.add_paragraph(style=style)
    if bold_prefix and text.startswith(bold_prefix):
        run = paragraph.add_run(bold_prefix)
        run.bold = True
        run.font.name = "宋体"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        paragraph.add_run(text[len(bold_prefix) :])
    else:
        paragraph.add_run(text)
    return paragraph


def add_numbered_list(doc, items):
    for item in items:
        paragraph = doc.add_paragraph(style="List Number")
        paragraph.add_run(item)


def add_bullet_list(doc, items):
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        paragraph.add_run(item)


def format_document(doc):
    section = doc.sections[0]
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "宋体"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.1
    normal.paragraph_format.space_after = Pt(6)

    for style_name, size, color, before, after in [
        ("Heading 1", 16, "2E74B5", 16, 8),
        ("Heading 2", 13, "2E74B5", 12, 6),
        ("Heading 3", 12, "1F4D78", 8, 4),
    ]:
        style = styles[style_name]
        style.font.name = "宋体"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)


def create_chart():
    for font_path in CHINESE_FONT_PATHS:
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
            plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=str(font_path)).get_name()]
            break
    plt.rcParams["axes.unicode_minus"] = False
    labels = [row[0] for row in RESULTS]
    f1 = [row[6] for row in RESULTS]
    colors = ["#7A9CC6"] * 4 + ["#4F8A8B"] * 2 + ["#D8894C"] + ["#9A8C98"] * 2
    plt.figure(figsize=(10, 5.4))
    bars = plt.barh(labels, f1, color=colors)
    plt.xlim(0.6, 1.0)
    plt.xlabel("Macro-F1")
    plt.title("不同文本分类方法的 Macro-F1 对比")
    plt.grid(axis="x", alpha=0.25)
    for bar, value in zip(bars, f1):
        plt.text(value + 0.004, bar.get_y() + bar.get_height() / 2, f"{value:.4f}", va="center", fontsize=9)
    plt.tight_layout()
    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(CHART_PATH, dpi=180)
    plt.close()


def build_docx():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    create_chart()

    doc = Document()
    format_document(doc)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("文本分类综合实验研究")
    run.bold = True
    run.font.name = "宋体"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run.font.size = Pt(22)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_run = subtitle.add_run("基于传统机器学习、深度神经网络、BERT 与 Qwen 大模型的对比分析")
    sub_run.font.name = "宋体"
    sub_run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    sub_run.font.size = Pt(12)
    sub_run.font.color.rgb = RGBColor(89, 89, 89)

    doc.add_paragraph()
    add_paragraph(
        doc,
        "摘要：本文围绕中文新闻文本分类任务，基于 cnews 中文新闻语料构建了多组分类实验。实验一采用 TF-IDF 与 TextRank 两种关键词特征提取方法，并结合朴素贝叶斯和决策树分类器，分析传统特征工程方法在文本分类中的表现。实验二采用 TextCNN 与 BiLSTM 两类深度神经网络模型，比较局部 n-gram 特征建模与序列建模对分类效果的影响。实验三采用 BERT-base-Chinese 进行预训练模型微调，并进一步扩展使用 Qwen2.5-1.5B-Instruct，分别考察零样本提示分类与 LoRA 少样本微调的效果。实验结果表明，BERT 在全量测试集上取得最高 Macro-F1 值 0.9649；TextCNN 在深度学习模型中表现较好，Macro-F1 为 0.9521；Qwen2.5-1.5B 经过 LoRA 少样本微调后，在每类 100 条训练样本条件下达到 0.9390 的 Macro-F1，体现出大模型在少样本场景下的适配能力。",
    )
    add_paragraph(doc, "关键词：文本分类；TF-IDF；TextRank；TextCNN；BiLSTM；BERT；Qwen；LoRA")

    doc.add_heading("1 引言", level=1)
    add_paragraph(
        doc,
        "文本分类是自然语言处理中的基础任务，其目标是根据文本内容自动判断文本所属类别。该任务广泛应用于新闻分类、舆情分析、垃圾信息过滤、问答系统和推荐系统等场景。由于中文文本存在词边界不显式、语义表达灵活、类别关键词分布差异较大等特点，中文文本分类通常需要结合分词、特征提取、分类模型和评价指标进行系统设计。",
    )
    add_paragraph(
        doc,
        "本文以中文新闻分类为实验对象，按照由浅入深的技术路线展开研究：首先使用传统机器学习方法，分析 TF-IDF、TextRank 与朴素贝叶斯、决策树之间的组合效果；其次使用 TextCNN 和 BiLSTM 进行深度神经网络分类；最后使用 BERT 预训练模型进行微调，并扩展尝试 Qwen2.5-1.5B 大语言模型的零样本分类和 LoRA 微调。通过多类模型的统一评价，本文比较不同方法在中文新闻分类任务中的准确率、精确率、召回率和 F1 值，并结合 P-R 曲线与 ROC 曲线进行综合分析。",
    )

    doc.add_heading("2 数据集与实验任务", level=1)
    add_paragraph(
        doc,
        "本文采用 cnews 中文新闻分类数据集，数据位于项目目录“文本分类（新闻语料）”下。数据集包含训练集、验证集和测试集，文本类别包括体育、娱乐、家居、房产、教育、时尚、时政、游戏、科技、财经，共 10 个类别。",
    )
    add_table(
        doc,
        ["数据文件", "用途", "样本数量", "说明"],
        [
            ["cnews.train.txt", "训练集", "50000", "用于传统模型、深度模型、BERT 及 Qwen LoRA 训练"],
            ["cnews.val.txt", "验证集", "5000", "用于深度模型、BERT 和 Qwen LoRA 选择模型"],
            ["cnews.test.txt", "测试集", "10000", "用于全量模型最终评价"],
        ],
        widths=[Cm(4), Cm(3), Cm(3), Cm(8)],
    )
    add_paragraph(
        doc,
        "实验评价采用 Accuracy、Macro Precision、Macro Recall、Macro-F1、Weighted-F1 等指标。由于数据集类别较为均衡，Accuracy 与 Macro-F1 均具有较强参考价值；其中 Macro-F1 能更直接体现模型在各类别上的平均分类能力。",
    )

    doc.add_heading("3 方法设计", level=1)
    doc.add_heading("3.1 传统机器学习方法", level=2)
    add_paragraph(
        doc,
        "传统文本分类方法通常包括文本预处理、特征提取和分类器训练三个步骤。本文首先对中文文本进行分词，再分别采用 TF-IDF 与 TextRank 提取文本特征。",
    )
    add_bullet_list(
        doc,
        [
            "TF-IDF 通过词频和逆文档频率衡量词项对文档的重要性，适合提取类别区分度较高的关键词。",
            "TextRank 将文本中的词语视为图节点，通过词语共现关系构建图结构，并利用迭代排序提取关键词。",
            "朴素贝叶斯基于条件独立假设进行概率分类，训练速度快，适合高维稀疏文本特征。",
            "决策树通过特征划分构建树形判别结构，具有较强可解释性，但在高维文本特征下容易受稀疏性影响。",
        ],
    )

    doc.add_heading("3.2 深度神经网络方法", level=2)
    add_paragraph(
        doc,
        "深度神经网络方法不再完全依赖人工设计的关键词特征，而是通过词向量和神经网络结构自动学习文本表示。本文实现了 TextCNN 与 BiLSTM 两种模型。",
    )
    add_bullet_list(
        doc,
        [
            "TextCNN 使用多尺度卷积核提取局部 n-gram 特征，能够较好捕获新闻文本中的关键词组和局部语义模式。",
            "BiLSTM 从正向和反向两个方向建模文本序列，能够利用上下文顺序信息，但训练速度相对较慢，对样本长度和超参数较敏感。",
        ],
    )

    doc.add_heading("3.3 预训练模型与大模型方法", level=2)
    add_paragraph(
        doc,
        "预训练语言模型通过大规模语料学习通用语言表示，再在下游任务上微调。本文采用 BERT-base-Chinese 进行中文新闻分类微调，同时扩展尝试 Qwen2.5-1.5B-Instruct。",
    )
    add_bullet_list(
        doc,
        [
            "BERT 分类实验将文本输入预训练编码器，并在顶部加入分类层，通过训练集和验证集完成监督微调。",
            "Qwen 零样本分类不更新模型参数，而是通过提示词要求模型在 10 个类别中直接输出新闻类别。",
            "Qwen LoRA 微调冻结大部分原模型参数，仅训练少量低秩适配参数和分类层，从而降低 8GB 显存环境下的大模型微调成本。",
        ],
    )

    doc.add_heading("4 实验设置", level=1)
    add_paragraph(
        doc,
        "实验环境为 Windows + Python，深度学习模型使用 PyTorch，传统模型使用 scikit-learn，中文分词使用 jieba。GPU 为 NVIDIA GeForce RTX 4060 Laptop GPU，显存约 8GB。传统机器学习、TextCNN、BiLSTM 与 BERT 均在全量 cnews 数据集上完成训练和测试。Qwen 作为扩展实验，由于全量大模型训练耗时较长，采用抽样实验进行验证。",
    )
    add_table(
        doc,
        ["实验类型", "模型或方法", "数据规模", "输出目录"],
        [
            ["传统机器学习", "TF-IDF/TextRank + 贝叶斯/决策树", "train 50000, test 10000", "outputs/traditional_full"],
            ["深度学习", "TextCNN", "train 50000, val 5000, test 10000", "outputs/textcnn_full"],
            ["深度学习", "BiLSTM", "train 50000, val 5000, test 10000", "outputs/bilstm_full"],
            ["预训练模型", "BERT-base-Chinese", "train 50000, val 5000, test 10000", "outputs/bert_bert-base-chinese_full"],
            ["大模型扩展", "Qwen 零样本", "test 20/class", "outputs/qwen_zero_shot_...sample_20_test"],
            ["大模型扩展", "Qwen LoRA", "train 100/class, val 50/class, test 100/class", "outputs/qwen_lora_...sample_100_train_50_val_100_test"],
        ],
        widths=[Cm(3), Cm(4.4), Cm(5), Cm(6)],
    )

    doc.add_heading("5 实验结果与分析", level=1)
    doc.add_heading("5.1 总体结果", level=2)
    add_paragraph(doc, "各模型在测试集或抽样测试集上的主要评价结果如表 3 所示。")
    result_rows = []
    for method, category, scale, acc, precision, recall, f1 in RESULTS:
        result_rows.append([method, category, scale, f"{acc:.4f}", f"{precision:.4f}", f"{recall:.4f}", f"{f1:.4f}"])
    add_table(
        doc,
        ["方法", "类型", "数据规模", "Accuracy", "Macro-P", "Macro-R", "Macro-F1"],
        result_rows,
        widths=[Cm(4.2), Cm(3), Cm(3.2), Cm(2.2), Cm(2.2), Cm(2.2), Cm(2.2)],
    )
    add_paragraph(doc, "图 1 展示了不同方法的 Macro-F1 对比。")
    doc.add_picture(str(CHART_PATH), width=Inches(6.2))
    caption = doc.add_paragraph("图 1 不同文本分类方法的 Macro-F1 对比")
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("5.2 传统机器学习结果分析", level=2)
    add_paragraph(
        doc,
        "传统方法中，TF-IDF + 朴素贝叶斯取得最佳效果，Accuracy 为 0.9132，Macro-F1 为 0.9082；TextRank + 朴素贝叶斯的 Macro-F1 为 0.9013，略低于 TF-IDF。该结果说明在新闻分类任务中，类别关键词与词频统计具有较强判别能力，TF-IDF 能够较好地保留全局区分信息。",
    )
    add_paragraph(
        doc,
        "决策树模型整体弱于朴素贝叶斯，其中 TextRank + 决策树的 Macro-F1 仅为 0.8173。这与文本特征高维稀疏的特点有关，决策树在特征空间划分时容易受到局部特征和噪声影响，而朴素贝叶斯更适合处理词袋特征下的概率分类。",
    )

    doc.add_heading("5.3 深度神经网络结果分析", level=2)
    add_paragraph(
        doc,
        "TextCNN 在全量测试集上取得 Accuracy 0.9525、Macro-F1 0.9521，明显优于传统方法和 BiLSTM。新闻文本的类别判断往往依赖若干关键词或短语组合，TextCNN 的卷积结构能够有效捕获这些局部语义模式。",
    )
    add_paragraph(
        doc,
        "BiLSTM 的 Accuracy 为 0.9063，Macro-F1 为 0.9045，低于 TextCNN。BiLSTM 能够建模序列上下文，但在本实验设置下，长文本截断、训练轮数和模型容量可能限制了其表现。相比之下，TextCNN 对新闻分类中的局部关键词更加敏感，因此效果更稳定。",
    )

    doc.add_heading("5.4 BERT 结果分析", level=2)
    add_paragraph(
        doc,
        "BERT-base-Chinese 在全量测试集上取得 Accuracy 0.9651、Macro-F1 0.9649，是本实验全量结果中表现最好的方法。其原因在于 BERT 通过大规模中文语料预训练获得了较强的上下文语义表示能力，并能在微调过程中适配新闻分类任务。",
    )
    add_paragraph(
        doc,
        "从验证集训练过程看，BERT 第 2 轮验证 Macro-F1 达到 0.9728，第 3 轮下降到 0.9646，说明继续训练会出现一定过拟合趋势。因此实验保存验证集表现最优的模型用于测试，保证最终结果具有较好的泛化性。",
    )

    doc.add_heading("5.5 Qwen 大模型扩展实验分析", level=2)
    add_paragraph(
        doc,
        "Qwen2.5-1.5B-Instruct 零样本分类在每类 20 条测试样本上取得 Accuracy 0.7000、Macro-F1 0.6685。该结果说明大语言模型无需训练即可依据提示词完成一定程度的类别判断，但输出稳定性和类别边界把握仍弱于监督学习方法。",
    )
    add_paragraph(
        doc,
        "Qwen LoRA 微调在每类仅 100 条训练样本的条件下，测试 Accuracy 和 Macro-F1 均达到 0.9390，显著高于零样本分类。这说明 LoRA 能够以较低显存和较小训练代价将大模型适配到具体分类任务。与 BERT 全量微调相比，Qwen LoRA 的训练数据规模更小，结果略低但具有少样本优势。",
    )
    add_paragraph(
        doc,
        "需要说明的是，Qwen 零样本输出的是文本类别，而非严格的类别概率，因此其 P-R 曲线和 ROC 曲线使用硬标签近似绘制；Qwen LoRA 和其他监督模型则可基于分类概率绘制曲线，评价更规范。",
    )

    doc.add_heading("6 P-R 曲线与 ROC 曲线说明", level=1)
    add_paragraph(
        doc,
        "本实验对各类监督模型均保存了 P-R 曲线和 ROC 曲线。P-R 曲线以 Recall 为横轴、Precision 为纵轴，适合观察模型在不同阈值下查准率与查全率之间的关系；ROC 曲线以假正例率为横轴、真正例率为纵轴，能够反映模型区分正负样本的整体能力。对于多分类任务，本文采用 one-vs-rest 的方式进行微平均计算。",
    )
    add_paragraph(
        doc,
        "从实验指标看，Macro-F1 较高的方法，其 P-R 曲线和 ROC 曲线通常也更靠近理想区域。BERT 和 TextCNN 的曲线表现较优，说明二者对各类别均具有较强区分能力；传统方法中朴素贝叶斯优于决策树，Qwen LoRA 明显优于 Qwen 零样本分类。",
    )

    doc.add_heading("7 结论", level=1)
    add_paragraph(
        doc,
        "本文围绕中文新闻文本分类任务，依次实现并比较了传统机器学习、深度神经网络、预训练模型和大语言模型扩展方法。实验结果表明：",
    )
    add_numbered_list(
        doc,
        [
            "在传统机器学习方法中，TF-IDF + 朴素贝叶斯表现最好，说明统计特征在新闻分类中仍具有较强有效性。",
            "在深度神经网络中，TextCNN 优于 BiLSTM，说明局部关键词和短语模式对新闻类别判断非常关键。",
            "BERT-base-Chinese 全量微调取得最佳总体效果，证明预训练语言模型能够显著提升中文文本分类性能。",
            "Qwen 零样本分类能够在不训练的情况下完成一定程度的分类，但效果不如监督微调方法。",
            "Qwen LoRA 微调在少样本条件下取得较高分类效果，体现出大模型参数高效微调的应用价值。",
        ],
    )
    add_paragraph(
        doc,
        "总体而言，若追求稳定的全量分类效果，BERT 是本实验中最优选择；若考虑少样本学习和大模型能力展示，Qwen LoRA 具有较好的扩展意义。后续工作可进一步尝试更大规模的 Qwen LoRA 训练、QLoRA 量化微调以及更细粒度的提示词优化。",
    )

    doc.add_heading("参考文献", level=1)
    refs = [
        "Manning C. D., Raghavan P., Schütze H. Introduction to Information Retrieval. Cambridge University Press, 2008.",
        "Mihalcea R., Tarau P. TextRank: Bringing Order into Text. Proceedings of EMNLP, 2004.",
        "Kim Y. Convolutional Neural Networks for Sentence Classification. Proceedings of EMNLP, 2014.",
        "Hochreiter S., Schmidhuber J. Long Short-Term Memory. Neural Computation, 1997.",
        "Devlin J., Chang M. W., Lee K., Toutanova K. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL, 2019.",
        "Hu E. J. et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR, 2022.",
        "Qwen Team. Qwen2.5 Technical Report and Model Cards. https://huggingface.co/Qwen",
        "scikit-learn Developers. scikit-learn documentation. https://scikit-learn.org/",
        "Hugging Face. Transformers documentation. https://huggingface.co/docs/transformers/",
    ]
    add_numbered_list(doc, refs)

    doc.save(DOCX_PATH)
    print(DOCX_PATH)


if __name__ == "__main__":
    build_docx()
