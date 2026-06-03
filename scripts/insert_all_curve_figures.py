from copy import deepcopy
from datetime import datetime
from pathlib import Path
import shutil

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPER_PATH = PROJECT_ROOT / "outputs" / "paper" / "文本分类综合论文.docx"


MISSING_FIGURES = [
    (
        PROJECT_ROOT / "outputs" / "traditional_full" / "figures" / "tfidf_naive_bayes_pr_curve.png",
        "图8 TF-IDF + 朴素贝叶斯模型 P-R 曲线",
    ),
    (
        PROJECT_ROOT / "outputs" / "traditional_full" / "figures" / "tfidf_naive_bayes_roc_curve.png",
        "图9 TF-IDF + 朴素贝叶斯模型 ROC 曲线",
    ),
    (
        PROJECT_ROOT / "outputs" / "traditional_full" / "figures" / "textrank_naive_bayes_pr_curve.png",
        "图10 TextRank + 朴素贝叶斯模型 P-R 曲线",
    ),
    (
        PROJECT_ROOT / "outputs" / "traditional_full" / "figures" / "textrank_naive_bayes_roc_curve.png",
        "图11 TextRank + 朴素贝叶斯模型 ROC 曲线",
    ),
    (
        PROJECT_ROOT / "outputs" / "traditional_full" / "figures" / "tfidf_decision_tree_pr_curve.png",
        "图12 TF-IDF + 决策树模型 P-R 曲线",
    ),
    (
        PROJECT_ROOT / "outputs" / "traditional_full" / "figures" / "tfidf_decision_tree_roc_curve.png",
        "图13 TF-IDF + 决策树模型 ROC 曲线",
    ),
    (
        PROJECT_ROOT / "outputs" / "traditional_full" / "figures" / "textrank_decision_tree_pr_curve.png",
        "图14 TextRank + 决策树模型 P-R 曲线",
    ),
    (
        PROJECT_ROOT / "outputs" / "traditional_full" / "figures" / "textrank_decision_tree_roc_curve.png",
        "图15 TextRank + 决策树模型 ROC 曲线",
    ),
    (
        PROJECT_ROOT / "outputs" / "bilstm_full" / "figures" / "bilstm_pr_curve.png",
        "图16 BiLSTM 模型 P-R 曲线",
    ),
    (
        PROJECT_ROOT / "outputs" / "bilstm_full" / "figures" / "bilstm_roc_curve.png",
        "图17 BiLSTM 模型 ROC 曲线",
    ),
    (
        PROJECT_ROOT
        / "outputs"
        / "qwen_zero_shot_Qwen_Qwen2.5-1.5B-Instruct_sample_20_test"
        / "figures"
        / "qwen_zero_shot_pr_curve.png",
        "图18 Qwen 零样本分类 P-R 曲线",
    ),
    (
        PROJECT_ROOT
        / "outputs"
        / "qwen_zero_shot_Qwen_Qwen2.5-1.5B-Instruct_sample_20_test"
        / "figures"
        / "qwen_zero_shot_roc_curve.png",
        "图19 Qwen 零样本分类 ROC 曲线",
    ),
]


def insert_paragraph_after(paragraph, text=None):
    new_p = deepcopy(paragraph._p)
    for child in list(new_p):
        new_p.remove(child)
    paragraph._p.addnext(new_p)
    inserted = Paragraph(new_p, paragraph._parent)
    if text:
        inserted.add_run(text)
    return inserted


def set_caption_style(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in paragraph.runs:
        run.font.name = "宋体"
        run.font.size = Pt(10)


def main():
    if not PAPER_PATH.exists():
        raise FileNotFoundError(PAPER_PATH)
    for figure_path, _ in MISSING_FIGURES:
        if not figure_path.exists():
            raise FileNotFoundError(figure_path)

    backup = PAPER_PATH.with_name(
        f"{PAPER_PATH.stem}_backup_before_all_curves_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
    )
    shutil.copy2(PAPER_PATH, backup)

    doc = Document(PAPER_PATH)
    if any("图19 Qwen 零样本分类 ROC 曲线" in paragraph.text for paragraph in doc.paragraphs):
        print("All curve figures already appear to be inserted; no changes made.")
        return

    cursor = None
    for paragraph in doc.paragraphs:
        if paragraph.text.strip() == "图7 Qwen LoRA 模型 ROC 曲线":
            cursor = paragraph
            break
    if cursor is None:
        raise RuntimeError("Could not find insertion point: 图7 Qwen LoRA 模型 ROC 曲线")

    note = insert_paragraph_after(
        cursor,
        "为完整对应实验要求，下面继续列出其余模型的 P-R 曲线和 ROC 曲线，包括四组传统机器学习方法、BiLSTM 以及 Qwen 零样本分类。"
        "其中 Qwen 零样本分类由文本标签输出构造硬标签曲线，主要用于补充展示。",
    )
    cursor = note

    for figure_path, caption in MISSING_FIGURES:
        pic_para = insert_paragraph_after(cursor)
        pic_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = pic_para.add_run()
        run.add_picture(str(figure_path), width=Inches(5.6))
        cursor = pic_para

        caption_para = insert_paragraph_after(cursor, caption)
        set_caption_style(caption_para)
        cursor = caption_para

    doc.save(PAPER_PATH)
    print(f"Updated: {PAPER_PATH}")
    print(f"Backup: {backup}")


if __name__ == "__main__":
    main()
