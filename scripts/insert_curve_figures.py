from copy import deepcopy
from datetime import datetime
from pathlib import Path
import shutil

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPER_PATH = PROJECT_ROOT / "outputs" / "paper" / "文本分类综合论文.docx"

FIGURES = [
    (
        PROJECT_ROOT / "outputs" / "bert_bert-base-chinese_full" / "figures" / "bert_pr_curve.png",
        "图2 BERT 模型 P-R 曲线",
    ),
    (
        PROJECT_ROOT / "outputs" / "bert_bert-base-chinese_full" / "figures" / "bert_roc_curve.png",
        "图3 BERT 模型 ROC 曲线",
    ),
    (
        PROJECT_ROOT / "outputs" / "textcnn_full" / "figures" / "textcnn_pr_curve.png",
        "图4 TextCNN 模型 P-R 曲线",
    ),
    (
        PROJECT_ROOT / "outputs" / "textcnn_full" / "figures" / "textcnn_roc_curve.png",
        "图5 TextCNN 模型 ROC 曲线",
    ),
    (
        PROJECT_ROOT
        / "outputs"
        / "qwen_lora_Qwen_Qwen2.5-1.5B-Instruct_sample_100_train_50_val_100_test"
        / "figures"
        / "qwen_lora_pr_curve.png",
        "图6 Qwen LoRA 模型 P-R 曲线",
    ),
    (
        PROJECT_ROOT
        / "outputs"
        / "qwen_lora_Qwen_Qwen2.5-1.5B-Instruct_sample_100_train_50_val_100_test"
        / "figures"
        / "qwen_lora_roc_curve.png",
        "图7 Qwen LoRA 模型 ROC 曲线",
    ),
]


def insert_paragraph_after(paragraph, text=None):
    new_p = deepcopy(paragraph._p)
    for child in list(new_p):
        new_p.remove(child)
    paragraph._p.addnext(new_p)
    new_para = paragraph._parent.paragraphs[-1]
    # python-docx's paragraph list is not live in insertion order here; wrap manually.
    from docx.text.paragraph import Paragraph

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
    for path, _ in FIGURES:
        if not path.exists():
            raise FileNotFoundError(path)

    backup = PAPER_PATH.with_name(
        f"{PAPER_PATH.stem}_backup_before_curves_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
    )
    shutil.copy2(PAPER_PATH, backup)

    doc = Document(PAPER_PATH)
    if any("图2 BERT 模型 P-R 曲线" in paragraph.text for paragraph in doc.paragraphs):
        print("Curve figures already appear to be inserted; no changes made.")
        return

    target = None
    for paragraph in doc.paragraphs:
        if "P-R 曲线与 ROC 曲线说明" in paragraph.text:
            target = paragraph
            break
    if target is None:
        raise RuntimeError("Could not find section heading: P-R 曲线与 ROC 曲线说明")

    cursor = target
    intro = insert_paragraph_after(
        cursor,
        "为直观展示代表性模型在不同阈值下的分类性能，本文选取 BERT、TextCNN 与 Qwen LoRA 三种模型绘制 P-R 曲线和 ROC 曲线。"
        "其中，BERT 代表预训练模型，TextCNN 代表深度神经网络模型，Qwen LoRA 代表大模型参数高效微调方法。",
    )
    cursor = intro

    for figure_path, caption in FIGURES:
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
