import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import LabelBinarizer, LabelEncoder
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "文本分类（新闻语料）"
QWEN_INSTRUCT = "Qwen/Qwen2.5-1.5B-Instruct"
QWEN_BASE = "Qwen/Qwen2.5-1.5B"
RANDOM_SEED = 42

os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "models" / "huggingface_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args():
    parser = argparse.ArgumentParser(description="Qwen zero-shot and LoRA text classification.")
    parser.add_argument("--mode", choices=["zero_shot", "lora"], default="zero_shot")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--full-data", action="store_true")
    parser.add_argument("--max-train-per-class", type=int, default=100)
    parser.add_argument("--max-val-per-class", type=int, default=50)
    parser.add_argument("--max-test-per-class", type=int, default=100)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--patience", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    if args.model_name is None:
        args.model_name = QWEN_INSTRUCT
    if args.mode == "zero_shot":
        args.max_train_per_class = 0
        args.max_val_per_class = 0
    if args.full_data:
        args.max_train_per_class = None
        args.max_val_per_class = None
        args.max_test_per_class = None
    if args.output_dir is None:
        args.output_dir = default_output_dir(args)
    return args


def default_output_dir(args):
    model_tag = args.model_name.replace("/", "_").replace("\\", "_")
    if args.full_data:
        suffix = "full"
    elif args.mode == "zero_shot":
        test_part = "all" if args.max_test_per_class is None else str(args.max_test_per_class)
        suffix = f"sample_{test_part}_test"
    else:
        train_part = "all" if args.max_train_per_class is None else str(args.max_train_per_class)
        val_part = "all" if args.max_val_per_class is None else str(args.max_val_per_class)
        test_part = "all" if args.max_test_per_class is None else str(args.max_test_per_class)
        suffix = f"sample_{train_part}_train_{val_part}_val_{test_part}_test"
    return PROJECT_ROOT / "outputs" / f"qwen_{args.mode}_{model_tag}_{suffix}"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(device_arg):
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def model_dtype(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device.type == "cuda":
        return torch.float16
    return torch.float32


def clear_broken_local_proxy():
    broken_proxy = "http://127.0.0.1:9"
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "GIT_HTTP_PROXY", "GIT_HTTPS_PROXY"):
        if os.environ.get(name) == broken_proxy:
            os.environ[name] = ""


def read_cnews_file(path, max_per_class=None, seed=RANDOM_SEED):
    rows_by_label = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            label, text = line.split("\t", 1)
            rows_by_label[label].append(text)

    rng = random.Random(seed)
    texts = []
    labels = []
    for label in sorted(rows_by_label):
        items = rows_by_label[label]
        if max_per_class is not None and len(items) > max_per_class:
            items = rng.sample(items, max_per_class)
        texts.extend(items)
        labels.extend([label] * len(items))
    return texts, labels


def ensure_output_dirs(output_dir):
    for subdir in ("reports", "figures", "models", "predictions"):
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)


def dataframe_to_markdown(df):
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        values = []
        for header in headers:
            value = row[header]
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def save_config(args, device, class_names):
    config = {
        "mode": args.mode,
        "model_name": args.model_name,
        "data_dir": str(args.data_dir),
        "output_dir": str(args.output_dir),
        "max_train_per_class": args.max_train_per_class,
        "max_val_per_class": args.max_val_per_class,
        "max_test_per_class": args.max_test_per_class,
        "max_len": args.max_len,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "patience": args.patience,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "local_files_only": args.local_files_only,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "random_seed": RANDOM_SEED,
        "classes": list(class_names),
    }
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def plot_curves(y_true, y_score, figure_dir, experiment_name):
    y_score = np.nan_to_num(y_score, nan=0.0, posinf=1.0, neginf=0.0)
    lb = LabelBinarizer()
    y_bin = lb.fit_transform(y_true)

    precision, recall, _ = precision_recall_curve(y_bin.ravel(), y_score.ravel())
    pr_auc = auc(recall, precision)
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, label=f"micro-average PR (AUC = {pr_auc:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"P-R Curve: {experiment_name}")
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(figure_dir / f"{experiment_name}_pr_curve.png", dpi=180)
    plt.close()

    fpr, tpr, _ = roc_curve(y_bin.ravel(), y_score.ravel())
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"micro-average ROC (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve: {experiment_name}")
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(figure_dir / f"{experiment_name}_roc_curve.png", dpi=180)
    plt.close()


def save_confusion_matrix(y_true, y_pred, class_names, output_dir, experiment_name):
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    df = pd.DataFrame(matrix, index=class_names, columns=class_names)
    df.to_csv(output_dir / "reports" / f"{experiment_name}_confusion_matrix.csv", encoding="utf-8-sig")

    plt.figure(figsize=(8, 7))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.title(f"Confusion Matrix: {experiment_name}")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(output_dir / "figures" / f"{experiment_name}_confusion_matrix.png", dpi=180)
    plt.close()


def save_test_report(y_true, y_pred, y_score, class_names, output_dir, experiment_name):
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0,
    )
    (output_dir / "reports" / f"{experiment_name}_classification_report.txt").write_text(
        report_text, encoding="utf-8"
    )
    with (output_dir / "reports" / f"{experiment_name}_classification_report.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)

    summary = pd.DataFrame(
        [
            {
                "experiment": experiment_name,
                "accuracy": accuracy_score(y_true, y_pred),
                "macro_precision": report_dict["macro avg"]["precision"],
                "macro_recall": report_dict["macro avg"]["recall"],
                "macro_f1": report_dict["macro avg"]["f1-score"],
                "weighted_precision": report_dict["weighted avg"]["precision"],
                "weighted_recall": report_dict["weighted avg"]["recall"],
                "weighted_f1": report_dict["weighted avg"]["f1-score"],
            }
        ]
    )
    summary.to_csv(output_dir / "summary.csv", index=False, encoding="utf-8-sig")
    with (output_dir / "summary.md").open("w", encoding="utf-8") as f:
        f.write(dataframe_to_markdown(summary))
        f.write("\n")

    plot_curves(y_true, y_score, output_dir / "figures", experiment_name)
    save_confusion_matrix(y_true, y_pred, class_names, output_dir, experiment_name)


def hard_label_scores(y_pred, num_classes):
    scores = np.zeros((len(y_pred), num_classes), dtype=np.float32)
    for i, label_id in enumerate(y_pred):
        scores[i, label_id] = 1.0
    return scores


def build_prompt(text, class_names):
    class_text = "、".join(class_names)
    return (
        f"请判断下面新闻文本属于哪个类别。类别只能从以下列表中选择：{class_text}。\n"
        f"新闻文本：{text}\n"
        "请只输出一个类别名称，不要输出解释。"
    )


def parse_generated_label(text, class_names):
    cleaned = text.strip().replace("类别：", "").replace("类别:", "")
    for label in class_names:
        if cleaned == label:
            return label
    for label in class_names:
        if label in cleaned:
            return label
    return None


def run_zero_shot(args, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _, all_labels = read_cnews_file(args.data_dir / "cnews.test.txt", max_per_class=1)
    class_names = sorted(set(all_labels))
    save_config(args, device, class_names)

    test_texts, test_labels = read_cnews_file(args.data_dir / "cnews.test.txt", args.max_test_per_class)
    label_encoder = LabelEncoder()
    y_true = label_encoder.fit_transform(test_labels)
    class_names = list(label_encoder.classes_)

    print(f"Loading Qwen zero-shot model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        local_files_only=args.local_files_only,
        trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=model_dtype(device),
        local_files_only=args.local_files_only,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    predictions = []
    raw_outputs = []
    unknown_count = 0
    for text in tqdm(test_texts, desc="zero-shot", ncols=90):
        prompt = build_prompt(text, class_names)
        messages = [
            {"role": "system", "content": "你是一个中文新闻分类助手。"},
            {"role": "user", "content": prompt},
        ]
        if hasattr(tokenizer, "apply_chat_template"):
            model_input = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            model_input = prompt
        encoded = tokenizer(model_input, return_tensors="pt").to(device)
        with torch.no_grad():
            generated_ids = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.temperature > 0,
                temperature=args.temperature if args.temperature > 0 else None,
                pad_token_id=tokenizer.eos_token_id,
            )
        output_ids = generated_ids[0][encoded["input_ids"].shape[1] :]
        output_text = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        raw_outputs.append(output_text)
        label = parse_generated_label(output_text, class_names)
        if label is None:
            unknown_count += 1
            label = class_names[0]
        predictions.append(label)

    y_pred = label_encoder.transform(predictions)
    y_score = hard_label_scores(y_pred, len(class_names))
    pred_df = pd.DataFrame(
        {
            "true_label": test_labels,
            "pred_label": predictions,
            "raw_output": raw_outputs,
            "text": test_texts,
        }
    )
    pred_df.to_csv(args.output_dir / "predictions" / "zero_shot_predictions.csv", index=False, encoding="utf-8-sig")

    with (args.output_dir / "reports" / "zero_shot_notes.txt").open("w", encoding="utf-8") as f:
        f.write("Zero-shot Qwen outputs labels as text, so curves use hard predicted-label indicators.\n")
        f.write(f"Unknown parsed outputs: {unknown_count}\n")

    save_test_report(y_true, y_pred, y_score, class_names, args.output_dir, "qwen_zero_shot")
    print(f"Test accuracy={accuracy_score(y_true, y_pred):.4f}. Results saved to: {args.output_dir}")


class QwenClassificationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        encoded = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def train_lora_epoch(model, loader, optimizer, device, accumulation_steps):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    optimizer.zero_grad()
    for step, batch in enumerate(tqdm(loader, desc="train", ncols=90, leave=False), start=1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss / accumulation_steps
        loss.backward()
        if step % accumulation_steps == 0 or step == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        logits = outputs.logits
        total_loss += outputs.loss.item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += labels.size(0)
    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate_lora(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_labels = []
    all_probs = []
    for batch in tqdm(loader, desc="eval", ncols=90, leave=False):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        probs = torch.softmax(outputs.logits.float(), dim=1)
        total_loss += outputs.loss.item() * labels.size(0)
        total_correct += (outputs.logits.argmax(dim=1) == labels).sum().item()
        total_samples += labels.size(0)
        all_labels.extend(labels.cpu().numpy().tolist())
        all_probs.append(probs.cpu().numpy())

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "labels": np.array(all_labels),
        "probs": np.vstack(all_probs),
    }


def save_training_history(history, output_dir):
    df = pd.DataFrame(history)
    df.to_csv(output_dir / "training_history.csv", index=False, encoding="utf-8-sig")
    with (output_dir / "training_history.md").open("w", encoding="utf-8") as f:
        f.write(dataframe_to_markdown(df))
        f.write("\n")


def run_lora(args, device):
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    train_texts, train_labels = read_cnews_file(
        args.data_dir / "cnews.train.txt", args.max_train_per_class
    )
    val_texts, val_labels = read_cnews_file(args.data_dir / "cnews.val.txt", args.max_val_per_class)
    test_texts, test_labels = read_cnews_file(args.data_dir / "cnews.test.txt", args.max_test_per_class)
    print(
        f"Train samples: {len(train_texts)}, val samples: {len(val_texts)}, "
        f"test samples: {len(test_texts)}"
    )

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_labels)
    y_val = label_encoder.transform(val_labels)
    y_test = label_encoder.transform(test_labels)
    class_names = list(label_encoder.classes_)
    save_config(args, device, class_names)

    print(f"Loading Qwen LoRA model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        local_files_only=args.local_files_only,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(class_names),
        id2label={i: label for i, label in enumerate(class_names)},
        label2id={label: i for i, label in enumerate(class_names)},
        torch_dtype=model_dtype(device),
        local_files_only=args.local_files_only,
        trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=["score"],
    )
    model = get_peft_model(model, lora_config).to(device)
    model.print_trainable_parameters()

    train_dataset = QwenClassificationDataset(train_texts, y_train, tokenizer, args.max_len)
    val_dataset = QwenClassificationDataset(val_texts, y_val, tokenizer, args.max_len)
    test_dataset = QwenClassificationDataset(test_texts, y_test, tokenizer, args.max_len)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_val_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    best_dir = args.output_dir / "models" / "qwen_lora_best"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_lora_epoch(
            model, train_loader, optimizer, device, args.gradient_accumulation_steps
        )
        val_result = evaluate_lora(model, val_loader, device)
        val_pred = val_result["probs"].argmax(axis=1)
        val_report = classification_report(
            val_result["labels"],
            val_pred,
            output_dict=True,
            zero_division=0,
        )
        val_macro_f1 = val_report["macro avg"]["f1-score"]
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_result["loss"],
            "val_accuracy": val_result["accuracy"],
            "val_macro_f1": val_macro_f1,
        }
        history.append(row)
        print(
            f"Epoch {epoch}/{args.epochs}: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"val_loss={val_result['loss']:.4f}, val_acc={val_result['accuracy']:.4f}, "
            f"val_macro_f1={val_macro_f1:.4f}"
        )
        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}.")
                break

    save_training_history(history, args.output_dir)
    test_result = evaluate_lora(model, test_loader, device)
    y_pred = test_result["probs"].argmax(axis=1)
    pd.DataFrame(
        {
            "true_label": [class_names[i] for i in test_result["labels"]],
            "pred_label": [class_names[i] for i in y_pred],
            "text": test_texts,
        }
    ).to_csv(args.output_dir / "predictions" / "lora_predictions.csv", index=False, encoding="utf-8-sig")
    save_test_report(
        test_result["labels"],
        y_pred,
        test_result["probs"],
        class_names,
        args.output_dir,
        "qwen_lora",
    )
    print(f"Test accuracy={accuracy_score(test_result['labels'], y_pred):.4f}. Results saved to: {args.output_dir}")


def main():
    args = parse_args()
    clear_broken_local_proxy()
    set_seed(RANDOM_SEED)
    ensure_output_dirs(args.output_dir)
    device = choose_device(args.device)
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    if args.mode == "zero_shot":
        run_zero_shot(args, device)
    else:
        run_lora(args, device)


if __name__ == "__main__":
    main()
