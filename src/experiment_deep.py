import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import jieba
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import LabelBinarizer, LabelEncoder
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "\u6587\u672c\u5206\u7c7b\uff08\u65b0\u95fb\u8bed\u6599\uff09"
RANDOM_SEED = 42
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def parse_args():
    parser = argparse.ArgumentParser(description="Deep neural text classification on cnews.")
    parser.add_argument("--model", choices=["textcnn", "bilstm"], default="textcnn")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-train-per-class", type=int, default=1000)
    parser.add_argument("--max-val-per-class", type=int, default=200)
    parser.add_argument("--max-test-per-class", type=int, default=300)
    parser.add_argument("--full-data", action="store_true")
    parser.add_argument("--vocab-size", type=int, default=50000)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--num-filters", type=int, default=128)
    parser.add_argument("--filter-sizes", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    if args.full_data:
        args.max_train_per_class = None
        args.max_val_per_class = None
        args.max_test_per_class = None
    if args.output_dir is None:
        args.output_dir = default_output_dir(args)
    return args


def default_output_dir(args):
    if args.full_data:
        suffix = "full"
    else:
        train_part = "all" if args.max_train_per_class is None else str(args.max_train_per_class)
        val_part = "all" if args.max_val_per_class is None else str(args.max_val_per_class)
        test_part = "all" if args.max_test_per_class is None else str(args.max_test_per_class)
        suffix = f"sample_{train_part}_train_{val_part}_val_{test_part}_test"
    return PROJECT_ROOT / "outputs" / f"{args.model}_{suffix}"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def is_valid_token(word):
    word = word.strip()
    if len(word) < 2:
        return False
    if re.fullmatch(r"\d+", word):
        return False
    if re.fullmatch(r"[A-Za-z]+", word):
        return len(word) > 2
    return bool(re.search(r"[\u4e00-\u9fffA-Za-z]", word))


def tokenize(text):
    return [word for word in jieba.lcut(text) if is_valid_token(word)]


def tokenize_texts(texts, desc):
    return [tokenize(text) for text in tqdm(texts, desc=desc, ncols=90)]


def build_vocab(tokenized_texts, vocab_size):
    counter = Counter()
    for tokens in tokenized_texts:
        counter.update(tokens)

    most_common = counter.most_common(max(0, vocab_size - 2))
    word2idx = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for word, _ in most_common:
        word2idx[word] = len(word2idx)
    return word2idx


def encode_tokens(tokens, word2idx, max_len):
    ids = [word2idx.get(token, 1) for token in tokens[:max_len]]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


class NewsDataset(Dataset):
    def __init__(self, tokenized_texts, labels, word2idx, max_len):
        self.x = torch.tensor(
            [encode_tokens(tokens, word2idx, max_len) for tokens in tokenized_texts],
            dtype=torch.long,
        )
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class TextCNN(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding_dim, num_filters, filter_sizes, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=embedding_dim,
                    out_channels=num_filters,
                    kernel_size=filter_size,
                )
                for filter_size in filter_sizes
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)

    def forward(self, x):
        embedded = self.embedding(x).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            feature = torch.relu(conv(embedded))
            pooled.append(torch.max(feature, dim=2).values)
        features = torch.cat(pooled, dim=1)
        return self.fc(self.dropout(features))


class BiLSTM(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding_dim, hidden_size, num_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        _, (hidden, _) = self.lstm(embedded)
        forward_last = hidden[-2]
        backward_last = hidden[-1]
        features = torch.cat([forward_last, backward_last], dim=1)
        return self.fc(self.dropout(features))


def choose_device(device_arg):
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    for x, y in tqdm(loader, desc="train", ncols=90, leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_samples += y.size(0)
    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_labels = []
    all_probs = []
    for x, y in tqdm(loader, desc="eval", ncols=90, leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        probs = torch.softmax(logits, dim=1)

        total_loss += loss.item() * y.size(0)
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total_samples += y.size(0)
        all_labels.extend(y.cpu().numpy().tolist())
        all_probs.append(probs.cpu().numpy())

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "labels": np.array(all_labels),
        "probs": np.vstack(all_probs),
    }


def plot_curves(y_true, y_score, figure_dir, experiment_name):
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


def ensure_output_dirs(output_dir):
    for subdir in ("reports", "figures", "models"):
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)


def save_config(args, device, vocab_size, class_names):
    config = {
        "model": args.model,
        "data_dir": str(args.data_dir),
        "output_dir": str(args.output_dir),
        "max_train_per_class": args.max_train_per_class,
        "max_val_per_class": args.max_val_per_class,
        "max_test_per_class": args.max_test_per_class,
        "vocab_size": vocab_size,
        "max_len": args.max_len,
        "embedding_dim": args.embedding_dim,
        "num_filters": args.num_filters,
        "filter_sizes": args.filter_sizes,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "patience": args.patience,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "random_seed": RANDOM_SEED,
        "classes": list(class_names),
    }
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def save_training_history(history, output_dir):
    df = pd.DataFrame(history)
    df.to_csv(output_dir / "training_history.csv", index=False, encoding="utf-8-sig")
    with (output_dir / "training_history.md").open("w", encoding="utf-8") as f:
        f.write(dataframe_to_markdown(df))
        f.write("\n")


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


def main():
    args = parse_args()
    set_seed(RANDOM_SEED)
    ensure_output_dirs(args.output_dir)
    device = choose_device(args.device)
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_texts, train_labels = read_cnews_file(
        args.data_dir / "cnews.train.txt", args.max_train_per_class
    )
    val_texts, val_labels = read_cnews_file(args.data_dir / "cnews.val.txt", args.max_val_per_class)
    test_texts, test_labels = read_cnews_file(
        args.data_dir / "cnews.test.txt", args.max_test_per_class
    )
    print(
        f"Train samples: {len(train_texts)}, val samples: {len(val_texts)}, "
        f"test samples: {len(test_texts)}"
    )

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_labels)
    y_val = label_encoder.transform(val_labels)
    y_test = label_encoder.transform(test_labels)
    class_names = list(label_encoder.classes_)

    train_tokens = tokenize_texts(train_texts, "tokenize train")
    val_tokens = tokenize_texts(val_texts, "tokenize val")
    test_tokens = tokenize_texts(test_texts, "tokenize test")
    word2idx = build_vocab(train_tokens, args.vocab_size)
    print(f"Vocabulary size: {len(word2idx)}")
    save_config(args, device, len(word2idx), class_names)

    train_dataset = NewsDataset(train_tokens, y_train, word2idx, args.max_len)
    val_dataset = NewsDataset(val_tokens, y_val, word2idx, args.max_len)
    test_dataset = NewsDataset(test_tokens, y_test, word2idx, args.max_len)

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
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    if args.model == "textcnn":
        model = TextCNN(
            vocab_size=len(word2idx),
            num_classes=len(class_names),
            embedding_dim=args.embedding_dim,
            num_filters=args.num_filters,
            filter_sizes=args.filter_sizes,
            dropout=args.dropout,
        )
    else:
        model = BiLSTM(
            vocab_size=len(word2idx),
            num_classes=len(class_names),
            embedding_dim=args.embedding_dim,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
        )
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    best_model_path = args.output_dir / "models" / f"{args.model}_best.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_result = evaluate_loader(model, val_loader, criterion, device)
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
            torch.save(model.state_dict(), best_model_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}.")
                break

    save_training_history(history, args.output_dir)

    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    test_result = evaluate_loader(model, test_loader, criterion, device)
    y_pred = test_result["probs"].argmax(axis=1)
    save_test_report(
        test_result["labels"],
        y_pred,
        test_result["probs"],
        class_names,
        args.output_dir,
        args.model,
    )

    print(
        f"Test accuracy={accuracy_score(test_result['labels'], y_pred):.4f}. "
        f"Results saved to: {args.output_dir}"
    )


if __name__ == "__main__":
    main()
