import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import jieba
import jieba.analyse
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    precision_recall_curve,
    roc_curve,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelBinarizer, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "文本分类（新闻语料）"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "traditional"
RANDOM_SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(description="Traditional text classification experiments on cnews.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. If omitted, it is named by the sample size automatically.",
    )
    parser.add_argument("--max-train-per-class", type=int, default=1000)
    parser.add_argument("--max-test-per-class", type=int, default=300)
    parser.add_argument(
        "--full-data",
        action="store_true",
        help="Use all cnews train and test samples, overriding max sample limits.",
    )
    parser.add_argument("--max-features", type=int, default=20000)
    parser.add_argument("--textrank-top-k", type=int, default=30)
    parser.add_argument("--decision-tree-max-depth", type=int, default=80)
    parser.add_argument("--run", choices=["all", "tfidf", "textrank"], default="all")
    args = parser.parse_args()
    if args.full_data:
        args.max_train_per_class = None
        args.max_test_per_class = None
    if args.output_dir is None:
        args.output_dir = default_output_dir(args)
    return args


def default_output_dir(args):
    if args.full_data:
        suffix = "full"
    else:
        train_part = "all" if args.max_train_per_class is None else str(args.max_train_per_class)
        test_part = "all" if args.max_test_per_class is None else str(args.max_test_per_class)
        suffix = f"sample_{train_part}_train_{test_part}_test"
    return PROJECT_ROOT / "outputs" / f"traditional_{suffix}"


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
    labels = []
    texts = []
    for label in sorted(rows_by_label):
        items = rows_by_label[label]
        if max_per_class is not None and len(items) > max_per_class:
            items = rng.sample(items, max_per_class)
        labels.extend([label] * len(items))
        texts.extend(items)
    return texts, labels


def chinese_tokenizer(text):
    words = jieba.lcut(text)
    return [w for w in words if is_valid_token(w)]


def is_valid_token(word):
    word = word.strip()
    if len(word) < 2:
        return False
    if re.fullmatch(r"\d+", word):
        return False
    if re.fullmatch(r"[A-Za-z]+", word):
        return len(word) > 2
    return bool(re.search(r"[\u4e00-\u9fffA-Za-z]", word))


def textrank_keywords(text, top_k):
    keywords = jieba.analyse.textrank(
        text,
        topK=top_k,
        withWeight=False,
        allowPOS=("n", "nr", "ns", "nt", "nz", "v", "vn", "a"),
    )
    return " ".join(w for w in keywords if is_valid_token(w))


def build_feature_sets(train_texts, test_texts, args):
    feature_sets = {}
    if args.run in ("all", "tfidf"):
        tfidf = TfidfVectorizer(
            tokenizer=chinese_tokenizer,
            token_pattern=None,
            max_features=args.max_features,
            min_df=2,
            max_df=0.9,
            sublinear_tf=True,
        )
        x_train = tfidf.fit_transform(train_texts)
        x_test = tfidf.transform(test_texts)
        feature_sets["tfidf"] = (x_train, x_test, tfidf)

    if args.run in ("all", "textrank"):
        print("Extracting TextRank keywords for training texts...")
        train_keywords = [
            textrank_keywords(text, args.textrank_top_k)
            for text in tqdm(train_texts, ncols=80)
        ]
        print("Extracting TextRank keywords for test texts...")
        test_keywords = [
            textrank_keywords(text, args.textrank_top_k)
            for text in tqdm(test_texts, ncols=80)
        ]
        count_vectorizer = CountVectorizer(
            max_features=args.max_features,
            min_df=2,
            max_df=0.9,
            binary=True,
            token_pattern=r"(?u)\b\w+\b",
        )
        x_train = count_vectorizer.fit_transform(train_keywords)
        x_test = count_vectorizer.transform(test_keywords)
        feature_sets["textrank"] = (x_train, x_test, count_vectorizer)
    return feature_sets


def get_classifiers(args):
    return {
        "naive_bayes": MultinomialNB(alpha=0.1),
        "decision_tree": DecisionTreeClassifier(
            max_depth=args.decision_tree_max_depth,
            min_samples_leaf=2,
            random_state=RANDOM_SEED,
        ),
    }


def evaluate_model(model, x_test, y_test, label_encoder, output_dir, experiment_name):
    y_pred = model.predict(x_test)
    y_score = model.predict_proba(x_test)
    class_names = list(label_encoder.classes_)

    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        zero_division=0,
    )

    report_path = output_dir / "reports" / f"{experiment_name}_classification_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    with (output_dir / "reports" / f"{experiment_name}_classification_report.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)

    plot_curves(y_test, y_score, class_names, output_dir / "figures", experiment_name)

    return {
        "experiment": experiment_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_precision": report_dict["macro avg"]["precision"],
        "macro_recall": report_dict["macro avg"]["recall"],
        "macro_f1": report_dict["macro avg"]["f1-score"],
        "weighted_precision": report_dict["weighted avg"]["precision"],
        "weighted_recall": report_dict["weighted avg"]["recall"],
        "weighted_f1": report_dict["weighted avg"]["f1-score"],
    }


def plot_curves(y_test, y_score, class_names, figure_dir, experiment_name):
    lb = LabelBinarizer()
    y_true = lb.fit_transform(y_test)
    if y_true.shape[1] == 1:
        return

    precision, recall, _ = precision_recall_curve(y_true.ravel(), y_score.ravel())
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

    fpr, tpr, _ = roc_curve(y_true.ravel(), y_score.ravel())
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


def save_summary(rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    summary_path = output_dir / "summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    with (output_dir / "summary.md").open("w", encoding="utf-8") as f:
        f.write(dataframe_to_markdown(summary))
        f.write("\n")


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


def save_config(args):
    config = {
        "data_dir": str(args.data_dir),
        "output_dir": str(args.output_dir),
        "max_train_per_class": args.max_train_per_class,
        "max_test_per_class": args.max_test_per_class,
        "max_features": args.max_features,
        "textrank_top_k": args.textrank_top_k,
        "decision_tree_max_depth": args.decision_tree_max_depth,
        "run": args.run,
        "random_seed": RANDOM_SEED,
    }
    with (args.output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def main():
    args = parse_args()
    ensure_output_dirs(args.output_dir)
    save_config(args)

    train_file = args.data_dir / "cnews.train.txt"
    test_file = args.data_dir / "cnews.test.txt"
    print(f"Reading train data: {train_file}")
    train_texts, train_labels = read_cnews_file(train_file, args.max_train_per_class)
    print(f"Reading test data: {test_file}")
    test_texts, test_labels = read_cnews_file(test_file, args.max_test_per_class)
    print(f"Train samples: {len(train_texts)}, test samples: {len(test_texts)}")

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_labels)
    y_test = label_encoder.transform(test_labels)

    with (args.output_dir / "label_classes.json").open("w", encoding="utf-8") as f:
        json.dump(list(label_encoder.classes_), f, ensure_ascii=False, indent=2)

    feature_sets = build_feature_sets(train_texts, test_texts, args)
    classifiers = get_classifiers(args)

    results = []
    for feature_name, (x_train, x_test, _) in feature_sets.items():
        for classifier_name, classifier in classifiers.items():
            experiment_name = f"{feature_name}_{classifier_name}"
            print(f"Training {experiment_name}...")
            classifier.fit(x_train, y_train)
            result = evaluate_model(
                classifier,
                x_test,
                y_test,
                label_encoder,
                args.output_dir,
                experiment_name,
            )
            results.append(result)
            print(
                f"{experiment_name}: accuracy={result['accuracy']:.4f}, "
                f"macro_f1={result['macro_f1']:.4f}"
            )

    save_summary(results, args.output_dir)
    print(f"Done. Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
