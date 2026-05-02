"""
Sentiment analysis pipeline — IMDb movie reviews (binary: negative / positive).

Steps: load data → preprocess → BoW / TF-IDF → Logistic Regression & Naive Bayes
→ metrics, confusion matrices, and plots (matplotlib, seaborn, wordcloud).

Run:
  python src/sentiment_pipeline.py [--max_samples 4000]

Requires: pip install -r requirements.txt
"""

from __future__ import annotations

import argparse
import os
import re
import ssl
from typing import Iterable, List, Tuple

import matplotlib.pyplot as plt
import nltk
import pandas as pd
import seaborn as sns
from datasets import load_dataset
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def _ensure_nltk() -> None:
    """Ensure punkt/stopwords/wordnet resources exist for local preprocessing."""
    for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            # Some networks intercept TLS; unverified HTTPS is fallback for NLTK corpuses only.
            old = getattr(ssl, "_create_default_https_context", None)

            ssl._create_default_https_context = ssl._create_unverified_context  # type: ignore[attr-defined]
            try:
                nltk.download(pkg, quiet=True)
            finally:
                if old is not None:
                    ssl._create_default_https_context = old  # type: ignore[attr-defined]


def _tokenize_keep_alphanum(tokens: Iterable[str]) -> List[str]:
    return [t for t in tokens if t.isalnum()]


def preprocess_documents(texts: pd.Series, use_lemmatization: bool = True) -> List[str]:
    """
    Cleaning + tokenization + stopword removal + stemming/lemmatization.

    Outputs space-separated normalized tokens for sklearn CountVectorizer / TfidfVectorizer.
    """
    sw = set(stopwords.words("english"))
    stemmer = PorterStemmer()
    lemm = WordNetLemmatizer()
    normalized: List[str] = []

    for raw in texts.astype(str):
        text = raw.lower().strip()
        text = re.sub(r"http\S+", " ", text)
        tokens = word_tokenize(text)
        tokens = _tokenize_keep_alphanum(tokens)
        tokens = [t for t in tokens if t not in sw and len(t) > 1]

        if use_lemmatization:
            tokens = [lemm.lemmatize(t, pos="v") for t in tokens]
        else:
            tokens = [stemmer.stem(t) for t in tokens]

        normalized.append(" ".join(tokens))

    return normalized


def load_imdb_rows(max_samples: int | None = None) -> pd.DataFrame:
    """Hugging Face IMDb: train+test concatenated for a single stratified split in this demo."""
    ds = load_dataset("imdb")
    train_df = ds["train"].to_pandas()
    test_df = ds["test"].to_pandas()
    full = pd.concat([train_df, test_df], ignore_index=True)
    full = full.sample(frac=1.0, random_state=42).reset_index(drop=True)

    if max_samples is not None and max_samples < len(full):
        full = full.head(max_samples).copy()

    return full


def make_vectorizer(kind: str):
    if kind == "bow":
        # Bag of Words: term frequency only (presence/absence weighted by freq in doc)
        return CountVectorizer(ngram_range=(1, 1), max_features=20_000, min_df=2)
    if kind == "tfidf":
        # TF-IDF: boosts terms that distinguish a doc from the corpus average
        return TfidfVectorizer(ngram_range=(1, 1), max_features=20_000, min_df=2)
    raise ValueError("kind must be 'bow' or 'tfidf'")


def lr_pipeline(kind: str) -> Pipeline:
    return Pipeline(
        [
            ("vect", make_vectorizer(kind)),
            ("clf", LogisticRegression(max_iter=600, solver="liblinear")),
        ]
    )


def nb_pipeline(kind: str) -> Pipeline:
    return Pipeline([("vect", make_vectorizer(kind)), ("clf", MultinomialNB())])


def evaluate_clf(name: str, clf: Pipeline, X_test: List[str], y_test):
    y_pred = clf.predict(X_test)
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="binary", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="binary", zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average="binary", zero_division=0)),
        "report": classification_report(y_test, y_pred, digits=4, zero_division=0),
        "y_pred": y_pred,
    }


def plot_metric_bars(summary: pd.DataFrame, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    melted = summary.melt(
        id_vars="setup",
        value_vars=["accuracy", "precision", "recall", "f1"],
        var_name="metric",
        value_name="value",
    )
    sns.barplot(data=melted, x="setup", y="value", hue="metric", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title("Sentiment classification — metric comparison")
    ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion(y_true, y_pred, title: str, out_path: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["neg", "pos"])
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_word_cloud(text_series: Iterable[str], out_path: str, title: str) -> None:
    from wordcloud import WordCloud

    raw = " ".join(str(t) for t in text_series)
    if len(raw.strip()) < 60:
        return
    wc = WordCloud(
        width=1400,
        height=720,
        background_color="white",
        colormap="plasma",
        max_words=200,
        collocations=False,
    ).generate(raw)
    fig, ax = plt.subplots(figsize=(15, 7.8))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="IMDb sentiment NLP pipeline")
    parser.add_argument("--max_samples", type=int, default=None, help="Subset for faster CPU runs.")
    parser.add_argument(
        "--use_stemming",
        action="store_true",
        help="Stem with PorterStemmer instead of WordNet lemmatization.",
    )
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)
    _ensure_nltk()

    print("Loading dataset (imdb) — first execution may download the archive...")
    df = load_imdb_rows(max_samples=args.max_samples)
    texts = preprocess_documents(df["text"], use_lemmatization=not args.use_stemming)
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        y,
        test_size=args.test_size,
        stratify=y,
        random_state=args.random_state,
    )

    setups: List[Tuple[str, str, Pipeline]] = []
    for kind in ("bow", "tfidf"):
        label = kind.upper()
        setups.append((f"{label} + Logistic Regression", label, lr_pipeline(kind)))
        setups.append((f"{label} + Multinomial NB", label, nb_pipeline(kind)))

    rows = []
    best = (-1.0, None)

    print(f"Train rows: {len(X_train)}, Test rows: {len(X_test)}\n")

    for i, (setup_name, _short, clf) in enumerate(setups):
        clf.fit(X_train, y_train)
        metrics = evaluate_clf(setup_name, clf, X_test, y_test)
        rows.append(
            {
                "setup": setup_name,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
            }
        )

        print("=" * 72)
        print(setup_name)
        print(metrics["report"])
        print(
            "Accuracy {:.4f} | Precision {:.4f} | Recall {:.4f} | F1 {:.4f}".format(
                metrics["accuracy"],
                metrics["precision"],
                metrics["recall"],
                metrics["f1"],
            )
        )

        slug = "{:02d}_{}".format(
            i,
            "".join(ch if ch.isalnum() else "_" for ch in setup_name.lower()).strip("_"),
        )
        cm_path = os.path.join("outputs", f"confusion_{slug}.png")
        plot_confusion(y_test, metrics["y_pred"], setup_name, cm_path)

        acc = metrics["accuracy"]
        if acc > best[0]:
            best = (acc, (setup_name, metrics["y_pred"]))

        del metrics["y_pred"]

    summary = pd.DataFrame(rows)
    print("\nAggregated:")
    print(summary.to_string(index=False))

    csv_path = os.path.join("outputs", "metrics_summary.csv")
    summary.to_csv(csv_path, index=False)
    plot_metric_bars(summary, os.path.join("outputs", "metrics_bar_chart.png"))

    # Sample word clouds (small slice for readability)
    pos_idx = df["label"] == 1
    neg_idx = df["label"] == 0
    pos_text = df.loc[pos_idx, "text"].head(400)
    neg_text = df.loc[neg_idx, "text"].head(400)

    plot_word_cloud(
        preprocess_documents(pos_text),
        os.path.join("outputs", "wordcloud_positive.png"),
        "Word cloud — normalized positive snippets",
    )
    plot_word_cloud(
        preprocess_documents(neg_text),
        os.path.join("outputs", "wordcloud_negative.png"),
        "Word cloud — normalized negative snippets",
    )

    print(f"\nBest setup by accuracy: {best[1][0]} ({best[0]:.4f})")
    print(f"Plots & CSV saved under ./outputs/ (see README for interpreting figures).")


if __name__ == "__main__":
    main()
