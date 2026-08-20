"""
Week 1: exploratory analysis of the Financial PhraseBank sentences.

Checks class balance, sentence length distribution, and reads real
sample sentences from each class by eye — the same "look at it before
trusting it" discipline used at the start of every project in this
portfolio, applied here to text instead of tabular data.
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter
import re
from s3_utils import upload_file

DATA_PATH = Path("data/raw/financial_phrasebank.csv")
PLOTS_DIR = Path("results/eda_plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Common English stopwords to exclude from word-frequency analysis —
# without this, "the", "to", "and" would dominate every class's top
# words and hide anything actually distinguishing.
STOPWORDS = {
    "the", "to", "of", "in", "a", "and", "is", "for", "on", "its",
    "was", "will", "from", "by", "as", "at", "an", "be", "with", "that",
}


def class_balance(df: pd.DataFrame):
    counts = df["label_name"].value_counts()
    pct = df["label_name"].value_counts(normalize=True) * 100

    print("=== Class balance ===")
    for label in counts.index:
        print(f"  {label}: {counts[label]} ({pct[label]:.1f}%)")

    # Fixed label order + matching color map, rather than relying on
    # value_counts()'s frequency-sorted order lining up with a color
    # list positionally — that mismatch produced mislabeled colors
    # (neutral showing red, positive showing gray) until caught here.
    label_order = ["negative", "neutral", "positive"]
    color_map = {"negative": "tab:red", "neutral": "tab:gray", "positive": "tab:green"}
    counts_ordered = counts.reindex(label_order).fillna(0)
    colors = [color_map[label] for label in label_order]

    fig, ax = plt.subplots(figsize=(7, 5))
    counts_ordered.plot(kind="bar", ax=ax, color=colors)
    ax.set_ylabel("Count")
    ax.set_title("Class Balance: Financial PhraseBank Sentiment Labels")
    plt.xticks(rotation=0)
    plt.tight_layout()
    out_path = PLOTS_DIR / "class_balance.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")
    upload_file(out_path, s3_key="financial-nlp-project/results/eda_plots/class_balance.png")


def sentence_length_distribution(df: pd.DataFrame):
    df = df.copy()
    # Word count, not character count — more meaningful for text models,
    # since it's roughly proportional to how many tokens a model will see.
    df["word_count"] = df["sentence"].str.split().str.len()

    print("\n=== Sentence length (word count) by class ===")
    print(df.groupby("label_name")["word_count"].describe()[["mean", "min", "max"]].to_string())

    fig, ax = plt.subplots(figsize=(8, 5))
    for label in df["label_name"].unique():
        subset = df[df["label_name"] == label]["word_count"]
        ax.hist(subset, bins=15, alpha=0.5, label=label)
    ax.set_xlabel("Word count")
    ax.set_ylabel("Number of sentences")
    ax.set_title("Sentence Length Distribution by Class")
    ax.legend()
    plt.tight_layout()
    out_path = PLOTS_DIR / "sentence_length.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")
    upload_file(out_path, s3_key="financial-nlp-project/results/eda_plots/sentence_length.png")


def sample_sentences(df: pd.DataFrame, n=3):
    """Read a few real examples per class — the same discipline as
    reading raw data by eye before trusting it in every other project."""
    print("\n=== Sample sentences per class ===")
    for label in df["label_name"].unique():
        print(f"\n--- {label} ---")
        samples = df[df["label_name"] == label]["sentence"].sample(min(n, len(df)), random_state=42)
        for s in samples:
            print(f"  \"{s}\"")


def top_words_by_class(df: pd.DataFrame, top_n=10):
    """Simple word-frequency check per class — a first, cheap signal of
    what actually distinguishes positive/negative/neutral language,
    before reaching for any model at all."""
    print("\n=== Top words by class (stopwords excluded) ===")
    for label in df["label_name"].unique():
        text = " ".join(df[df["label_name"] == label]["sentence"]).lower()
        words = re.findall(r"[a-z]+", text)
        words = [w for w in words if w not in STOPWORDS and len(w) > 2]
        top = Counter(words).most_common(top_n)
        print(f"\n--- {label} ---")
        print("  " + ", ".join(f"{w} ({c})" for w, c in top))


def main():
    df = pd.read_csv(DATA_PATH)
    class_balance(df)
    sentence_length_distribution(df)
    sample_sentences(df)
    top_words_by_class(df)


if __name__ == "__main__":
    main()



    