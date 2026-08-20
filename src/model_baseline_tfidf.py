"""
Week 2: TF-IDF + Logistic Regression baseline for financial sentiment.

Same discipline as every other project in this portfolio: don't skip
the simple model. A linear TF-IDF baseline is fast, genuinely
interpretable (you can read off exactly which words drive each class
from the model's own coefficients), and sets the bar the Week 3
transformer models actually need to beat to justify their added
complexity and training cost.
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from nlp_eval_utils import load_and_split, evaluate_and_log, LABEL_ORDER, S3_PROJECT_PREFIX
from s3_utils import upload_file

RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "eda_plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def plot_confusion_matrix(cm, model_name: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(LABEL_ORDER)))
    ax.set_yticks(range(len(LABEL_ORDER)))
    ax.set_xticklabels(LABEL_ORDER)
    ax.set_yticklabels(LABEL_ORDER)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix: {model_name}")

    # Annotate each cell with its raw count — a heatmap alone forces the
    # reader to guess at exact numbers from color intensity.
    for i in range(len(LABEL_ORDER)):
        for j in range(len(LABEL_ORDER)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    out_path = PLOTS_DIR / f"confusion_matrix_{model_name}.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved confusion matrix plot to {out_path}")
    upload_file(out_path, s3_key=f"{S3_PROJECT_PREFIX}results/eda_plots/confusion_matrix_{model_name}.png")


def print_top_words_per_class(model, vectorizer, top_n=10):
    """
    Logistic regression's own coefficients ARE the interpretability —
    no separate tool needed. For each class, the words with the largest
    positive coefficient are what most strongly push the model toward
    predicting that class.
    """
    feature_names = vectorizer.get_feature_names_out()
    print("\nTop words per class (by logistic regression coefficient):")
    for i, label in enumerate(LABEL_ORDER):
        coefs = model.coef_[i]
        top_idx = coefs.argsort()[::-1][:top_n]
        top_words = [(feature_names[j], coefs[j]) for j in top_idx]
        print(f"\n--- {label} ---")
        print("  " + ", ".join(f"{w} ({c:+.2f})" for w, c in top_words))


def main():
    train_df, test_df = load_and_split()
    print(f"Train: {len(train_df)} sentences, Test: {len(test_df)} sentences")

    # min_df=2: ignore words appearing in only 1 sentence — these can't
    # generalize and mostly just add noise/overfitting risk on a
    # dataset this small (2,264 sentences total).
    # ngram_range=(1,2): unigrams AND bigrams — captures short financial
    # phrases like "net profit" or "operating margin" as single features,
    # not just isolated words.
    vectorizer = TfidfVectorizer(min_df=2, ngram_range=(1, 2), stop_words="english")
    X_train = vectorizer.fit_transform(train_df["sentence"])
    X_test = vectorizer.transform(test_df["sentence"])

    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")

    # class_weight="balanced": adjusts for the 61/25/13 imbalance
    # automatically, same principle as the credit-risk project's
    # class-weighted models beating unweighted ones.
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(X_train, train_df["label_name"])

    predictions = model.predict(X_test)

    cm = evaluate_and_log("tfidf_logistic_regression", test_df["label_name"], predictions)
    plot_confusion_matrix(cm, "tfidf_logistic_regression")
    print_top_words_per_class(model, vectorizer)


if __name__ == "__main__":
    main()




    