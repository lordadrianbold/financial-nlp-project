"""
Shared evaluation utilities for Weeks 2-3.

Centralizes the train/test split and metrics logging so the TF-IDF
baseline (Week 2) and the transformer models (Week 3) all evaluate on
the SAME split and report metrics the SAME way — a direct, fair
three-way comparison, same discipline as every other project in this
portfolio.

S3 prefix is baked directly into every upload call from the start here
— this project doesn't repeat the mistake found (and only fixed on the
THIRD portfolio project) of relying on an S3_PREFIX environment variable
that silently does nothing when a script passes an explicit s3_key.
"""

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
from s3_utils import upload_file

S3_PROJECT_PREFIX = "financial-nlp-project/"

DATA_PATH = Path("data/raw/financial_phrasebank.csv")
RESULTS_PATH = Path("results/model_comparison.csv")
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

LABEL_ORDER = ["negative", "neutral", "positive"]  # fixed order for consistent reporting


def load_and_split(test_size=0.2, random_state=42):
    """
    Load the sentences and do a stratified train/test split — this
    dataset ships no pre-made split (confirmed in Week 1), so every
    model script needs to create its own. Stratifying preserves the
    61/25/13 class balance in both train and test, same discipline as
    the credit-risk project's imbalanced-target split.
    """
    df = pd.read_csv(DATA_PATH)
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["label_name"]
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def evaluate_and_log(model_name: str, y_true, y_pred):
    """
    Compute per-class precision/recall/F1 plus overall accuracy, and
    append to the shared comparison table. Per-class metrics matter
    here specifically because the classes are imbalanced (61/25/13) —
    overall accuracy alone could look artificially good from a model
    that just predicts "neutral" most of the time.
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABEL_ORDER, zero_division=0
    )

    print(f"\n{model_name}:")
    print(f"  Overall accuracy: {accuracy:.3f}")
    print(f"  {'Class':<10}{'Precision':<12}{'Recall':<12}{'F1':<12}{'Support':<10}")
    for i, label in enumerate(LABEL_ORDER):
        print(f"  {label:<10}{precision[i]:<12.3f}{recall[i]:<12.3f}{f1[i]:<12.3f}{support[i]:<10}")

    cm = confusion_matrix(y_true, y_pred, labels=LABEL_ORDER)
    print(f"\n  Confusion matrix (rows=actual, columns=predicted, order={LABEL_ORDER}):")
    print(f"  {cm}")

    # One row per class per model, so the comparison table can be
    # filtered/pivoted either way later (by model, or by class).
    rows = []
    for i, label in enumerate(LABEL_ORDER):
        rows.append({
            "model": model_name, "class": label,
            "precision": precision[i], "recall": recall[i], "f1": f1[i], "support": support[i],
        })
    rows.append({
        "model": model_name, "class": "OVERALL",
        "precision": accuracy, "recall": accuracy, "f1": accuracy, "support": sum(support),
    })
    new_rows = pd.DataFrame(rows)

    if RESULTS_PATH.exists():
        existing = pd.read_csv(RESULTS_PATH)
        existing = existing[existing["model"] != model_name]
        combined = pd.concat([existing, new_rows], ignore_index=True)
    else:
        combined = new_rows

    combined.to_csv(RESULTS_PATH, index=False)
    upload_file(RESULTS_PATH, s3_key=f"{S3_PROJECT_PREFIX}results/model_comparison.csv")

    return cm




