"""
Week 2 diagnostic: read actual misclassified sentences by eye.

A confusion matrix tells you HOW MANY sentences got confused between
which classes, but not WHY — this script pulls the actual sentence text
for a specific confusion pair (default: true=neutral, predicted=positive)
so you can read them directly and look for a pattern, the same "look at
the real data, don't just trust the metric" discipline used throughout
this whole portfolio.

Uses the exact same train/test split (same random_state) and model
configuration as model_baseline_tfidf.py, so this examines the SAME
misclassified examples you saw in that run's confusion matrix — not a
newly (possibly different) trained model.
"""

import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from nlp_eval_utils import load_and_split
from s3_utils import upload_file

S3_PROJECT_PREFIX = "financial-nlp-project/"

RESULTS_DIR = Path("results")


def find_confused_examples(test_df: pd.DataFrame, predictions, true_label: str, predicted_label: str) -> pd.DataFrame:
    """
    Filter down to sentences where the TRUE label was `true_label` but
    the model predicted `predicted_label` instead — this isolates one
    specific cell of the confusion matrix as actual, readable rows.
    """
    mask = (test_df["label_name"] == true_label) & (predictions == predicted_label)
    return test_df[mask].copy()


def main():
    train_df, test_df = load_and_split()

    # Identical configuration to model_baseline_tfidf.py — must match
    # exactly, or this would be diagnosing a DIFFERENT model's mistakes.
    vectorizer = TfidfVectorizer(min_df=2, ngram_range=(1, 2), stop_words="english")
    X_train = vectorizer.fit_transform(train_df["sentence"])
    X_test = vectorizer.transform(test_df["sentence"])

    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(X_train, train_df["label_name"])
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    class_order = list(model.classes_)

    confused = find_confused_examples(test_df, predictions, "neutral", "positive")
    print(f"Found {len(confused)} sentences: true=neutral, predicted=positive\n")

    for idx in confused.index:
        sentence = test_df.loc[idx, "sentence"]
        # Get this specific row's predicted probability for each class,
        # to see HOW CONFIDENT the model was — a narrow miss (e.g. 0.45
        # neutral vs 0.50 positive) tells a different story than a
        # confident, clear-cut wrong answer.
        row_position = test_df.index.get_loc(idx)
        probs = probabilities[row_position]
        prob_str = ", ".join(f"{cls}={p:.2f}" for cls, p in zip(class_order, probs))
        print(f"  \"{sentence}\"")
        print(f"    probabilities: {prob_str}\n")

    out_path = RESULTS_DIR / "neutral_predicted_positive_examples.csv"
    confused.to_csv(out_path, index=False)
    print(f"Saved {len(confused)} examples to {out_path}")
    upload_file(out_path, s3_key=f"{S3_PROJECT_PREFIX}results/neutral_predicted_positive_examples.csv")


if __name__ == "__main__":
    main()



    