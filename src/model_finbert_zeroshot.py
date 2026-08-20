"""
Week 3a: zero-shot FinBERT evaluation (no fine-tuning).

FinBERT (ProsusAI/finbert) is BERT further pretrained on financial text,
then fine-tuned for sentiment on this exact Financial PhraseBank dataset
by its original authors — so this isn't really "zero-shot" in the
strictest sense (it has seen this task before, just not this exact
train/test split), but it IS zero-shot relative to OUR pipeline: we
apply it directly with no training of our own, as a strong pretrained
baseline to compare our TF-IDF model and our own fine-tuned model
against.

IMPORTANT: FinBERT's label ordering has a documented history of
confusion in the community — a GitHub discussion is literally titled
"id2label inconsistent with config.json?", and different tutorials
online assume different orderings (some say index 0=positive, others
assume 0=neutral). Rather than hardcode a guess from any one source,
this script reads the mapping directly from the model's own loaded
config (`model.config.id2label`) at runtime — correct no matter what
the current live mapping actually is, and immune to any future change.
"""

import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from nlp_eval_utils import load_and_split, evaluate_and_log

# The specific pretrained model to load from the Hugging Face Hub —
# a single source of truth for the name, referenced below instead of
# repeating the string in multiple places.
MODEL_NAME = "ProsusAI/finbert"


def main():
    """
    Loads FinBERT, runs it over every test-set sentence one at a time
    (no fine-tuning, no gradient updates — pure inference), and logs
    the results into the same shared comparison table Week 2's TF-IDF
    baseline used, so all models end up directly comparable side by
    side in results/model_comparison.csv.
    """
    # Only the test set is used here — this model isn't being trained
    # on our training split at all, so there's no need to load it.
    _, test_df = load_and_split()

    print(f"Loading {MODEL_NAME}...")
    # AutoTokenizer/AutoModelForSequenceClassification automatically
    # pick the correct tokenizer and model architecture classes for
    # whatever MODEL_NAME actually is, rather than us having to hardcode
    # e.g. "this is specifically a BERT model, use BertTokenizer."
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    # eval() switches off training-only behavior (like dropout) — always
    # required before using a model purely for inference/prediction.
    model.eval()

    # Read the label mapping directly from the model's own config,
    # rather than hardcoding an assumed order — see module docstring
    # for why this matters specifically for this model.
    id2label = model.config.id2label
    print(f"Model's own label mapping: {id2label}")

    predictions = []
    # no_grad(): disables gradient tracking for everything inside this
    # block. We're not training, so computing gradients here would only
    # waste memory and time — this is the inference-only equivalent of
    # calling model.eval() above.
    with torch.no_grad():
        # Looping one sentence at a time (not batched) — simpler code,
        # and fine performance-wise since Week 1 confirmed the test set
        # is small (a few hundred sentences after the 80/20 split).
        for sentence in test_df["sentence"]:
            # Converts the raw sentence string into the numeric token
            # IDs the model actually operates on. truncation=True and
            # max_length=512 guard against any unusually long sentence
            # exceeding what BERT-based models can accept as input.
            inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=512)
            # A forward pass through the model — logits are the raw,
            # un-normalized output scores, one per class.
            logits = model(**inputs).logits
            # softmax converts raw logits into proper probabilities
            # (summing to 1 across the 3 classes) — [0] takes the first
            # (and only) sentence in this single-item batch.
            probs = F.softmax(logits, dim=-1)[0]
            # argmax finds the index of the highest-probability class —
            # that index is what actually gets mapped to a label name.
            predicted_idx = int(torch.argmax(probs).item())
            # .lower() defensively, in case the config uses "Positive"
            # (capitalized) rather than "positive" — normalizes either
            # way to match this project's lowercase label convention
            # used everywhere else (confirmed in Week 1/2).
            predictions.append(id2label[predicted_idx].lower())

    # Wrapping in a pd.Series with the SAME index as test_df is what
    # lets evaluate_and_log() (and anything else downstream) correctly
    # line up each prediction with its true label — a plain Python list
    # would still be positionally correct here, but an explicit matching
    # index removes any ambiguity if this code is ever refactored to
    # filter/reorder rows first.
    predictions = pd.Series(predictions, index=test_df.index)
    evaluate_and_log("finbert_zeroshot", test_df["label_name"], predictions)


if __name__ == "__main__":
    main()





    