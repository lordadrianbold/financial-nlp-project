"""
Week 3b: fine-tune DistilBERT on the Financial PhraseBank training set.

Uses a manual PyTorch training loop rather than `transformers`'
higher-level `Trainer`/`TrainingArguments` API deliberately —
`Trainer`'s argument names and defaults have changed across
`transformers` versions often enough to be a known source of breakage
(e.g. `evaluation_strategy` vs `eval_strategy` renamed between
versions). A manual loop is more code, but every line is something we
directly control and can debug, rather than depending on a
higher-level abstraction's exact current API surface — the same
"prefer the more robust, more transparent approach" choice made when
Week 1's dataset loading bypassed `load_dataset()`'s script-detection
entirely.

Also directly re-checks the SAME 15 sentences flagged in Week 2 as
"true=neutral, predicted=positive" for the TF-IDF baseline — the
specific, falsifiable hypothesis set up in notes.md: does a
transformer, which can weigh context and word order more richly than
TF-IDF, handle these borderline "reports a figure with no evaluative
language" sentences any better?
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from nlp_eval_utils import load_and_split, evaluate_and_log, LABEL_ORDER

# Hyperparameters — grouped as named constants at the top rather than
# scattered as magic numbers through the code, so they're easy to find
# and tune later without hunting through the whole script.
MODEL_NAME = "distilbert-base-uncased"
EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
# Fixes PyTorch's random weight initialization and data shuffling order,
# so re-running this script produces the same result each time —
# without this, results would vary slightly run to run.
torch.manual_seed(42)

# Fixed mapping, defined once here (not read from any pretrained
# model's config, since this is a fresh classification head WE are
# training from scratch on top of DistilBERT) — every other script in
# this project already uses this exact label ordering, so keeping it
# consistent here too.
LABEL2ID = {label: i for i, label in enumerate(LABEL_ORDER)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}


class SentimentDataset(Dataset):
    """
    Thin wrapper so PyTorch's DataLoader can batch tokenized sentences +
    labels together automatically. `encodings` is the dict a tokenizer
    produces (input_ids, attention_mask, etc., each a tensor covering
    ALL sentences at once); this class's job is just to let DataLoader
    pull out one sentence's worth of each tensor at a time by index.
    """
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        # Tells DataLoader how many total examples exist, so it knows
        # when it's covered a full epoch.
        return len(self.labels)

    def __getitem__(self, idx):
        # For a given index, slice out that ONE sentence's worth of
        # every encoded field (input_ids, attention_mask, ...) plus its
        # label, and package them together as a single training example.
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def main():
    train_df, test_df = load_and_split()
    print(f"Train: {len(train_df)}, Test: {len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # num_labels=3 tells the model to attach a fresh, randomly-
    # initialized 3-way classification head on top of DistilBERT's
    # pretrained language understanding — that head is what actually
    # gets trained below; DistilBERT's own weights get fine-tuned too,
    # just starting from a much better point than random.
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
    )

    # Convert the string labels ("negative"/"neutral"/"positive") into
    # the integer IDs PyTorch's loss functions actually expect.
    train_labels = train_df["label_name"].map(LABEL2ID).tolist()
    test_labels = test_df["label_name"].map(LABEL2ID).tolist()

    # Tokenize ALL training/test sentences at once (not one at a time,
    # unlike the FinBERT zero-shot script) — padding=True pads every
    # sentence to the same length within the batch so they can be
    # stacked into a single tensor, and max_length=128 caps how long any
    # one sentence's tokens can be (Financial PhraseBank sentences are
    # short news sentences, so 128 tokens is generous headroom).
    train_encodings = tokenizer(
        train_df["sentence"].tolist(), truncation=True, padding=True, max_length=128, return_tensors="pt"
    )
    test_encodings = tokenizer(
        test_df["sentence"].tolist(), truncation=True, padding=True, max_length=128, return_tensors="pt"
    )

    train_dataset = SentimentDataset(train_encodings, train_labels)
    # shuffle=True: reshuffles training example order every epoch, so
    # the model doesn't learn any spurious pattern from a fixed order.
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Use a GPU automatically if one's available, otherwise fall back to
    # CPU — this dataset is small enough (~1,800 training sentences)
    # that CPU training is genuinely fine, just slower than a GPU would be.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    model.to(device)

    # AdamW is the standard optimizer choice for fine-tuning transformer
    # models — 2e-5 is a commonly-used, conservative learning rate for
    # this kind of fine-tuning (small enough not to destroy the
    # pretrained knowledge already in the model's weights).
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # train(): switches ON training-only behavior (like dropout), the
    # opposite of eval() used later for inference.
    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        for batch in train_loader:
            # Move this batch's tensors onto whichever device (CPU/GPU)
            # the model itself is on — a tensor on the wrong device
            # would cause an error when the model tries to use it.
            batch = {k: v.to(device) for k, v in batch.items()}
            # Clear gradients from the PREVIOUS batch before computing
            # new ones — without this, gradients would incorrectly
            # accumulate across batches instead of being independent.
            optimizer.zero_grad()
            # Forward pass: since we passed "labels" as part of the
            # batch, the model automatically computes the loss for us
            # internally, available as outputs.loss.
            outputs = model(**batch)
            loss = outputs.loss
            # Backward pass: computes how much each of the model's
            # weights contributed to this batch's error.
            loss.backward()
            # Actually updates the model's weights using those gradients.
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1}/{EPOCHS}  avg loss={total_loss / len(train_loader):.4f}")

    # --- Evaluate on the held-out test set ---
    # eval() + no_grad(): switch off training-only behavior and disable
    # gradient tracking, since we're only scoring the model now, not
    # training it further — same pattern used in every other model
    # script across this whole portfolio.
    model.eval()
    predictions = []
    with torch.no_grad():
        # Process the test set in batches (not all at once) to keep
        # memory usage bounded, same BATCH_SIZE as training for
        # simplicity — batch size doesn't need to match during
        # inference, but reusing the same constant avoids introducing
        # an unnecessary second tuning knob.
        for i in range(0, len(test_df), BATCH_SIZE):
            batch_encodings = {k: v[i:i + BATCH_SIZE].to(device) for k, v in test_encodings.items()}
            logits = model(**batch_encodings).logits
            # argmax picks the highest-scoring class per sentence;
            # .cpu().numpy() moves the result off the GPU (if used) and
            # into a plain NumPy array for easy handling afterward.
            batch_preds = torch.argmax(logits, dim=-1).cpu().numpy()
            predictions.extend(batch_preds)

    # Map the predicted integer IDs back to readable label strings, and
    # attach the SAME index as test_df so downstream code can correctly
    # align each prediction with its true label.
    predicted_labels = pd.Series([ID2LABEL[p] for p in predictions], index=test_df.index)
    evaluate_and_log("distilbert_finetuned", test_df["label_name"], predicted_labels)

    # --- Directly re-check the SAME 15 sentences flagged in Week 2 ---
    # This is the actual hypothesis test, not just a comparison of
    # aggregate accuracy: does this model get these SPECIFIC borderline
    # sentences right, where the TF-IDF baseline didn't?
    week2_confused_path = Path("results/neutral_predicted_positive_examples.csv")
    if week2_confused_path.exists():
        week2_confused = pd.read_csv(week2_confused_path)
        # isin(): finds which test-set sentences are exactly the same
        # ones Week 2 flagged as misclassified — this only works
        # correctly because both scripts use the identical stratified
        # train/test split (same random_state), so the SAME sentences
        # end up in the test set both times.
        matched = test_df[test_df["sentence"].isin(week2_confused["sentence"])]
        if len(matched) > 0:
            matched_encodings = tokenizer(
                matched["sentence"].tolist(), truncation=True, padding=True, max_length=128, return_tensors="pt"
            ).to(device)
            with torch.no_grad():
                logits = model(**matched_encodings).logits
                new_preds = torch.argmax(logits, dim=-1).cpu().numpy()
            print(f"\n=== Re-checking Week 2's {len(matched)} 'neutral predicted as positive' sentences ===")
            correct_now = 0
            for sentence, pred_id in zip(matched["sentence"], new_preds):
                pred_label = ID2LABEL[pred_id]
                # "Correct" here specifically means "predicted neutral"
                # — these are all TRUE neutral sentences by construction
                # (that's exactly what Week 2's confusion filter selected
                # for), so getting it right means predicting neutral,
                # not just "not positive."
                is_correct = pred_label == "neutral"
                correct_now += int(is_correct)
                marker = "FIXED" if is_correct else "still wrong"
                print(f"  [{marker}] predicted={pred_label}: \"{sentence[:80]}...\"")
            print(f"\nDistilBERT correctly identified {correct_now}/{len(matched)} of the "
                  f"sentences the TF-IDF baseline got wrong on this specific pattern.")
    else:
        print("\n(Week 2's confusion examples file not found — run diagnose_confusion.py first "
              "to enable the direct hypothesis re-check.)")


if __name__ == "__main__":
    main()



    