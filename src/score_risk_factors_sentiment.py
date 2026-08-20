"""
Week 4 (continued): score each 10-K's Risk Factors text with FinBERT,
producing one aggregate sentiment score per fiscal year.

Uses FinBERT specifically (the Week 3 winner) rather than our own
fine-tuned DistilBERT — DistilBERT only ever saw short, single-sentence
news headlines during training, while FinBERT was purpose-built and
tuned for financial sentiment more broadly. Applying DistilBERT to long,
legally-worded 10-K risk disclosures would be a real domain shift beyond
what it was trained for; FinBERT is the safer choice for this specific
new text domain.

Sentiment scoring convention matches FinBERT's own creators' recommended
approach (their official predict.py script): score = P(positive) -
P(negative), a single continuous number from -1 (fully negative) to +1
(fully positive), with neutral sentences pulling the score toward 0
without being simply ignored.

IMPORTANT: sentence splitting on real 10-K text is genuinely tricky —
naive splitting on periods breaks on abbreviations ("U.S.", "Inc.",
"e.g.") and on decimal numbers ("$1.2 billion"). A simple, dependency-
light regex splitter is used here rather than pulling in nltk (which
would need its own separate data download — exactly the kind of extra
external dependency that's caused real problems earlier this week) —
verified against representative real-10-K-style text before trusting it
on the actual filings.
"""

import re
import torch
import torch.nn.functional as F
import pandas as pd
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from s3_utils import upload_file

S3_PROJECT_PREFIX = "financial-nlp-project/"

MODEL_NAME = "ProsusAI/finbert"
FILINGS_DIR = Path("data/raw/10k_filings")
# How many sentences to feed the model at once — a tradeoff: larger
# batches run faster overall (fewer separate forward passes) but use
# more memory per step; 16 is a conservative, CPU-friendly choice.
BATCH_SIZE = 16

# Common abbreviations that would otherwise cause a false sentence
# split — the period after these should NOT be treated as end-of-sentence.
ABBREVIATIONS = [
    "U.S.", "U.K.", "Inc.", "Corp.", "Ltd.", "Co.", "e.g.", "i.e.",
    "vs.", "etc.", "Mr.", "Mrs.", "Dr.", "Jr.", "Sr.", "No.", "approx.",
]


def split_into_sentences(text: str) -> list[str]:
    """
    A deliberately simple, dependency-light sentence splitter — good
    enough for aggregate sentiment scoring across thousands of
    sentences, where a handful of imperfect splits won't meaningfully
    shift an average score, even though it's not a fully correct NLP
    sentence tokenizer.

    Strategy: temporarily replace periods inside known abbreviations and
    inside decimal numbers with a placeholder character that won't be
    mistaken for a sentence boundary, split on remaining
    sentence-ending punctuation, then restore the placeholder back to a
    real period in the output.
    """
    protected = text

    # Protect periods inside common abbreviations (e.g. "U.S." -> "U<DOT>S<DOT>")
    for abbr in ABBREVIATIONS:
        protected_abbr = abbr.replace(".", "<DOT>")
        protected = protected.replace(abbr, protected_abbr)

    # Protect periods inside decimal numbers (e.g. "1.2" -> "1<DOT>2") —
    # \d\.\d matches a digit, a period, then another digit specifically,
    # so this won't touch a period that's genuinely ending a sentence
    # right after a number (e.g. "...grew by 10%. The company also...").
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)

    # Now split on sentence-ending punctuation followed by whitespace —
    # any period remaining at this point is a genuine sentence boundary,
    # since the risky cases were already protected above. The
    # (?<=[.!?]) lookbehind KEEPS the punctuation attached to the
    # sentence it ends, rather than stripping it off during the split.
    raw_sentences = re.split(r"(?<=[.!?])\s+", protected)

    # Restore the protected periods and clean up whitespace/empty strings.
    sentences = [s.replace("<DOT>", ".").strip() for s in raw_sentences]
    return [s for s in sentences if len(s) > 10]  # drop tiny fragments/artifacts


def score_sentences(sentences: list[str], tokenizer, model, device) -> pd.DataFrame:
    """
    Runs FinBERT over a list of sentences IN BATCHES (not one at a time
    like Week 3's smaller-scale zero-shot script) — necessary here since
    a single filing can have several hundred sentences, and 11 filings
    at one-sentence-at-a-time would be considerably slower than
    necessary.
    """
    # Read the label mapping directly from the model's own config, same
    # discovery-based approach used in Week 3's zero-shot script — not
    # hardcoded, since this exact model's label ordering has a
    # documented history of community confusion.
    id2label = model.config.id2label
    all_scores = []
    all_labels = []

    # no_grad(): this is pure inference (scoring), not training — no
    # need to track gradients, which would only cost extra memory/time.
    with torch.no_grad():
        # Step through the sentence list BATCH_SIZE at a time, rather
        # than one sentence per forward pass — e.g. with 500 sentences
        # and BATCH_SIZE=16, this loop runs about 32 times total instead
        # of 500 times.
        for i in range(0, len(sentences), BATCH_SIZE):
            batch = sentences[i:i + BATCH_SIZE]
            # padding=True pads every sentence in THIS batch to the
            # length of the longest one in the batch, so they can be
            # stacked into a single tensor for one forward pass.
            # truncation=True + max_length=512 protects against any
            # single sentence somehow exceeding BERT's input limit
            # (shouldn't normally happen for a single real sentence, but
            # guards against a sentence-splitting edge case slipping
            # through as one unusually long fragment).
            inputs = tokenizer(batch, return_tensors="pt", truncation=True,
                                max_length=512, padding=True).to(device)
            # One forward pass scores the ENTIRE batch at once — logits
            # comes back as a 2D tensor: one row per sentence in the
            # batch, one column per class (negative/neutral/positive).
            logits = model(**inputs).logits
            # softmax converts each row's raw logits into proper
            # probabilities that sum to 1 across the 3 classes.
            probs = F.softmax(logits, dim=-1)

            # Unpack this batch's results back into per-sentence values —
            # `row` here is one sentence's 3-class probability vector.
            for row in probs:
                # Builds e.g. {"negative": 0.05, "neutral": 0.10, "positive": 0.85}
                # for this one sentence, using the model's own label names.
                prob_dict = {id2label[i].lower(): row[i].item() for i in range(len(row))}
                # FinBERT's own official scoring convention: positive
                # probability minus negative probability, giving one
                # continuous number from -1 to +1. .get(..., 0) guards
                # against a missing key rather than raising a KeyError,
                # though both "positive" and "negative" should always
                # be present given this model's known 3-class output.
                net_score = prob_dict.get("positive", 0) - prob_dict.get("negative", 0)
                all_scores.append(net_score)
                # The single most likely label — whichever key has the
                # highest probability value in this sentence's dict.
                all_labels.append(max(prob_dict, key=prob_dict.get))

    # One row per sentence, in the same order as the input list — this
    # is what lets a later step exactly line up a sentence's text with
    # its own computed score.
    return pd.DataFrame({"sentence": sentences, "net_sentiment": all_scores, "predicted_label": all_labels})


def main():
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    # eval(): switches off training-only behavior (like dropout) — this
    # model is being used purely for inference here, never trained.
    model.eval()
    # Use a GPU automatically if one's available, otherwise fall back to
    # CPU — same pattern as Week 3's DistilBERT fine-tuning script.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Running on: {device}")

    # glob() finds every file matching the naming pattern
    # fetch_10k_risk_factors.py produces — sorted() ensures they're
    # processed in a consistent (chronological, since the filenames
    # embed dates) order every run, not whatever arbitrary order the
    # filesystem happens to list them in.
    filing_files = sorted(FILINGS_DIR.glob("risk_factors_*.txt"))
    if not filing_files:
        # Fails clearly and immediately if the prerequisite script
        # hasn't been run yet, rather than silently producing an empty
        # or nonsensical result.
        raise FileNotFoundError(
            f"No filing text files found in {FILINGS_DIR} — run "
            f"fetch_10k_risk_factors.py first."
        )

    yearly_results = []
    for filing_path in filing_files:
        # Extract just the date portion from a filename like
        # "risk_factors_2024-11-01.txt" -> "2024-11-01".
        filing_date = filing_path.stem.replace("risk_factors_", "")
        print(f"\nScoring {filing_date}...")

        text = filing_path.read_text(encoding="utf-8")
        sentences = split_into_sentences(text)
        print(f"  Split into {len(sentences)} sentences")

        scored = score_sentences(sentences, tokenizer, model, device)

        # Apple always files its 10-K in October/November, reporting on
        # the fiscal year that just ended that September — so the
        # filing's calendar year IS the fiscal year being reported on.
        # Slicing the first 4 characters of "2024-11-01" gives "2024".
        fiscal_year = int(filing_date[:4])

        # The single aggregate number this whole script exists to
        # produce: the average sentiment across every sentence in this
        # filing's Risk Factors section.
        avg_sentiment = scored["net_sentiment"].mean()
        # What fraction of sentences fell into each predicted label —
        # a secondary, more interpretable view alongside the single
        # averaged score.
        label_pct = scored["predicted_label"].value_counts(normalize=True) * 100

        print(f"  Average net sentiment: {avg_sentiment:+.4f}")
        print(f"  Label breakdown: {dict(label_pct.round(1))}")

        yearly_results.append({
            "filing_date": filing_date,
            "fiscal_year": fiscal_year,
            "num_sentences": len(sentences),
            "avg_net_sentiment": avg_sentiment,
            # .get(..., 0) handles the case where a filing happens to
            # have ZERO sentences of some label (e.g. no negative
            # sentences at all) — without this, a missing key would
            # raise a KeyError instead of correctly recording 0%.
            "pct_positive": label_pct.get("positive", 0),
            "pct_negative": label_pct.get("negative", 0),
            "pct_neutral": label_pct.get("neutral", 0),
        })

        # Save the full per-sentence scores too, not just the aggregate
        # — useful for Week 5 interpretation (e.g. reading the most
        # negative sentences from a specific year by eye).
        sentence_out_path = Path(f"data/processed/sentiment_detail_{filing_date}.csv")
        scored.to_csv(sentence_out_path, index=False)
        upload_file(sentence_out_path, s3_key=f"{S3_PROJECT_PREFIX}data/processed/sentiment_detail_{filing_date}.csv")

    # Build the final year-by-year summary table — sort_values ensures
    # it reads chronologically (oldest fiscal year first) regardless of
    # the order filings happened to be processed in above.
    yearly_df = pd.DataFrame(yearly_results).sort_values("fiscal_year")
    out_path = Path("data/processed/risk_factors_sentiment_by_year.csv")
    yearly_df.to_csv(out_path, index=False)
    upload_file(out_path, s3_key=f"{S3_PROJECT_PREFIX}data/processed/risk_factors_sentiment_by_year.csv")

    print(f"\n=== Sentiment by fiscal year ===")
    print(yearly_df.to_string(index=False))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()



    