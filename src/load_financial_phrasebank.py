"""
Week 1: load the Financial PhraseBank dataset.

Financial PhraseBank (Malo et al., 2014) is a real, peer-reviewed
benchmark: ~4,840 sentences from financial news, each labeled
positive/negative/neutral by 16 people with finance/accounting/economics
backgrounds.

THREE real, current gotchas found and worked around here, in order of
discovery:

1. The correct current identifier is "takala/financial_phrasebank" — NOT
   the bare "financial_phrasebank" name used in many older tutorials.
   The old short name is fully broken (404s against the Hub).

2. `load_dataset("takala/financial_phrasebank", ...)` fails with
   "Dataset scripts are no longer supported" — the repo still contains a
   legacy loading script, and current `datasets` versions refuse to
   execute it.

3. The repo does NOT currently have a Parquet-converted version despite
   an old commit suggesting one existed at some point — confirmed by
   directly listing the repo's actual current files, which showed only:
   .gitattributes, README.md, financial_phrasebank.py, and
   data/FinancialPhraseBank-v1.0.zip. The Parquet files from that old
   commit are gone from the current main branch.

Given all of that, the most robust fix is to skip `datasets` entirely
for this step and download+parse the raw zip directly via
`huggingface_hub`'s plain file-download function — this never touches
`load_dataset()`'s script-detection logic at all, so it's immune to any
of the above.

The original file format inside the zip is unusual: each line is
"<sentence>@<label>" (e.g. "Profit rose 10%.@positive"), encoded in
latin-1 (not UTF-8) — both are well-documented quirks of this specific,
fairly old academic dataset release. Split on the LAST "@" (not the
first), since a sentence could theoretically contain an "@" character
itself (e.g. an email address or ticker mention) but the label always
comes after the final one.
"""

import pandas as pd
import zipfile
import io
from pathlib import Path
from huggingface_hub import hf_hub_download
from s3_utils import upload_file

OUT_PATH = Path("data/raw/financial_phrasebank.csv")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

REPO_ID = "takala/financial_phrasebank"
ZIP_FILENAME = "data/FinancialPhraseBank-v1.0.zip"
TARGET_FILE_HINT = "allagree"  # case-insensitive substring to find inside the zip


def download_and_extract():
    """
    Downloads the raw zip via a plain, direct Hub file fetch (no dataset
    script involved at all), then finds and parses the "AllAgree" file
    inside it. Searches for the filename by substring match rather than
    hardcoding an exact path/casing, since the zip's internal folder
    structure isn't confirmed and old dataset releases are often
    inconsistent about capitalization (Sentences_AllAgree.txt vs.
    sentences_allagree.txt, etc.).
    """
    zip_path = hf_hub_download(repo_id=REPO_ID, filename=ZIP_FILENAME, repo_type="dataset")
    print(f"Downloaded zip to {zip_path}")

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        print(f"Files inside zip: {names}")

        matches = [n for n in names if TARGET_FILE_HINT in n.lower() and n.lower().endswith(".txt")]
        if not matches:
            raise FileNotFoundError(
                f"No file containing '{TARGET_FILE_HINT}' found inside the zip. "
                f"Files present: {names}"
            )
        target_name = matches[0]
        print(f"Using file: {target_name}")

        raw_bytes = zf.read(target_name)

    # latin-1, not utf-8 — this is the documented encoding for this
    # specific, fairly old dataset release; using utf-8 here would raise
    # a UnicodeDecodeError on some lines.
    text = raw_bytes.decode("latin-1")
    return text


def parse_lines(text: str) -> pd.DataFrame:
    rows = []
    skipped = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # rsplit with maxsplit=1: split on the LAST "@" only, in case the
        # sentence itself happens to contain one.
        parts = line.rsplit("@", 1)
        if len(parts) != 2:
            skipped += 1
            continue
        sentence, label = parts
        rows.append({"sentence": sentence.strip(), "label_name": label.strip().lower()})

    if skipped:
        print(f"Skipped {skipped} malformed line(s) that didn't match the expected format")

    return pd.DataFrame(rows)


def main():
    text = download_and_extract()
    df = parse_lines(text)

    print(f"\nLoaded {len(df)} sentences")
    print(f"\nLabel distribution:")
    print(df["label_name"].value_counts())

    df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved to {OUT_PATH}")

    upload_file(OUT_PATH, s3_key="financial-nlp-project/data/raw/financial_phrasebank.csv")


if __name__ == "__main__":
    main()



    