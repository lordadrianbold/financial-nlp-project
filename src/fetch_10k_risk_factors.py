"""
Week 4: fetch Apple's real 10-K filings and extract the Item 1A
"Risk Factors" section from each — the most qualitative, sentiment-rich
part of a 10-K, and the natural text to apply a sentiment model to.

Reuses the SEC EDGAR access pattern from the time-series forecasting
project (same CIK, same User-Agent requirement), but this is a
genuinely different kind of fetch: that project pulled structured
numeric facts from the XBRL API; this one pulls the actual filing
DOCUMENT (HTML) and has to parse real, messy, inconsistently-formatted
text out of it — a different class of problem with different failure
modes.

IMPORTANT — a real, known difficulty tackled here: 10-K filings contain
BOTH a Table of Contents listing "Item 1A" as a short reference AND the
actual Item 1A section itself, often thousands of words later. A naive
"find the first occurrence of 'Item 1A' and grab text until 'Item 1B'"
approach would frequently grab the tiny TOC line instead of the real
section. Handled here by finding ALL occurrences of the start marker,
extracting the text following each one, and keeping whichever candidate
is actually LONG (a TOC reference is a few words; a real Risk Factors
section is thousands) — verified against a synthetic mock 10-K
structure with both a TOC and a real section before trusting it on
real filings.
"""

import re
import time
import requests
import pandas as pd
from pathlib import Path
from bs4 import BeautifulSoup
from s3_utils import upload_file

S3_PROJECT_PREFIX = "financial-nlp-project/"

# SEC requires a real name + contact email in the User-Agent — a generic
# or missing one gets rejected with a 403. Update this to your own info
# before running (SEC uses this to contact you if your usage pattern
# ever looks like abuse, not to spam you).
HEADERS = {"User-Agent": "AMENA BOLADUADUA adrian.boladuadua@gmail.com"}

CIK = "0000320193"  # Apple — same CIK used in the forecasting project
OUT_DIR = Path("data/raw/10k_filings")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# A real Risk Factors section runs to thousands of characters; a Table-
# of-Contents reference to it is only a few words. This threshold is
# what separates "found the real section" from "only found the TOC
# line" in extract_risk_factors_section() below.
MIN_SECTION_LENGTH = 2000


def get_10k_filing_list(cik: str) -> pd.DataFrame:
    """
    Fetch the full list of this company's SEC filings (every form type
    they've ever submitted), then filter down to just 10-Ks. SEC's
    "submissions" endpoint returns recent filings as several PARALLEL
    lists (one list of forms, one of dates, one of accession numbers,
    etc., all the same length and index-aligned) rather than a list of
    filing objects — zipping them together into a DataFrame here makes
    them much easier to filter and inspect.
    """
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    resp = requests.get(url, headers=HEADERS)
    # Raises an exception immediately on a bad HTTP status (e.g. 403,
    # 404) rather than silently continuing with an empty/error response.
    resp.raise_for_status()
    data = resp.json()

    recent = data["filings"]["recent"]
    df = pd.DataFrame({
        "form": recent["form"],
        "filingDate": recent["filingDate"],
        "accessionNumber": recent["accessionNumber"],
        "primaryDocument": recent["primaryDocument"],
    })
    # Keep only annual reports (10-K) — this same company will have
    # hundreds of other filing types (8-K, 10-Q, DEF 14A, etc.) mixed
    # into this same list, all of which get discarded here.
    return df[df["form"] == "10-K"].reset_index(drop=True)


def build_filing_url(cik: str, accession_number: str, primary_document: str) -> str:
    """
    Construct the actual document URL from its accession number.
    SEC's URL structure requires the accession number WITHOUT dashes in
    the path, even though it's displayed WITH dashes everywhere else
    (including in the submissions JSON itself) — an easy, silent
    off-by-format bug if not handled explicitly.
    """
    # e.g. "0000320193-24-000123" -> "000032019324000123"
    accession_no_dashes = accession_number.replace("-", "")
    # SEC's archive URLs use the CIK WITHOUT its leading zeros (e.g.
    # "320193", not "0000320193") — int() strips them cleanly, then
    # str() converts back to text for use in the URL string.
    cik_no_leading_zeros = str(int(cik))
    return f"https://www.sec.gov/Archives/edgar/data/{cik_no_leading_zeros}/{accession_no_dashes}/{primary_document}"


def extract_risk_factors_section(html_text: str) -> str:
    """
    Parse the raw filing HTML down to plain text, then find the REAL
    Item 1A Risk Factors section — not the Table of Contents reference
    to it. See module docstring for the "longest candidate wins"
    heuristic and why it's necessary.
    """
    # html.parser is the built-in parser (no extra dependency beyond
    # bs4 itself) — sufficient here since we only need get_text(), not
    # any of BeautifulSoup's more advanced DOM-navigation features.
    soup = BeautifulSoup(html_text, "html.parser")
    # separator=" " inserts a space between text from different HTML
    # tags (e.g. between a </p> and the next <p>) — without it, text
    # from adjacent tags could get jammed together with no space at all.
    full_text = soup.get_text(separator=" ", strip=True)

    # Case-insensitive search for every place "Item 1A" appears, allowing
    # for inconsistent spacing/punctuation real filings often have
    # (e.g. "Item 1A." vs "Item  1A" vs "ITEM 1A:") — \s* matches any
    # amount of whitespace (including none), and [.:]? optionally
    # matches a single trailing period or colon.
    start_pattern = re.compile(r"item\s*1a[.:]?\s*risk\s*factors", re.IGNORECASE)
    end_pattern = re.compile(r"item\s*1b[.:]?\s*unresolved", re.IGNORECASE)

    # finditer() (not search()) finds EVERY occurrence in the whole
    # document, not just the first — necessary since we expect at least
    # two: the TOC reference and the real section.
    start_matches = list(start_pattern.finditer(full_text))
    if not start_matches:
        raise ValueError("Could not find any 'Item 1A Risk Factors' marker in this filing.")

    candidates = []
    for start_match in start_matches:
        # .end() is the character position right AFTER the matched
        # marker text itself — this is where the actual section content
        # (or, for the TOC, just a page number) begins.
        start_idx = start_match.end()
        # Search for the Item 1B marker only AFTER this particular
        # start position (pos=start_idx) — otherwise it could match an
        # Item 1B occurrence that comes BEFORE this Item 1A occurrence,
        # which would produce a nonsensical (negative-length or wildly
        # wrong) slice.
        end_match = end_pattern.search(full_text, pos=start_idx)
        # If no Item 1B marker is found at all (shouldn't normally
        # happen, but real filings are inconsistent), fall back to a
        # generous fixed window instead of grabbing the ENTIRE rest of
        # the document.
        end_idx = end_match.start() if end_match else min(start_idx + 50000, len(full_text))
        candidate_text = full_text[start_idx:end_idx].strip()
        candidates.append(candidate_text)

    # The real section is the LONGEST candidate — a TOC reference is
    # short (maybe just a page number and nothing else); the actual
    # section runs to thousands of words. max(..., key=len) picks
    # whichever candidate string has the most characters.
    best_candidate = max(candidates, key=len)
    if len(best_candidate) < MIN_SECTION_LENGTH:
        # Deliberately fails LOUDLY here rather than silently returning
        # a too-short, likely-wrong candidate — a clear error now saves
        # a much more confusing debugging session later if this feeds
        # into a sentiment model as if it were real, substantial text.
        raise ValueError(
            f"Longest candidate section was only {len(best_candidate)} characters — "
            f"shorter than the expected minimum ({MIN_SECTION_LENGTH}). This filing's "
            f"structure may not match the expected pattern; inspect it manually."
        )

    return best_candidate


def main():
    print(f"Fetching 10-K filing list for CIK {CIK}...")
    filings = get_10k_filing_list(CIK)
    print(f"Found {len(filings)} 10-K filings:")
    print(filings[["filingDate", "accessionNumber"]].to_string(index=False))

    results = []
    # iterrows() lets us process one filing (one row) at a time, since
    # each requires its own separate HTTP request and extraction —
    # unlike a vectorized pandas operation, this genuinely has to happen
    # sequentially, one filing after another.
    for _, row in filings.iterrows():
        url = build_filing_url(CIK, row["accessionNumber"], row["primaryDocument"])
        print(f"\nFetching {row['filingDate']}: {url}")

        try:
            resp = requests.get(url, headers=HEADERS)
            resp.raise_for_status()
            risk_text = extract_risk_factors_section(resp.text)
            print(f"  Extracted {len(risk_text)} characters of Risk Factors text")

            out_path = OUT_DIR / f"risk_factors_{row['filingDate']}.txt"
            out_path.write_text(risk_text, encoding="utf-8")
            upload_file(out_path, s3_key=f"{S3_PROJECT_PREFIX}data/raw/10k_filings/{out_path.name}")

            results.append({
                "filingDate": row["filingDate"],
                "accessionNumber": row["accessionNumber"],
                "char_count": len(risk_text),
                "file_path": str(out_path),
            })
        except Exception as e:
            # Catches ANY failure for this specific filing (network
            # error, extraction error, etc.) and records it, rather
            # than letting one bad filing crash the entire run and lose
            # results already gathered for every other filing.
            print(f"  FAILED: {e}")
            results.append({
                "filingDate": row["filingDate"],
                "accessionNumber": row["accessionNumber"],
                "char_count": 0,
                "file_path": None,
                "error": str(e),
            })

        # SEC's fair-access guidelines ask for no more than ~10 requests
        # per second; a small delay here is polite and avoids any risk
        # of being rate-limited mid-run across multiple filings.
        time.sleep(0.5)

    # Saved regardless of how many individual filings succeeded or
    # failed — this summary is itself useful for spotting a pattern
    # (e.g. "every filing before 2015 failed" would point at a
    # formatting difference specific to older filings).
    summary_df = pd.DataFrame(results)
    summary_path = Path("data/processed/10k_fetch_summary.csv")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False)
    upload_file(summary_path, s3_key=f"{S3_PROJECT_PREFIX}data/processed/10k_fetch_summary.csv")
    print(f"\nSaved fetch summary to {summary_path}")


if __name__ == "__main__":
    main()




    