"""
Week 5 (continued): outlier sensitivity check on the lagged
sentiment-vs-revenue-growth correlation.

The lagged correlation (r=-0.728, p=0.064) LOOKS like a strong signal,
but with only 7 fiscal years of data, a single unusual year can
dominate a correlation coefficient entirely. This script tests that
directly with a leave-one-out analysis: rerun the correlation 7 times,
each time excluding one fiscal year, and see how much the result
depends on any single data point. A genuinely robust relationship
should survive removing any one point without collapsing; a fragile,
outlier-driven one won't.
"""

import pandas as pd
from pathlib import Path
from scipy import stats
from s3_utils import upload_file

S3_PROJECT_PREFIX = "financial-nlp-project/"

MERGED_PATH = Path("data/processed/sentiment_revenue_merged.csv")


def leave_one_out_analysis(df: pd.DataFrame, sentiment_col: str, growth_col: str) -> pd.DataFrame:
    """
    For each fiscal year present, compute the correlation using every
    OTHER year (i.e. with that one year excluded), and compare against
    the correlation using the full dataset. A large swing when excluding
    a particular year means that year's data point is disproportionately
    driving the overall result — worth knowing before trusting a
    correlation computed from a small sample.
    """
    # dropna() removes any row missing either value (e.g. the very last
    # fiscal year, which has no "next year" to compare against and so
    # was already NaN by construction in signal_test.py's shift(-1)).
    # reset_index(drop=True) gives clean 0..n-1 row numbers afterward,
    # since dropna() leaves gaps in the original index.
    valid = df.dropna(subset=[sentiment_col, growth_col]).reset_index(drop=True)
    if len(valid) < 4:
        # A leave-one-out check on fewer than 4 points wouldn't be
        # meaningful — removing one of only 3 points leaves just 2,
        # which trivially always gives a "perfect" correlation
        # regardless of any real pattern. Failing loudly here avoids
        # producing a misleadingly confident-looking but meaningless result.
        raise ValueError(f"Need at least 4 valid data points for a meaningful leave-one-out check, have {len(valid)}.")

    # The baseline: the correlation computed using ALL available data
    # points, exactly as originally reported in signal_test.py — every
    # leave-one-out result below gets compared against this number.
    r_full, p_full = stats.pearsonr(valid[sentiment_col], valid[growth_col])
    print(f"Full dataset (n={len(valid)}): r={r_full:+.3f}, p={p_full:.3f}")
    print()
    print("=== Leave-one-out: removing each fiscal year one at a time ===")

    results = []
    # Loop over every fiscal year present in the data, each time
    # temporarily excluding just that one year and recomputing the
    # correlation on the remaining points.
    for excluded_year in valid["fiscal_year"]:
        # Keep every row EXCEPT the one matching excluded_year — this is
        # what actually implements "leave one out" for this iteration.
        subset = valid[valid["fiscal_year"] != excluded_year]
        r, p = stats.pearsonr(subset[sentiment_col], subset[growth_col])
        # How far this year's exclusion moved the result away from the
        # full-dataset baseline — the core number this whole analysis
        # exists to compute.
        delta = r - r_full
        print(f"  Excluding FY{excluded_year}: r={r:+.3f} (change from full: {delta:+.3f}), p={p:.3f}, n={len(subset)}")
        results.append({
            "excluded_fiscal_year": excluded_year, "r_without": r, "p_without": p,
            "delta_from_full": delta, "n": len(subset),
        })

    results_df = pd.DataFrame(results)
    # Sort by absolute delta, descending — the year with the LARGEST
    # swing when removed is the one most responsible for the full
    # dataset's correlation result, shown first. .abs() is necessary
    # here since a delta could be either strongly positive OR strongly
    # negative and both represent equally large influence — sorting on
    # the raw (signed) value would incorrectly rank a big positive swing
    # above an equally big negative one.
    results_df = results_df.reindex(results_df["delta_from_full"].abs().sort_values(ascending=False).index)

    # .iloc[0] is now the single most influential year, since the
    # DataFrame was just sorted with the largest swing first.
    most_influential = results_df.iloc[0]
    print(f"\nMost influential single year: FY{int(most_influential['excluded_fiscal_year'])} "
          f"(removing it shifts r by {most_influential['delta_from_full']:+.3f})")
    # 0.3 is a simple, stated rule-of-thumb threshold for "large" here —
    # not a statistically rigorous cutoff, just a reasonable line for
    # flagging a swing worth taking seriously versus normal fluctuation.
    if abs(most_influential["delta_from_full"]) > 0.3:
        print("--> This is a LARGE swing relative to the full-dataset r — the correlation "
              "appears fragile and substantially dependent on this one data point, not a "
              "robust pattern across the whole sample.")
    else:
        print("--> No single year dominates the result disproportionately — a comparatively "
              "more robust (though still small-sample) finding.")

    return results_df, r_full, p_full


def main():
    # Fail clearly and immediately if the prerequisite script hasn't
    # been run yet, rather than a confusing pandas error further down.
    if not MERGED_PATH.exists():
        raise FileNotFoundError(
            f"{MERGED_PATH} not found — run signal_test.py first to generate it."
        )

    df = pd.read_csv(MERGED_PATH)
    results_df, r_full, p_full = leave_one_out_analysis(
        df, "avg_net_sentiment", "next_year_revenue_growth_pct"
    )

    out_path = Path("results/outlier_sensitivity.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_path, index=False)
    upload_file(out_path, s3_key=f"{S3_PROJECT_PREFIX}results/outlier_sensitivity.csv")
    print(f"\nSaved leave-one-out results to {out_path}")


if __name__ == "__main__":
    main()



    