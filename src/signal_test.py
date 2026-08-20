"""
Week 5: the actual signal test — does Risk Factors sentiment relate to
Apple's real revenue growth?

This is the whole point of building this project the way it was built:
not just "here's a sentiment classifier," but a genuine, testable
question with real financial stakes, tested honestly against real data
— whichever way the answer goes.

Two comparisons are tested, not just one, because they ask genuinely
different questions:
  1. SAME-YEAR: does this year's Risk Factors sentiment correlate with
     this year's revenue growth? (Are risk factors just accurately
     describing the year that already happened?)
  2. LAGGED (predictive): does this year's Risk Factors sentiment
     correlate with NEXT year's revenue growth? (Is there any genuine
     forward-looking signal — the more interesting, harder question,
     and the one actually worth asking if this were a real investment
     thesis.)

REQUIRES: Apple's real quarterly_revenue.csv from the time-series
forecasting project (this portfolio's first project). Two ways to get
it here:
  - Locally: copy it into data/raw/ yourself before running.
  - In Docker/AWS: automatically downloaded from S3 if not found
    locally and S3_BUCKET is set — the forecasting project already
    uploads this exact file to the SAME shared bucket (at the bucket
    root, not under any project-specific prefix, since that project
    predates the prefix-fix applied starting with the anomaly detection
    project). This is the one place in this whole portfolio where a
    container genuinely depends on another project's output existing in
    S3 first — worth being explicit about, not silently assumed.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from s3_utils import upload_file, download_file

S3_PROJECT_PREFIX = "financial-nlp-project/"

REVENUE_PATH = Path("data/raw/quarterly_revenue.csv")  # copy from ts-forecast-project, or auto-downloaded from S3
# The EXACT key the forecasting project uploads this file to — at the
# bucket root, with no prefix, since that project was built before the
# S3-prefix-namespacing fix used in this portfolio's later projects.
REVENUE_S3_KEY = "data/processed/quarterly_revenue.csv"
SENTIMENT_PATH = Path("data/processed/risk_factors_sentiment_by_year.csv")
PLOTS_DIR = Path("results/eda_plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def aggregate_revenue_to_fiscal_year(quarterly_df: pd.DataFrame) -> pd.DataFrame:
    """
    Apple's quarterly_revenue.csv (from the forecasting project) has one
    row per quarter with a `quarter_end` date. This sums 4 quarters into
    one annual total per fiscal year, since sentiment is only available
    at annual (per-filing) granularity — there's no meaningful way to
    compare a single sentence's sentiment against a single quarter's
    revenue when the Risk Factors section itself is only published once
    a year.
    """
    df = quarterly_df.copy()
    df["quarter_end"] = pd.to_datetime(df["quarter_end"])
    # Apple's fiscal year ends in late September — a quarter ending in
    # Oct/Nov/Dec is fiscal Q1 of the FOLLOWING fiscal year, not part of
    # the calendar year it falls in (e.g. a quarter ending Dec 2022 is
    # fiscal Q1 of FY2023, not FY2022). Matches the same fiscal-year
    # convention used in fetch_10k_risk_factors.py, where a 10-K filed
    # in Nov 2024 reports on "fiscal 2024" (the year that just ended
    # that September) — so the Dec/Mar/Jun/Sep quarters making up that
    # same fiscal year must all be labeled 2024 too, for the later merge
    # against sentiment data to actually line up correctly.
    df["fiscal_year"] = df["quarter_end"].apply(
        lambda d: d.year + 1 if d.month >= 10 else d.year
    )
    annual = df.groupby("fiscal_year")["revenue"].sum().reset_index()
    annual = annual.rename(columns={"revenue": "annual_revenue"})
    # Only keep fiscal years with a FULL 4 quarters — a partial year
    # (e.g. the most recent one, if only 2-3 quarters have been
    # reported so far) would understate revenue and distort growth
    # calculations if included.
    quarter_counts = df.groupby("fiscal_year").size()
    complete_years = quarter_counts[quarter_counts == 4].index
    annual = annual[annual["fiscal_year"].isin(complete_years)]
    return annual


def compute_revenue_growth(annual_df: pd.DataFrame) -> pd.DataFrame:
    """Year-over-year revenue growth rate — the actual outcome being tested against."""
    df = annual_df.sort_values("fiscal_year").copy()
    df["revenue_growth_pct"] = df["annual_revenue"].pct_change() * 100
    return df


def run_correlation_test(merged: pd.DataFrame, sentiment_col: str, growth_col: str, label: str):
    """
    Pearson correlation + p-value between a sentiment measure and a
    revenue growth measure. Reports the result honestly regardless of
    outcome — a weak or non-significant correlation is a legitimate,
    reportable finding about the limits of sentiment as a forecasting
    signal, not a failure to hide.
    """
    valid = merged.dropna(subset=[sentiment_col, growth_col])
    if len(valid) < 3:
        print(f"\n{label}: not enough overlapping data points to test (need at least 3, have {len(valid)})")
        return None

    r, p_value = stats.pearsonr(valid[sentiment_col], valid[growth_col])
    print(f"\n{label}:")
    print(f"  n = {len(valid)} fiscal years")
    print(f"  Pearson r = {r:+.3f}")
    print(f"  p-value = {p_value:.3f}")
    if p_value < 0.05:
        print(f"  --> Statistically significant at the 0.05 level.")
    else:
        print(f"  --> NOT statistically significant at the 0.05 level "
              f"(with only {len(valid)} data points, this test has very "
              f"low statistical power — a null result here is expected "
              f"and uninformative on its own, not strong evidence of "
              f"'no relationship').")
    return {"label": label, "n": len(valid), "r": r, "p_value": p_value}


def main():
    # Fail early and clearly if the prerequisite file wasn't copied over
    # — better than a confusing pandas error several lines later from
    # trying to read a nonexistent file. Before giving up, though, try
    # downloading it from S3 first — this is what makes an automated
    # Docker/ECS run possible without a manual local copy step.
    if not REVENUE_PATH.exists():
        print(f"{REVENUE_PATH} not found locally — attempting to download from S3...")
        REVENUE_PATH.parent.mkdir(parents=True, exist_ok=True)
        downloaded = download_file(REVENUE_S3_KEY, REVENUE_PATH)
        if not downloaded:
            raise FileNotFoundError(
                f"{REVENUE_PATH} not found locally, and S3 download failed or "
                f"S3_BUCKET isn't set. Either copy quarterly_revenue.csv from the "
                f"time-series forecasting project's data/processed/ folder into "
                f"{REVENUE_PATH.parent}/ manually, or set S3_BUCKET to enable "
                f"automatic download."
            )

    quarterly_revenue = pd.read_csv(REVENUE_PATH)
    annual_revenue = aggregate_revenue_to_fiscal_year(quarterly_revenue)
    annual_revenue = compute_revenue_growth(annual_revenue)

    sentiment = pd.read_csv(SENTIMENT_PATH)

    # inner join: keeps only fiscal years present in BOTH datasets —
    # e.g. if sentiment data covers 2015-2025 but revenue data only
    # extends through 2024, the unmatched year(s) are automatically
    # dropped rather than appearing as rows full of NaN.
    merged = pd.merge(sentiment, annual_revenue, on="fiscal_year", how="inner")
    print(f"Merged {len(merged)} fiscal years with both sentiment and revenue data")
    print(merged[["fiscal_year", "avg_net_sentiment", "pct_negative", "annual_revenue", "revenue_growth_pct"]].to_string(index=False))

    # --- Comparison 1: same-year ---
    # Tests whether sentiment simply DESCRIBES the year that already
    # happened (a much easier bar to clear than genuine prediction).
    same_year_results = run_correlation_test(
        merged, "avg_net_sentiment", "revenue_growth_pct",
        "SAME-YEAR: this year's sentiment vs. this year's revenue growth"
    )

    # --- Comparison 2: lagged (predictive) ---
    # Shift sentiment BACK by one year so each row pairs THIS year's
    # sentiment with NEXT year's growth — this is what actually tests
    # "does sentiment predict the future," not just "does it describe
    # the present."
    merged_sorted = merged.sort_values("fiscal_year").reset_index(drop=True)
    # .shift(-1) moves each row's growth value UP by one position, so
    # row i's "next_year_revenue_growth_pct" column actually holds row
    # (i+1)'s real growth value — pairing THIS row's sentiment with
    # NEXT row's outcome. The final row necessarily gets NaN here (there
    # is no "next year" after the most recent one), which
    # run_correlation_test()'s dropna() call handles automatically.
    merged_sorted["next_year_revenue_growth_pct"] = merged_sorted["revenue_growth_pct"].shift(-1)
    lagged_results = run_correlation_test(
        merged_sorted, "avg_net_sentiment", "next_year_revenue_growth_pct",
        "LAGGED: this year's sentiment vs. NEXT year's revenue growth"
    )

    # --- Visualization: sentiment and revenue growth over time, dual axis ---
    # Two series on one chart, sharing the x-axis but each with its OWN
    # y-axis scale (sentiment ranges roughly -1 to +1; revenue growth is
    # in percentage points, a very different range) — twinx() is what
    # creates that second, independently-scaled y-axis.
    fig, ax1 = plt.subplots(figsize=(11, 6))
    color1 = "tab:red"
    ax1.set_xlabel("Fiscal year")
    ax1.set_ylabel("Avg net sentiment (Risk Factors)", color=color1)
    ax1.plot(merged["fiscal_year"], merged["avg_net_sentiment"], marker="o", color=color1, label="Sentiment")
    ax1.tick_params(axis="y", labelcolor=color1)

    ax2 = ax1.twinx()
    color2 = "tab:blue"
    ax2.set_ylabel("Revenue growth (%)", color=color2)
    ax2.plot(merged["fiscal_year"], merged["revenue_growth_pct"], marker="s", color=color2, linestyle="--", label="Revenue growth")
    ax2.tick_params(axis="y", labelcolor=color2)

    plt.title("Risk Factors Sentiment vs. Apple Revenue Growth, by Fiscal Year")
    fig.tight_layout()
    out_path = PLOTS_DIR / "sentiment_vs_revenue_growth.png"
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved plot to {out_path}")
    upload_file(out_path, s3_key=f"{S3_PROJECT_PREFIX}results/eda_plots/sentiment_vs_revenue_growth.png")

    # Save the merged analysis table for reference/reuse — e.g. if Week 6
    # or a future analysis wants to reload this exact combined dataset
    # without re-running the whole merge/aggregation pipeline again.
    out_csv = Path("data/processed/sentiment_revenue_merged.csv")
    merged_sorted.to_csv(out_csv, index=False)
    upload_file(out_csv, s3_key=f"{S3_PROJECT_PREFIX}data/processed/sentiment_revenue_merged.csv")
    print(f"Saved merged data to {out_csv}")

    # --- Honest summary ---
    # Prints both results together at the end, in plain language, so the
    # takeaway is readable at a glance without having to scroll back
    # through the full correlation test output above.
    print("\n=== Summary ===")
    for result in [same_year_results, lagged_results]:
        # Skip either result if it was None (e.g. too few data points to
        # test at all) — avoids crashing on a missing dict.
        if result:
            # Simple, commonly-used thresholds for describing correlation
            # strength in plain words alongside the raw r value.
            strength = "weak" if abs(result["r"]) < 0.3 else "moderate" if abs(result["r"]) < 0.6 else "strong"
            significance = "significant" if result["p_value"] < 0.05 else "not significant"
            print(f"  {result['label']}: r={result['r']:+.3f} ({strength}), {significance} (p={result['p_value']:.3f})")


if __name__ == "__main__":
    main()




    