# Financial Text Sentiment Analysis: From Benchmark to Real Signal Test

An NLP project in three parts: build and rigorously evaluate a
financial sentiment classifier on a real, peer-reviewed benchmark
dataset, apply the winning model to Apple's actual SEC 10-K Risk
Factors filings, then test — honestly, whichever way it goes — whether
that sentiment relates to Apple's real revenue growth (reusing the
actual dataset from this portfolio's first project).

## Result

| Model | Accuracy | Negative F1 | Neutral F1 | Positive F1 |
|---|---|---|---|---|
| TF-IDF baseline | 86.3% | 0.763 | 0.928 | 0.762 |
| **FinBERT (zero-shot)** | **96.9%** | 0.959 | **0.980** | 0.950 |
| DistilBERT (fine-tuned) | 96.0% | 0.922 | 0.984 | 0.926 |

Both transformers dramatically outperformed the TF-IDF baseline. A
specific, falsifiable hypothesis raised by the baseline's failure
pattern — bare factual statements reporting financial figures with no
evaluative language, systematically misread as positive — was tested
directly against the fine-tuned DistilBERT and **confirmed completely:
15 out of 15** of the exact sentences the baseline got wrong were
correctly reclassified.

## The actual signal test

Applied FinBERT to all 11 of Apple's real 10-K Risk Factors sections
(2015-2025) and tested whether sentiment predicts subsequent revenue
growth:

| Comparison | n | r | p-value | Significant? |
|---|---|---|---|---|
| Same-year | 7 | -0.155 | 0.740 | No |
| Lagged (predictive) | 7 | -0.728 | 0.064 | No (borderline) |

The lagged result looks like a strong signal — until a leave-one-out
sensitivity check shows it's driven almost entirely by a single
extraordinary year (excluding FY2020 alone drops the correlation from
-0.728 to -0.057). **The honest conclusion: this dataset is too small
to reliably support either "sentiment predicts revenue" or "it
doesn't" — the apparent correlation is fragile, not a proven signal.**
That's a legitimate, useful finding about the limits of small-sample
financial NLP, not a failed analysis — full mechanism and reasoning in
[`notes.md`](notes.md#week-5-the-actual-signal-test--interpretation).

## Real bugs found and fixed along the way

This project's debugging story is different in kind from the other
three — mostly **broken/deprecated public infrastructure**, not
deployment configuration:
- The commonly-used Financial PhraseBank identifier is dead (404s); the
  correct one still fails via `datasets` (deprecated loading script);
  even a promising Parquet-based workaround turned out to be based on
  stale search results, not the repo's actual current state. Fixed by
  bypassing `datasets` entirely — direct zip download and parsing.
- FinBERT's label ordering has documented community-wide confusion —
  handled by reading the mapping from the model's own live config at
  runtime, not hardcoding a guess from any single source.
- A fiscal-year calculation bug (Oct/Nov/Dec quarter adjustment
  backwards) was caught by testing against hand-constructed
  known-correct values before ever running it against real data — left
  uncaught, it would have silently misaligned every year in the actual
  signal test.

Full details in [`notes.md`](notes.md).

## Why this project is structured differently for deployment

Unlike the other three projects in this portfolio, this one has real,
distinct deployment considerations worth knowing before running it:

1. **Heavy dependencies**: `transformers` + `torch` make this image
   substantially larger than the others, and the `pip install` layer
   alone takes noticeably longer to build.
2. **Long runtime**: the full pipeline — Financial PhraseBank
   loading/training, fine-tuning DistilBERT, fetching and scoring 11
   real SEC filings with FinBERT (thousands of sentence-level inference
   calls) — can take 30-60+ minutes total, versus a few minutes for the
   other three projects. Fine for a batch job with no time limit, but
   worth expecting.
3. **Model weights are NOT baked into the image** — DistilBERT (~250MB)
   and FinBERT (~440MB) download fresh from Hugging Face Hub every
   container run. A deliberate, documented trade-off (simpler image,
   repeated download) rather than an oversight.
4. **A genuine cross-project dependency**: Week 5's signal test needs
   `quarterly_revenue.csv` from the time-series forecasting project
   (this portfolio's first project). `signal_test.py` automatically
   downloads it from the shared S3 bucket if not found locally — the
   one place in this whole portfolio where a container depends on
   another project's S3 output already existing.

## Project structure

```
financial-nlp-project/
├── data/
│   ├── raw/                # Financial PhraseBank + fetched 10-K filings
│   └── processed/          # cleaned data, sentiment scores, merged analysis tables
├── src/                    # all scripts, run from the project root
├── results/
│   └── eda_plots/           # class balance, confusion matrices, sentiment/revenue chart
├── notebooks/               # optional space for interactive exploration
├── notes.md                  # full week-by-week write-up and findings
├── requirements.txt
├── Dockerfile
└── .dockerignore
```

## Local setup (no Docker)

1. Create and activate a virtual environment:
   ```
   python -m venv venv
   ```
   Windows Command Prompt: `venv\Scripts\activate`
   Windows PowerShell: `.\venv\Scripts\Activate.ps1`

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
   `transformers`/`torch`/`datasets` are large — this install takes
   noticeably longer than the other three projects.

3. Before running `fetch_10k_risk_factors.py`, update the `User-Agent`
   line with your own name/email (SEC requires this, same as the
   forecasting project).

4. Run scripts in this order:
   ```
   python src/load_financial_phrasebank.py
   python src/explore_sentiment_data.py
   python src/model_baseline_tfidf.py
   python src/diagnose_confusion.py
   python src/model_finbert_zeroshot.py
   python src/model_distilbert_finetune.py
   python src/fetch_10k_risk_factors.py
   python src/score_risk_factors_sentiment.py
   ```
   Then, for the signal test — copy `quarterly_revenue.csv` from the
   forecasting project's `data/processed/` folder into this project's
   `data/raw/` folder first (or set `S3_BUCKET` to download it
   automatically — see below):
   ```
   python src/signal_test.py
   python src/outlier_sensitivity_check.py
   ```

## Running with Docker

1. Install Docker Desktop, then build the image (expect a notably
   longer build than the other three projects, given the heavy
   dependencies):
   ```
   docker build -t financial-nlp .
   ```

2. Run the full pipeline (expect 30-60+ minutes):
   ```
   docker run financial-nlp
   ```

3. Given the long total runtime, it's often more practical to run one
   sub-pipeline at a time instead — see the Dockerfile itself for the
   exact override commands for each of the three sub-pipelines
   (Financial PhraseBank, SEC filings, signal test).

## Optional: S3 uploads (and one automatic download)

`src/s3_utils.py` uploads every output across all three sub-pipelines
to S3 — but only if `S3_BUCKET` is set. Every upload is namespaced
under `financial-nlp-project/` in the bucket.

`signal_test.py` additionally **downloads** `quarterly_revenue.csv`
automatically from the shared bucket (at its actual existing location —
the bucket root, since the forecasting project predates this
portfolio's S3-prefix-namespacing convention) if the file isn't found
locally. This is what makes an automated container run possible without
a manual copy-paste step.

To enable S3:
```
# Linux/Mac
export S3_BUCKET=your-bucket-name

# Windows cmd
set S3_BUCKET=your-bucket-name
```
Or when running the container:
```
docker run -e S3_BUCKET=your-bucket-name financial-nlp
```

## Deploying on AWS

Reuses the same cluster and IAM roles already set up for the other
three projects — only a new ECR repository was needed.

1. **Push the image to ECR**:
   ```
   aws ecr create-repository --repository-name financial-nlp-project
   aws ecr get-login-password | docker login --username AWS --password-stdin <account-id>.dkr.ecr.<region>.amazonaws.com
   docker tag financial-nlp:latest <account-id>.dkr.ecr.<region>.amazonaws.com/financial-nlp-project:latest
   docker push <account-id>.dkr.ecr.<region>.amazonaws.com/financial-nlp-project:latest
   ```
   **Real issue hit and fixed**: the first build took 34.7 minutes,
   almost entirely from `pip install torch` defaulting to the
   GPU/CUDA-enabled build (2GB+) even though Fargate has no GPU at all.
   Fixed by installing `torch` explicitly from PyTorch's CPU-only index
   first (see `Dockerfile`) — this alone should cut a full rebuild's
   time dramatically.

2. **Task sizing**: 2 vCPU / 8GB — heavier than the tabular-data
   projects in this portfolio, reflecting the real memory footprint of
   loading transformer models and running inference over thousands of
   sentences. Ran successfully at this size across all four
   sub-pipelines.

3. **Register the task definition directly via CLI JSON**, reusing
   `ts-forecast-task-role` (task role) and `ecsTaskExecutionRole`
   (execution role), with `S3_BUCKET` set as an environment variable.

4. **Run each of the four sub-pipelines as SEPARATE task executions**,
   using `--overrides file://some-overrides.json` to swap in a
   different command each time — deliberately, not as a shortcut. Given
   this project's long total runtime and multiple external dependencies
   (Hugging Face Hub, SEC EDGAR), a single 30-60 minute combined run
   means any late-stage transient failure forces re-running everything,
   including already-successful earlier steps. Running independently
   also means each piece can be verified on its own before moving to
   the next. Passing the overrides via a `file://` JSON file (rather
   than inline on the command line) matters specifically on Windows —
   `cmd.exe`'s handling of `&&` inside quoted strings broke the
   inline-JSON approach even with correct-looking escaping.

5. **Two genuine, distinct issues hit during actual deployment, both
   resolved by simple retries — but only after being correctly
   diagnosed as retry-worthy, not assumed**:
   - A confusing task-visibility mystery: a task that launched
     successfully (real ARN, no errors) later couldn't be found via
     `describe-tasks`, `list-tasks` (any filter), CloudWatch logs, or
     even the AWS Console UI — five independent checks, all empty.
     Rather than keep guessing, relaunched and monitored the retry in
     real time (checking every 15-20 seconds); it succeeded and was
     caught immediately, suggesting the first attempt likely also
     succeeded but was missed to an AWS-side indexing delay during the
     extended troubleshooting window.
   - A separate, genuinely different `CannotPullContainerError` (a
     network timeout pulling from ECR) — correctly distinguished from
     the above by its specific, different error message, and correctly
     diagnosed as a one-off transient blip (not a real config issue)
     specifically because the same image had already pulled
     successfully twice before on identical infrastructure. Resolved by
     simply retrying.

6. **Verify with the FULL logs AND a direct S3 listing, not exit code
   alone** — the same lesson learned the hard way on the credit-risk
   and anomaly detection projects, and directly validated again here:
   every one of the 27 final output files was confirmed present and
   correctly namespaced under `financial-nlp-project/` in the shared
   bucket.

## Notes

Full week-by-week reasoning, every verified finding, and the complete
signal-test methodology (including the outlier sensitivity analysis) is
in [`notes.md`](notes.md).

## Project status

All six weeks are complete and **fully verified live on AWS** — not
just locally or in Docker. All four sub-pipelines (Financial PhraseBank
baseline, SEC filings fetch + FinBERT scoring, FinBERT zero-shot +
DistilBERT fine-tuning, and the signal test + outlier check) ran
successfully on ECS Fargate, each confirmed via complete CloudWatch logs
and a direct S3 listing, with every result matching local and Docker
runs exactly. The deployment surfaced and resolved several genuine
issues along the way — a real S3-upload coverage gap found and fixed
before ever touching AWS, a diagnosed and fixed Docker build-time
problem, a confusing task-visibility mystery worked through
systematically, a transient ECR pull failure correctly distinguished
from a real one, and a Windows shell-escaping problem solved by
removing the fragility entirely. This closes out the fourth and final
project in this portfolio.
fixed before ever touching AWS, not after.



