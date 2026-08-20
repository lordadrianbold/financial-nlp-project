# Use a slim Python base image to keep the image as small as reasonably
# possible — though this project's transformers/torch dependencies make
# it inherently much larger than the other three projects in this
# portfolio regardless.
FROM python:3.11-slim

# build-essential/gcc/g++ for compiling any C-extension dependencies;
# curl/unzip for installing the AWS CLI (used by the entrypoint-style
# S3 download logic built directly into signal_test.py this time,
# rather than a separate shell script).
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first so Docker can cache this layer —
# only re-runs if requirements.txt changes, not on every code edit.
# NOTE: this layer alone will be several GB given torch + transformers +
# datasets — expect this build to take noticeably longer than the other
# three projects in this portfolio.
COPY requirements.txt .
# torch is installed FIRST and separately, from PyTorch's own CPU-only
# index — pip's default torch install pulls the GPU/CUDA-enabled build
# (2GB+), which is completely wasted size for a container that will only
# ever run on Fargate's CPU-only compute. This one change alone cuts the
# torch download from 2GB+ down to a few hundred MB.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY . .

# Make sure output folders exist even before scripts create files in them
RUN mkdir -p data/raw data/processed results/eda_plots

# IMPORTANT — a real, deliberate trade-off, not an oversight: pretrained
# model weights (DistilBERT ~250MB, FinBERT ~440MB) are NOT baked into
# this image at build time. They download fresh from Hugging Face Hub
# every time the container actually RUNS model_finbert_zeroshot.py,
# model_distilbert_finetune.py, or score_risk_factors_sentiment.py —
# meaning every run needs real internet access and will re-download
# ~700MB combined. Baking the weights into the image instead would
# avoid this repeated download but make the image itself substantially
# larger and more complex to build; left as a known, documented
# limitation rather than solved here.

# Runtime is genuinely long for the full pipeline: Financial PhraseBank
# loading/training + fine-tuning DistilBERT (several minutes on CPU) +
# fetching and scoring 11 real SEC filings with FinBERT (thousands of
# sentence-level inference calls) can together take 30-60+ minutes on a
# modest Fargate task. This is fine for a batch job with no time limit,
# but very different from the other three projects' few-minutes runtimes
# — worth expecting, not being surprised by.

# Optional S3 upload/download: set at `docker run` time with
#   docker run -e S3_BUCKET=your-bucket-name <image>
# Every script's outputs are namespaced under financial-nlp-project/ in
# the bucket. signal_test.py additionally DOWNLOADS
# quarterly_revenue.csv from the shared bucket automatically if it's not
# found locally — the one place in this whole portfolio where a
# container depends on another project's S3 output existing first.

# Default: run the FULL pipeline across all three weeks' sub-pipelines,
# in dependency order. Given the long total runtime, it's often more
# practical to override this at `docker run` time and run just one
# sub-pipeline instead — see the three grouped examples below.
#
#   Financial PhraseBank pipeline only:
#     docker run <image> sh -c "python src/load_financial_phrasebank.py && python src/explore_sentiment_data.py && python src/model_baseline_tfidf.py && python src/diagnose_confusion.py && python src/model_finbert_zeroshot.py && python src/model_distilbert_finetune.py"
#
#   SEC filings pipeline only (needs Financial PhraseBank data already present, for the FinBERT step's comparison context):
#     docker run <image> sh -c "python src/fetch_10k_risk_factors.py && python src/score_risk_factors_sentiment.py"
#
#   Signal test only (needs Week 4's output already present):
#     docker run -e S3_BUCKET=your-bucket-name <image> sh -c "python src/signal_test.py && python src/outlier_sensitivity_check.py"
CMD ["sh", "-c", "\
    python src/load_financial_phrasebank.py && \
    python src/explore_sentiment_data.py && \
    python src/model_baseline_tfidf.py && \
    python src/diagnose_confusion.py && \
    python src/model_finbert_zeroshot.py && \
    python src/model_distilbert_finetune.py && \
    python src/fetch_10k_risk_factors.py && \
    python src/score_risk_factors_sentiment.py && \
    python src/signal_test.py && \
    python src/outlier_sensitivity_check.py \
"]




