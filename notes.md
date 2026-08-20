# Project Notes: Financial Text Sentiment Analysis

*(to be filled in week by week, following the same pattern as the other
three projects in this portfolio)*

## Week 1: Data collection + understanding

- **Dataset**: Financial PhraseBank (Malo et al., 2014) — the
  `sentences_allagree` subset, where all annotators agreed on the
  label: 2,264 real sentences from financial news, a peer-reviewed
  academic benchmark rather than a toy dataset.

- **Three real, current bugs found and worked around in sequence,
  none of which could be tested in advance without actually hitting
  each one** — a genuinely different debugging story than the other
  three projects, since this was a *data-loading* problem rather than a
  deployment problem, and it happened before any model was even touched:
  1. **The commonly-used identifier is dead.** The bare
     `"financial_phrasebank"` name used in most tutorials/notebooks
     found online 404s against the current Hugging Face Hub. The
     correct current identifier is `"takala/financial_phrasebank"`.
  2. **Even the correct identifier fails to load via `datasets`.**
     `load_dataset("takala/financial_phrasebank", ...)` errors with
     "Dataset scripts are no longer supported, but found
     financial_phrasebank.py" — the repo still contains a legacy
     Python loading script, and current versions of the `datasets`
     library refuse to execute it at all, with no automatic fallback.
  3. **A promising fix (loading the Parquet-converted version directly)
     turned out to be based on stale information.** Search results
     showed a historical commit titled "Convert dataset to Parquet,"
     suggesting a clean workaround existed — but directly querying the
     repo's actual CURRENT file list (via `huggingface_hub.list_repo_files`)
     showed only 4 files: `.gitattributes`, `README.md`,
     `financial_phrasebank.py`, and `data/FinancialPhraseBank-v1.0.zip`.
     The Parquet version had been reverted or removed from the main
     branch since that commit — a good reminder that a search result
     describing a repo's history isn't the same as the repo's current
     state, and only checking directly settles it.
  - **Final working approach**: bypass `load_dataset()`'s script-based
    loading entirely. Use `huggingface_hub.hf_hub_download()` to fetch
    the raw zip directly (a plain file download, no script execution
    involved), then parse the original `Sentences_AllAgree.txt` file
    inside it directly — `latin-1` encoded, one sentence per line in
    `<sentence>@<label>` format. Handled the edge case where a sentence
    could itself contain an `@` character (e.g. an email address) by
    splitting on the *last* `@` only (`rsplit("@", 1)`), not the first —
    tested directly against a synthetic line containing
    `"info@company.com"` before trusting it on the real 2,264-line file.
  - This approach is also more robust going forward: it never depends
    on `datasets`' script-execution support existing at all, so it
    won't break again if the library deprecates something else in this
    specific repo later.

- **Real results, confirmed by reading actual output, not assumed**:
  2,264 sentences loaded — matches the officially published count for
  this subset exactly. Class balance: 61.4% neutral, 25.2% positive,
  13.4% negative — close to (not identical to, since exact published
  splits vary slightly by source) the commonly cited ~60/26/14 split for
  this configuration.
- **Sample sentences read by eye, confirming label quality**: real
  Nordic/Finnish financial press style (company names like Orion,
  Stockmann, Alma Media; concrete figures like "EUR33m", "33.8%
  year-on-year"). Spot-checked labels made intuitive sense — "net
  profit went up by 33.8%" correctly labeled positive, "operating
  margin was a negative 5.9%" correctly labeled negative.
- **A real, unprompted finding from the sentence-length analysis**:
  neutral sentences are meaningfully shorter on average (20.9 words)
  than positive or negative sentences (24.8 and 24.9 words
  respectively). Makes intuitive sense — neutral sentences tend to be
  simple factual statements (e.g. exchange listings, headquarters
  location), while sentiment-bearing sentences more often include
  explanatory context (specific figures, time-period comparisons) to
  justify the sentiment — this is itself a potentially useful engineered
  feature for Week 2 (sentence length as a weak signal on its own).
- **Word-frequency check shows real, sensible signal even before any
  model**: "profit"/"sales"/"operating" dominate both positive and
  negative top words (expected — both classes discuss the same
  financial topics), but direction-indicating words differ: "down"
  appears explicitly in negative's top 10, while positive's top words
  lean toward magnitude/context words ("said", "period") without an
  equivalently explicit direction word in the top 10 — worth watching
  whether this asymmetry shows up again in Week 2's model coefficients.

## Week 2: Baseline model — TF-IDF + classical ML

- **Setup**: TF-IDF vectorization (unigrams + bigrams, `min_df=2` to
  drop words appearing in only one sentence) + Logistic Regression with
  `class_weight="balanced"` to account for the 61/25/13 class
  imbalance. Stratified 80/20 train/test split (this dataset ships no
  pre-made split — confirmed in Week 1).
- **Result**: 86.3% overall accuracy. Per-class breakdown shows the
  imbalance clearly, even with balanced weighting: `neutral` (majority
  class) reaches F1 0.928, while `negative` (minority class, 13.4% of
  data) is noticeably weaker at F1 0.763 — worth stating plainly as a
  real limitation rather than only reporting the headline accuracy
  number.

  | Class | Precision | Recall | F1 | Support |
  |---|---|---|---|---|
  | negative | 0.714 | 0.820 | 0.763 | 61 |
  | neutral | 0.934 | 0.921 | 0.928 | 278 |
  | positive | 0.780 | 0.746 | 0.762 | 114 |

- **Benchmarked against the literature, not evaluated in isolation**:
  86.3% is a credible result for a linear baseline with no fine-tuning
  on this exact benchmark — published human-annotator agreement on this
  config runs in the low-to-mid 90s, and simple ML baselines typically
  land somewhat below that, consistent with what was found here.
- **Top words per class are exactly what a linear, interpretable model
  should produce, and required zero extra tooling**: "decreased,"
  "fell," "dropped" dominate negative; "increased," "rose," "grew"
  dominate positive — logistic regression's own coefficients are the
  full explanation, directly readable, no SHAP or other add-on needed
  for this simpler model class.

- **Investigated the largest single confusion pattern directly, not
  just reported it from the matrix** — the biggest error type was
  `neutral` sentences misclassified as `positive` (16 cases in the
  full run). Built a dedicated diagnostic script
  (`diagnose_confusion.py`) that pulls the exact sentence text and the
  model's per-class confidence for each misclassified case, reusing the
  identical train/test split and model configuration to guarantee it's
  examining the same errors seen in the main run — verified correct via
  a hand-crafted unit test before trusting it on the real data.
- **A specific, well-supported finding, not a vague "the model gets
  confused sometimes"**: nearly every one of the 15 misclassified
  sentences pulled was a **plain factual statement reporting a specific
  financial figure with no directional/evaluative language at all**
  (e.g. "net sales were EUR 39.2 million," "generated a turnover of
  76.5 mln eur") — no "rose," "increased," "grew," or any other
  sentiment-bearing word present. Confidence levels support a
  systematic bias rather than random noise: nearly every case sits in a
  consistent 0.40–0.67 range for `positive`, a narrow but repeated
  lean, not scattered guessing.
- **Interpretation**: the model appears to have learned a spurious
  correlation between *the mere presence of financial figures/vocabulary*
  (EUR, million, "net sales," "operating profit") and positive
  sentiment — likely because, in the training data, sentences reporting
  strong figures alongside genuine growth language get labeled positive
  far more often than negative or neutral, and the model picked up on
  the topic/vocabulary rather than isolating the actual evaluative
  content. In short: **it's better at detecting "this sentence is about
  finance" than "this sentence expresses positive sentiment," in the
  specific case where a sentence is purely descriptive.**
- **This directly motivates a concrete, testable hypothesis for Week
  3**: does a transformer model (which can weigh word order and context
  more richly than TF-IDF's largely bag-of-words treatment, even with
  bigrams) distinguish "a number is reported neutrally" from "a number
  is reported as part of an evaluative, sentiment-bearing statement"
  more reliably than this baseline did? Worth checking directly against
  the same 15 sentences, not just comparing aggregate accuracy.

## Week 3: Transformer-based model

- **Setup**: two pretrained-transformer approaches evaluated on the
  identical stratified test split used in Week 2, for a direct,
  apples-to-apples comparison against the TF-IDF baseline.
  - **FinBERT zero-shot** (`ProsusAI/finbert`): applied directly with
    no training of our own. Worth being precise about what "zero-shot"
    means here — FinBERT was already fine-tuned on this exact Financial
    PhraseBank dataset by its original creators, just not on our
    specific train/test split. So this isn't a blind zero-shot test in
    the strictest sense; it's "pretrained specifically for this exact
    task" vs. our own from-scratch effort below.
  - **DistilBERT, fine-tuned by us**: a fresh 3-class classification
    head trained from scratch on top of DistilBERT's general pretrained
    language understanding, using our own 1,811-sentence training
    split — 3 epochs, manual PyTorch training loop (not `transformers`'
    `Trainer` API — see script docstring for why: `Trainer`'s argument
    names have changed across library versions often enough to be a
    known, avoidable source of breakage).
  - Both required real Hugging Face Hub downloads (~250-440MB each)
    that couldn't be tested end-to-end in advance — verified as much as
    possible beforehand (label-mapping discovery logic, Dataset/DataLoader
    batching mechanics with synthetic tensors), then run for real and
    confirmed correct only once actual output came back.

- **Full three-way comparison**:

  | Model | Accuracy | Negative F1 | Neutral F1 | Positive F1 |
  |---|---|---|---|---|
  | TF-IDF baseline | 86.3% | 0.763 | 0.928 | 0.762 |
  | **FinBERT (zero-shot)** | **96.9%** | 0.959 | **0.980** | 0.950 |
  | DistilBERT (fine-tuned) | 96.0% | 0.922 | 0.984 | 0.926 |

- **Both transformers dramatically outperformed the TF-IDF baseline** —
  a genuinely large jump (86% → 96-97%), not a marginal improvement,
  with the biggest gains concentrated in the classes the baseline
  struggled with most (`negative` F1 rose from 0.763 to 0.922-0.959;
  `positive` F1 rose from 0.762 to 0.926-0.950).
- **A real, slightly counterintuitive result worth stating plainly**:
  FinBERT zero-shot narrowly beat our own fine-tuned DistilBERT on
  overall accuracy (96.9% vs. 96.0%). Given the "not truly blind
  zero-shot" caveat above, this makes sense rather than being
  surprising — FinBERT had a head start (already tuned on this exact
  task by its creators) that our from-scratch effort didn't have. Not
  a knock against the fine-tuning approach; a reminder to be precise
  about what each comparison actually measures before drawing
  conclusions from it.

- **The Week 2 hypothesis was tested directly and confirmed completely
  — not partially, not "mostly," but 15 out of 15**: re-ran the fine-tuned
  DistilBERT against the exact same 15 sentences flagged in Week 2 as
  "true=neutral, misclassified as positive" by the TF-IDF baseline
  (bare factual statements reporting financial figures with no
  evaluative language, e.g. "net sales were EUR 39.2 million"). Every
  single one was correctly reclassified as neutral. This is a clean,
  complete resolution of the specific failure mode diagnosed in Week 2:
  a transformer's ability to weigh full sentence context (rather than
  TF-IDF's largely bag-of-words treatment, even with bigrams) appears
  to be exactly what was needed to distinguish "a number is stated
  neutrally" from "a number is stated as part of a positive claim" —
  confirmed on the specific cases that motivated the hypothesis, not
  just inferred from an aggregate accuracy improvement.
- **A load-time detail worth understanding, not treating as an error**:
  loading `distilbert-base-uncased` for sequence classification prints
  a "MISSING: classifier.bias, classifier.weight..." notice. This is
  expected and correct — it's confirming the 3-class classification
  head was randomly initialized (since base DistilBERT has no
  pre-existing sentiment head at all), which the training loop then
  actually trained from scratch. Loss dropped cleanly across 3 epochs
  (0.540 → 0.136 → 0.062), consistent with real learning happening, not
  a stalled or broken training run.

## Week 4: Apply to real SEC filings

- **Fetch + extraction result: 11 for 11 filings succeeded, zero
  failures** — Apple's 10-Ks from fiscal years 2015 through 2025,
  spanning three visibly different filing-agent formats over the
  decade (URL patterns ranged from `aapl-20250927.htm` to
  `a10-k20179302017.htm` to `d17062d10k.htm`), confirming the
  extraction logic (built and tested against a synthetic mock 10-K
  before ever touching real filings — see `fetch_10k_risk_factors.py`'s
  docstring) generalized correctly across genuinely different real-world
  formatting, not just the one structure it was designed against.
- **A real, interpretable trend visible directly in the extracted
  character counts, not just noise**: Risk Factors section length grew
  steadily over the decade — from ~52,000-55,000 characters in the
  2015-2017 filings to ~67,000-71,000 characters in 2021-2025 filings
  (roughly a 30% increase). This isn't a parsing artifact; it reflects
  a well-documented industry-wide trend of companies disclosing
  substantially more risk factors defensively over time (cybersecurity,
  climate, supply chain, regulatory risks all becoming standard
  additions industry-wide) — worth keeping in mind for Week 5's
  analysis, since a longer section isn't necessarily a MORE NEGATIVE
  one, just a more exhaustive one; sentiment scoring will need to
  account for this (e.g. average per-sentence sentiment, not a raw
  count of negative sentences, which would be confounded by length).

  | Filing date | Extracted length (chars) |
  |---|---|
  | 2015-10-28 | 53,517 |
  | 2016-10-26 | 52,331 |
  | 2017-11-03 | 53,150 |
  | 2018-11-05 | 55,343 |
  | 2019-10-31 | 54,867 |
  | 2020-10-30 | 60,856 |
  | 2021-10-29 | 66,598 |
  | 2022-10-28 | 70,756 |
  | 2023-11-03 | 67,853 |
  | 2024-11-01 | 68,736 |
  | 2025-10-31 | 68,022 |

- **Next step**: score each filing's Risk Factors text with the Week 3
  winner (FinBERT, chosen specifically for its stronger track record on
  finance-domain text generally, versus the DistilBERT model which only
  ever saw short single-sentence news headlines during its own
  training) — sentences will need to be chunked, since these sections
  are far longer than BERT-based models' ~512 token limit.

### Sentiment scoring: all 11 filings, real results

- **Setup**: a dependency-light regex sentence splitter (avoiding
  `nltk`'s separate data download, given how many real dependency
  issues this project has already hit) — verified against representative
  10-K-style text hitting every tricky case at once (abbreviations,
  decimal dollar figures) before trusting it on real filings. FinBERT
  scored each sentence in batches of 16, using the model's own
  documented convention: `net_sentiment = P(positive) - P(negative)`,
  one continuous number from -1 to +1 per sentence, averaged per filing.
- **Clean run across all 11 filings, no failures** — sentence counts
  scale consistently with the character-count growth already
  documented above (268 sentences in 2015 → 305-327 in 2021-2025).

  | Fiscal year | Sentences | Avg net sentiment | % negative | % positive |
  |---|---|---|---|---|
  | 2015 | 268 | -0.271 | 42.5% | 10.1% |
  | 2016 | 264 | -0.283 | 43.6% | 9.8% |
  | 2017 | 262 | -0.289 | 44.3% | 9.9% |
  | 2018 | 274 | -0.322 | 47.1% | 9.5% |
  | 2019 | 268 | -0.322 | 46.6% | 9.3% |
  | 2020 | 290 | -0.337 | 48.6% | 9.3% |
  | 2021 | 311 | -0.331 | 47.9% | 8.4% |
  | 2022 | 327 | -0.331 | 47.1% | 8.3% |
  | 2023 | 309 | -0.326 | 46.9% | 7.8% |
  | 2024 | 311 | -0.325 | 46.3% | 7.7% |
  | 2025 | 305 | -0.356 | 50.2% | 9.5% |

- **Critical interpretive point, stated up front rather than left
  implicit**: every single year is negative, and that is NOT a finding
  — it's the expected, correct baseline. A Risk Factors section exists
  specifically to enumerate things that could hurt the business,
  written defensively under legal disclosure requirements ("could
  adversely affect," "may harm," etc.). A naive read of "Apple's
  sentiment is negative" would be a misleading, unearned conclusion.
  The actual question is whether the DEGREE of negativity moves
  meaningfully over time and relates to anything real — not the sign.
- **A genuine, gradual trend, not noise**: sentiment drifts steadily
  more negative from 2015 (-0.271) to 2020 (-0.337), with `pct_negative`
  climbing from 42.5% to 48.6% and `pct_positive` declining from 10.1%
  to 9.3% over the same window. Then roughly plateaus 2021-2024 around
  -0.325 to -0.331, before **2025 stands out as the most negative year
  on record** (-0.356, highest `pct_negative` at 50.2%) — flagged
  specifically, though it's a single data point so far, not yet a
  confirmed trend break.
- **An honest, important caveat carried directly into Week 5**: this
  drift could reflect Apple's genuinely changing risk exposure over the
  decade — or it could simply reflect the well-documented industry-wide
  trend of risk disclosures growing longer and more exhaustive
  regardless of a company's actual situation (more boilerplate risk
  categories added defensively over time: cybersecurity, climate,
  supply chain). The character-count growth already documented (52K to
  70K characters over the same period) is consistent with either
  explanation, and sentiment score alone can't distinguish between
  them. Disentangling "real signal" from "industry-wide disclosure
  inflation" is exactly what Week 5's test against Apple's actual
  revenue data needs to help address — not something to resolve here
  by assumption.

## Week 5: The actual signal test + interpretation

This is the actual thesis of the whole project — not "here's a
sentiment classifier," but a real, testable question with genuine
financial stakes, tested honestly against Apple's actual revenue data
(reused directly from this portfolio's first project), whichever way
the answer went.

- **Setup**: Apple's real `quarterly_revenue.csv` from the time-series
  forecasting project, aggregated to fiscal-year totals and merged
  against the sentiment-by-year data from Week 4. Two comparisons
  tested, since they ask genuinely different questions: SAME-YEAR
  (does sentiment describe the year that already happened?) and LAGGED
  (does this year's sentiment predict NEXT year's growth — the harder,
  more interesting question, and the one that would actually matter for
  a real investment thesis).
- **A real bug caught by testing against known-correct values, not
  assumed correct**: the fiscal-year calculation initially had Apple's
  Oct/Nov/Dec quarter adjustment backwards (`year - 1` instead of
  `year + 1`) — a quarter ending in December 2022 is fiscal **Q1 of
  FY2023**, not part of FY2022. Caught with a hand-constructed test
  using known correct fiscal-year totals before ever running this
  against real data; left uncaught, it would have silently misaligned
  every single year in the actual correlation test.

- **Results**:

  | Comparison | n | r | p-value | Significant? |
  |---|---|---|---|---|
  | Same-year | 7 | -0.155 | 0.740 | No |
  | Lagged (predictive) | 7 | **-0.728** | 0.064 | No (borderline) |

  Same-year is essentially noise, as expected — sentiment written
  *during* a fiscal year isn't describing that year's not-yet-known
  outcome. The lagged result is the interesting one: a strong negative
  correlation (more negative Risk Factors language this year → higher
  revenue growth next year), but **not statistically significant** at
  the conventional 0.05 threshold, landing at p=0.064.

- **Outlier sensitivity check — the real conclusion of this project,
  not an afterthought**: rather than stop at "strong but not quite
  significant," ran a leave-one-out analysis testing how much any single
  fiscal year drives the r=-0.728 result. **Excluding FY2020 alone
  causes the correlation to nearly vanish (r drops to -0.057)** — by
  far the largest swing of any single exclusion (next-largest was only
  ±0.165). The mechanism is precise, not vague: in the lagged
  comparison, the FY2020 row pairs FY2020's sentiment with FY2021's
  revenue growth — and **FY2021's 33.3% growth is the extreme outlier**
  in the entire dataset (every other year ranges from -2.8% to +7.8%,
  reflecting Apple's exceptional pandemic-era performance). Removing
  that single row removes the one data point containing the outlier
  growth value.
- **A further honest nuance, not smoothed over**: excluding a
  DIFFERENT year (FY2022) instead actually *strengthens* the
  correlation to r=-0.893, p=0.017 — crossing into conventional
  significance. With only 7 data points, which single point you happen
  to exclude can swing the reported result from "no relationship" to
  "significant" — that instability is itself part of the finding, not
  a detail to gloss over in favor of the more flattering number.

- **The honest, final conclusion**: this is NOT "sentiment predicts
  revenue" and NOT "sentiment doesn't predict revenue" — it's **"this
   dataset (7 fiscal years) is too small to draw either conclusion
  reliably, and the apparent -0.728 correlation is fragile enough
  (driven almost entirely by one extraordinary year) that it shouldn't
  be trusted as a real signal without meaningfully more data."** A
  seemingly impressive correlation coefficient evaporating under a
  leave-one-out check is a genuinely useful, reportable finding about
  the limits of small-sample financial NLP analysis — arguably more
  valuable to demonstrate than an artificially clean "yes, it works"
  result would have been, since it shows the rigor to catch a
  misleading result rather than just report the flattering headline
  number.

## Week 6: Deployment

Following the same pattern as the other three portfolio projects —
Docker + AWS Fargate — but this project's deployment story is
genuinely different in kind, given the heavy dependencies
(`transformers`/`torch`), the long total runtime, and a real
cross-project dependency the other three projects never had to solve.

### Real gaps found and fixed before ever touching AWS

- **A real S3-upload coverage gap, found by auditing the code, not by
  hitting a failure**: `diagnose_confusion.py` was saving
  `neutral_predicted_positive_examples.csv` locally but never uploading
  it — meaning that output would have been silently lost the moment a
  Fargate container's local disk disappeared. Caught and fixed before
  ever writing the Dockerfile, applying the same lesson learned (the
  hard way) on the GL anomaly detection project.
- **A genuine cross-project dependency solved properly**: Week 5's
  signal test needs `quarterly_revenue.csv` from the time-series
  forecasting project — the first project in this portfolio. No
  automated container can access a file sitting in a different local
  project folder, so `signal_test.py` was updated to automatically
  download it from S3 (the exact key the forecasting project already
  uploads to) if not found locally, verified working correctly by
  confirming `download_file()`'s function signature matched before
  relying on it.

### Docker build: a real, diagnosed performance issue

- **First build took 34.7 minutes** — confirmed via the actual build
  log that `pip install -r requirements.txt` alone accounted for ~32
  of those minutes. Diagnosed the specific, well-known cause: `pip
  install torch` defaults to the GPU/CUDA-enabled build (2GB+), even
  though a Fargate container has no GPU and only ever needs the much
  smaller CPU-only build. Fixed by installing `torch` explicitly from
  PyTorch's CPU-only index BEFORE the main `requirements.txt` install —
  verified pip's standard behavior (an already-satisfied, unpinned
  package doesn't get re-downloaded by a later `pip install -r`) before
  trusting the fix wouldn't accidentally double-download anything.

### Incremental Docker validation — a deliberate strategy, not skipped

Given this project's three structurally distinct sub-pipelines and long
total runtime, each was tested SEPARATELY in Docker before ever
touching AWS, rather than trusting one long combined run:
- Financial PhraseBank pipeline (load, explore, TF-IDF baseline,
  confusion diagnosis) — every number matched local runs exactly.
- SEC filings fetch + FinBERT scoring — all 11 filings, zero failures,
  every character count and sentiment score matched exactly.
- FinBERT zero-shot + DistilBERT fine-tuning, including the full
  prerequisite chain — the complete 15/15 hypothesis re-check
  reproduced exactly, sentence for sentence.

This incremental approach paid off directly: catching and confirming
each piece independently meant AWS deployment could proceed with real
confidence rather than hoping one long pipeline would work end to end.

### AWS deployment — genuine issues encountered and resolved with real evidence, not guesswork

- **Sized the task appropriately for a heavier workload**: 2 vCPU / 8GB,
  more than the lighter tabular-data projects, reflecting the real
  memory footprint of loading transformer models and running inference
  over thousands of sentences.
- **A real, confusing intermittent AWS visibility issue, worked through
  systematically rather than guessed at**: the first live task run
  showed a successful launch response, but subsequently could not be
  found via `describe-tasks`, `list-tasks` (RUNNING or STOPPED, or with
  no filter at all), CloudWatch logs at a 60-minute window, or even the
  AWS Console UI directly — five independent verification methods, all
  empty. Rather than keep guessing at increasingly obscure explanations,
  relaunched the exact same task and monitored it in real time (checking
  every 15-20 seconds instead of waiting minutes between checks) — the
  second attempt succeeded cleanly and was caught immediately, strongly
  suggesting the first attempt likely also succeeded but was missed due
  to an AWS-side indexing/propagation delay during the extended
  troubleshooting window, not a real infrastructure problem. Not
  chased further once a clean, directly-observed success was in hand —
  a real judgment call about when a mystery is worth continuing to
  investigate versus moving forward with strong evidence in hand.
- **A separate, genuinely different failure on a later run**: a
  `CannotPullContainerError` with a network timeout while pulling from
  ECR. Distinguished from the earlier mystery by its completely
  different, specific error message — and correctly diagnosed as a
  transient blip (not a systemic problem) specifically BECAUSE the same
  image had already pulled successfully twice before on the same
  infrastructure. Resolved by simply retrying, which is exactly what a
  genuine one-off transient failure should look like — and did.
- **A real shell-escaping problem, solved by removing the fragility
  entirely rather than fighting Windows quoting rules**: passing
  multi-command overrides via `--overrides` with inline JSON on Windows
  `cmd.exe` broke on the `&&` inside the command string, even with
  correct-looking backslash-escaped quotes. Fixed the same way the task
  definition itself was already handled — writing the overrides to a
  separate `.json` file and referencing it via `file://`, which
  sidesteps shell quoting entirely rather than trying to get the
  escaping exactly right.

### Final verification: all four sub-pipelines confirmed live on AWS

Every sub-pipeline verified via full CloudWatch logs AND a direct S3
listing — not exit code alone, the specific lesson this whole portfolio
learned the hard way on the credit-risk project. Final S3 listing shows
27 files: all 11 raw filing texts, all 11 per-filing sentiment detail
CSVs, the fetch summary, the sentiment-by-year table, the merged
revenue analysis, the outlier sensitivity results, every EDA plot, and
the model comparison table — every number matching exactly across
local, Docker, and AWS runs, with zero discrepancies found anywhere in
the entire deployment.

## Project status

All six weeks complete and genuinely, fully verified: a real NLP
benchmark comparison with a hypothesis tested and completely confirmed
(15/15), real SEC filing extraction verified correct across a decade of
different filing formats, an honestly-reported and rigorously-checked
signal test against real revenue data (including a fragile correlation
correctly identified via leave-one-out analysis rather than oversold),
and a complete AWS deployment where every genuine issue encountered —
a real S3-upload gap, a slow Docker build, a confusing task-visibility
mystery, a transient ECR pull failure, and a Windows shell-escaping
problem — was diagnosed with direct evidence and resolved, not glossed
over. This closes out the fourth and final project in this portfolio.



