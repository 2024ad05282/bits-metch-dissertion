# Stage 1 build spec: settlement-fail prediction (M.Tech dissertation)

> **For Claude Code.** You are starting in an empty folder. Build Stage 1 of an M.Tech dissertation project end to end by following this spec. If this text was pasted into the chat, first create the `docs/` folder and save this text verbatim as `docs/STAGE1_SPEC.md`, so that later sessions can re-read it.

---

## 0. Context (read first)

**Project title.** "Risk, cost and capacity-aware corrective-action algorithm for settlement fails, with validated evidence rules and explicit escalation logic."

The project has two stages:

- **Stage 1 (this spec):** for each trade, predict the probability that it fails settlement, P(fail), and the likely cause, P(reason | fail), together with per-trade explanations. Stage 1 also contains a supporting study: when is a pretrained tabular foundation model preferable to tuned XGBoost?

**Pretrained model used.** The proposal names Google's TabFM, but the student has decided to use **TabPFN from Prior Labs, through its cloud API** (`tabpfn-client`), with `model_path="v4_default"`. This is expected to be TabPFN-4 (announced in December 2026). Prior Labs reports that TabPFN-4 can use up to 10 million training rows as context in a single forward pass, so the whole train set (about 2 million rows) can be one context. Its weights are not public yet, so the API is the only route. These figures are self-reported: confirm them in Phase 7. Call it "TabPFN" everywhere in code and reports, and record the switch in `docs/decisions.md` (the student will inform the supervisor).
- **Stage 2 (not in this spec):** a cost- and capacity-aware action engine that consumes the Stage 1 outputs. Stage 1 must export a clean, documented contract for it (Phase 9).

**Dataset.** Hugging Face dataset `rohanjain2312/settlement-trades-synthetic` (MIT licence, fully synthetic, seeded generator):

- about 3,144,572 trades over 503 business days (24 months), with 30 columns and an overall fail rate of 3.00%
- monthly trade files under `data/trades/`
- reference tables under `data/reference/` (counterparties, securities, calendar)
- a `truth/` folder with hidden generator internals
- `samples/`, `reports/` and `README.md`

Verify all of this against the README and the repository file list. Where they differ, the README wins; record the difference in `docs/decisions.md`.

**Columns (verify against the README):**

- **Identifiers, dates and size (never model inputs):** `trade_id`, `trade_date`, `settle_date`, `desk_id`, `cpty_id`, `sec_id`, `notional`
- **The 20 model features:**
  - categorical: `ssi_match_status`, `instruction_hour_bucket`, `cpty_type`, `asset_class`
  - binary: `corporate_action_in_window`, `is_cross_border`, `holiday_in_settlement_window`, `is_period_end`
  - numeric: `ssi_age_days`, `hours_to_confirmation`, `amendment_count`, `allocation_delay_hrs`, `chain_depth`, `obligation_coverage_ratio`, `cpty_fail_rate_30d`, `pair_history_trades_90d`, `security_fail_rate_30d`, `notional_vs_cpty_median`, `abs_price_deviation_bps`, `market_volatility_level`
- **Targets (never model inputs):**
  - `failed` (0/1)
  - `fail_reason` (`ssi_problem`, `shortfall`, `unmatched`, `other`; null when `failed = 0`)
  - `scenario_mask` (bitmask, used only for evaluation breakdowns)

**Published split (by trade month):** train = months 1–16, validation = months 17–20, test = months 21–24, with a 5-business-day gap between splits.

**Deadline.** The mid-semester review is on **18 December 2026**. Prioritise Phases 0–6 (see the milestone note after Phase 6).

---

## 1. Non-negotiable rules

1. **Forbidden inputs.** Model inputs come only from the 20 features, through one function, `get_model_inputs()`, which is the single source of truth. A unit test must fail if any forbidden column can reach a model.
2. **No `truth/` folder and no generator code.** Never download or read the dataset's `truth/` folder, and do not read the generator's source code. Stage 2 evidence rules must be written from domain knowledge, independent of the generator.
3. **Train-only fitting.** Every imputer, encoder, scaler, model and TabPFN context is fitted on, or drawn from, train months only. Validation is used for tuning and calibration.
4. **The test set is used once.** Every number reported before the freeze comes from validation. Test metrics come from a single `evaluate --final` run after the freeze (Phase 9). The Phase 10 study experiments may evaluate on test, but nothing may be tuned or selected from test results.
5. **No resampling of validation or test data.** If a test subsample is needed for compute reasons, it must be either a uniform random sample or carry inverse-probability weights, so that its metrics estimate the full test population. Never use "all fails plus some non-fails" without weights: that inflates PR-AUC.
6. **No invented numbers.** Reports are generated only from saved artifacts, and results are never hard-coded. Never invent external statistics (ESMA, ECB, DTCC, SEC, NY Fed); leave clearly marked placeholders for the student to fill in from sources.
7. **Secrets stay in `.env`.** The Prior Labs API token lives only in a git-ignored `.env` file that the student fills in themselves. Commit a `.env.example` with empty placeholders, and load values at runtime with `python-dotenv`. Never ask for the token in chat; never open, print, log or copy `.env` or its values; never hard-code a key. Add a test that fails if any git-tracked file contains a string starting with `tabpfn_sk_`. If a Hugging Face download is ever gated, ask the student to log in themselves with `huggingface-cli login` (or `hf auth login`).
8. **Reproducibility.** Everything is config-driven (YAML), with fixed seeds, pinned package versions, a pinned dataset revision and a run manifest saved for every run.
9. **Decision log.** Record every assumption or judgement call in `docs/decisions.md`: date, decision, alternatives and reason. This file feeds the dissertation's methodology section.
10. **Git stays local.** Do not add a remote or push anywhere unless the student asks.
11. **External API data.** Only this public synthetic dataset may be sent to the Prior Labs API. Never send confidential or employer data to it.

---

## 2. How to work

- Work phase by phase through Phases 0–11. Each phase has a definition of done (DoD); do not start a phase until the previous DoD is met.
- Build and run everything in **dev mode** first, on a small sample that keeps the time structure. Then run **full mode**.
- After each phase:
  - run `pytest`
  - update `PROGRESS.md`
  - commit with the message `phase N: <summary>`
  - give the student a short plain-language summary of what was done and what the results mean (the student may write in Hinglish; simple English or Hinglish is fine)
- Run long jobs (full-data tuning, TabPFN scoring, experiments) in the background with progress logs, and state the expected runtime before starting.
- **Stop and ask the student only at these checkpoints:**
  1. Python 3.10–3.12 is not available: ask them to install Python 3.11.
  2. The Prior Labs token is missing from `.env`, or authentication fails: ask the student to add or fix it in `.env` themselves, never in chat.
  3. A GPU stack (CUDA PyTorch) or any download larger than about 2 GB needs installing.
  4. Right before the one-time `evaluate --final` run.
  5. Any deviation from this spec, for example switching to a different pretrained model.
  6. Before any TabPFN API job whose estimated usage is more than half of the remaining quota.
- **Windows.** The student uses Windows 11. Use `pathlib`, avoid `make` and shell-specific tricks, and call the venv interpreter directly: `.venv/Scripts/python` on Windows, `.venv/bin/python` elsewhere.

---

## 3. Repository layout (create in Phase 0)

```
.
├── README.md                  # what this is, how to reproduce, index of results
├── CLAUDE.md                  # short rules for future Claude sessions (section 1 + key commands)
├── PROGRESS.md                # phase checklist
├── pyproject.toml             # package "settlefail", src layout, editable install
├── requirements.txt           # direct dependencies
├── requirements.lock.txt      # pip freeze after install
├── .env.example               # committed: placeholders only (TABPFN_CLIENT_API_URL, empty TABPFN_ACCESS_TOKEN)
├── .env                       # git-ignored: filled in by the student only
├── .gitignore                 # .env, data/, outputs/, .venv/, caches, *.parquet, *.pkl, *.joblib
├── configs/
│   ├── base.yaml
│   ├── dev.yaml               # overrides: sample fraction, fewer trials, smaller bootstrap
│   └── full.yaml
├── docs/
│   ├── STAGE1_SPEC.md         # this file
│   ├── decisions.md
│   ├── data_dictionary.md
│   └── stage2_contract.md
├── data/                      # git-ignored
│   ├── raw/                   # layer 1: untouched download + MANIFEST.json
│   ├── interim/               # layer 2: merged, typed, validated
│   └── processed/{dev,full}/  # layer 3: split files, model-ready
├── src/settlefail/
│   ├── cli.py                 # all commands (Typer or argparse)
│   ├── config.py
│   ├── data/          download.py, load.py, validate.py, split.py, sample.py, calendar.py
│   ├── audit/         leakage.py, stats_tests.py, drift.py, multicollinearity.py, missingness.py
│   ├── eda/           eda.py, plots.py, realism.py
│   ├── features/      preprocess.py   # get_model_inputs(), fitted transformers
│   ├── models/        logreg.py, xgb.py, tabpfn.py, context.py, reason.py,
│   │                  calibration.py, routing.py, explain.py
│   ├── evaluation/    metrics.py, topk.py, bootstrap.py, delong.py, stats.py, timing.py, report.py
│   ├── experiments/   learning_curve.py, failure_rate.py, cold_start.py, drift.py, context_selection.py
│   └── utils/         io.py, logging.py, seed.py, manifest.py
├── tests/                     # pytest unit tests
├── notebooks/                 # optional read-only views of results; no core logic here
├── reports/                   # generated markdown + figures/ + tables/ (small; commit them)
└── outputs/                   # git-ignored: models/, scores/, runs/<timestamp>_<command>/
```

---

## 4. Configuration (`configs/base.yaml`, starting values)

```yaml
project:
  seed: 42
  mode: dev                      # dev | full
paths:
  raw: data/raw
  interim: data/interim
  processed: data/processed
  outputs: outputs
  reports: reports
data:
  hf_repo: rohanjain2312/settlement-trades-synthetic
  hf_revision: null              # set to the dataset commit SHA after the first download
  allow_patterns: ["README.md", "data/*", "reports/*", "samples/*"]
  ignore_patterns: ["truth/*"]
  dev_sample_frac_per_month: 0.02
split:
  by: trade_date                 # month index 1..24
  train_months: [1, 16]
  val_tune_months: [17, 18]      # hyperparameter tuning, early stopping
  val_cal_months: [19, 20]       # calibration, routing, thresholds
  test_months: [21, 24]
  gap_business_days: 5
features:
  categorical: [ssi_match_status, instruction_hour_bucket, cpty_type, asset_class]
  binary: [corporate_action_in_window, is_cross_border, holiday_in_settlement_window, is_period_end]
  numeric: [ssi_age_days, hours_to_confirmation, amendment_count, allocation_delay_hrs,
            chain_depth, obligation_coverage_ratio, cpty_fail_rate_30d, pair_history_trades_90d,
            security_fail_rate_30d, notional_vs_cpty_median, abs_price_deviation_bps,
            market_volatility_level]
  forbidden: [trade_id, trade_date, settle_date, desk_id, cpty_id, sec_id, notional,
              failed, fail_reason, scenario_mask]
targets:
  binary: failed
  reason: fail_reason
  reason_classes: [ssi_problem, shortfall, unmatched, other]
evaluation:
  daily_group_col: settle_date
  topk: [0.01, 0.02, 0.05]
  thresholds: [f1_max, youden, precision_50]   # chosen on val_cal, applied unchanged to test
  bootstrap_B: 1000              # dev: 200
  ci: 0.95
  alpha: 0.05
  ece_bins: 15
xgb:
  optuna_trials: 60              # dev: 15
  early_stopping_rounds: 100
tabpfn:
  backend: api                         # Prior Labs cloud API via tabpfn-client
  client_version: "0.11.2"
  api_url_env: TABPFN_CLIENT_API_URL   # value lives in .env
  token_env: TABPFN_ACCESS_TOKEN       # value lives in .env, filled in by the student
  model_path: v4_default
  n_estimators: 8
  strategies: [full_train, random, failure_enriched, nearest_neighbour]   # full_train is the main configuration
  context_sizes: [10000, 100000, 500000]   # for the selected-context strategies
  max_context_rows: null               # set from the API docs in Phase 7 (TabPFN-4 is reported at 10,000,000); larger row sets use a chunk ensemble
  enrichment_rates: [0.10, 0.30, 0.50]
  nn_clusters: 20                      # fewer clusters = fewer API fit calls
  predict_batch_rows: 5000             # adjust to the API's documented limit
  eval_sample_rows: 100000             # fixed uniform test sample for head-to-head comparisons; lower it if the quota requires
  quota_ask_fraction: 0.5              # ask before a job uses more than this share of the remaining quota
experiments:
  seeds: [0, 1, 2, 3, 4]
  learning_curve_sizes: [1000, 10000, 100000, 500000, 1000000]   # plus the full train set
  failure_rates: [0.30, 0.10, 0.03]
  failure_sweep_size: 10000
  cold_start_rows: [0, 100, 200, 500]
```

**Why validation is split in two.** `val_tune` (months 17–18) is used for hyperparameters and early stopping. `val_cal` (months 19–20) is used for calibration, routing and thresholds. This way, those choices are not made on the same data that was used for tuning. Record this in `docs/decisions.md` as a sub-split of the proposal's validation period.

---

## 5. Phases

### Phase 0: Environment and repo bootstrap

1. Check the Python version, git, free disk space (at least 3 GB), RAM, GPU (`nvidia-smi`) and CPU cores. Save the results to `reports/environment.md`.
2. Run `git init` (branch `main`). Create the layout from section 3, plus `.gitignore`, a README skeleton, `CLAUDE.md`, `PROGRESS.md` and `docs/decisions.md`.
3. Create `.venv` and install: pandas, pyarrow, numpy, scipy, scikit-learn, xgboost, optuna, shap, statsmodels, scikit-posthocs, matplotlib, huggingface_hub, pyyaml, python-dotenv, typer, tqdm, psutil, joblib, pytest and ruff. `tabpfn-client==0.11.2` comes in Phase 7. Write `requirements.lock.txt`.
4. Create `.env.example` containing `TABPFN_CLIENT_API_URL=https://api.priorlabs.ai` and an empty `TABPFN_ACCESS_TOKEN=`, and make sure `.env` is listed in `.gitignore`. Tell the student to copy `.env.example` to `.env` and paste their token into `.env` themselves, in their own editor.
5. Create a CLI skeleton with a `setup-check` command, and add a smoke test. `setup-check` reports whether `.env` exists and whether the token variable is set, without ever printing its value.

**DoD:** `python -m settlefail.cli setup-check` works, `pytest` passes, and the first commit is made.

### Phase 1: Data acquisition and data layers

1. **Download (layer 1, raw).** First list the repository files and confirm the layout. Then call `huggingface_hub.snapshot_download(repo_type="dataset", ...)` with `allow_patterns` and `ignore_patterns` from the config, so that nothing under `truth/` is fetched.
   - Record the dataset commit SHA and a SHA-256 hash per file in `data/raw/MANIFEST.json`, and pin the revision in the config.
   - Never modify `data/raw/`.
2. **Read the README.** Record in `docs/decisions.md`: the official column list, the category values, the exact split and gap rule, and anything that differs from this spec.
3. **Interim layer (layer 2).**
   - Concatenate the monthly trade files into one table with memory-efficient dtypes (category, float32, int8/int16).
   - Add helper columns that are not model inputs:
     - `month_idx`: 1–24, from `trade_date`
     - `settlement_lag_bd`: business days between `trade_date` and `settle_date`, using the reference calendar
   - Save the result as `data/interim/trades.parquet`.
4. **Validation checks.** Fail loudly, and write the results to `reports/tables/data_validation.csv`:
   - all 30 expected columns are present with sensible dtypes, and `trade_id` is unique
   - `settle_date >= trade_date`, and the `settlement_lag_bd` distribution looks sensible (expect mostly T+1/T+2)
   - category values match the README (no unexpected values)
   - `failed` is in {0, 1}; `fail_reason` is null **if and only if** `failed = 0`; reason values are one of the 4 classes
   - the overall fail rate is about 3.00%, and the reason shares are about 29.8 / 24.9 / 18.8 / 26.5% (tolerance ±0.5 percentage points; report the actual values)
   - null rate per column, and value ranges (min, max, quantiles)
   - the row count is about 3,144,572, with 503 distinct business days
5. **Processed layer (layer 3).**
   - Assign splits by trade month: `train` = months 1–16, `val_tune` = 17–18, `val_cal` = 19–20, `test` = 21–24.
   - Apply the 5-business-day gap exactly as the README defines it. If the README is ambiguous, drop the last 5 business days before each boundary (the end of month 16 and the end of month 20). That way every train label is known before validation starts, and the test set stays intact. Settlement lag is at most 2–3 business days, which is under 5. Record this as a decision.
   - Dev sample: a seeded random sample from each month, so that every split exists.
   - Save `data/processed/{dev,full}/{train,val_tune,val_cal,test}.parquet` and `split_summary.csv`, with rows, fails, fail rate, reason mix and date range per split.
6. **Single source of truth.** `features/preprocess.py::get_model_inputs(df)` returns only the 20 features.

**Tests:**
- splits do not overlap and respect the months and the gap
- no test dates appear in train
- forbidden columns are never returned by `get_model_inputs`
- `failed` and `fail_reason` are consistent

**DoD:** the validation report is clean (or every exception is explained in `decisions.md`), the split summary is saved, tests pass, and the phase is committed.

### Phase 2: Data audit → `reports/01_data_audit.md` (deliverable D1)

With about 2 million training rows, nearly every test will be "significant". Report **effect sizes with CIs** next to the p-values, and base conclusions on the effect sizes.

| Purpose | Method |
|---|---|
| Split integrity: fail rate and reason mix across splits | Chi-square test of independence + Cramér's V |
| Temporal drift (train vs val_tune, val_cal and test; features only, no labels) | Two-sample KS (numeric); chi-square (categorical); PSI with 10 train-quantile bins, flagged above 0.2; PSI per month against the train baseline |
| Association of each feature with failure (train only) | Mann–Whitney U + rank-biserial correlation (numeric); chi-square + Cramér's V (categorical); Benjamini–Hochberg FDR across features |
| Leakage screen (train only) | Single-feature ROC-AUC and PR-AUC; flag ROC-AUC ≥ 0.95 |
| Point-in-time check of `cpty_fail_rate_30d` and `security_fail_rate_30d` | See the note below this table |
| Multicollinearity (for LR) | Spearman correlation heatmap; VIF on a 200k-row train sample, flagged above 10 |
| Missingness | Null rate per feature per split; fail rate for null vs non-null rows. Nulls may be informative (e.g. confirmation not yet received). Decide on imputation and missing indicators |
| Near-constant features | Variance and unique counts, especially for `market_volatility_level` |

**Point-in-time check, in detail.** Recompute two versions of each rolling feature for the same entity over the prior 30 days:

- a past-only version, using only trades with `settle_date < trade_date`
- a "leaky" version that also includes outcomes not yet known at `trade_date`

Report the Spearman correlation of the provided feature with each version. If the provided feature tracks the leaky version more closely, flag possible leakage. The smoothing method differs, so exact equality is not expected.

**DoD:** the report has tables, figures and a "flags and actions" section; decisions are recorded; the phase is committed.

### Phase 3: EDA → `reports/02_eda.md`

Label-based analyses (fail rates, reason mixes) use **train + validation only**. The test set may be used only for unlabelled feature distributions.

Save figures as PNG (300 dpi) + SVG, and tables as CSV + markdown. Produce:

- daily volume and daily fails over time, and fail rate by month
- fail rate and reason mix by `asset_class`, `cpty_type`, `ssi_match_status` and `instruction_hour_bucket`
- fail rate by `is_period_end`, `holiday_in_settlement_window`, `is_cross_border`, `corporate_action_in_window` and volatility buckets
- fail rate by settlement cycle (`settlement_lag_bd`: T+1 vs T+2), for the later T+1 what-if
- numeric feature distributions split by `failed` (log scale where skewed)
- a missingness table and cardinalities
- a segment table for `asset_class × cpty_type`: rows, fails and fail rate (this shows the thin segments)
- counterparties:
  - trades per counterparty
  - fail concentration (the share of fails that come from the top 10% of counterparties)
  - the share of val/test trades whose `cpty_id` never appears in train (cold start)
- notional distribution by asset class
- **Realism-check table (template).** Synthetic-side numbers next to empty "public statistic" and "source" columns, for the student to fill in. Do not invent the external numbers. Synthetic-side rows:
  - overall fail rate
  - fail rate by asset class
  - period-end vs not
  - volatility effect
  - cross-border effect
  - reason mix

**DoD:** the report renders with all figures, and the phase is committed.

### Phase 4: Preprocessing and binary baselines

**Preprocessor.** Fit it on train only and save it:
- one-hot encoding for categoricals (`handle_unknown="ignore"`)
- median imputation + missing-indicator columns
- standard scaling (LR only)

XGBoost uses NaN natively and one-hot categoricals, without scaling.

**Logistic regression.** Use `class_weight="balanced"`, and tune C on a log grid (for example 1e-3 to 1e2) by val_tune PR-AUC.

**XGBoost.**
- Settings: `tree_method="hist"` (`device="cuda"` if a GPU is available), `objective="binary:logistic"`, `eval_metric="aucpr"`, and early stopping on val_tune.
- `scale_pos_weight` = n_neg / n_pos from train (about 32). Let Optuna also try 1. Calibration in Phase 6 corrects the resulting probability bias.
- Run a seeded Optuna TPE search over:
  - `max_depth`: 3–10
  - `learning_rate`: 0.01–0.3 (log scale)
  - `min_child_weight`: 1–50 (log scale)
  - `subsample`: 0.5–1
  - `colsample_bytree`: 0.5–1
  - `reg_lambda`: 1e-3–10 (log scale)
  - `reg_alpha`: 1e-3–10 (log scale)
  - `gamma`: 0–5
  - `n_estimators`: up to 3000, with early stopping after 100 rounds
- Save the best parameters, the trial history and the model.

**Scoring.** Score val_tune and val_cal, and save the raw scores. Test is scored later.

**DoD:** val_cal metrics with bootstrap CIs for both models (metric definitions are in Phase 9), and tuning curves; the phase is committed.

### Phase 5: Reason model, P(reason | fail) → `reports/04_reason_model.md`

1. Train on **failed trades only** from the train months, with target `fail_reason` (4 classes).
2. Build two models:
   - multinomial LR with balanced class weights
   - XGBoost `multi:softprob` with balanced sample weights, tuned with Optuna on val_tune failed trades (objective: multi-class log loss; also report macro-F1)
3. Evaluate on val_cal failed trades:
   - macro-F1, plus precision and recall per class
   - confusion matrix and log loss
   - top-label calibration (ECE)
   - McNemar's test between the two models
4. Output P(reason | fail) for **every** trade in val_cal and test (each row sums to 1). Also output the joint probability P(fail) × P(reason | fail) for Stage 2.
5. Optional (Phase 7 onwards): TabPFN multi-class through the API, if the usage quota allows.

**DoD:** report and saved models; the phase is committed.

### Phase 6: Calibration and explanations → `reports/05_calibration.md`

**Calibration.**
1. For each binary model, fit both Platt (sigmoid) and isotonic calibration on val_cal, using 5-fold **day-blocked cross-fitting**. This gives out-of-fold calibrated val_cal scores, which are honest scores for tuning Stage 2.
2. Pick the method with the lower out-of-fold Brier score, and refit it on all of val_cal for use on test.
3. Report before/after metrics:
   - Brier score
   - ECE with 15 equal-mass bins (primary) and with 15 equal-width bins (secondary). Most probabilities are near 0, so equal-width bins put almost everything in the first bin.
   - reliability diagrams

**Explanations.**
- Compute XGBoost per-trade contributions with `booster.predict(..., pred_contribs=True)` (TreeSHAP), and aggregate one-hot contributions back to the original feature name.
- Save the top 3 features per trade (name, value and signed contribution) for val_cal and test.
- Make a global mean-|SHAP| bar chart, and a beeswarm plot on a sample.

**DoD:** report, calibrated score files and SHAP files; the phase is committed.

> **Mid-semester milestone (18 Dec 2026).** Phases 0–6 are complete in dev mode, and Phases 4–6 have also run in full mode if time allows. Report validation (val_cal) results only; test results come after the freeze.

### Phase 7: TabPFN through the Prior Labs API, with context selection

1. **Research first, before writing any code.** Read the `tabpfn-client` 0.11.2 documentation (its PyPI page and the PriorLabs GitHub README) and the Prior Labs API docs. Record in `decisions.md`:
   - how authentication works, and which `model_path` options exist (what `v4_default` refers to)
   - limits: maximum context rows and features per `fit` (TabPFN-4 is reported to take up to 10 million training rows in one forward pass, with KV-cache support reportedly capped at 4 million rows; confirm both for the API), maximum rows per `predict`, maximum upload size, and request timeouts
   - the usage quota (how usage is counted, daily limits), rate limits, and whether the client can report remaining usage
   - how it handles categorical and missing values, and multi-class support
   - terms of use and data retention (confirm that academic use is allowed)
   - reproducibility options (`random_state`, model versioning)
   
   **Setup.** The student copies `.env.example` to `.env` and pastes the token there. In code:
   - call `load_dotenv()`
   - set `TABPFN_CLIENT_API_URL` in `os.environ` **before** importing `tabpfn_client`
   - call `set_access_token(...)` with the value of the `TABPFN_ACCESS_TOKEN` environment variable
   - create `TabPFNClassifier(n_estimators=..., model_path=...)` with the values from the config
   
   Run a tiny smoke test (about 200 dev rows) to confirm access. If the token is missing or authentication fails, that is **checkpoint 2**: ask the student to fix `.env` themselves, and never ask for the token in chat.
2. **Wrapper** (`models/tabpfn.py`): `fit_context(X_ctx, y_ctx)` and `predict_proba(X)`, with:
   - prediction batching (`predict_batch_rows` from the config, within the API limits)
   - retries with exponential backoff for rate-limit and network errors
   - a disk cache of predictions, keyed by a hash of the context, the scored rows, `model_path` and `n_estimators`, so the same call is never paid for twice
   - a usage log in `outputs/tabpfn_usage.csv` (timestamp, call type, rows, features, duration), and a budget guard that stops before a job crosses `quota_ask_fraction`
   - timing hooks
   - large contexts: use the client's documented upload method for a context of about 2 million rows; if one upload is too large or times out, stop and report at checkpoint 6 instead of silently subsampling
3. **Context selection** (`models/context.py`). The context always comes from train months only. Four strategies:
   - `full_train`: the entire train set as one context (about 2 million rows), when it fits within `max_context_rows` and the API's upload limits. This is the main TabPFN configuration, because XGBoost trains on exactly the same rows.
   - `random`: a uniform sample of k train rows (natural fail rate of about 3%)
   - `failure_enriched`: a stratified sample with a target fail share (10%, 30% or 50%, from the config), stratified by month and `asset_class`
   - `nearest_neighbour`:
     - standardise the features
     - cluster the rows to be scored (MiniBatchKMeans, C clusters from the config; each cluster costs one API `fit` call)
     - for each cluster centroid, retrieve the k nearest train rows
     - top up with the nearest failed trades so that each context has a minimum fail share
     - score each cluster with its own context
   
   **Prior correction** for enriched contexts, applied before calibration. With context fail share π_c and true train fail rate π:
   `p' = p·(π/π_c) / (p·(π/π_c) + (1−p)·((1−π)/(1−π_c)))`
4. **Timing test, then score.** Before the first `full_train` call, run a timing test (for example a 100,000-row context and 1,000 scored rows), extrapolate the time and API usage of the full runs, and apply the usage check. Always score `full_train`, the main configuration. On val_tune (on a uniform sample if needed), compare the selected-context strategies with it, to see whether a smaller context can match it. Then score val_cal with `full_train`, and with the best selected context if it differs and the quota allows, fully or on a uniform or weighted sample (rule 5), and calibrate as in Phase 6.
5. Record latency (ms per 1,000 trades) and peak memory for **all** models. For TabPFN, latency is API wall-clock time including the network, so report it separately: it is not comparable with local CPU or GPU timings.
6. **Reproducibility of a cloud model.** For every run, record the `tabpfn-client` version, `model_path`, `n_estimators`, any model version string the API returns, and the date. The server-side model can change over time; list this as a threat to validity.

**DoD:** TabPFN val_cal metrics with CIs, compared against LR and XGBoost, plus a compute profile and the API usage log; the phase is committed.

### Phase 8: Segment routing

- **Segments:** `asset_class × cpty_type` (configurable), plus a `cold_start` flag for counterparties unseen in train. The flag is known at prediction time.
- **Routing rule** (fitted on val_cal). Route a segment to TabPFN if either condition holds:
  - it has fewer than N train fails (N chosen on val_cal), **or**
  - TabPFN's val_cal PR-AUC in that segment beats XGBoost with the paired-bootstrap 90% CI above 0, and the segment has at least 30 val_cal fails.
  
  Otherwise route it to XGBoost. Calibrate each model first, then route. On test, TabPFN scores only the routed segments (in full, so `p_fail_final` covers every trade) and the fixed comparison sample from Phase 9, which keeps API usage down.
- **Outputs:**
  - `p_fail_final` and `model_used` per trade
  - a routing table with: segment, train rows, train fails, val PR-AUC per model, and the decision

**DoD:** a routed-vs-single-model comparison on val_cal and the routing table; the phase is committed.

### Phase 9: Evaluation harness, freeze, one-time test evaluation, Stage 2 export → `reports/03_stage1_results.md` (deliverable D2)

**Metric definitions** (implement in `evaluation/`, and unit-test each one):

- **PR-AUC** = average precision (`average_precision_score`, step-wise; say so in the report). This is the primary metric.
- **Recall at 50% precision** = the highest recall among thresholds with precision ≥ 0.5.
- **Top-k capture**, for k = 1%, 2% and 5%:
  - group trades by day (`settle_date`, configurable)
  - rank each day's trades by score and take the top ⌈k·n_day⌉
  - count how many of that day's fails were captured
  - report the micro version (total captured ÷ total fails) as primary, and the mean across days as secondary
- **Balanced accuracy** at the threshold that maximises Youden's J on val_cal.
- **Threshold metrics:** accuracy, precision, recall, F1, specificity and the confusion matrix (TP, FP, TN, FN), at the three thresholds in `evaluation.thresholds`: the F1-maximising threshold, the Youden's J threshold, and the threshold with the highest recall at precision ≥ 0.5. Choose each on val_cal (calibrated scores) and apply it unchanged to test. On val_cal these metrics are in-sample, so label them as optimistic.
- **No-skill baseline row:** always show an "always predict no-fail" row next to the models: accuracy = 1 − fail rate (about 97%), precision undefined, recall 0, F1 0, PR-AUC ≈ fail rate, top-k capture ≈ k (random order). Never present accuracy without this row.
- **Top-k precision:** the share of each day's top-k% flagged trades that actually fail, reported next to top-k capture.
- **Secondary:** ROC-AUC, Brier score, ECE, latency and memory.

**Statistics:**

- **95% CIs:** bootstrap with B = 1000 (200 in dev). Resample **settlement days** with replacement within each month (blocked and stratified), and use percentile intervals.
- **PR-AUC difference between two models:** paired bootstrap on identical resamples, with two-sided p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)). The same paired bootstrap gives CIs and p-values for differences in F1, precision, recall, accuracy and top-k capture.
- **ROC-AUC difference:** fast DeLong (Sun & Xu, 2014). Unit-test it against the bootstrap on synthetic data.
- **Paired decisions at fixed thresholds, and reason-model correctness:** McNemar (exact when there are fewer than 25 discordant pairs).
- **Across seeds, months or segments:** Wilcoxon signed-rank for 2 models; Friedman + Nemenyi post-hoc for more than 2.
- **Multiple comparisons:** Holm–Bonferroni within each family of comparisons, at α = 0.05. Always report effect sizes with CIs.

**Fair comparison rules (TabPFN vs XGBoost and LR).** These apply to every comparison that involves TabPFN: on val_cal in Phases 7–8 and on test in Phases 9–10.
- Same inputs (the 20 features) and the same training period (train months only; TabPFN's context comes from there too).
- Same selection data: val_tune is used both for XGBoost tuning and for choosing TabPFN's strategy and context size.
- The same calibration procedure on val_cal (Phase 6), and the same metrics and statistical tests.
- Head-to-head comparisons always use exactly the same rows. On test, because of the API quota, TabPFN scores one fixed uniform sample: seeded, with the same fraction of trades from every settlement day, sized by `tabpfn.eval_sample_rows` and recorded in `decisions.md`. If the quota allows TabPFN to score the full test set, use the full test set instead, and record that. Every paired test that involves TabPFN uses the same rows. LR, XGBoost and the routed model are also reported on the full test set.
- Comparisons between TabPFN strategies belong to the Phase 10 context-selection experiment.
- **Headline comparison: the same rows for both models.** XGBoost trained on the full train set vs TabPFN with the full train set as its context (`full_train`). If the full train set does not fit in one context, use the chunk ensemble from the Phase 10 equal-data rule, and say so. TabPFN with its best selected context, if different, is reported as a second TabPFN row.
- Label every comparison in the reports as **equal data** (both models see exactly the same rows: the headline comparison, and the Phase 10 learning-curve and failure-rate experiments) or **practical** (the models use different data, for example TabPFN with a smaller selected context).

**Freeze and test.**
1. When Phases 4–8 are final, commit and tag `stage1-freeze`.
2. Then (checkpoint 4) run `evaluate --final`.
3. This writes `outputs/TEST_EVALUATED.lock` with a timestamp, the git hash and a config hash. A second run refuses unless `--force` is passed with a reason, which is appended to `decisions.md`.

**Results tables:**
- every model (LR, XGBoost, TabPFN, routed) × every metric, with 95% CIs, on the comparison sample; LR, XGBoost and the routed model also on the full test set
- pairwise comparisons against LR (as stated in the proposal) and against XGBoost, with Holm-corrected p-values
- results per test month and per segment
- the reason-model table

**Stage 2 contract** (`docs/stage2_contract.md` and `outputs/stage1/schema.json`):

- `outputs/stage1/scores_{val_cal,test}.parquet` with these columns:
  - `trade_id`, `trade_date`, `settle_date`, `desk_id`, `cpty_id`, `sec_id`, `notional`, `asset_class`, `cpty_type`, `settlement_lag_bd`, `split`, `cold_start`
  - `p_fail_lr`, `p_fail_xgb`, `p_fail_tabpfn` (nullable), `p_fail_final`, `model_used`
  - `p_reason_ssi_problem`, `p_reason_shortfall`, `p_reason_unmatched`, `p_reason_other`
  - `shap_top{1,2,3}_{feature,value,contrib}`
  
  The val_cal scores must be the out-of-fold calibrated ones.
- `outputs/stage1/labels_{val_cal,test}.parquet`: `trade_id`, `failed`, `fail_reason`, `scenario_mask`, clearly marked **evaluation only**.
- Stage 2 joins the raw features from `data/processed/full/*.parquet` by `trade_id`, and uses the same daily grouping column (`settle_date`).

**DoD:** the report has the test results; the contract files are validated against the schema by a test; the phase is committed and tagged.

### Phase 10: TabPFN vs XGBoost study (supporting study, O2) → `reports/06_tabpfn_study.md` (deliverable D4)

All experiments use:
- seeds 0–4
- the same fixed evaluation set as the Phase 9 head-to-head comparisons; an experiment that targets one segment (cold start) may score that segment of test in full if the quota allows. Record the choice in `decisions.md`
- CIs and Holm-corrected comparisons

Nothing is tuned on test.

Before each experiment, estimate its TabPFN API usage (number of `fit` and `predict` calls, rows × features) and compare it with the remaining quota. If it is more than half of the remaining quota, that is checkpoint 6. Cap context sizes at the API's documented maximum.

| Experiment | Design | Output |
|---|---|---|
| Learning curve | Train sizes 1k, 10k, 100k, 500k and 1M (stratified from train at the natural fail rate), plus full (the Phase 9 headline run; reuse its scores). Models: LR, XGBoost (light tuning on val_tune), TabPFN with exactly the same rows as context (equal-data rule below) | PR-AUC, top-k capture, and precision, recall and F1 at the val_cal thresholds, vs size, with CI bands |
| Failure-rate sweep | Fixed size (e.g. 10k); training fail share of 30%, 10% and 3%, made by subsampling non-fails; both models get the same rows (equal-data rule below); evaluate on natural-rate data | PR-AUC, and Brier after prior correction, per rate |
| Cold start | Hold out one `asset_class` (repeat for each), or one `cpty_type`, from train. Add back 0, 100, 200 and 500 rows of it: XGBoost is retrained with them, TabPFN gets them in its context. Evaluate on that segment in test | PR-AUC vs rows added |
| Drift | Per test month, compare: XGBoost (train only); TabPFN with a static context; TabPFN with a rolling context, refreshed each test month with trades whose outcome was known before the month started (time-respecting, and documented as a separate setting). Optionally, XGBoost refitted monthly on the same data, for fairness | Metric per month |
| Context selection | Selected-context strategies × context size × enrichment rate, compared with `full_train`: can a smaller context match the full one at lower cost and latency? | Table + plot, with `full_train` as a reference line |
| Calibration | Brier and ECE before and after calibration, per model | Reliability diagrams |
| Effort (optional) | Wall-clock time to tune XGBoost per segment vs TabPFN zero-shot | Time vs accuracy |

**Equal-data rule (learning curve and failure-rate sweep).** XGBoost's training rows and TabPFN's context are exactly the same rows. TabPFN gets no extra failure enrichment or nearest-neighbour selection here; the experiment alone defines the rows.
- If the rows fit within `tabpfn.max_context_rows`, they form a single context.
- If they do not, use a **chunk ensemble**: split the same rows into disjoint chunks of at most `max_context_rows` rows, stratified by label so that every chunk keeps the same fail share. Score the evaluation set once with each chunk as the context, and average the probabilities. Report the number of chunks next to each result.
- The full-train point (about 2 million rows) is requested by the student. It is the Phase 9 headline run, so reuse those scores: one context when the full train set fits within `max_context_rows`, as TabPFN-4 is reported to allow. Only if the confirmed limit is smaller, use a chunk ensemble of about 2,000,000 ÷ `max_context_rows` chunks: estimate its API usage and run time first, and show the estimate to the student. If it passes the usage check, run it; one seed is enough if the quota is tight. If it does not pass, stop at checkpoint 6 with the options (fewer seeds, a smaller fixed uniform evaluation sample, or reporting the full-train point as a practical comparison only) and let the student decide. In the reports, describe it accurately: an ensemble over disjoint chunks that together cover the whole train set, not one context that holds all rows.
- If the usage check fails for the large sizes, offer the student options at checkpoint 6: fewer seeds for those sizes, or a smaller fixed uniform evaluation sample for this experiment. Record the choice in `decisions.md`.

End the report with a **draft TabPFN-vs-XGBoost guideline**: a list of conditions (data size, fail rate, cold start, drift, latency, licence), each mapped to a recommended model and linked to its evidence (table or figure, with CIs). Mark it as a draft for the student to review and rewrite.

**DoD:** report and figures; the phase is committed.

### Phase 11: Wrap-up for the dissertation

- `reports/stage1_summary.md` contains:
  - the findings per objective (O1: prediction comparison; O2: pretrained-model study)
  - one headline comparison table: every model × PR-AUC, top-k capture and top-k precision, precision, recall, F1 and accuracy at the fixed thresholds, and Brier, with 95% CIs. Include the no-skill baseline row. The TabPFN rows are `full_train` (the main one) and the best selected context, if different.
  - limitations and threats to validity: synthetic data, generator circularity, no days-late information, TabPFN-4 being a cloud-only model whose published figures were self-reported when this study ran, and the assumptions from `decisions.md`
  - an index of figures and tables with suggested captions
  
  Mark the drafted text as a starting point for the student's own writing.
- The README explains one-command reproduction (`python -m settlefail.cli all --config configs/full.yaml`), runtimes and the hardware used.
- All tests pass; make the final commit and tag `stage1-v1.0`.

---

## 6. CLI commands (`python -m settlefail.cli <command> --config <file>`)

| Command | What it does |
|---|---|
| `setup-check` | Environment report |
| `download` | Phase 1 download |
| `build-data` | Interim + processed layers, validation, dev sample |
| `audit` | Phase 2 |
| `eda` | Phase 3 |
| `train-baselines` | Phase 4 |
| `train-reason` | Phase 5 |
| `calibrate`, `explain` | Phase 6 |
| `tabpfn-score` | Phase 7 |
| `route` | Phase 8 |
| `evaluate` | Validation metrics; `--final` for the one-time test run |
| `export-stage2` | Contract files |
| `experiment <name>` | Phase 10 experiments |
| `report` | Regenerate all reports from artifacts |
| `all` | Everything in order (except `--final` and the long experiments) |

---

## 7. Code and report standards

**Code.** Python 3.11, type hints, docstrings, `ruff` formatting, `logging` instead of print, and small pure functions where possible.

**Runs.** Every run writes `outputs/runs/<timestamp>_<command>/` containing:
- the resolved config
- metrics as JSON
- logs
- a manifest with the git hash, package versions, dataset revision, seeds and data file hashes

**Figures.** Use a consistent style, readable fonts and axis labels with units. Save each figure as PNG (300 dpi) and SVG under `reports/figures/`, with stable names.

**Tables.** Save as CSV and markdown, with 4 decimals and CIs written as `0.4123 [0.4011, 0.4240]`.

**Reports.** Regenerate them with `cli report`, from saved artifacts only.

---

## 8. Final definition of done (Stage 1)

- [ ] All DoDs for Phases 0–11 are met, and `pytest` is green
- [ ] D1 data audit, D2 results with CIs and tests, D4 TabPFN study + draft guideline
- [ ] Stage 2 contract files, schema and docs
- [ ] `decisions.md` complete; `PROGRESS.md` fully ticked
- [ ] Clean git history with phase commits and the tags `stage1-freeze` and `stage1-v1.0`
