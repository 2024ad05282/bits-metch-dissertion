# Decision log

Every assumption or judgement call made while building Stage 1, oldest first. Each entry gives
the date, the phase, the decision, the alternatives considered and the reason. This file feeds
the methodology chapter of the dissertation.

---

### D-001 · 2026-12-15 · Phase 0 · Pretrained model: TabPFN through the Prior Labs API
- **Decision:** Use TabPFN from Prior Labs through its cloud API (`tabpfn-client`), with
  `model_path="v4_default"` (expected to be TabPFN-4), instead of Google's TabFM named in the
  proposal. It is called "TabPFN" everywhere in code and reports.
- **Alternatives:** Google TabFM (as in the proposal); local TabPFN weights (not public for v4).
- **Reason:** The student's decision. The student will inform the supervisor. Prior Labs'
  figures (10 million context rows in one forward pass, KV cache capped at 4 million rows) are
  self-reported and will be confirmed from the API documentation in Phase 7.

### D-002 · 2026-12-15 · Phase 0 · Python 3.13 instead of the specified 3.11
- **Decision:** The project runs on Python 3.13.7 (the version already installed).
- **Alternatives:** Install Python 3.11 with `uv python install 3.11` (user-local, no admin
  rights); install Python 3.11 from python.org.
- **Reason:** The machine had Python 3.13 and 3.9 but no 3.10–3.12 (spec checkpoint 1). The
  student chose to use Python 3.13. The code stays compatible with Python 3.11+
  (`requires-python = ">=3.11"`, `ruff` target `py311`). Risk: `tabpfn-client==0.11.2` may not
  support 3.13; this is checked when it is installed in Phase 7.

### D-003 · 2026-12-15 · Phase 0 · Validation period split into val_tune and val_cal
- **Decision:** The proposal's validation period (months 17–20) is sub-split into `val_tune`
  (months 17–18: hyperparameters and early stopping) and `val_cal` (months 19–20: calibration,
  routing and thresholds).
- **Alternatives:** One validation set for everything; cross-validation inside train.
- **Reason:** Calibration, routing and threshold choices are then not made on the same data that
  was used for tuning, so val_cal metrics are not inflated by tuning. Train and test periods are
  unchanged from the published split.

### D-004 · 2026-12-15 · Phase 0 · Dev and full results are kept apart
- **Decision:** Dev mode writes to `outputs/dev/` and `reports/dev/`; full mode writes to
  `outputs/` and `reports/` (the committed results). Processed data lives in
  `data/processed/{dev,full}/`.
- **Alternatives:** One output folder overwritten by whichever mode ran last.
- **Reason:** A dev run can never overwrite or be mistaken for a full-mode result. Every report
  states its mode at the top.

### D-005 · 2026-12-15 · Phase 0 · Secret-scan test pattern
- **Decision:** The secret-scan test flags the token prefix followed by at least 8 token
  characters, in every git-tracked file and every untracked file that git would add. It never
  opens `.env`. A second test checks that `.env` is git-ignored and not tracked.
- **Alternatives:** Flag any occurrence of the bare prefix.
- **Reason:** The spec itself (saved in `docs/STAGE1_SPEC.md`) mentions the bare prefix, so a
  bare-prefix rule would always fail. Real tokens are long random strings, which the pattern
  catches; a unit test confirms that it catches a fake token.

### D-006 · 2026-12-15 · Phase 0 · Dependency installation and pinning
- **Decision:** The virtual environment is a standard `python -m venv .venv` (with pip);
  packages were installed with `uv pip install` for speed. After the first install,
  `requirements.txt` pins every direct dependency with `==`, and `requirements.lock.txt` holds
  the full `pip freeze`.
- **Alternatives:** pip only (slower); conda (not on PATH).
- **Reason:** Speed, with the same result as pip. Anyone can reproduce with
  `pip install -r requirements.lock.txt`.

### D-007 · 2026-12-15 · Phase 0 · Configuration additions beyond the spec's starting values
- **Decision:** `configs/base.yaml` keeps every starting value from the spec and adds clearly
  marked sections: `audit` (PSI bins and flag, leakage flag, VIF sample and flag, bootstrap size
  for effect-size CIs, point-in-time window), `logreg` (C grid), `reason` (Optuna trials),
  `calibration` (folds, methods), `explain` (top-n, beeswarm sample), `routing` (segment
  columns), and `xgb.max_estimators`, `xgb.device`, `xgb.pruning`.
- **Alternatives:** Hard-code these values in the code.
- **Reason:** Rule 8 (everything config-driven). Each value that involves a judgement call has
  its own entry below when it is first used.

### D-008 · 2026-12-15 · Phase 1 · Anonymous Hugging Face access
- **Decision:** Download the dataset anonymously (`token=False`; config `data.hf_anonymous: true`).
- **Alternatives:** Use the Hugging Face login stored on the machine; ask the student to log in again.
- **Reason:** The dataset is public and not gated. The stored login on this machine had expired,
  so every request that sent it failed with HTTP 401. Anonymous access needs no login. If the
  dataset ever becomes gated, the student logs in with `hf auth login` and sets
  `hf_anonymous: false`.

### D-009 · 2026-12-15 · Phase 1 · Dataset revision and what the README says
- **Decision:** The dataset is pinned to commit `d667112f3468f9b57ca36b733d86997b44a9717b`
  (repository last modified 2026-10-08) in `configs/base.yaml`; per-file SHA-256 hashes are in
  `data/raw/MANIFEST.json`. From the README: 3,144,572 trades over 503 business days, 3.00%
  failed; reason mix ssi_problem 29.8%, shortfall 24.9%, unmatched 18.8%, other 26.5%; splits by
  trade month train [1, 16], validation [17, 20], test [21, 24], "with a gap of 5 business days";
  the same 30 columns as the spec (7 ids/dates/size, 20 features, 3 targets) with the category
  levels in `data.categories`.
- **Differences from the spec:** none in totals, columns or split. Details the spec did not
  state: months run 2024-01 to 2025-12 (train 2024-01 to 2025-04, validation 2025-05 to 2025-08,
  test 2025-09 to 2025-12); files are parquet; five numeric features have 1.2–2.0% nulls;
  `ssi_match_status` has an explicit `missing` level (not a null); `amendment_count`,
  `chain_depth` and `pair_history_trades_90d` are integers; the two 30-day fail-rate features are
  "smoothed toward the overall rate when there are few trades"; the coverage report says the
  test period contains a volatility-spike regime that validation does not.
  `samples/test_sample.parquet` (a test-period sample for the dataset's demo app) is downloaded
  but never used.
- **Reason:** Rule 8 and Phase 1 step 2.

### D-010 · 2026-12-15 · Phase 1 · The 5-business-day gap
- **Decision:** Drop the trades of the last 5 business days of month 16 (April 2025) and of
  month 20 (August 2025): 65,655 trades in total. There is no gap between val_tune and val_cal.
- **Alternatives:** Drop the first 5 business days of months 17 and 21.
- **Reason:** The README only says "a gap of 5 business days". The spec's default rule reproduces
  the dataset's published split sizes exactly (train 2,043,690; validation 483,249; test 551,978,
  from `reports/coverage_report.md`); the alternative does not (2,076,652 / 485,651 / 522,222).
  With the gap, every train trade settles before validation starts (the longest settlement lag
  is 5 business days), and the test set stays intact. val_tune and val_cal are never used to fit
  models, so they need no gap between them.

### D-011 · 2026-12-15 · Phase 1 · Definition of settlement_lag_bd
- **Decision:** `settlement_lag_bd` = number of business days in (trade_date, settle_date] on
  the reference calendar (0 = same-day settlement). The calendar ends on 2025-12-31, so it is
  extended with the settle dates observed after that day (10,427 trades settle in January 2026).
  A settle date that is not a business day would count as the next business day; this happens
  for 0 rows.
- **Alternatives:** Plain Monday–Friday counting (`numpy.busday_count`), which ignores holidays.
- **Reason:** The spec asks for the reference calendar. Resulting distribution: see
  `reports/tables/data_validation.csv` (mostly T+1 and T+2).

### D-012 · 2026-12-15 · Phase 1 · Generator internals are not used
- **Decision:** From the reference calendar only the list of trading days is used. Its other
  columns (`vol_spike`, `volume_multiplier`, `home_holiday_week`) are generator regime markers and
  are never used, neither as inputs nor in analysis. The dataset's
  `reports/validation_summary.json` contains a "true importance" ranking from the generator; it
  is not used for any modelling, feature or evaluation choice. `scenario_mask` is used only for
  evaluation breakdowns.
- **Alternatives:** Use the regime markers as context in EDA or evaluation.
- **Reason:** In the spirit of rule 2: keep Stage 1 independent of generator internals to limit
  circularity. A real operations team would not have these markers.

### D-013 · 2026-12-15 · Phase 1 · Dev sample
- **Decision:** A seeded (seed 42) 2% sample of the non-gap rows of every month, built by
  `build-data` together with the full layer (`data/processed/dev/`). Split sizes are in
  `reports/tables/split_summary_dev.csv`.
- **Alternatives:** Sample whole days; sample only some months.
- **Reason:** Keeps the time structure, and every split exists.

### D-014 · 2026-12-15 · Phase 1 · Expected values and tolerances for validation
- **Decision:** The category levels, totals (rows, business days, months, fail rate, reason
  shares) and published split sizes are copied from the README and the coverage report into
  `configs/base.yaml` (`data.categories`, `data.expected`). Fail rate and reason shares are
  checked with a ±0.5 percentage-point tolerance; "mostly T+1/T+2" means at least 90% of trades.
  A failing check stops `build-data` unless it is listed in `data.validation_exceptions` and
  explained here.
- **Alternatives:** Hard-coded expectations in the code.
- **Reason:** Phase 1 step 4; the 90% threshold is a judgement call.

### D-015 · 2026-12-15 · Phase 1 · Helper columns and label-free loading of test rows
- **Decision:** Processed split files hold the 30 published columns plus the helpers `month_idx`
  and `settlement_lag_bd` (never model inputs). Code that scores or describes test rows before
  the final evaluation loads them with `labels=False`, which drops `failed`, `fail_reason` and
  `scenario_mask`.
- **Reason:** Rules 1 and 4.

### D-016 · 2026-12-15 · Phase 2 · Missing values: imputation per model
- **Decision:** The logistic regression gets median imputation (train medians) plus one
  missing-indicator column for every feature that has nulls in train. XGBoost receives the
  nulls as NaN and uses its built-in missing-value handling (a learned default direction at
  each split). Both are implemented in `features/preprocess.py` (`Preprocessor`, fitted on train
  only).
- **Alternatives:** Drop rows with nulls (loses rows and is not possible at scoring time);
  model-based imputation (iterative or KNN), which is slow on two million rows and adds a second
  model to explain; indicators only for the features whose nulls look informative.
- **Reason:** Five features have about 1–2% nulls (audit section 7). On train, only
  `notional_vs_cpty_median` shows a fail-rate difference between null and non-null rows whose
  95% CI excludes zero. An indicator costs one column and does no harm when the nulls carry no
  signal, and the spec notes that nulls may be informative (for example, a confirmation not yet
  received).

### D-017 · 2026-12-15 · Phase 2 · All 20 features are kept
- **Decision:** No feature is dropped or transformed away after the audit.
- **Alternatives:** Drop `market_volatility_level` (a day-level feature with a large PSI between
  periods); drop the features whose association with failure is negligible by effect size;
  drop `is_period_end` (the weakest single feature).
- **Reason:** The audit raised no leakage, near-constant or VIF flag, and both rolling fail rates
  behave as point-in-time features (D-019). A negligible marginal association does not rule out
  value through interactions, which the tree models can use. Drift is handled by reporting
  results per month and as a threat to validity (D-020), not by removing features.

### D-018 · 2026-12-15 · Phase 2 · Test labels in the split-integrity check only
- **Decision:** Before the freeze, test labels are read in exactly one place: the
  split-integrity table of the data audit (fail rate and reason mix per split, with chi-square
  and Cramér's V). `audit.split_integrity` loads only the test columns `failed` and
  `fail_reason` for this. Every other analysis that touches test rows uses features only, and no
  modelling, threshold, feature or tuning choice uses this table.
- **Alternatives:** Leave test out of the split-integrity check until the final evaluation.
- **Reason:** The spec's Phase 2 table asks for the fail rate and reason mix "across splits"
  while restricting only the drift analysis to features. The check is descriptive. Knowing that
  the test base rate is higher than validation's matters for how calibration results will be
  read (a base-rate shift shows up as calibration error on test), but nothing is tuned or
  selected on it, so rule 4 holds. The Phase 3 EDA does not use test labels at all.

### D-019 · 2026-12-15 · Phase 2 · Point-in-time check: smoothing and the lag profile
- **Decision:** The spec's check is implemented as written: each rolling fail rate is
  recomputed from train rows as a past-only version (same entity, settled in [t − 30, t − 1]
  calendar days) and a leaky version (past-only plus the trades still pending at t, the row
  itself excluded), and the feature is flagged if its Spearman correlation with the leaky
  version is higher. Both versions are smoothed toward the train fail rate with prior weight
  m = 20 (`audit.pit_prior_weight`); a raw variant on rows with trades in both windows is a
  robustness check. In addition, a **lag profile** correlates the feature with 30-day windows of
  equal length whose end moves from t − 5 to t + 3. If the spec's rule raises a flag but every
  lag-profile peak lies at t − 1 or earlier, the report says "no evidence of leakage" and
  explains why.
- **Alternatives:** The spec's comparison alone; rebuild the generator's exact formula (not
  possible without reading its code, rule 2).
- **Reason:** The leaky version always contains more trades than the past-only version, so on a
  small sample (the 2% dev sample) it can correlate better simply because it is less noisy. The
  equal-length windows remove this bias. On full data both checks agree: the past-only version
  correlates more for both features, and both lag profiles peak at the window ending at t − 1
  (`reports/01_data_audit.md`, section 5). Conclusions about point-in-time correctness are drawn
  from the full-mode audit only.

### D-020 · 2026-12-15 · Phase 2 · Reading PSI for day-level features
- **Decision:** Next to each split's PSI against train, the drift table shows the median and the
  maximum PSI of the individual train months against pooled train. A split whose PSI lies within
  that within-train range is described as "not a new kind of shift". The flag threshold (0.2)
  and the flags themselves are unchanged.
- **Alternatives:** The 0.2 rule alone; PSI computed on one value per day.
- **Reason:** `market_volatility_level` is constant within a trade date, so a month contains only
  about 20 distinct values and its PSI against train is large even between train months. The
  0.2 rule alone flags it in every period without saying whether the later periods are unusual.
  The within-train range gives that context.

### D-021 · 2026-12-15 · Phase 3 · EDA conventions
- **Decision:**
  - Label-based views pool train, val_tune and val_cal (the spec's "train + validation");
    test rows are loaded without label columns and appear only in unlabelled views (daily
    volume, trades per counterparty, cold start, null rates, cardinalities).
  - Rates carry Wilson 95% CIs, and the report says that these treat trades as independent.
  - Volatility buckets are quintiles of the per-day `market_volatility_level` over train days
    (the feature is constant within a trade date), applied unchanged to validation days.
  - Numeric distributions: features with at most 15 distinct values get one bin per value;
    non-negative features with skewness above 2 are drawn on a log(1 + x) axis; continuous
    histograms cover the 0.5th–99.5th percentiles in 40 bins. Shares are per outcome group,
    so settled and failed trades can be compared despite the imbalance.
  - Fail concentration ranks counterparties by their number of fails in train + validation
    (ties broken by trade count) and reports the top 10% (rounded up).
  - A segment (`asset_class × cpty_type`) is marked thin when it has fewer than 30 val_cal
    fails, the minimum the Phase 8 routing rule needs to compare models within a segment.
- **Alternatives:** Day-blocked bootstrap CIs already in the EDA (planned for Phase 9
  evaluation instead); volatility quintiles over trades rather than days (busy days would count
  more); a fixed minimum number of rows or train fails for "thin".
- **Reason:** Rules 3–5 (no test labels before the freeze); readable figures; thresholds taken
  from the spec where it gives one (top 10%, 30 val_cal fails).

### D-022 · 2026-12-15 · Phase 4 · Metric and bootstrap implementation
- **Decision:**
  - Metrics are implemented once in `evaluation/` with optional sample weights and unit-tested
    against scikit-learn. PR-AUC is average precision (step-wise). A trade is flagged when its
    score is at least the threshold.
  - Top-k capture shares ties at the day's cut-off fairly: if r of t tied trades must be
    flagged, each counts r / t (the expected value under a random tie-break). A constant score
    therefore captures about k, the no-skill value.
  - The no-skill row is a constant score equal to the train fail rate. It flags nothing at any
    threshold ("always predict no-fail").
  - Threshold rules (`f1_max`, `youden`, `precision_50`): ties go to the highest threshold (the
    fewest flagged trades). `precision_50` is undefined when no threshold reaches precision
    0.5. In Phase 4 the thresholds are chosen on raw val_cal scores and evaluated on the same
    rows, so the report labels those metrics optimistic.
  - Bootstrap: days are `settle_date` values; strata are the calendar months of those days. A
    replicate is a vector of day weights (how often each day was drawn), which equals
    evaluating the concatenated resample. The seed is the project seed, so every phase that
    evaluates val_cal uses identical resamples and comparisons across phases stay paired. ECE
    bins and thresholds are fixed on the full evaluation set and held fixed in the replicates.
  - Paired bootstrap p = 2 min(P(Δ ≤ 0), P(Δ ≥ 0)). A p of 0 is reported as "< 1/B" and
    replaced by 1/B in the Holm adjustment (conservative). Holm runs over all rows of one
    comparison table (one family). ROC-AUC differences are tested only with DeLong, as the spec
    says, so the same hypothesis is not counted twice in the family.
- **Alternatives:** Break top-k ties by row order (arbitrary, and biased for calibrated scores
  with many ties); re-choose thresholds and ECE bins inside every replicate (wider CIs that
  also include selection noise); copy the resampled rows (slower, same numbers).
- **Reason:** Exact agreement with the standard definitions (tested), deterministic results,
  and a bootstrap fast enough for B = 1000 on about 230,000 val_cal rows.

### D-023 · 2026-12-15 · Phase 4 · Baseline training protocol
- **Decision:**
  - Logistic regression: lbfgs, L2 penalty, `class_weight="balanced"`. Each C on the grid is
    fitted on train and scored on val_tune. Ties in val_tune PR-AUC go to the smaller C. The
    model fitted on train at that C is kept; there is no refit.
  - XGBoost: train and val_tune matrices are built once (`QuantileDMatrix`, 256 bins) and
    reused by every trial. Early stopping uses XGBoost's `aucpr` on val_tune (as the spec
    says), and the booster is cut back to its best round. The Optuna objective is val_tune
    average precision computed by `evaluation.metrics`, because XGBoost's `aucpr` interpolates
    the curve differently from average precision, the study's primary metric.
  - Optuna: TPE sampler seeded with the project seed (10 random start-up trials, the default).
    `scale_pos_weight` is a categorical choice between 1 and n_neg/n_pos of train. The best
    trial's booster is the final model, with no refit.
  - No pruning: the `xgb.pruning` key planned in D-007 is removed.
  - After training, the booster is switched to the CPU for scoring, so scoring latency is
    measured on the same device for every local model. Latency includes preprocessing.
- **Alternatives:** Optimise XGBoost's `aucpr` directly; refit the best parameters on train
  (same data, so the same model at more cost); Optuna median pruning.
- **Reason:** Selection follows the primary metric. Early stopping already ends poor trials
  early. Median pruning compares trials at equal boosting rounds, so it would favour high
  learning rates and cut off slow trials that end well. A full search takes about an hour on
  this GPU, which is acceptable.

### D-024 · 2026-12-15 · Phase 4 · Where validation results are reported
- **Decision:** `reports/03_stage1_results.md` (deliverable D2) is built up phase by phase.
  Until the freeze it holds validation results only and says so at the top. Phase 4 adds the
  baselines on raw scores; later phases add calibrated results, TabPFN, routing and, after the
  freeze, test. Raw scores are saved in `outputs/scores/baselines_{val_tune,val_cal}.parquet`
  with `trade_id` and the two score columns only. Labels are joined from the split files when
  needed.
- **Alternatives:** A separate Phase 4 report; results only as tables until Phase 9.
- **Reason:** The mid-semester review needs a readable validation report. One growing report
  avoids two documents with overlapping numbers. Score files without labels keep the Stage 2
  contract clean (labels are a separate, evaluation-only file).

### D-025 · 2026-12-15 · Phase 5 · Reason-model protocol and outputs
- **Decision:**
  - Inputs and data:
    - Both reason models use the Phase 4 preprocessor, which is fitted on all train rows
      (train only, rule 3).
    - Training uses the failed trades of the train months.
  - Tuning:
    - Logistic regression also has its C tuned, on the Phase 4 grid, by val_tune log loss.
      The spec names no tuning for it; this keeps it a fair baseline.
    - XGBoost uses the Phase 4 tree search space without `scale_pos_weight`, with balanced
      sample weights.
    - Validation log loss is unweighted (the natural reason mix of the failed trades).
  - Model selection: the model with the lower val_tune log loss provides `p_reason_*`. Both
    models' probabilities are also saved, as `p_reason_<class>_lr` and `p_reason_<class>_xgb`.
  - Evaluation on val_cal failed trades:
    - macro-F1 (unweighted mean of per-class F1; a class neither present nor predicted
      scores 0);
    - log loss;
    - top-label ECE, in 15 equal-mass bins of the highest class probability;
    - McNemar's test: exact binomial below 25 discordant pairs, otherwise chi-square with
      continuity correction;
    - day-blocked bootstrap CIs, as in D-022.
  - Outputs and the joint probability:
    - P(reason | fail) is written for every trade of val_cal and of test, as the spec asks.
      Test rows are loaded with `labels=False` and scored from features only; no test
      metric is computed (rule 4).
    - The joint probability P(fail) × P(reason | fail) is written in Phase 6, once P(fail) is
      calibrated, instead of from raw Phase 4 scores.
- **Alternatives:**
  - Weight the validation log loss by class.
  - Select the reason model on val_cal.
  - Compute the joint probability from raw P(fail) in Phase 5.
- **Reason:**
  - Stage 2 uses these numbers as probabilities, so they are judged on the natural mix.
  - Model choices stay on val_tune (D-003).
  - A product with an uncalibrated P(fail) is not a probability; Phase 6 is the first point
    at which the joint is meaningful.

### D-026 · 2026-12-15 · Phase 6 · Calibration and explanation details
- **Decision:**
  - Platt scaling is a two-parameter logistic fit on the logit of the raw score, by maximum
    likelihood. Isotonic outputs are kept within [1e-6, 1 − 1e-6], so no trade gets a
    probability of exactly 0 or 1.
  - Cross-fitting folds: val_cal settlement days are shuffled with the project seed and dealt
    into 5 folds, so whole days stay together and the folds have equal numbers of days. The
    method with the lower out-of-fold Brier score is selected per model, then refit on all of
    val_cal for test. The selection table shows 6 decimals instead of the usual 4, because the
    two methods often differ only in the 5th or 6th decimal.
  - Thresholds for test are chosen on the out-of-fold calibrated val_cal scores. They are saved
    in `models/thresholds.json`.
  - The joint probability uses the calibrated XGBoost P(fail), the stronger single model on
    validation PR-AUC. Phase 8–9 replace it with `p_fail_final` once routing exists.
  - TreeSHAP runs on the uncalibrated XGBoost booster, in log-odds units. Calibration is
    monotone, so it changes neither the ranking of trades nor the sign of a contribution. On
    the GPU it takes seconds; CPU TreeSHAP on all val_cal and test rows would take about an
    hour.
  - Test rows are explained from features only, as the spec asks.
  - GPU jobs are never run at the same time. When they were, an XGBoost trial slowed from
    about 30 seconds to over 10 minutes.
- **Alternatives:**
  - Fit Platt on the raw score instead of its logit.
  - Use contiguous blocks of days as folds.
  - Explain the calibrated model, with KernelSHAP (slow, approximate).
  - Use the `shap` package's beeswarm plot (it does not follow the report style).
- **Reason:** The logit is the natural scale for scores that are already probabilities. Random
  day folds mix early and late days, so no fold is calibrated only on another period. Exact
  TreeSHAP is fast and additive.

### D-027 · 2026-12-15 · Phase 7 · TabPFN API research (before any TabPFN code)
Sources, read on 2026-12-15: docs.priorlabs.ai (index, `models`, `models/selecting-model-version`,
`api/metering`, `api/rate-limits`, `api/security`, and the client pages `authentication`,
`configuration`, `usage-and-costs`, `user-data`), the GitHub README (main branch), priorlabs.ai
`terms` (status 23 Jun 2026), `privacy-policy` and `aup`. The PyPI page returned a bot challenge,
so the 0.11.2 metadata and defaults were read from the wheel itself, as text, without running it.
- **Findings:**
  - **Install conflict.** `tabpfn-client==0.11.2` requires `pandas<=2.3.3` and
    `scikit-learn<=1.9.0`. The project is pinned to pandas 3.1.2 and scikit-learn 1.10.0, on
    which Phases 4–6 ran. Installing it into `.venv` would downgrade both. **Not installed;
    waiting for the student's decision** (see "Open").
  - **Authentication.** `set_access_token(token)` keeps the token in memory for the process
    and never writes it to disk. Only the opt-in `interactive_login()` caches a token on disk.
    Without a token, `fit` raises an error and never prompts. The client's own variable is
    `TABPFN_TOKEN`; we keep `TABPFN_ACCESS_TOKEN` (spec) and pass it through
    `set_access_token`. `TABPFN_CLIENT_API_URL` overrides the default host `api.priorlabs.ai`.
  - **Model.** `model_path="v4_default"` selects TabPFN-4, the hosted default. Other names
    include `v3.5_default` and `v3.5-fast_default`. Leaving `model_path` empty lets the server
    choose, so we always set it.
  - **Limits (TabPFN-4 Base/Plus).**
    - 10,000,000 training rows, 23,000 features, 160 classes and 20.48 billion cells per
      training upload.
    - Up to 1,000,000 rows per predict request; the client splits larger sets itself.
    - KV-cache builds (`fit_mode="fit_with_cache"`) take up to 4,000,000 rows.
    - The upload size in bytes is not stated (the API's `get_settings` endpoint reports it).
    - Timeouts: `TABPFN_CLIENT_TIMEOUT` 900 s, `TABPFN_CLIENT_UPLOAD_TIMEOUT` 7,200 s,
      `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT` 7,200 s.
    - A full-train context (about 2 million rows x 20 features) is within these limits.
  - **Quota.**
    - Usage is counted in tokens; the formula is not published.
    - `estimate_cost(X_train, X_test, operation="predict", n_estimators=...)` quotes a cost
      from the shapes only, with no upload and no quota used. `get_api_usage()` returns a text
      summary of usage, limit and reset time.
    - Minimum charge: 10,000 tokens per billable operation in the docs (12,000 announced).
      The smoke test was charged 12,000 (pricing version `tabpfn_v4_2026_11`). Uploads and
      fits are not charged under current pricing.
    - Budget: 5,000,000 tokens a day (reset at 00:00 UTC). Monthly: 20,000,000 in the first
      14 days of a new account, then 5,000,000. Over budget returns HTTP 429.
    - Rate limits per minute / hour: predict 60 / 1,500, fit 60 / 1,000, upload 120 / 3,000.
  - **Data handling.** Categorical columns and missing values are handled by the model
    (`categorical_features_indices` is available); multi-class up to 160 classes.
  - **Terms and retention.**
    - Terms section 1.2 directs the services at business customers. The docs mention an
      "Academic Plan" with extra allowance for a verified academic email, but no page states
      that thesis use of the hosted API is allowed.
    - AUP: no personal data may be uploaded. Our data is public and synthetic, with none.
    - Terms 7.4: uploaded content may be used for "Model Improvements" unless the customer
      objects, either with an account toggle or by e-mail.
    - The security page says uploads "may be stored temporarily"; no duration is given.
      `UserDataClient.delete_all_datasets()` deletes them.
  - **Telemetry.** The dependency `tabpfn-common-utils` contains PostHog telemetry. It is off
    when `TABPFN_DISABLE_TELEMETRY=1`, or when the remote telemetry config cannot be reached.
  - **Reproducibility.** `TabPFNClassifier(model_path, n_estimators, random_state=0 by default,
    categorical_features_indices, fit_mode)`. The server-side model can change without a new
    client version, so every run records the client version, `model_path`, `n_estimators`,
    `random_state` and the date. This is a threat to validity.
- **Decision (for the wrapper):**
  - Set `TABPFN_DISABLE_TELEMETRY=1` before importing the client.
  - Always pass `model_path` and `random_state`.
  - Size every job with `estimate_cost` before it runs, and check it against `get_api_usage`
    and `quota_ask_fraction`.
  - Delete uploaded datasets at the end of the study.
  - `predict_batch_rows` will be raised from 5,000 towards the documented 1,000,000-row
    limit, because every billable call costs at least 10,000 tokens.
- **Open (student):**
  1. ~~Environment~~: resolved on 2026-12-15, a separate `.venv-tabpfn` (D-028).
  2. Confirm that thesis use of the hosted API is allowed under your account or plan (the
     Academic Plan, or an e-mail to Prior Labs).
  3. Decide whether to switch off "Model Improvements" use of uploads in your account.
  4. Quota: the monthly budget is the binding limit for the full-train runs; check
     `estimate_cost` figures together before any large job (checkpoint 6).
- **Alternatives:** Install with `--no-deps` and ignore the caps (an untested combination);
  local TabPFN weights on the GPU (non-commercial licence, CUDA stack; checkpoint 3).
- **Reason:** The spec asks for research before code. The facts above set the wrapper's
  design, and the install conflict and the terms questions are the student's decisions.

### D-028 · 2026-12-15 · Phase 7 · Separate environment for the TabPFN client
- **Decision (student's choice):**
  - `tabpfn-client==0.11.2` gets its own environment, `.venv-tabpfn` (Python 3.13.7, git-ignored),
    pinned in `requirements-tabpfn.txt` and `requirements-tabpfn.lock.txt`. It resolves to
    pandas 2.3.3, scikit-learn 1.9.0 and pyarrow 25.0.1. `.venv` is unchanged (pandas 3.1.2,
    scikit-learn 1.10.0), so the Phase 4–6 results stay on the stack they were produced with.
  - The newest client, 0.11.6, has the same caps, so upgrading the client is no way out.
  - The main environment keeps all model inputs (`get_model_inputs()`), context selection,
    caching, the usage log and the budget guard. The TabPFN environment only runs a small worker
    that reads model inputs from a file, calls the API and writes probabilities back. It never
    sees ids, dates or labels other than the context labels.
  - Verified offline (no token loaded, telemetry off): the client imports, `pip check` is clean,
    `v4_default` is among `TabPFNClassifier.list_available_models()`, and `random_state`
    defaults to 0.
  - Smoke test on 2026-12-15 (`tabpfn-score --smoke`, dev): 200 train rows as context and 50
    val_tune rows scored, `v4_default`, 8 estimators, `random_state` 42. Fit 4.3 s, predict 0.9 s.
    The estimate (12,000 tokens) matched the charge. `get_api_usage()` reports usage against a
    20,000,000-token limit (the monthly pool), and 4,534,661 tokens had already been used
    before this project's first call. The daily 5,000,000 limit is not shown by the client.
- **Alternatives:**
  - Downgrade pandas and scikit-learn in `.venv` and re-run Phases 4–6.
  - Install the client with `--no-deps`, ignoring its caps (an untested combination).
- **Reason:** The validated main stack stays as it is. File-based hand-over is simple, keeps
  the forbidden-input rule in one place, and Parquet works across both pyarrow versions.

### D-029 · 2026-12-15 · Phase 7 · API cost structure and what it means for the plan
Free quotes from `estimate_cost` (`tabpfn-score --quote`, saved in
`outputs/dev/tabpfn/cost_quotes.json`). Only row and column counts were sent; no data was
uploaded and no tokens were used. Pricing version `tabpfn_v4_2026_11`, 20 features, 8 estimators
unless stated.
- **Findings:**
  - **Every predict call pays for its whole context again.** With the full train set as
    context (2,043,690 rows):
    - 1 scored row: 3,950,646 tokens
    - all of val_cal (231,148 rows): 5,967,741 tokens
    - 1,000,000 rows: 15,666,363 tokens
  - **Cost is exactly proportional to `n_estimators`.** val_cal costs 745,968, 1,491,935,
    2,983,871 and 5,967,741 tokens for 1, 2, 4 and 8 estimators.
  - **Contexts of 1,000,000 rows or more are priced the same.** Scoring 100,000 rows costs
    4,772,294 tokens with 1M, 1.25M, 1.5M or 2.04M context rows, and 2,863,953 with 750,000.
    No page explains this:
    - the docs give 10,000,000 training rows for TabPFN-4, with no automatic subsampling;
    - "billing uses the full uploaded training row count".
    **Open** (resolved in D-030): whether the server uses every context row. This must be settled before the
    headline run, because it decides whether that comparison is "equal data".
  - **A cached context costs a quarter of the standard price.** (`fit_mode="fit_with_cache"`,
    operation `cache_predict`.)
    - val_tune + val_cal in one operation: 2,160,338 tokens.
    - The full test set: 2,363,994 tokens.
    - Cache builds have no token charge under current pricing, and cached predictions are the
      same as standard ones (client README).
    - However, the KV-cache page says cached predictions accept at most 10,000 test rows per
      request (`models` says 1,000,000). Whether a large cached prediction is billed as one
      operation must be checked with one small paid test before we rely on it. (Resolved in
      D-030 without a paid test: the client itself splits cached predictions into 10,000-row calls.)
  - **A single standard call can exceed the daily limit of 5,000,000.** For example,
    full_train -> val_cal with 8 estimators.
  - **Account usage before this project's first call** (`get_api_usage`): 4,546,661 of
    20,000,000. Reset 2027-01-01 00:00 UTC.
  - **The 20,000,000 limit is temporary.** The metering page says it applies only in the
    first 14 days of a new account, then 5,000,000 a month, and tokens already used still
    count.
- **Decision:**
  - `predict_batch_rows`: 5,000 -> 1,000,000, the documented maximum. With 5,000-row batches,
    val_cal alone would take 47 calls of about 4,000,000 tokens each.
  - Each context is scored in as few calls as possible. Validation rows that share a context
    are scored in the same call: TabPFN test rows attend only to the context, never to each
    other, so this changes nothing in the scores.
  - Before any job, `tabpfn-score --quote` prices it, and checkpoint 6 applies to the quoted
    figures.
  - (Superseded by D-030: the student chose 4.) `n_estimators` stays at 8 for now. The student decides at checkpoint 6 whether to use
    TabPFN-4's default of 4, which halves every cost.
- **Alternatives:**
  - Keep small batches (not affordable).
  - Score only uniform samples of validation and test (allowed by rule 5; kept as a fallback).
- **Reason:** The token budget, not compute, limits the TabPFN study. The full Phase 10 plan
  at standard prices needs several times the monthly allowance, so each saving above is
  needed before a large job is run.

### D-030 · 2026-12-15 · Phase 7 · How TabPFN is run on the validation splits
- **Decision:**
  - **4 estimators** (the student's choice at checkpoint 6; TabPFN-4's default). Cost is
    proportional to `n_estimators` (D-029). With 8, the headline call alone (6,458,719 tokens)
    would be above the daily limit of 5,000,000.
  - **The whole train set is one context.** The client's limits for `v4_default` (read with
    the client's own `_limit_for_model_path`, free): 10,000,000 training rows and 20.48 billion
    cells per estimator, 1,000,000 rows per predict call, 160 classes. So all 2,043,690 train
    rows fit in one context and every estimator gets all of them; `max_context_rows` is set to
    10,000,000 and no chunk ensemble is needed. The flat price above 1,000,000 context rows
    (D-029) is read as a price cap: no page describes subsampling. This cannot be checked from
    outside the server, so it is listed with the threats to validity.
  - **No cached fit.** The client splits cached predictions into calls of at most 10,000 rows
    and prices each call with the whole context: val_tune + val_cal would take 49 calls and
    about 49 million tokens (8 estimators). Standard predict calls take up to 1,000,000 rows.
  - **One headline call.** The full-train context scores a val_tune sample and all of val_cal
    in a single call: quoted at 3,229,359 tokens (4 estimators), against 4,320,675 for all of
    val_tune + val_cal. TabPFN scores each row from the context alone, so sharing the call
    changes no score.
  - **val_tune sample:** 50,000 rows (`val_tune_sample_rows`), uniform and seeded, with the
    same fraction of trades from every settlement day (largest-remainder allocation). All
    strategies are compared on these rows (spec Phase 7, step 4: "on a uniform sample if
    needed").
  - **Strategies:** random and failure-enriched contexts of 10,000, 100,000 and 500,000 rows
    (fail shares 10%, 30%, 50%; stratified by month and asset class). A failure-enriched
    context is skipped when train has too few fails: 500,000 rows at 30% or 50% would need
    150,000 or 250,000 fails, and train has 57,150. Nearest-neighbour contexts only at 10,000
    and 100,000 rows (`nn_context_sizes`) with 20 clusters: every cluster is a separate paid
    call with its own context.
  - **Nearest-neighbour details:** MiniBatchKMeans (seeded) on the rows being scored;
    Euclidean distance in the Phase 4 logistic-regression feature space (train-fitted median
    imputation, missing indicators, standardised numeric features, one-hot categoricals);
    contexts topped up to at least 10% fails by replacing the farthest non-fails with the
    nearest fails.
  - **Prior correction** (spec formula): failure-enriched scores from the context's fail share
    to the train fail rate. Topped-up nearest-neighbour scores from the context's fail share to
    the fail share of the k nearest rows before the top-up (at least half a fail), so only the
    artificial enrichment is removed and the neighbourhood's own fail rate is kept. Random and
    full-train contexts are not corrected.
  - **Best selected context:** the strategy with the highest val_tune PR-AUC, `full_train`
    included (ties go to `full_train`). If it is `full_train`, there is no second TabPFN row;
    otherwise it is scored on val_cal (nearest-neighbour: val_cal is clustered again) and
    reported as a **practical** comparison.
  - **val_cal comparisons:** raw scores for the ranking metrics (TabPFN vs XGBoost and LR:
    **equal data**; Holm over that table), and the Phase 6 procedure for calibration (the same
    day folds, checked in code; Platt vs isotonic by OOF Brier), with Brier compared on the OOF
    calibrated scores as a second Holm family. TabPFN's calibrators and thresholds are saved in
    `models/tabpfn_calibrators.joblib` and `models/tabpfn_calibration.json`; Phase 6 files are
    not changed.
  - **Guards and order:**
    - all pending jobs are quoted first (free); checkpoint 6 if the total is above half of the
      remaining quota;
    - the timing test runs first, and the run stops if it was charged more than 10% above its
      quote;
    - before every job, the tokens this project logged since 00:00 UTC plus the quote must stay
      within the daily limit (the client cannot see the server's daily counter); a 429 refusal
      also stops the run;
    - finished jobs are kept and reused, so a stopped run resumes for free;
    - after a failed predict call, a job is retried automatically only if it is quoted at
      100,000 tokens or less and the usage check shows no charge;
    - the worker timeout is 14,400 s, above the client's own upload (7,200 s) and polling
      (7,200 s) timeouts.
    - Order: the timing test, the headline, then the cheapest jobs first.
  - **Latency** is the client's wall-clock time per call (fit = upload and server fit, predict =
    request to result), reported apart from local timings. Memory is the worker process tree's
    peak resident memory (client side only).
- **Alternatives:** 8 estimators (over the daily limit in one call); scoring all of val_tune
  (1,091,316 more tokens); a cached fit (49,345,676 against 8,641,351 tokens for val_tune + val_cal at 8 estimators,
  about 5.7 times dearer); nearest-neighbour contexts
  of 500,000 rows; correcting nearest-neighbour scores to the train fail rate (this would erase
  each neighbourhood's own fail rate and distort the ranking across clusters).
- **Reason:** The plan fits the daily and monthly budgets. The headline stays an equal-data
  comparison, and every comparison is paired on identical rows.

### D-031 · 2026-12-16 · Phase 7 · Nearest-neighbour contexts: the spec's top-up method is kept
- **Decision:** The full run uses the spec's nearest-neighbour method as written
  (`tabpfn_runtime.nn_method: topup`): for each of 20 clusters of the scored trades, the nearest
  train trades, topped up with the nearest train fails to at least 10% fails, with scores
  prior-corrected to the neighbourhood's natural fail share (D-030). The student asked for the
  default settings ("default setting wala karo") rather than a redesign, so no deviation from the
  spec is made. All other TabPFN settings also stay at their defaults (`v4_default`, the client's
  default preprocessing); only `n_estimators` is 4 (D-030).
- **Known weakness, reported:** in dev the topped-up contexts scored far below `full_train`
  (val_tune sample PR-AUC 0.035 against 0.268). The natural neighbourhoods hold only 0.1-0.5%
  fails, so the topped-up fails come from farther away and the context teaches "far from the
  cluster centre = fail". The full run confirms it (val_tune sample PR-AUC 0.0286 for 10,000-row
  and 0.0620 for 100,000-row contexts, against 0.2438 for `full_train`). The report states this
  next to the nearest-neighbour rows.
- **Alternatives:** a radius method (`--nn-method radius`: fails and non-fails drawn from one
  radius around the cluster, implemented and unit-tested; dev PR-AUC 0.129, still below random
  contexts of the same size), not run on full data; dropping the strategy (a spec deviation).
- **Reason:** The spec defines the strategy; the student chose the defaults; the radius variant
  did not beat the simpler random contexts in dev, so it would not change the selected strategy.

### D-032 · 2026-12-16 · Phase 8 · Segment routing details
- **Decision:**
  - **Segments:** `asset_class x cpty_type` (`routing.segment_cols`), plus `cold_start` for
    counterparties not among the train counterparties. The flag needs only the saved list of
    train counterparty ids (`models/routing.json`), so it is known at prediction time;
    `cpty_id` is read for this flag only and never reaches a model (rule 1).
  - **Scores:** the calibrated out-of-fold val_cal scores (Phase 6 for XGBoost, Phase 7 for
    TabPFN `full_train`), as the spec says "calibrate each model first, then route".
  - **Rule (b):** paired day-blocked bootstrap (the same replicates as every other val_cal
    table) of the PR-AUC difference inside the segment, 90% percentile interval
    (`routing.ci`), and at least 30 val_cal fails (`routing.min_val_fails`).
  - **N:** every value at which the routing changes is tried (0 and each segment's train fails
    + 1); the one with the highest routed val_cal PR-AUC wins, ties to the smallest N (fewest
    trades sent to the API). A segment not seen on val_cal goes to XGBoost.
  - **Reporting:** the routed val_cal numbers are labelled in-sample (rule and N are fitted on
    val_cal); the report also states the spread of the routed PR-AUC across N next to the
    width of XGBoost's CI.
- **Alternatives:** choosing N by cross-fitting over val_cal days (more honest but not in the
  spec); routing on raw scores; a minimum number of val_cal trades instead of fails.
- **Reason:** follows the spec's rule literally; the ties rule keeps API usage on test low; the
  in-sample label and the spread sentence keep the reader from over-reading a fitted gain.

### D-033 · 2026-12-17 · Phase 9 · The one-time test evaluation: comparison sample, TabPFN calls and guards
- **Decision:**
  - **Comparison sample:** 100,000 test trades (`tabpfn.eval_sample_rows`), drawn with seed
    `[42, 90]` so that every settlement day gives the same fraction of its trades
    (largest-remainder allocation, as in Phase 7). Every comparison that involves TabPFN uses
    these rows; LR, XGBoost and the routed model are also reported on all 551,978 test trades.
  - **TabPFN calls on test (free quote, 2026-12-17):**
    - one call with the `full_train` context (2,043,690 rows) scores the sample plus every trade
      of the segments routed to TabPFN (46,704 trades; 138,328 in all): 2,553,916 tokens;
    - the best selected context of Phase 7 (`failure_enriched_100000_0.3`) scores the sample:
      88,362 tokens. Its rows are rebuilt with the Phase 7 code and seed and checked row for row
      against the context Phase 7 sent for val_cal (the run stops if they differ).
    - In all 2,642,278 tokens, against 9,483,291 left of the 20,000,000 account limit
      (checkpoint 6 starts at 4,741,646) and 0 used today of the daily 5,000,000.
  - **The full test set was priced and not chosen:** `full_train` -> all 551,978 test trades
    costs 4,727,987 tokens in one call, plus 848,656 for the best context: 5,576,643 in all, 59%
    of the remaining quota. Phase 10 must use the same evaluation set as these head-to-head
    comparisons for every experiment, which would raise its cost three to five times. So the
    quota does not allow the full test set (spec, fair comparison rules).
  - **Rescoring check:** before test is scored, the saved LR and XGBoost models score val_cal
    through the test code path (CPU) and must reproduce the saved Phase 4 scores within 1e-5
    (full run: 0 for LR, 1.2e-07 for XGBoost).
  - **Order and guards:** the `stage1-freeze` tag must exist and be in the history of HEAD; all
    API calls finish before any test label is read; `outputs/TEST_EVALUATED.lock` is written
    ("started") right before the labels are read and set to "complete" at the end; a second run
    refuses unless `--force` comes with `--reason`, which is appended here as a new entry. A run
    stopped by the daily limit reads no label, writes no lock and resumes for free (finished API
    jobs are reused).
  - **Thresholds and calibrators** are the val_cal ones of Phases 6-8, applied unchanged.
  - **Holm families:** each block of the comparison tables is one family (ranking metrics on
    raw scores; the routed model; Brier on calibrated scores; metrics at the fixed thresholds),
    separately for the comparison sample and for all trades; the per-month comparisons are one
    family; the McNemar rows are one family.
  - **Dry run:** `evaluate` (no `--final`) runs the same evaluation code on val_cal from the
    saved scores and never opens the test split.
- **Alternatives:** the full test set (above); a smaller sample (wider CIs, no saving that
  matters, because the `full_train` context alone costs 1,975,323 tokens per call); a separate
  call for the routed segments (the context would be paid twice).
- **Reason:** follows the spec's fair-comparison rules within the quota and leaves enough for the
  Phase 10 study; the guards make the "test set is used once" rule checkable.

### D-034 · 2026-12-17 · Phase 9 · Stage 2 contract details
- **Decision:**
  - **Extra columns:** `p_joint_<reason>` = `p_fail_final` x `p_reason_<reason>` (the joint
    probability of Phase 5), added after the spec's columns; nothing in the spec's list is
    removed or renamed.
  - **Scores:** val_cal uses the out-of-fold calibrated scores (Phases 6-7) and the Phase 8
    routing; test uses the calibrators refitted on all of val_cal, unchanged. `p_fail_tabpfn` is
    null on test outside the rows TabPFN scored; `p_fail_final` is never null.
  - **Explanations:** `shap_top*` always explain the XGBoost score, also for trades routed to
    TabPFN (TabPFN has no TreeSHAP); the column descriptions say so.
  - **When:** the test files are written only after the test evaluation is complete (the labels
    file reads the test labels); `export-stage2` before that writes val_cal only.
  - **Checks:** every export is validated (`validate_contract`, also unit-tested): column names,
    order and types; nulls; ids aligned between scores and labels; probabilities in [0, 1];
    reasons summing to 1; the joint columns; `p_fail_final` following `model_used`; labels
    consistent (`fail_reason` null exactly when `failed` = 0). Each Parquet file carries the
    contract version, config hash and git hash in its metadata.
  - **Where:** full mode writes `docs/stage2_contract.md`; dev mode writes its copy next to the
    dev files (`outputs/dev/stage1/`), so a dev run never overwrites the committed document.
- **Alternatives:** leaving the joint probability to Stage 2; SHAP for TabPFN (KernelSHAP through
  the API would cost tokens per explained trade).
- **Reason:** Stage 2 ranks actions by fail risk and by cause, so the joint probability saves it
  a step; the checks make the contract testable, as the Phase 9 DoD asks.

### D-035 · 2026-12-17 · Phase 10 · The study's TabPFN budget (checkpoint 6)
- **Decision:** at checkpoint 6 on 2026-12-17 the student chose **"Include TabPFN at 1M, 1
  seed"**. The free quotes (`experiment all --quote`) price the whole plan at 6,182,380 tokens;
  the config records `experiments.approved_tokens: 6300000`. The account had 6,841,013 of its
  20M tokens left (a temporary limit, D-029).

  | experiment | TabPFN jobs | quoted tokens |
  |---|---|---|
  | learning curve: 1k, 10k, 100k x 5 seeds; 500k and 1M x 1 seed | 17 | 4,327,996 |
  | failure-rate sweep: 3 shares x 5 seeds | 15 | 476,880 |
  | cold start: 5 asset classes x 4 levels x 3 seeds | 60 | 729,312 |
  | drift: static recent + 3 rolling months | 4 | 206,382 |
  | context selection: its own 100k-at-30% contexts x 5 seeds (the rest reused) | 5 | 441,810 |

  - LR and XGBoost keep all five seeds at every size; only TabPFN uses seed 0 alone at 500k and
    1M, and its comparisons use the common seeds.
  - Cold start runs three seeds (0-2) instead of five, to fit the 1M point.
  - The learning-curve TabPFN calls also score the 30,000-trade val_cal threshold subsample (one
    call per context), so TabPFN's thresholds come from val_cal like the other models'.
  - Cold start scores the class's trades in the comparison sample, not the whole test segment of
    the class (the spec allows the full segment if the quota allows; it does not).
  - **Guard:** each experiment prices its pending jobs first and stops at checkpoint 6 if the
    Phase 10 tokens spent plus the quote pass `approved_tokens`, or the quote passes what is left
    on the account. This approved total replaces the spec's per-experiment "half of the remaining
    quota" check: the learning curve alone is above half of what remains, and the student
    approved it knowingly. The 5M daily limit stops a run before the job that would pass it; the
    next run resumes and reuses every finished job.
- **Alternatives (offered at the checkpoint):** drop the 1M point (about 3.8M tokens in all);
  fewer seeds everywhere; a smaller evaluation sample for the large sizes.
- **Reason:** the student wanted the 1M point; the plan still leaves about 0.66M tokens in
  reserve.

### D-036 · 2026-12-17 · Phase 10 · Study design details
- **Decision:**
  - **Equal data:** in the learning curve, the sweep, cold start and the drift refits, LR's and
    XGBoost's training rows are exactly TabPFN's context rows, and each model's preprocessor is
    fitted on those rows.
  - **Light tuning:** XGBoost gets a seeded 10-trial TPE search (the spec's space, early stopping
    on val_tune) per size and seed; LR its C grid on val_tune. The full-train point reuses the
    frozen Phase 4 models (a larger search), so it is not the same tuning effort as the sampled
    sizes.
  - **Thresholds:** chosen on raw scores of a uniform 30,000-trade val_cal subsample (seed
    [42, 91]) with the three Phase 6 rules, and applied unchanged to test.
  - **Statistics:** a result over seeds is the per-replicate mean over seeds on the Phase 9
    bootstrap replicates (B = 1000); paired differences; Holm within each experiment's table;
    a Wilcoxon test over seeds as a consistency check.
  - **Failure-rate sweep:** XGBoost keeps `scale_pos_weight` = 1 so the training share is the only
    treatment; the Brier score is reported after the prior correction (and raw).
  - **Cold start:** `asset_class` (not `cpty_type`); a base of 10,000 rows from the other classes
    at the natural fail rate, plus 0, 100, 200 or 500 nested rows of the held-out class.
    XGBoost's settings come from a light search on val_tune without the class (base rows only)
    and are refitted unchanged with the added rows, so no data of the class is used for tuning.
  - **Drift:** an outcome counts as known once its settlement date has passed; the recent and
    rolling contexts are the latest 100,000 known trades before the (first) test month, so the
    rolling context takes in earlier test months' outcomes, as the spec's time-respecting
    rolling setting describes. XGBoost is refitted on the same rows with the Phase 4 settings (no
    later validation data exists for tuning at that time); there is no random draw, so no seeds.
  - **Context selection:** nearest-neighbour contexts are not rerun on test (D-031); jobs shared
    with the learning curve and the sweep are reused; enriched scores are prior-corrected; the
    cost column is a free quote.
  - **Effort:** only the learning-curve timings; the optional per-segment tuning was not run.
  - **Dev mode:** the study needs the test lock, which exists only in full mode, so a dev run
    never sends test rows to the API; the experiments are tested end to end with a fake API on a
    synthetic pipeline.
  - **Guideline:** generated by a fixed rule from the Holm-adjusted comparisons and marked as a
    draft; licence and deployment rows are placeholders for the student.
- **Alternatives:** the full Phase 4 search at every size (hours per size at 1M rows); cold
  start on `cpty_type`; refitting or retuning XGBoost monthly on later validation data.
- **Reason:** the same rows and comparable tuning effort for both models keep the comparisons
  equal data, and nothing is tuned or selected on test.

### D-037 · 2026-12-17 · Phase 10 · Finishing the study on the same day after the key change
- **Decision:** the student replaced the Prior Labs API key on 2026-12-17 (the old one had been
  pasted in chat) and asked to finish the study that day. The new key's account showed 0 of
  20,000,000 tokens used. The project's own daily guard sums every job this project logged
  since 00:00 UTC, for any key (4,958,340 that day), so it no longer described the new key's
  usage. The remaining learning-curve and context-selection jobs therefore ran with the guard
  raised for those runs only (`experiment ... --daily-limit 9958340`: the old key's day plus
  5,000,000 for the new key). The approved Phase 10 total (D-035) and the API's own limits
  still applied; a refusal by the API stops a run gracefully and keeps finished jobs.
- **Alternatives:** waiting for the 00:00 UTC reset (05:30 IST), as first proposed.
- **Reason:** the student's request; no plan, budget or result changed, only the day the jobs
  ran.

### D-038 · 2026-12-17 · Phase 10 · Holm families in the learning curve and drift
- **Decision:** the learning curve's comparisons are adjusted with Holm within each model pair
  (TabPFN vs XGBoost, TabPFN vs LR, XGBoost vs LR: 18 comparisons each), and drift's within two
  families (TabPFN vs XGBoost on the same rows; settings within one model). The other
  experiments keep one family per table (at most 20 comparisons).
- **Alternatives:** one family per table, as first run: 54 comparisons in the learning curve.
  A paired-bootstrap p cannot go below 1/B (B = 1000), so Holm over 54 tests cannot go below
  0.054, and no comparison could ever be significant at 0.05, however large (for example
  TabPFN - XGBoost PR-AUC at 1,000 rows, +0.0558 [+0.0493, +0.0623]). More replicates would
  change every CI of the study.
- **Reason:** each model pair answers its own question; with families of 18 the smallest
  possible adjusted p is 0.018. The change is mechanical (the 1/B floor, which holds whatever the
  data) and was made for both experiments the same way; the first run's tables are replaced.

### D-039 · 2026-12-18 · Phase 10 · The planned Holm family is primary again, with B = 10,000
- **Decision:** in the learning curve and drift, the primary multiple-comparison result is Holm
  over each experiment's whole table, the family planned before the study ran (D-036): 54
  comparisons in the learning curve, every comparison of the drift table. To make that family
  usable, these two experiments use B = 10,000 bootstrap replicates instead of 1,000
  (`experiments.bootstrap_B`), so the smallest possible adjusted p over 54 tests is 0.0054
  instead of 0.054. The D-038 grouping (Holm within each model pair; within TabPFN vs XGBoost and
  within settings of one model in drift) is shown beside it, at the same B, in the column
  `p_holm_d038` / "p (Holm, D-038 grouping)". Verdicts and the draft guideline follow the primary
  result.
  - The tables are recomputed from the saved predictions only, with
    `experiment <name> --analysis-only`: no model is fitted and no API call is made (a missing
    saved fit or TabPFN job stops the run). The comparison sample, the seeds, the thresholds and
    every score are unchanged; only the bootstrap replicates change, so the CIs of these two
    experiments move slightly.
  - The other experiments keep B = 1,000 and one Holm family per table: their families have at
    most 20 comparisons, so the 1/B floor does not block them, and their grouping never changed.
  - Decided on 2026-12-18 at the student's request (verification item 7), before the
    B = 10,000 results were computed. Logged here before the rerun.
- **Alternatives:** keep D-038 as the primary grouping (it was chosen after the first test
  results were seen, so it can be read as post hoc); B = 10,000 for every experiment (changes
  every CI of the study and is not needed for the floor problem); report only the B = 1,000
  single family (no comparison could ever be significant, which says nothing about the data).
- **Reason:** the family is again the one planned before any result was seen; the only change
  is more replicates, a precision setting that does not depend on the data. Showing both
  groupings lets the reader see that the conclusion does not hinge on the choice.

### D-040 · 2026-12-18 · Phase 11 · Run manifests that pin the code; no API calls in re-analyses
- **Decision:**
  - A run manifest now records the git state at the **start** of the run (`git_recorded_at:
    "start"`): HEAD, the dirty flag, the changed files (`git status --porcelain`, untracked
    included, at most 200 lines) and `code_diff_sha256`, a hash of `git diff HEAD` plus the
    untracked files under `src/`, `configs/` and `tests/`. `git_at_end` keeps HEAD and the dirty
    flag at the end. Before this change the git fields were read at the end of a run, after it
    had rewritten tracked reports, so 49 of 50 manifests say "dirty" (VERIFICATION.md).
  - `report` now writes a manifest (inputs: the summary artifact of every report). The runtime
    table of `stage1_summary.md` leaves the `report` command out, so a rebuild still changes no
    report.
  - The Phase 10 (`experiment`) and `export-stage2` manifests list their input files with hashes
    (data splits, the Phase 9 scores and lock, the val_cal score files).
  - `--analysis-only` and `tp.api_blocked()`: inside them the TabPFN worker is never started
    (scoring, price quotes, smoke test); a saved identical price quote is reused. Context
    selection asks for free price quotes of its context sizes on every run, so its earlier
    reruns (2026-12-17) contacted the API for quotes; no tokens were charged (quotes are free).
- **Alternatives:** keep end-of-run git fields (cannot tell uncommitted code from rewritten
  reports); store the full diff in every manifest (large; the hash identifies the code and the
  diff itself stays in git once committed).
- **Reason:** spec section 7 (every run writes a manifest with the git hash and data file
  hashes); deviations 13 and 14 of `reports/VERIFICATION.md`.

---

## Stage 2 (mid-term scope: `docs/STAGE2_MIDTERM_SPEC.md`)

Entries from D-041 on belong to Stage 2. The first group (D-041 to D-053) records the decisions the
spec asks for at the start (its section 2).

### D-041 · 2026-12-18 · Stage 2 Phase 0 · The mid-term scope
- **Decision:** the mid-term builds only Phases 0–4 and M5 of Stage 2 (the deterministic action
  engine, its baselines, the day simulator and preliminary results), on `s2_tune` (val_cal trade
  month 19) only. `s2_holdout` (val_cal month 20) and test (months 21–24) stay untouched until the
  final: while `stage2.scope` is `midterm`, `load_period`, `load_labels` and every `--period`
  option refuse them. The one exception is the Phase 0 structural check (row counts, join status,
  inconsistent label rows and overall fail rates, all already published by Stage 1).
- **Alternatives:** build the agent layer now; use all of val_cal for preliminary results.
- **Reason:** the student's mid-term needs the engine and a report; keeping month 20 and test
  unseen keeps the final's holdout validation and one-time test evaluation honest.

### D-042 · 2026-12-18 · Stage 2 Phase 0 · Tuning on month 19, validating on month 20 (final)
- **Decision:** in the final, Stage 2's few thresholds are tuned on val_cal month 19 (`s2_tune`)
  and validated once on month 20 (`s2_holdout`), then the engine is frozen before test.
- **Alternatives:** tune on train or val_tune; tune on all of val_cal; cross-fit over val_cal days.
- **Reason:** Stage 1 scores (calibrated P(fail), P(reason | fail), SHAP) exist only for val_cal
  and test, so the engine can only be run, and therefore tuned, on val_cal. Splitting val_cal by
  month keeps one untouched validation month.

### D-043 · 2026-12-18 · Stage 2 Phase 0 · The action is chosen by its expected value over the reason distribution
- **Decision:** each acting action's net benefit is NB_a = P(fail) × Σ_r q_r × E[a, r] × L_r − K_a,
  summed over all four reasons, and the decision table picks the highest NB (contribution N1).
- **Alternatives:** "most likely reason → its action" (the naive rule, kept as ablation A4);
  thresholds on each reason probability.
- **Reason:** when the cause is uncertain, an action that works for any cause (escalation) can be
  worth more than a direct fix for the most likely cause; under the cost model this choice
  maximises the expected net saving per trade (Proposition 1), and the naive rule is a special
  case (Proposition 2).

### D-044 · 2026-12-18 · Stage 2 Phase 0 · The order of the decision table
- **Decision:** the spec's order, first match wins: (1) high value and P(fail) ≥ 0.05 → escalate
  (tier 1); (2) no acting action with NB > 0 → no_action; (3) low confidence and NB_escalate > 0
  → escalate; (4) high unexplained risk (no kept rule fires) and NB_escalate > 0 → escalate;
  (5) cold-start counterparty and NB_escalate > 0 → escalate; (6) otherwise the action with the
  highest NB.
- **Alternatives:** money first (rule 2 before rule 1); escalation rules before the value check;
  a scoring function instead of an ordered table.
- **Reason:** rule 1 is the guardrail that a high-value risky trade is never closed automatically,
  so it must come before "No action". Rule 2 next means an escalation (rules 3–5) is only chosen
  when it pays, so escalations never spend capacity on trades that are not worth any action.
  Every outcome carries a reason code, so an analyst can read why it was chosen.

### D-045 · 2026-12-18 · Stage 2 Phase 0 · An hours budget derived from the proposal's review shares
- **Decision:** each day's capacity is H_day = b × n_day × 0.25 analyst hours, for the proposal's
  budgets b = 1%, 2% and 5% (n_day = all trades settling that day in the period), and trades are
  selected by a greedy knapsack on hours. A count budget (k = ⌈b × n_day⌉ trades, every review
  counting as one) is reported as a secondary check.
- **Alternatives:** a count budget only (as in Stage 1's daily top-k); a fixed number of hours per
  day.
- **Reason:** the proposal states budgets as shares of daily trades; actions take different
  analyst times (0.25 or 0.5 h), so a count budget would treat a borrow like a phone call. The
  reference of 0.25 h per review makes the hours budget equal to the count budget when every
  action takes 0.25 h.

### D-046 · 2026-12-18 · Stage 2 Phase 0 · An expected-value simulator instead of Monte Carlo
- **Decision:** the day simulator credits each reviewed failing trade with E[a, r*] fails
  prevented and E[a, r*] × L_r* penalty avoided (r* = the true reason), instead of drawing random
  outcomes.
- **Alternatives:** Monte Carlo draws of prevention with seeds.
- **Reason:** expected values are deterministic (spec rule 9), have no simulation noise, and give
  the same means as an infinite number of draws; the day bootstrap then carries the sampling
  uncertainty of the days.

### D-047 · 2026-12-18 · Stage 2 Phase 0 · Penalty rates, and the ETF and repo assumptions
- **Decision:** the CSDR cash-penalty rates of Commission Delegated Regulation (EU) 2017/389 as
  cited in the proposal: 1.0 bp per day for equities (assuming every equity has a liquid market),
  0.2 bp for corporate bonds and 0.1 bp for government bonds. ETF 0.5 bp and repo 0.1 bp are
  provisional, with the source "to confirm".
- **Alternatives:** ESMA's November 2024 technical advice (higher, proposed rates); leaving ETF
  and repo out of the money metrics.
- **Reason:** 2017/389 is the rule in force as far as the spec could confirm; no amending act
  could be confirmed when the spec was written. The student checks EUR-Lex before the final
  write-up and updates `configs/stage2.yaml` if an amendment applies. No rate is invented: the ETF
  and repo values are marked as assumptions to confirm.

### D-048 · 2026-12-18 · Stage 2 Phase 0 · The bank bears the penalty of every fail (upper bound)
- **Decision:** every fail costs the bank its full cash penalty (`money.bank_bears_penalty: true`),
  and the fixed cost per fail is 0 in the mid-term (`fail_fixed_cost_eur`; 0, 100 and 250 are
  varied in the final).
- **Alternatives:** split the penalty between the two counterparties by fault; add an operational
  cost per fail now.
- **Reason:** the dataset does not say which side caused a fail, and CSDR penalties are paid by the
  failing participant, so "always the bank" is an upper bound. Every money figure is therefore a
  simulated upper-bound expected value, and every report says so.

### D-049 · 2026-12-18 · Stage 2 Phase 0 · The extra expected-loss comparison
- **Decision:** besides the proposal's baselines (risk-only ranking, static rules, multi-class
  XGBoost), an expected-loss ranking is compared: trades ordered by EP = P(fail) × Σ q_r L_r, with
  the action of the most likely reason.
- **Alternatives:** the proposal's baselines only.
- **Reason:** it shows what the engine adds beyond weighting risk by money (the choice of action,
  the per-hour ranking, "No action" and escalation). It is labelled as an extra comparison.

### D-050 · 2026-12-18 · Stage 2 Phase 0 · A minimum P(fail) for high-value escalation
- **Decision:** decision rule 1 escalates a trade when its notional is at least the 99.5th
  percentile of train notional **and** P(fail) ≥ 0.05 (`escalation.high_value_min_p_fail`).
- **Alternatives:** the proposal's rule as worded, notional above a limit only.
- **Reason:** without a minimum risk, large but safe trades would take tier-1 places and use up
  the daily review capacity before any risky trade is reviewed.

### D-051 · 2026-12-18 · Stage 2 Phase 0 · No gap between s2_tune and s2_holdout
- **Decision:** `s2_tune` (trade month 19) and `s2_holdout` (trade month 20) are adjacent, with no
  gap. Both are cut by trade month, so they share no trades; a few settlement days at the turn of
  the month (2025-08-01 to 2025-08-04) hold trades of both periods, and each period keeps its own
  partial days.
- **Alternatives:** drop a few business days between them, as Stage 1 did before test.
- **Reason:** Stage 2 fits no model on val_cal and tunes only a few thresholds, so the leakage risk
  a gap guards against is small, and month 20 is already the shorter month (D-053).

### D-052 · 2026-12-18 · Stage 2 Phase 0 · A minor limitation: Stage 1 used both val_cal months
- **Decision:** accepted and reported as a limitation. Stage 1 cross-fitted its calibration over
  both val_cal months (5 day-blocked folds, D-026) and chose its thresholds and routing on all of
  val_cal (D-032), so the month-19 scores carry a little information from month-20 labels.
- **Alternatives:** recalibrate Stage 1 on month 19 only (breaks the frozen Stage 1, rule 1).
- **Reason:** Stage 1 is frozen. The effect should be small: the calibration maps are monotone
  fits (Platt for XGBoost, isotonic for TabPFN) over about 230,000 trades, the thresholds are not
  engine inputs, and the routing rule changes which model scores a segment, not the model itself.

### D-053 · 2026-12-18 · Stage 2 Phase 0 · Month 20 is shorter than month 19
- **Decision:** recorded as a property of the data, not changed. `s2_tune` has 134,979 trades
  over 22 trade dates (24 settlement days, 2025-07-01 to 2025-08-04); `s2_holdout` has 96,169
  trades over 16 trade dates (18 settlement days), because Stage 1 dropped the last 5 business
  days of month 20 before the test boundary (D-010). (Counts from the raw features, no labels.)
- **Alternatives:** none (the gap belongs to the frozen Stage 1 split).
- **Reason:** the holdout validation in the final has fewer days and therefore wider CIs; the
  report says so.

### D-054 · 2026-12-18 · Stage 2 Phase 0 · Stage 2 configuration and its additions
- **Decision:**
  - `configs/stage2.yaml` holds the spec's starting values unchanged. The Stage 2 loader
    (`settlefail.stage2.config.load_stage2_config`) merges it *under* `configs/dev.yaml` or
    `configs/full.yaml`, whose `stage2:` block holds the dev overrides (5 Optuna trials, B = 200).
    Stage 1 commands still use `settlefail.config.load_config`, so their code paths are unchanged;
    the Stage 1 dev config now carries the small `stage2:` override block, which no Stage 1 code
    reads.
  - Additions, marked in the file: `rules_file` (the pre-registered rules), `sources` (a source
    for the groups whose values carry none in the spec's block: effectiveness, capacity,
    escalation and confidence; rule 7) and `pinned_runs.require_clean_code`.
  - The multi-class XGBoost baseline reuses Stage 1's reason-model settings for the boosting
    rounds and early stopping (`reason.max_estimators` 2,000, `reason.early_stopping_rounds` 50).
- **Alternatives:** merge `stage2.yaml` inside the Stage 1 loader (changes every Stage 1 config);
  a `source` key inside every effectiveness row (changes the spec's block).
- **Reason:** rule 1 (Stage 1 code paths unchanged), rule 7 (a source for every assumption) and
  rule 8 (config-driven).

### D-055 · 2026-12-18 · Stage 2 Phase 0 · Phase 0 check details
- **Decision:**
  - **Structural label check** (`io.check_label_files`): for val_cal and test, counts only (rows,
    fails, overall fail rate, one-to-one join, rows where `fail_reason` is set but `failed` = 0 or
    the reverse). Stage 1's `validate_contract` is also run on the full contract. No other test
    label is read, and no Stage 2 choice is made from these counts.
  - **`s2_tune` fail rate and reason mix** are computed in Phase 0, as the spec asks, and shown
    next to every later result (the money totals scale with them). They are descriptive: nothing
    is selected from them before the pre-registration.
  - **"No file in `outputs/stage1/` changed"** since `stage1-v1.0`: `outputs/` is git-ignored, so
    the check compares the newest contract file time (2026-12-17 10:26 UTC, the last
    `export-stage2` run) with the `stage1-v1.0` commit time (2026-12-17 15:26 UTC). The parquet
    metadata names the freeze commit `07b1aa4`. From now on the SHA-256 checksums in
    `outputs/stage2/stage1_inputs.json` are the reference, and every Stage 2 run stops if a file
    differs.
  - **Flagged threshold:** Stage 1 saved an F1-max threshold for the routed score, which is
    `p_fail_final`: 0.153564 in `outputs/models/routing.json` (Phase 8, out-of-fold calibrated
    val_cal scores). It is used as saved; nothing is recomputed.
  - **The shift of D-039**, re-read from the Stage 1 tables: val_cal fail rate 2.31% and routed
    ROC-AUC 0.8515; test 4.47% and 0.8630; test months 22–23 together 5.64% (16,242 of 287,805
    trades, `final_test_by_month.csv`), against "about 5.7%" in the spec.
- **Alternatives:** compute the test fail rate per month from the labels (more test-label reads
  than the spec allows); recompute the threshold on val_cal.
- **Reason:** spec Phase 0 and rule 4.

### D-056 · 2026-12-18 · Stage 2 Phase 0 · Pinned runs
- **Decision:** every Stage 2 command runs in a Stage 1 run folder (`RunContext`: config copy,
  log, manifest with the git state at the start, packages and input checksums). In full mode, a
  Stage 2 command refuses to start when `src/`, `configs/`, `tests/` or `pyproject.toml` hold
  uncommitted changes; generated reports and docs may be dirty, because runs rewrite them. Each
  manifest records `code_clean` and the checksums of the Stage 1 contract files.
- **Alternatives:** warn only; require a fully clean tree (every run that writes a tracked report
  would block the next one).
- **Reason:** spec rule 11: in Stage 1 most manifests could not pin the code (VERIFICATION.md,
  deviation 13).

### D-057 · 2026-12-19 · Stage 2 Phase 2 · Checkpoint 2: the pre-registration as approved
- **Decision (student, at checkpoint 2):** the draft is approved with these decisions, before any
  label-based Stage 2 run:
  1. **UNM_NO_CONFIRM is removed** from `configs/stage2_rules.yaml`. The spec's own condition for
     it ("keep only if the Stage 1 audit shows that a null means this") is not met: on train, the
     fail rate is 2.82% with a null `hours_to_confirmation` and 2.80% without (difference +0.0002
     [−0.0014, +0.0019], p = 0.77; `reports/tables/audit_missing_vs_fail.csv`). 12 rules remain.
  2. **The static-rules baseline keeps its `hours_to_confirmation isnull` condition** exactly as
     in the spec, so the baseline is the one the spec defines.
  3. **Ablation A4:** decision rules 2 and 6 both use the action mapped from the most likely
     reason and that action's NB (rule 2: `no_action` when that NB ≤ 0; rule 6: that action,
     ranked by its V); the money calculation and the escalation rules 1, 3, 4 and 5 stay as in
     the full engine.
  4. **Test details:** two-sided tests, with the direction checked by the sign of the mean daily
     difference; Fisher's exact test when an expected count is below 5; RH6 is supported only if
     all eight scenarios pass after Holm.
  5. **Keep criteria unchanged.** The pre-registration notes that, with cause base shares of
     18.9–29.8% among train fails, a precision lower bound ≥ 0.5 already implies a lift ≥ 1.68,
     so the lift criterion cannot bind on its own on this data.
  6. Everything else as shown: the other 12 rules, the assumptions, the confidence and
     escalation settings, the tuning grid, RH1–RH6 and the test families.
- **Alternatives:** keep UNM_NO_CONFIRM and let the keep criteria decide; remove the `isnull`
  condition from the static baseline too; one-sided tests.
- **Reason:** removing a rule whose stated condition is already known to fail is cleaner than
  validating it; leaving the baseline as specified avoids tuning a comparator; the other details
  were the gaps in the spec that the student filled at the checkpoint.

### D-058 · 2026-12-19 · Stage 2 Phase 2 · Label hygiene from the pre-registration on
- **Decision:**
  - The months 22–23 fail rate in D-055 (5.64%) was **read from Stage 1's published table**
    `reports/tables/final_test_by_month.csv` (rows and fails of the "all trades" block), not
    computed from the test labels, so it is not a deviation.
  - Test labels were opened in Stage 2 only by the Phase 0 structural check
    (`io.check_label_files`, counts only, and Stage 1's `validate_contract`), in the three
    `stage2-check` runs of 2026-12-18 (dev twice, full once).
  - Before this entry, `load_labels("s2_tune")` read the whole `labels_val_cal.parquet` into
    memory and then kept the month-19 rows, so the month-20 (`s2_holdout`) labels were loaded
    but never used, counted or reported (in `stage2-check` and the real-data unit test). From now
    on `load_labels` reads only the requested period's rows (a parquet filter on `trade_id`),
    so no `s2_holdout` or test label is materialised.
  - From the `stage2-prereg` tag on, `stage2-check` skips every check that opens a label file
    (the Phase 0 exception is used once); `verify_stage1_inputs` still hashes the bytes of all
    contract files, which reads no label value.
- **Alternatives:** keep reading the whole val_cal label file and filter in memory.
- **Reason:** the student's instruction at checkpoint 2: read no `s2_holdout` or test labels
  from now on.

### D-059 · 2026-12-19 · Stage 2 Phase 2 · How the rule validation is computed
- **Decision:**
  - The chi-square test of rule firing × `fail_reason` uses the failed trades only (2 × 4 table,
    no continuity correction, Stage 1's `chi2_cramers_v`); Cramér's V gets a bootstrap 95% CI
    (B = `stage2.stats.bootstrap_B`, multinomial resampling of the table, seed 42). A rule that
    never fires on fails gets no test and is left out of the Holm correction.
  - The val_tune stability table reuses the rules as resolved on train (the volatility
    threshold 19.1797 is not recomputed) and reports, never re-selects.
  - The co-firing matrix is the share of the row rule's firings (all train trades) on which the
    column rule also fires (asymmetric, so rules with very different supports stay readable);
    a cause-level version for the kept set is added.
  - "Fails with no kept rule firing" counts a fail as explained when any kept rule fires,
    whatever its cause.
  - `rules_kept.json` stores the kept rules with resolved thresholds, the keep criteria and the
    pre-registration commit; the engine reads only this file.
- **Alternatives:** Yates-corrected chi-square; a symmetric co-firing measure (Jaccard); the
  phi coefficient instead of Cramér's V; a val_tune-resolved threshold.
- **Reason:** the spec asks for Cramér's V and Holm but leaves these details open; the choices
  reuse Stage 1's tested helpers and keep the engine's inputs fixed after train.

### D-060 · 2026-12-19 · Stage 2 Phase 3 · Engine details the spec leaves open
- **Decision:**
  - Ties: in NB, the first action in the order fix_ssi, arrange_borrow, chase_confirmation,
    escalate; in the reason probabilities, the first reason in the config order; in the queue,
    the lower trade id.
  - SHAP support counts a top-3 feature only if its contribution is strictly positive.
  - `needs_review` is set only on rule-6 decisions with low confidence (such a trade has
    NB_escalate ≤ 0, otherwise rule 3 would have caught it).
  - Tiers: 1 for ESC_HIGH_VALUE, 2 for every other acting decision, 0 for no_action (never
    queued). A tier-1 trade is queued even when its NB_escalate ≤ 0, because rule 1 is a
    mandatory review.
  - The count check (k = ⌈b × n_day⌉) takes the first k items of the same queue.
  - Exact check: tier 1 is filled first in the same way as the greedy fill, then `milp` solves
    the 0/1 knapsack of the tier-2 items on the hours left (items with NB ≤ 0 excluded; none
    exist in tier 2 by construction). This matches the setting of Proposition 3.
  - Break-even notional: −c/s when the slope s > 0, clipped at 0 when the action pays at every
    notional; infinite when s ≤ 0. Break-even P(fail): K/A, infinite when A = 0.
  - Ablations: A1 also removes the rule points from the confidence score (rule support is
    `none`); under A3 the tier-1 order by EP becomes an order by P(fail) × Σ q_r (losses are 1),
    and the simulator still counts real money.
  - The high-value limit is recomputed from train notional at every run (label-free;
    EUR 49,753,716 in full mode, as in the pre-registration).
  - The kept-rule helpers (`rule_to_dict`, `kept_path`, `load_kept`) moved from
    `rule_validation.py` to `rules.py`, so the engine never imports label code; a firewall test
    now checks imports too.
- **Alternatives:** random tie-breaking; counting SHAP features with zero contribution;
  excluding tier-1 trades with NB_escalate ≤ 0 from the queue; a joint milp over both tiers.
- **Reason:** deterministic outputs (the spec asks that the same input always gives the same
  output) and the closest reading of the spec's text.

### D-061 · 2026-12-19 · Stage 2 Phase 4 · Baselines, oracle, simulator and sanity checks
- **Decision:**
  - **Multi-class XGBoost** (baseline): five classes (no_action and the four acting actions),
    labels from train only; a new `Preprocessor` fitted on train; Stage 1's reason tuner
    (`tune_reason_xgb`: balanced sample weights, Optuna on the val_tune log loss of the natural
    class mix, early stopping on val_tune) with `stage2.multiclass_xgb.optuna_trials` trials and
    Stage 1's `reason.max_estimators` and `reason.early_stopping_rounds`. The saved model is
    reused when its `config_hash` equals the current config hash (`--retrain` forces a new fit),
    so a rerun of `stage2-baselines` or `stage2-midterm` does not retrain it.
  - Full-mode fit: 15 of the 20 trials stopped at the 2,000-round cap (Stage 1's
    `reason.max_estimators`); the cap was kept, so the baseline may be slightly under-fitted
    (best val_tune log loss 0.1651). A larger cap would change a Stage 1 setting for a baseline.
  - **Queues and actions** of the baselines are those of `stage2/baselines.py` (risk-only by
    P(fail), static rules by priority then a seeded order, multi-class by 1 − P(no_action),
    expected-loss by EP, random by a seeded order); static rules never queue a trade on which no
    rule fires. Static rules and random run with the five tie-break seeds and are averaged day by
    day before any statistic. Every method goes through the same greedy hours fill (one tier).
  - **Classification view** (population F, no capacity step): static rules say no_action when
    no rule fires; multi-class XGBoost takes the most likely of all five classes; the
    reason-mapped methods (risk-only, expected-loss, random) never say no_action and share one
    row.
  - **Oracle** (a ceiling, uses labels): failing trades only, each with the action mapped from
    its true reason, ranked by (E[a, r*] × L_{r*} − K_a) / hours_a, queued only when that value is
    positive, then the same greedy fill.
  - **Simulator:** a reviewed failing trade adds E[a, r*] expected fails prevented and
    E[a, r*] × L_{r*} penalty avoided; every review costs its hours and K_a; net saving =
    penalty avoided − action costs; a reviewed trade that settles is a wasted review. Money is
    always the real cost model, also for ablation A3.
  - **Count mode** (every review counts as one trade, k = ⌈b × n_day⌉, the first k of each
    queue) is simulated for every method, not only the engine, so the secondary check compares
    like with like.
  - **Sanity checks** (any FAIL stops the command): the oracle's net saving ≥ every method's on
    every day and budget; random below the engine and below risk-only in total net saving and
    penalty avoided at every budget; hours used ≤ capacity on every day (every method, budget,
    seed); every method sees the same days and budgets.
- **Alternatives:** class weights tuned for the 5-class model; one random seed; the oracle
  queuing every failing trade; the count check for the engine only.
- **Reason:** reuse Stage 1's tested tuner; compare every method under identical days, budgets
  and fill; make the oracle a true upper bound on net saving.

### D-062 · 2026-12-19 · Stage 2 Phase M5 · Preliminary analyses and the mid-term report
- **Decision:**
  - The engine-vs-baseline differences are paired by day (engine − other), with a percentile
    day-bootstrap 95% CI (B = `stage2.stats.bootstrap_B`) and an indicative two-sided Wilcoxon
    signed-rank test (zero differences dropped), as in the pre-registered families.
  - Cochran–Armitage trend test with scores 0, 1, 2 for low, medium, high confidence (levels
    with no failed trade are left out); 2×2 tests are chi-square without continuity correction,
    or Fisher's exact test when an expected count is below 5 (D-057).
  - Worked trades: for each action, the trade whose NB is closest to that action's median NB
    (no_action: the best NB over the four actions), ties by trade id.
  - The mid-term report (`stage2/midterm.py`) reads the Stage 1 numbers from the frozen
    full-mode tables in `reports/tables` in both modes (Stage 1 has no dev test results), and
    the Stage 2 numbers from the current mode. It links the Stage 1 figures with relative paths
    and never regenerates them. "Lift at top 1%" = top-1% precision ÷ the no-skill PR-AUC (the
    fail rate of the scored trades). The test count in section 3.4 counts `def test_` functions
    in `tests/`.
  - References: only the dataset page, Reg (EU) 2017/389 and the five starting references of the
    spec, each with no detail beyond the spec's and marked [verify]; the methods named in the
    Stage 1 reports (which cite no reference) are listed for the student to cite.
  - `pandoc` is not installed, so no `.docx` is exported (nothing is installed for it).
  - `stage2-midterm` runs `stage2-check` first, then Phases 1–4 and M5; it never reruns
    `stage2-prereg` (the pre-registration is fixed by its tag).
- **Alternatives:** continuity-corrected chi-square; regenerating the Stage 1 figures; lift as
  top-1% capture ÷ 1%.
- **Reason:** the pre-registered test details, no invented references, and Stage 1 artifacts
  left untouched.
