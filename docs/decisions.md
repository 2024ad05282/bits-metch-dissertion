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
