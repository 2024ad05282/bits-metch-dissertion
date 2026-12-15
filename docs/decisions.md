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
