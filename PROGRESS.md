# Progress

Phase checklist for Stage 1 (see `docs/STAGE1_SPEC.md`). A phase is ticked only when its
definition of done (DoD) is met. Mid-semester review: **18 December 2026** (Phases 0–6).

| Phase | Topic | Dev mode | Full mode | Committed |
|---|---|---|---|---|
| 0 | Environment and repo bootstrap | n/a | n/a | [x] |
| 1 | Data acquisition and data layers | [x] | [x] | [x] |
| 2 | Data audit (D1) | [x] | [x] | [x] |
| 3 | EDA | [x] | [x] | [x] |
| 4 | Preprocessing and binary baselines | [x] | [x] | [x] |
| 5 | Reason model | [x] | [x] | [x] |
| 6 | Calibration and explanations | [x] | [x] | [x] |
| 7 | TabPFN through the API, context selection | [ ] | [ ] | [ ] |
| 8 | Segment routing | [ ] | [ ] | [ ] |
| 9 | Evaluation harness, freeze, test, Stage 2 export (D2) | [ ] | [ ] | [ ] |
| 10 | TabPFN vs XGBoost study (D4) | [ ] | [ ] | [ ] |
| 11 | Wrap-up | [ ] | [ ] | [ ] |

## Log

- 2026-12-15 · Phase 0 done: environment checked (`reports/environment.md`), Python 3.13.7
  accepted by the student (D-002), layout, configs, CLI `setup-check`, smoke and secret-scan
  tests (9 passing), pinned requirements and lock file.
- 2026-12-15 · Phase 1 done: dataset downloaded anonymously at a pinned revision (no `truth/`),
  README facts recorded (D-009), interim layer with `month_idx` and `settlement_lag_bd`,
  validation 26 PASS + 1 INFO, gap rule reproduces the published split sizes exactly (D-010),
  processed full and dev splits, generated data dictionary, 37 tests passing.
- 2026-12-15 · Phase 2 done: `audit` command and `reports/01_data_audit.md` (full data) with
  9 sections and a "flags and actions" table. Effect sizes with 95% CIs throughout (Cramér's V,
  rank-biserial r with DeLong CIs, bootstrap CIs, BH-FDR). Results: no leakage-screen flag (best
  single-feature ROC-AUC 0.69, `cpty_fail_rate_30d`); both rolling fail rates are point-in-time
  (past-only correlation higher, lag profile peaks at t-1); no VIF or near-constant flags; 4 PSI
  flags, all within the month-to-month range already seen inside train; test fail rate 4.47% vs
  2.15-2.80% elsewhere. Decisions D-016 to D-020. Dev-mode reports are no longer committed
  (D-004). 58 tests passing.
- 2026-12-15 · Phase 3 done: `eda` command and `reports/02_eda.md` (full data, 10 sections,
  10 figures with table twins). Label-based views use train + validation only; test appears
  without labels. Highlights: fail rate 2.69% over train + validation (monthly 2.04%-4.74%);
  `ssi_match_status` drives the reason mix (V = 0.50); T+2 trades fail more often than T+1 in
  every asset class; the top 10% of counterparties carry 48% of fails; 5 thin segments (all
  `corporate_treasury`); 1.13% of test trades are cold start. Realism-check template left for
  the student to fill from public sources. Decision D-021. 66 tests passing.
- 2026-12-15 · Phase 4 done: `train-baselines` command and `reports/03_stage1_results.md`
  (full data, validation only). Preprocessing fitted on train only. Logistic regression: C = 0.01
  from an 11-value grid on val_tune. XGBoost: 60 TPE trials on val_tune (GPU, early stopping);
  best trial depth 3, 1,639 rounds, `scale_pos_weight` = 1. On val_cal (231,148 trades, 40 days,
  day-blocked bootstrap with B = 1000): PR-AUC 0.2438 [0.2344, 0.2536] for XGBoost, 0.2002
  [0.1908, 0.2103] for logistic regression, 0.0231 for no skill; difference 0.0436 [0.0381,
  0.0490], Holm p = 0.008. Daily top-1% capture 18.8% vs 16.2%. Metric code unit-tested against
  scikit-learn. Decisions D-022 to D-024. 82 tests passing.
- 2026-12-15 · Phase 5 done: `train-reason` command and `reports/04_reason_model.md` (full data,
  validation only). Trained on the 57,150 failed train trades with the Phase 4 preprocessor.
  Selected by val_tune log loss: XGBoost `multi:softprob` (30 TPE trials, 0.7621) over
  multinomial logistic regression (0.8361). On the 5,342 failed val_cal trades: macro-F1 0.6940
  [0.6831, 0.7050] vs 0.6773 [0.6669, 0.6877] and 0.1220 for the prior; log loss 0.7535 vs
  0.8305; McNemar p = 0.00014. `ssi_problem` is the easiest class (F1 0.81), `other` the hardest
  (0.60). P(reason) is written for every val_cal and test trade from features only. Decision
  D-025. 88 tests passing.
- 2026-12-15 · Phase 6 done: `calibrate` and `explain` commands and `reports/05_calibration.md`
  (full data, validation only). 5-fold day-blocked cross-fitting on val_cal; selected by
  out-of-fold Brier: isotonic for logistic regression (Brier 0.1281 raw -> 0.0202, ECE 0.2749 ->
  0.0006) and Platt for XGBoost (Brier 0.0196, ECE 0.0012 -> 0.0004; it was already close).
  Thresholds for test chosen on the out-of-fold calibrated scores (`models/thresholds.json`).
  Joint P(fail) x P(reason | fail) written for val_cal. TreeSHAP on the GPU for all val_cal and
  test trades (additivity error <= 1.7e-05); top features by mean |SHAP|: `ssi_match_status`,
  `cpty_fail_rate_30d`, `obligation_coverage_ratio`, `hours_to_confirmation`. Decision D-026.
  95 tests passing. Mid-semester milestone reached: Phases 0-6 run in dev and full mode.
