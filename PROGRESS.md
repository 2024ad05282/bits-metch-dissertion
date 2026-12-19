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
| 7 | TabPFN through the API, context selection | [x] | [x] | [x] |
| 8 | Segment routing | [x] | [x] | [x] |
| 9 | Evaluation harness, freeze, test, Stage 2 export (D2) | [x] | [x] | [x] |
| 10 | TabPFN vs XGBoost study (D4) | n/a (fake API, D-036) | [x] | [x] |
| 11 | Wrap-up | n/a | [x] | [x] |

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
- 2026-12-15 · Phase 7 started (not done): API research (D-027); `tabpfn-client` 0.11.2 in its
  own environment `.venv-tabpfn`, because it caps pandas and scikit-learn below the main stack
  (D-028); `tabpfn-score --smoke` worked (200 context rows, 50 scored, `v4_default`, 12,000
  tokens). Free cost quotes (D-029): each call pays for its context again; a cached context is
  4x cheaper; the token budget limits the study. Next: the wrapper (batching, cache, retries,
  budget guard) and context selection.
  Waiting on the student: terms for thesis use, and the "Model Improvements" setting.
- 2026-12-16 · Phase 7 done: `tabpfn-score` command and section 5 of
  `reports/03_stage1_results.md` (full data, validation only). TabPFN `v4_default`, 4 estimators,
  the client's default settings otherwise (D-030, D-031). Main configuration: the whole train set
  (2,043,690 rows) as one context, scoring a 50,000-row uniform val_tune sample and all of val_cal
  in one call (3,289,359 tokens; fit 42 s, predict 244 s). On val_cal (B = 1000), raw scores:
  PR-AUC 0.2460 [0.2366, 0.2556] for TabPFN vs 0.2438 for XGBoost and 0.2002 for logistic
  regression; TabPFN - XGBoost +0.0022 [0.0002, 0.0041], Holm p = 0.512 (not significant); ROC-AUC
  0.8513 vs 0.8514; top-1% capture 0.1923 vs 0.1879. TabPFN - LR significant on every metric.
  Isotonic calibration selected for TabPFN; calibrated Brier 0.019604 vs 0.019640 for XGBoost.
  Context strategies on the val_tune sample: 12 strategies, 5 worse than `full_train`, none
  better; nearest-neighbour (spec top-up method) far worse (0.029 and 0.062, D-031). Best:
  failure-enriched 100,000 rows at 30% fails, 0.2463 on val_cal (+0.0025 vs XGBoost, Holm p =
  0.60); its val_cal call cost 227,177 tokens, against 3,289,359 for the headline call (which also
  scored the val_tune sample). 5,838,048 tokens charged in all.
  Decisions D-030 and D-031. 113 tests passing.
- 2026-12-16 · Phase 8 done: `route` command and section 6 of `reports/03_stage1_results.md`.
  26 segments (asset class x counterparty type, plus cold start: 1,255 val_cal trades). Calibrated
  OOF scores; N = 751 chosen on val_cal; 10 segments (7.9% of val_cal trades) go to TabPFN, one of
  them (`etf x custodian`) also by rule (b). Routed PR-AUC 0.2442 vs 0.2438 for XGBoost alone,
  +0.0004 [-0.0001, 0.0010], Holm p = 1 (in-sample; the spread across N is within noise).
  `models/routing.json` holds the rule for test. Decision D-032. 116 tests passing.
  Next: Phase 9 (evaluation harness, freeze, one-time test run: ask the student first).
- 2026-12-17 · Phase 9 code done, test run not yet: `evaluate` (dry run on val_cal, section 7 of
  `reports/03_stage1_results.md`), `evaluate --final` with `--quote`, `--force --reason`, and
  `export-stage2` (val_cal contract files, `docs/stage2_contract.md`, validated on write).
  The test run is guarded: freeze tag in the history of HEAD, every API call before any test
  label is read, the lock written right before the labels, a refusal on a second run. Dry run on
  val_cal (B = 1000): the saved models reproduce the Phase 4 scores (max difference 1.2e-07);
  per month, TabPFN - XGBoost PR-AUC +0.0028 [0.0008, 0.0052] in month 19 (Holm p = 0.012) and
  +0.0014 [-0.0023, 0.0052] in month 20; across the 26 segments, Wilcoxon TabPFN vs XGBoost
  p = 0.76. Test plan quoted at 2,642,278 tokens (9,483,291 left): `full_train` on the
  100,000-trade comparison sample plus the 46,704 routed trades, and the best context on the
  sample; the full test set (5,576,643 tokens) was priced and not chosen. Decisions D-033 and
  D-034. 125 tests passing.
  Next: commit, tag `stage1-freeze`, then ask the student before `evaluate --final`.
- 2026-12-17 · Phase 9 done: tagged `stage1-freeze` (commit 07b1aa4); the student approved the
  one-time test run, and `evaluate --final` ran once (lock written 10:25 UTC; 2,642,278 tokens,
  exactly the quote). Test: 551,978 trades, 4.47% fails; comparison sample 100,000 trades.
  PR-AUC on the sample (raw, equal data): TabPFN 0.3532 [0.3331, 0.3728], XGBoost 0.3494
  [0.3295, 0.3687], LR 0.2904; TabPFN - XGBoost +0.0038 [0.0011, 0.0063], Holm p = 0.036; best
  selected context 0.3517 (+0.0023, not significant). Calibrated Brier equal (0.0356 both).
  On all test trades: XGBoost 0.3449 [0.3306, 0.3579], routed 0.3449 (difference -0.0000), LR
  0.2755 calibrated. The routing rule did not carry over: in 9 of the 10 routed segments TabPFN
  was below XGBoost on test. Reason model macro-F1 0.6813 (XGBoost) vs 0.6666 (LR). Stage 2
  contract exported for val_cal and test and validated (`docs/stage2_contract.md`). Dev mode:
  dry run and val_cal export (the one-time test run is full mode only). 125 tests passing.
  Next: Phase 10 (study; the student chose the TabPFN 1M point with one seed and three seeds for
  cold start, about 6.3M tokens).

- 2026-12-17 · Phase 10 (part 1): `experiment <name|all>` with `--quote`, the six experiments,
  `reports/06_tabpfn_study.md` with a rule-based draft guideline, and the Phase 11 pieces
  (`all` command, `reports/stage1_summary.md`). The whole study plan was priced for free at
  6,182,380 tokens, within the 6,300,000 the student approved (D-035; design in D-036).
  Finished on full data: calibration, drift, failure-rate sweep and cold start (1,412,574
  tokens, exactly the quotes). Equal data, 10,000 rows: TabPFN beat XGBoost in PR-AUC at every
  training fail share (+0.015 to +0.030, Holm p = 0.006) and in 4 of 5 held-out asset classes
  (repo: not significant). Drift: refreshing the context monthly did not beat a static recent
  context for either model, and both full-train models stayed ahead of the recent-data ones.
  The learning curve has started (1k and 10k contexts done; the rest after the 00:00 UTC
  reset), then context selection. 133 tests passing.
  Next: finish the learning curve and context selection after the daily reset.

- 2026-12-17 · Phase 10 done. After the student changed the API key, the learning curve and
  context selection were finished the same day with `--daily-limit` (D-037). The whole study
  used 6,182,380 tokens, exactly the quote and within the 6,300,000 approved (D-035). Holm is
  now applied within each question (per model pair in the learning curve, two families in
  drift), because one family of 54 could never reach 0.05 with B = 1000 (D-038); the analyses
  were rerun from the saved scores with no new tokens. Learning curve, equal data, PR-AUC
  TabPFN - XGBoost: +0.0558 at 1k, +0.0341 at 10k, +0.0107 at 100k, +0.0057 at 500k, +0.0032
  at 1M, +0.0038 at full train (all Holm p <= 0.03); the gap shrinks as data grows, and
  XGBoost has the higher F1 at the val_cal threshold at 500k and 1M. Context selection: natural
  500k and 1M contexts match full_train; the best selected 100k context is not significantly
  worse (-0.0015 [-0.0034, +0.0004]) at about 4% of the tokens. Calibration helps only
  logistic regression. 133 tests passing.
- 2026-12-17 · Phase 11 done: `reports/stage1_summary.md` (headline table with CIs, findings
  for O1 and O2, limitations, decision list, figure and table index, runtimes) regenerated from
  the final artifacts; README covers one-command reproduction, runtimes and hardware. Tagged
  `stage1-v1.0`. Open items for the student: the EDA realism template, the [STUDENT] rows of
  the draft guideline (latency, licence), the external-statistics placeholders, and rewriting
  the draft text in their own words.
- 2026-12-18 · stage1-v1.1, after the read-only check in `reports/VERIFICATION.md` (its items
  on Holm families and run manifests; the student chose these two). Primary result: the planned
  Holm family again (the whole table, D-036), with B = 10,000 for the learning curve and drift.
  The stage1-v1.0 grouping (D-038) is shown beside it (D-039). Reran with
  `experiment <name> --analysis-only` from the saved scores: no fits and no API calls (usage log
  unchanged), and `outputs/stage1/` is byte-identical. Learning curve, PR-AUC TabPFN - XGBoost:
  significant at 1k, 10k, 100k, 500k and full train (Holm p 0.0054 to 0.030), not at 1M
  (+0.0032 [+0.0007, +0.0056], Holm p 0.099; 0.062 under D-038). Two verdicts changed in each
  experiment: in the learning curve, TabPFN - XGBoost PR-AUC at 1M and XGBoost - LR PR-AUC at
  1k; in drift, XGBoost monthly refit vs full train in month 21 (PR-AUC, Brier). All of these
  are now "no significant difference". Learning-curve CIs moved by at most 0.0007. The Phase 9
  test comparison (B = 1000) is unchanged. Manifests now record the git state at the start of
  each run, with a hash of uncommitted code. `report` writes a manifest, and the experiment and
  export-stage2 manifests list their input files (D-040). 141 tests passing.
  Tagged `stage1-v1.1`.

# Stage 2 (mid-term scope, `docs/STAGE2_MIDTERM_SPEC.md`)

Every Stage 2 result in this scope is on `s2_tune` (val_cal trade month 19), labelled
PRELIMINARY. `s2_holdout` (month 20) and test stay untouched until the final.

| Phase | Topic | Dev mode | Full mode | Committed |
|---|---|---|---|---|
| 0 | Stage 2 bootstrap and Stage 1 check | [x] | [x] | [x] |
| 1 | Inputs, cost calculator, assumptions doc | [x] | [x] | [x] |
| 2 | Pre-registration and evidence rules (07) | [x] | [x] | [x] |
| 3 | Confidence, decision table, capacity, break-even: the engine | [x] | [x] | [x] |
| 4 | Baselines, day simulator, metrics | [x] | [x] | [x] |
| M5 | Preliminary results and the mid-term report | [x] | [x] | [x] |

## Stage 2 log

- 2026-12-18 · Stage 2 Phase 0 done: spec saved verbatim (`docs/STAGE2_MIDTERM_SPEC.md`);
  `settlefail.stage2` skeleton, `configs/stage2.yaml` (spec values plus marked additions,
  D-054), dev overrides in `configs/dev.yaml`, Stage 2 commands on the main CLI. `stage2-check`
  passes in dev and full mode (37 checks, `reports/tables/stage2_input_check.csv`): tree clean,
  `stage1-freeze` and `stage1-v1.0` present, test lock complete, contract files unchanged since
  `stage1-v1.0` and valid, probabilities in range, reasons sum to 1, SHAP names among the 20
  features, one-to-one joins, labels consistent, rows and fail rates equal to Stage 1's
  `split_summary.csv`. Checksums in `outputs/stage2/stage1_inputs.json`. `s2_tune`: 134,979
  trades over 24 settlement days, fail rate 2.34% (reason mix ssi 32.0%, shortfall 23.4%,
  unmatched 18.5%, other 26.0%). Flagged threshold 0.153564 (routed F1-max, `routing.json`).
  D-039 shift re-read: val_cal 2.31% / ROC-AUC 0.8515, test 4.47% / 0.8630, months 22-23 5.64%.
  Scope guard (s2_tune only) and label firewall tested. Decisions D-041 to D-056. 157 tests
  passing.
- 2026-12-18 · Stage 2 Phase 1 done: `io.load_period` (contract columns + the 20 features, no
  labels, sorted by settlement day) and `io.load_labels` (separate, scope-guarded); `n_day` per
  settlement day (`io.day_counts`, partial first and last days kept). Vectorised cost calculator
  (`stage2/cost.py`): L_r, EP, EPA_a, K_a, NB_a and V_a over the whole reason distribution;
  missing inputs raise. Worked example reproduced exactly (EPA EUR 168, NB EUR 148, V EUR 592 per
  hour). `docs/stage2_assumptions.md` generated from the config by `stage2-docs` (61 parameters,
  each with unit, source and the final's ±50% range or tuning grid). Label-firewall scan of the
  eight label-free modules. 196 tests passing.
- 2026-12-18 · Stage 2 Phase 2 started: safe rule language (`stage2/rules.py`: all/any clauses,
  10 operators, no eval, columns and category values validated, nulls never match a comparison,
  `{quantile: q}` resolved on train rows), the spec's draft `configs/stage2_rules.yaml`, and the
  pre-registration generator (`stage2-prereg --draft`). Label-free data check on train: every
  category value used by a rule exists; firing shares 0.4% (OTH_PERIOD_END_STRESS) to 25.6%
  (UNM_LATE_INSTRUCTION); volatility q0.90 = 19.18; high-value limit EUR 49,753,716.
  **Waiting at checkpoint 2** (pre-registration review); no label-based Stage 2 run yet.
- 2026-12-19 · Checkpoint 2 approved by the student (D-057): UNM_NO_CONFIRM removed, A4 defined,
  test details and keep criteria fixed. `docs/stage2_preregistration.md` committed and tagged
  `stage2-prereg` (commit 9a83403). `load_labels` now reads only the requested period's rows
  (D-058).
- 2026-12-19 · Stage 2 Phase 2 done: `stage2-rules` (refuses to run before the tag; code pinned
  at e18ac9b) validated the 12 pre-registered rules on train (2,043,690 trades, 57,150 fails):
  support, fail rate fired vs not, cause precision with Wilson 95% CIs, base share, lift of the
  lower bound, coverage, chi-square with Cramér's V (bootstrap CI) and Holm. **Kept 4:**
  SSI_STATUS (precision 74.1% [73.4%, 74.7%], coverage 86.6%), SHORT_COVERAGE (53.3%
  [52.6%, 54.0%], 69.8%), UNM_LATE_CONFIRM (68.4% [66.8%, 70.0%], 21.2%), UNM_LATE_ALLOCATION
  (56.5% [54.5%, 58.4%], 12.5%). **Dropped 8**, all on the precision lower bound (every rule had
  ≥ 300 fired fails); no rule for `other` was kept. 36.6% of train fails have no kept rule firing.
  Stability on val_tune (report only): kept rules' precision moves by −2.5 to +4.5 points.
  Report `reports/07_evidence_rules.md`; kept rules and the resolved threshold in
  `outputs/stage2/rules_kept.json`. D-059.
- 2026-12-19 · Stage 2 Phase 3 done: confidence scorer (rule and SHAP support, margin points),
  decision table with reason codes and `needs_review`, ablation variants A1-A6, capacity
  prioritiser (tiers, greedy fill with skipping, count check, exact `scipy.optimize.milp`),
  break-even notional and P(fail) per action (worked example: fix_ssi at EUR 595,238 and
  3.57%), and `run_engine` (vectorised; 134,979 `s2_tune` trades in 2.3 s, no labels). Engine on
  `s2_tune` (code pinned at f4b6e98): 129,408 no_action, 4,663 rule-6 actions, 908 escalations by
  rules 1, 3, 4 and 5 (134 high-value, 760 low confidence, 6 unexplained risk, 8 cold start);
  210 `needs_review`. Hours used ≤ capacity on every day and budget. Generated
  `docs/stage2_decision_table.md` (with a Mermaid flowchart); drafted `docs/stage2_theory.md`
  (Propositions 1-3 with proofs and tests). Proposition 2 tests pass. Label firewall extended:
  label-free modules never import label code. D-060.
- 2026-12-19 · Stage 2 Phase 4 done (code pinned at 91b0014): multi-class XGBoost baseline (5
  classes, Stage 1's reason tuner, 20 Optuna trials on GPU, 89 min; best val_tune log loss 0.1651,
  macro-F1 0.3059; 15 of 20 trials reached the 2,000-round cap of Stage 1's reason config),
  baselines (risk-only, static rules, multi-class, expected-loss, random; seeded ones averaged
  over 5 seeds), oracle ceiling, day simulator and metrics. `stage2-simulate` on s2_tune (24
  days): all 11 sanity checks PASS. At 2% (simulated expected values, PRELIMINARY): daily penalty
  avoided engine EUR 35,087 [18,706, 63,322], expected-loss 32,706, risk-only 12,230,
  multi-class 10,464, static 2,201, random 433, oracle 66,824. Classification view on F (3,596
  flagged trades): macro-F1 engine 0.2685, multi-class 0.3072, risk-only 0.2182, static 0.1971.
  D-061.
- 2026-12-19 · Stage 2 Phase M5 done (code pinned at 5bf574a): `stage2-preliminary` and
  `midterm-report` in full mode. RH1 preview at 2%: engine − risk-only daily penalty avoided
  +EUR 22,858 [+7,712, +48,755] (21 of 24 days better). Proposition 3 holds on all 72 day-budget
  cells (greedy ÷ optimal ≥ 0.99886). Reports `reports/stage2_preliminary.md` and
  `reports/midterm_report.md` (draft; no pandoc, so no .docx). `stage2-midterm --dev` ran all 8
  steps from a clean tree. D-062. **Waiting at checkpoint 4** (the student reviews the draft;
  tag `stage2-midterm` after the OK).
