# Progress

Phase checklist for Stage 1 (see `docs/STAGE1_SPEC.md`). A phase is ticked only when its
definition of done (DoD) is met. Mid-semester review: **18 December 2026** (Phases 0–6).

| Phase | Topic | Dev mode | Full mode | Committed |
|---|---|---|---|---|
| 0 | Environment and repo bootstrap | n/a | n/a | [x] |
| 1 | Data acquisition and data layers | [x] | [x] | [x] |
| 2 | Data audit (D1) | [ ] | [ ] | [ ] |
| 3 | EDA | [ ] | [ ] | [ ] |
| 4 | Preprocessing and binary baselines | [ ] | [ ] | [ ] |
| 5 | Reason model | [ ] | [ ] | [ ] |
| 6 | Calibration and explanations | [ ] | [ ] | [ ] |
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
