# CLAUDE.md

Stage 1 of an M.Tech dissertation: predict P(fail) and P(reason | fail) for settlement trades,
with explanations, and compare TabPFN (Prior Labs API) with tuned XGBoost.

- Spec: `docs/STAGE1_SPEC.md` (read it first). Progress: `PROGRESS.md`. Decisions: `docs/decisions.md`.
- The student may write in Hinglish; reply in simple English (or Hinglish).

## Non-negotiable rules (short form of spec section 1)
1. Model inputs come only from the 20 features, through
   `settlefail.features.preprocess.get_model_inputs()`. Never ids, dates, notional or labels.
2. Never download or read the dataset's `truth/` folder or the generator's code.
3. Fit every imputer, encoder, scaler, model and TabPFN context on train months only.
   `val_tune` = tuning and early stopping; `val_cal` = calibration, routing and thresholds.
4. The test set is used once: `evaluate --final` after the `stage1-freeze` tag. Ask first.
   Nothing is tuned or selected on test.
5. Never resample validation or test data, except a uniform sample or inverse-probability weights.
6. No invented numbers: reports come from saved artifacts; external statistics are placeholders.
7. Secrets: the Prior Labs token lives only in `.env` (git-ignored, filled in by the student).
   Never ask for it in chat; never open, print, log or copy `.env` or its values.
8. Config-driven, seeded, pinned versions and dataset revision; every run writes a manifest.
9. Log every judgement call in `docs/decisions.md` (date, decision, alternatives, reason).
10. Git stays local: no remote, no push unless the student asks.
11. Only this public synthetic dataset may be sent to the Prior Labs API.

## Stop and ask the student at these checkpoints
Python 3.10–3.12 missing (resolved: D-002) · Prior Labs token missing or auth fails (student
fixes `.env` themselves) · GPU stack or a download over ~2 GB · right before `evaluate --final` ·
any deviation from the spec · a TabPFN job above half of the remaining quota.

## Key commands (Windows; use `.venv/bin/python` elsewhere)
```
.venv\Scripts\python -m settlefail.cli setup-check --config configs/dev.yaml
.venv\Scripts\python -m settlefail.cli <command> --config configs/dev.yaml    # or configs/full.yaml
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check src tests
```
After each phase: run pytest, update `PROGRESS.md`, commit `phase N: <summary>`, and give the
student a short plain-language summary.

## Stage 2 (mid-term): the action engine
Spec: `docs/STAGE2_MIDTERM_SPEC.md` (read it first; Stage 1's rules still apply). Code in
`src/settlefail/stage2/`, config in `configs/stage2.yaml` (+ `configs/stage2_rules.yaml`),
loaded with `settlefail.stage2.config.load_stage2_config()`.
1. Stage 1 is frozen: never retrain, rescore or edit `outputs/stage1/`; no TabPFN or other paid
   API calls. Every run checks the contract checksums in `outputs/stage2/stage1_inputs.json`.
2. Label firewall: `rules, confidence, cost, decision, explain, capacity, engine, baselines`
   never read `failed`, `fail_reason` or `scenario_mask` (a test scans them); label code lives in
   `rule_validation, multiclass_xgb, oracle, simulate, metrics, experiments`.
3. Scope `midterm`: `s2_tune` (val_cal month 19) only. `s2_holdout` (month 20) and test are
   refused by `load_period`, `load_labels` and every `--period`; never work around the guard.
4. No label-based Stage 2 run before the `stage2-prereg` tag; a later change to the
   pre-registered files is a deviation (log it, keep the pre-registered results too). Test
   families never change after a result is seen.
5. Every assumption lives in `configs/stage2.yaml` with a source; `docs/stage2_assumptions.md`
   is generated. Money figures are simulated expected values: every report says so, and every
   Stage 2 result is labelled "PRELIMINARY (s2_tune, default parameters)".
6. Pinned runs: commit code before any full-mode run whose results go into a report (full mode
   refuses uncommitted `src/`, `configs/`, `tests/`).

Stop at: checkpoint 1 (Stage 1 not frozen, contract invalid, uncommitted files) · checkpoint 2
(pre-registration review, wait for an explicit OK, then tag `stage2-prereg`) · any spec
deviation · checkpoint 4 (mid-term report draft, then tag `stage2-midterm`).

```
.venv\Scripts\python -m settlefail.cli stage2-check --config configs/full.yaml
.venv\Scripts\python -m settlefail.cli stage2-engine --period s2_tune --config configs/full.yaml
.venv\Scripts\python -m settlefail.cli stage2-midterm --dev       # Phases 1-4 and M5 in dev mode
```
Other commands: `stage2-docs`, `stage2-prereg`, `stage2-rules`, `stage2-baselines`,
`stage2-simulate`, `stage2-preliminary`, `midterm-report`. After each Stage 2 phase: pytest,
ruff, update `PROGRESS.md` (Stage 2 section), commit `stage2 phase N: <summary>`.
