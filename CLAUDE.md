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
