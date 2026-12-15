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
