# Settlement-fail prediction: Stage 1 (M.Tech dissertation)

**Project:** "Risk, cost and capacity-aware corrective-action algorithm for settlement fails,
with validated evidence rules and explicit escalation logic."

Stage 1 predicts, for each trade, the probability that it fails settlement, P(fail), and the
likely cause, P(reason | fail), with per-trade explanations. It also studies when a pretrained
tabular model (TabPFN, through the Prior Labs API) is preferable to tuned XGBoost. Stage 2 (a
cost- and capacity-aware action engine) consumes the Stage 1 outputs through a documented
contract (`docs/stage2_contract.md`).

- Build spec: [`docs/STAGE1_SPEC.md`](docs/STAGE1_SPEC.md)
- Progress: [`PROGRESS.md`](PROGRESS.md) · Decisions: [`docs/decisions.md`](docs/decisions.md)
- Data: Hugging Face dataset `rohanjain2312/settlement-trades-synthetic` (MIT licence, fully
  synthetic). The dataset's `truth/` folder is never downloaded.

## Setup (Windows 11)

```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.lock.txt
.venv\Scripts\python -m pip install -e . --no-deps
.venv\Scripts\python -m settlefail.cli setup-check --config configs/dev.yaml
```

**TabPFN environment (Phase 7 on).** `tabpfn-client` 0.11.2 needs older pandas and
scikit-learn than the main stack, so it has its own environment, used only for the API calls
(D-028):

```
py -3.13 -m venv .venv-tabpfn
.venv-tabpfn\Scripts\python -m pip install -r requirements-tabpfn.lock.txt
```

On macOS/Linux use `.venv/bin/python`. The project was built on Python 3.13 (see
`docs/decisions.md`, D-002); Python 3.11+ is supported.

**TabPFN token (needed from Phase 7 only).** Copy `.env.example` to `.env` and paste your Prior
Labs token after `TABPFN_ACCESS_TOKEN=` yourself, in your own editor. `.env` is git-ignored;
never commit or share it.

## Commands

All commands: `.venv\Scripts\python -m settlefail.cli <command> --config configs/dev.yaml`
(dev mode: a 2% sample per month) or `--config configs/full.yaml` (all rows).

| Command | What it does |
|---|---|
| `setup-check` | Environment report (`reports/environment.md`) |
| `download` | Phase 1: download the dataset snapshot (never `truth/`) |
| `build-data` | Phase 1: interim and processed layers, validation, dev sample |
| `audit` | Phase 2: data audit, writes `01_data_audit.md` with its tables and figures |
| `eda` | Phase 3: exploratory analysis, writes `02_eda.md` with its tables and figures |
| `train-baselines` | Phase 4: logistic regression and tuned XGBoost, writes `03_stage1_results.md` |
| `train-reason` | Phase 5: reason model P(reason \| fail), writes `04_reason_model.md` |
| `calibrate` | Phase 6: Platt vs isotonic on val_cal (day-blocked cross-fitting), thresholds, writes `05_calibration.md` |
| `explain` | Phase 6: XGBoost TreeSHAP, top-3 features per trade, adds section 4 to `05_calibration.md` |
| `tabpfn-score` | Phase 7: TabPFN through the API: timing test, the whole train set as one context, context strategies on a val_tune sample, val_cal comparison with calibration; adds section 5 to `03_stage1_results.md`. Resumable: finished API jobs are reused |
| `tabpfn-score --smoke` | Phase 7: one tiny Prior Labs API call (about 250 dev rows) to confirm access |
| `tabpfn-score --quote` | Phase 7: price the planned API calls with `estimate_cost` (free; only row counts are sent) |
| `route` | Phase 8: segment routing on val_cal (asset class x counterparty type, plus cold start): each segment goes to XGBoost or TabPFN from the calibrated scores; writes `models/routing.json`, `routed_val_cal.parquet` and section 6 of `03_stage1_results.md`. No API calls |
| `evaluate` | Phase 9 dry run: the complete evaluation (metrics with CIs, paired tests, per month, per segment, McNemar, reason model) on val_cal from the saved scores; section 7 of `03_stage1_results.md`. Never opens the test split |
| `evaluate --final --quote` | Phase 9: price the TabPFN calls of the test run (free) and show the account usage |
| `evaluate --final` | Phase 9: **the one-time test evaluation**, only after the `stage1-freeze` tag and with the student's approval. Scores every test trade without labels (TabPFN: the fixed comparison sample plus the routed segments), then writes `outputs/TEST_EVALUATED.lock` and reads the labels. A second run refuses unless `--force --reason "..."` is given; the reason is appended to `docs/decisions.md` |
| `export-stage2` | Phase 9: Stage 2 contract files in `outputs/stage1/` (`scores_*`, `labels_*`, `schema.json`) and `docs/stage2_contract.md`, validated on write. Test files only after the test evaluation |
| `report` | Rebuild every report from saved artifacts |

More commands are added phase by phase (see the spec, section 6).

## Results

Reports are generated from saved artifacts only. Full-mode reports live in `reports/` and are
committed; dev-mode reports go to `reports/dev/`, which is git-ignored (D-004).

| Report | Phase | Status |
|---|---|---|
| `reports/environment.md` | 0 | generated |
| `reports/tables/data_validation.md`, `data_profile.md`, `split_summary.md` | 1 | generated (full data) |
| `docs/data_dictionary.md` | 1 | generated |
| `reports/01_data_audit.md` (D1) | 2 | generated (full data) |
| `reports/02_eda.md` (includes the realism-check template to fill in) | 3 | generated (full data) |
| `reports/03_stage1_results.md` (D2: validation results, Phases 4-8, and the Phase 9 evaluation) | 4-9 | generated (full data); the test section follows `evaluate --final` |
| `reports/04_reason_model.md` | 5 | generated (full data) |
| `reports/05_calibration.md` | 6 | generated (full data) |
| `docs/stage2_contract.md` and `outputs/stage1/schema.json` (Stage 2 contract) | 9 | generated (val_cal; test after `evaluate --final`) |

## Repository layout

See the spec, section 3. In short: `src/settlefail/` (package), `configs/` (YAML), `tests/`
(pytest), `docs/` (spec, decisions, data dictionary, Stage 2 contract), `reports/` (generated
markdown, figures and tables), `data/` and `outputs/` (git-ignored).
