"""Stage 2: the deterministic action engine (docs/STAGE2_MIDTERM_SPEC.md).

Components 1-5 (evidence rules, confidence scorer, cost calculator, decision logic, capacity
prioritiser) are plain Python with no language model. Modules that may read labels are kept apart
from the label-free decision code (spec rule 2):

- label-free: rules, confidence, cost, decision, explain, capacity, engine, baselines;
- may read labels: rule_validation, multiclass_xgb, oracle, simulate, metrics, experiments.
"""
