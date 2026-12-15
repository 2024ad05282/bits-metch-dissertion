"""settlefail: Stage 1 of the settlement-fail dissertation project.

Predicts P(fail) and P(reason | fail) per trade, with per-trade explanations, and compares a
pretrained tabular model (TabPFN) with tuned XGBoost. See docs/STAGE1_SPEC.md.
"""

__version__ = "0.1.0"
