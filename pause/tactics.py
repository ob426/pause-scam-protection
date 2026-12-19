"""Tactic model: which persuasion tactic is the offender most likely using?

Multi-label: one case can involve several of the five tactics. A separate
gradient-boosted classifier estimates each tactic. The model ABSTAINS when it
is not confident about every tactic, and the customer then gets the general
warning instead of a tactic-specific one.

Go-live rule from my design: the tactic model may only drive warnings if its
macro-F1 is at least 0.6 when it answers 70% of cases (and specialists agree
on the labels, Cohen's kappa above 0.6). Otherwise all warnings stay general.

Trained and tested on SYNTHETIC, ILLUSTRATIVE cases only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import CASE_SIGNAL_COLUMNS, TACTICS

GO_LIVE_COVERAGE = 0.70
GO_LIVE_MIN_MACRO_F1 = 0.60
GO_LIVE_MIN_KAPPA = 0.60


@dataclass
class TacticInference:
    abstained: bool
    tactics: list[str] = field(default_factory=list)   # predicted tactics, most likely first
    probabilities: dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0

    @property
    def primary(self) -> str | None:
        return None if self.abstained or not self.tactics else self.tactics[0]


def case_confidence(proba: np.ndarray) -> np.ndarray:
    """Confidence of a whole case: the least decisive of its five tactic calls."""
    proba = np.atleast_2d(proba)
    return np.maximum(proba, 1 - proba).min(axis=1)


class TacticModel:
    def __init__(self, random_state: int = 0, threshold: float | None = None):
        self.random_state = random_state
        self.threshold = threshold  # abstain when case confidence is below this
        self.version = "tactic-gbm-v0.1"
        self.models_: dict[str, HistGradientBoostingClassifier] = {}

    def fit(self, X: pd.DataFrame, Y: pd.DataFrame) -> "TacticModel":
        for t in TACTICS:
            m = HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.05, max_depth=3, random_state=self.random_state
            )
            self.models_[t] = m.fit(X[list(CASE_SIGNAL_COLUMNS)], Y[t])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.models_:
            raise RuntimeError("model is not fitted")
        Xs = X[list(CASE_SIGNAL_COLUMNS)]
        return np.column_stack([self.models_[t].predict_proba(Xs)[:, 1] for t in TACTICS])

    def set_threshold_for_coverage(self, X_val: pd.DataFrame, coverage: float = GO_LIVE_COVERAGE) -> float:
        """Choose the abstention threshold so the model answers ``coverage`` of validation cases."""
        conf = case_confidence(self.predict_proba(X_val))
        self.threshold = float(np.quantile(conf, 1 - coverage))
        return self.threshold

    def infer(self, signals: dict | pd.Series) -> TacticInference:
        """Infer tactics for one case, abstaining when not confident enough."""
        if self.threshold is None:
            raise RuntimeError("set an abstention threshold first")
        row = pd.DataFrame([{c: signals.get(c, np.nan) for c in CASE_SIGNAL_COLUMNS}], dtype=float)
        proba = self.predict_proba(row)[0]
        conf = float(case_confidence(proba)[0])
        probs = {t: round(float(p), 3) for t, p in zip(TACTICS, proba)}
        if conf < self.threshold:
            return TacticInference(abstained=True, probabilities=probs, confidence=conf)
        predicted = sorted((t for t in TACTICS if probs[t] >= 0.5), key=lambda t: -probs[t])
        return TacticInference(abstained=False, tactics=predicted, probabilities=probs, confidence=conf)
