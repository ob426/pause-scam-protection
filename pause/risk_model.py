"""Risk model: how likely is this payment to be part of an investment scam?

My design report specifies a recurrent neural network over the payment
sequence, checked against "a more interpretable gradient-boosted baseline".
This prototype builds that interpretable baseline: gradient boosting over
engineered sequence features (escalation, payee novelty, spend to new
payees, crypto share and so on), compared with the same algorithm given
only one payment's features. Scores are calibrated on held-out customers so
that a score of 0.3 means roughly a 30% scam rate.

Trained and tested on SYNTHETIC, ILLUSTRATIVE data only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import PER_TXN_FEATURES, REASON_PHRASES, SEQUENCE_FEATURES

_EPS = 1e-6
SCORE_FLOOR, SCORE_CEILING = 0.001, 0.999


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


@dataclass
class Attribution:
    feature: str
    contribution: float  # change in log-odds versus typical genuine payments
    reason: str


class RiskModel:
    """A class-weighted, calibrated scam-risk model.

    Parameters
    ----------
    view : "sequence" or "per_transaction"
        Which feature set the model may see.
    algorithm : "gbm" or "logistic"
    """

    def __init__(self, view: str = "sequence", algorithm: str = "gbm", random_state: int = 0):
        if view not in ("sequence", "per_transaction"):
            raise ValueError(f"unknown view {view!r}")
        self.view = view
        self.algorithm = algorithm
        self.random_state = random_state
        self.features = SEQUENCE_FEATURES if view == "sequence" else PER_TXN_FEATURES
        self.version = f"risk-{view}-{algorithm}-v0.1"
        self.base_ = None
        self.calibrated_ = None
        self.background_ = None

    def _make_base(self):
        if self.algorithm == "gbm":
            return HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                class_weight="balanced", random_state=self.random_state,
            )
        if self.algorithm == "logistic":
            return make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                LogisticRegression(class_weight="balanced", max_iter=5000),
            )
        raise ValueError(f"unknown algorithm {self.algorithm!r}")

    def fit(self, X_train: pd.DataFrame, y_train, X_cal: pd.DataFrame, y_cal) -> "RiskModel":
        """Fit on training customers, then calibrate (isotonic) on separate customers."""
        self.base_ = self._make_base().fit(X_train[self.features], y_train)
        self.calibrated_ = CalibratedClassifierCV(FrozenEstimator(self.base_), method="isotonic")
        self.calibrated_.fit(X_cal[self.features], y_cal)
        genuine = X_train[np.asarray(y_train) == 0][self.features]
        self.background_ = genuine.sample(n=min(200, len(genuine)), random_state=self.random_state)
        return self

    def predict_uncalibrated(self, X: pd.DataFrame) -> np.ndarray:
        """Class-weighted scores before calibration (these overstate risk)."""
        return self.base_.predict_proba(X[self.features])[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated probability that each payment is part of a scam."""
        if self.calibrated_ is None:
            raise RuntimeError("model is not fitted")
        p = self.calibrated_.predict_proba(X[self.features])[:, 1]
        # Isotonic calibration can return exactly 0 or 1 at the extremes. No
        # payment is certainly a scam or certainly genuine, so I clip.
        return np.clip(p, SCORE_FLOOR, SCORE_CEILING)

    def explain(self, x: pd.Series | pd.DataFrame, top: int | None = None) -> list[Attribution]:
        """Local attribution for one payment.

        For each feature I replace the payment's value with values from a
        sample of genuine training payments and measure how far the model's
        log-odds fall on average. A large positive number means "this feature
        is a main reason the payment looks risky". It is a simple
        occlusion-style estimate, not an exact decomposition.
        """
        row = (x.to_frame().T if isinstance(x, pd.Series) else x)[self.features].astype(float)
        bg = self.background_.to_numpy(dtype=float)
        base = _logit(self.base_.predict_proba(row)[:, 1])[0]
        blocks = []
        for j in range(len(self.features)):
            rep = np.repeat(row.to_numpy(), len(bg), axis=0)
            rep[:, j] = bg[:, j]
            blocks.append(rep)
        stacked = pd.DataFrame(np.vstack(blocks), columns=self.features)
        logits = _logit(self.base_.predict_proba(stacked)[:, 1]).reshape(len(self.features), len(bg))
        contrib = base - logits.mean(axis=1)
        out = [Attribution(f, float(c), REASON_PHRASES[f]) for f, c in zip(self.features, contrib)]
        out.sort(key=lambda a: a.contribution, reverse=True)
        return out[:top] if top else out
