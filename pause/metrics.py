"""Evaluation metrics that mirror Stage 1 of the PAUSE evaluation plan.

* Expected calibration error (ECE).
* Recall at a fixed daily specialist review capacity.
* Lead time: how many payments before the final loss a scam is first flagged.
* Fairness ratios against the best-served group (tolerance 1.25x).
* Macro-F1 at a given coverage for an abstaining multi-label classifier.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

FAIRNESS_TOLERANCE = 1.25


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width probability bins.

    ECE = sum over bins of (bin share of cases) * |observed rate - mean predicted|.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(y_true) == 0:
        raise ValueError("ECE needs at least one prediction")
    if np.any((y_prob < 0) | (y_prob > 1)):
        raise ValueError("probabilities must lie in [0, 1]")
    bins = np.minimum((y_prob * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def reliability_table(y_true, y_prob, n_bins: int = 10) -> pd.DataFrame:
    """Mean predicted and observed rate per non-empty bin (for plotting)."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.minimum((y_prob * n_bins).astype(int), n_bins - 1)
    df = pd.DataFrame({"bin": bins, "y": y_true, "p": y_prob})
    return df.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()


def flag_top_k_per_day(day, score, k: int) -> np.ndarray:
    """Flag the ``k`` highest-scoring payments each day (specialist capacity)."""
    df = pd.DataFrame({"day": np.asarray(day), "score": np.asarray(score)})
    rank = df.groupby("day")["score"].rank(method="first", ascending=False)
    return (rank <= k).to_numpy()


def recall_at_capacity(day, score, y_true, k: int) -> float:
    """Share of scam payments flagged when only ``k`` payments a day can be reviewed."""
    y_true = np.asarray(y_true).astype(bool)
    flagged = flag_top_k_per_day(day, score, k)
    return float(flagged[y_true].mean()) if y_true.any() else float("nan")


def lead_times(payments: pd.DataFrame, flagged: np.ndarray) -> pd.DataFrame:
    """Lead time for every scam case.

    For a scam with n payments, if the first flagged scam payment is the
    f-th, the lead time is n - f: the number of payments still to come
    before the final loss. 0 means it was flagged only at the final payment;
    a case never flagged has ``caught=False`` and no lead time.
    """
    scams = payments.loc[payments["is_scam"] == 1, ["customer_id", "scam_index"]].copy()
    scams["flagged"] = np.asarray(flagged)[(payments["is_scam"] == 1).to_numpy()]
    rows = []
    for cid, g in scams.groupby("customer_id"):
        n = int(g["scam_index"].max())
        hits = g.loc[g["flagged"], "scam_index"]
        first = int(hits.min()) if len(hits) else None
        rows.append({
            "customer_id": cid, "n_scam_payments": n, "caught": first is not None,
            "first_flagged_index": first, "lead_time": (n - first) if first is not None else np.nan,
        })
    return pd.DataFrame(rows)


def summarise_lead_times(lt: pd.DataFrame) -> dict:
    caught = lt[lt["caught"]]
    return {
        "cases": int(len(lt)),
        "cases_caught": int(len(caught)),
        "share_caught": round(float(lt["caught"].mean()), 3),
        "mean_lead_time_when_caught": round(float(caught["lead_time"].mean()), 2) if len(caught) else None,
        "median_lead_time_when_caught": float(caught["lead_time"].median()) if len(caught) else None,
        "share_caught_2plus_payments_before_final": round(float((lt["lead_time"] >= 2).mean()), 3),
    }


def fairness_ratios(rates: dict[str, float], tolerance: float = FAIRNESS_TOLERANCE) -> dict[str, dict]:
    """Compare each group's rate with the best-served (lowest-rate) group.

    Returns ``{group: {"rate", "ratio", "within_tolerance"}}``. If the best
    group's rate is zero, any group with a positive rate has an infinite
    ratio (and fails); groups also at zero have ratio 1.
    """
    if not rates:
        raise ValueError("no groups given")
    best = min(rates.values())
    out = {}
    for group, rate in rates.items():
        if best > 0:
            ratio = rate / best
        else:
            ratio = 1.0 if rate == 0 else math.inf
        out[group] = {"rate": rate, "ratio": ratio, "within_tolerance": bool(ratio <= tolerance)}
    return out


def macro_f1_at_coverage(y_true, y_pred, confidence, coverage: float) -> dict:
    """Macro-F1 over the cases a model answers when it answers only ``coverage`` of them.

    Cases are answered in order of decreasing confidence; the rest abstain.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    confidence = np.asarray(confidence)
    n_answer = max(1, int(round(coverage * len(confidence))))
    order = np.argsort(-confidence, kind="stable")[:n_answer]
    return {
        "coverage": n_answer / len(confidence),
        "macro_f1": float(f1_score(y_true[order], y_pred[order], average="macro", zero_division=0)),
        "confidence_threshold": float(confidence[order].min()),
    }
