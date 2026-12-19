import math

import numpy as np
import pandas as pd
import pytest

from pause.metrics import (
    expected_calibration_error, fairness_ratios, flag_top_k_per_day, lead_times, macro_f1_at_coverage,
    recall_at_capacity,
)


def test_ece_is_zero_when_perfectly_calibrated():
    y = np.array([0, 0, 0, 1] * 25)
    p = np.full(100, 0.25)
    assert expected_calibration_error(y, p) == pytest.approx(0.0)


def test_ece_known_value():
    # One bin: mean prediction 0.2, observed rate 0.5 -> ECE 0.3
    assert expected_calibration_error([0, 1], [0.2, 0.2]) == pytest.approx(0.3)


def test_ece_weights_bins_by_size():
    # Bin A (p=0.1, 3 cases, observed 0) error 0.1; bin B (p=0.9, 1 case, observed 1) error 0.1
    y, p = [0, 0, 0, 1], [0.1, 0.1, 0.1, 0.9]
    assert expected_calibration_error(y, p) == pytest.approx(0.1)


def test_ece_rejects_bad_probabilities():
    with pytest.raises(ValueError):
        expected_calibration_error([0, 1], [0.5, 1.2])


def test_fairness_ratio_logic():
    out = fairness_ratios({"a": 0.010, "b": 0.0125, "c": 0.013})
    assert out["a"]["ratio"] == pytest.approx(1.0)
    assert out["b"]["ratio"] == pytest.approx(1.25) and out["b"]["within_tolerance"]
    assert out["c"]["ratio"] == pytest.approx(1.3) and not out["c"]["within_tolerance"]


def test_fairness_ratio_with_zero_best_group():
    out = fairness_ratios({"a": 0.0, "b": 0.0, "c": 0.01})
    assert out["a"]["ratio"] == 1.0 and out["b"]["within_tolerance"]
    assert math.isinf(out["c"]["ratio"]) and not out["c"]["within_tolerance"]


def test_recall_at_capacity_takes_top_k_per_day():
    day = [0, 0, 0, 1, 1, 1]
    score = [0.9, 0.8, 0.1, 0.7, 0.2, 0.6]
    y = [1, 0, 1, 1, 0, 0]
    assert list(flag_top_k_per_day(day, score, 1)) == [True, False, False, True, False, False]
    assert recall_at_capacity(day, score, y, 1) == pytest.approx(2 / 3)
    assert recall_at_capacity(day, score, y, 3) == pytest.approx(1.0)


def test_lead_time_counts_payments_before_final_loss():
    payments = pd.DataFrame({
        "customer_id": ["x"] * 4 + ["y"] * 3,
        "is_scam": [1, 1, 1, 1, 1, 1, 1],
        "scam_index": [1, 2, 3, 4, 1, 2, 3],
    })
    flagged = np.array([False, True, True, False, False, False, False])
    lt = lead_times(payments, flagged).set_index("customer_id")
    assert lt.loc["x", "lead_time"] == 2  # first flagged at payment 2 of 4
    assert not lt.loc["y", "caught"]


def test_macro_f1_at_coverage_answers_most_confident_cases():
    y_true = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    y_pred = np.array([[1, 0], [0, 1], [0, 0], [1, 1]])  # last two wrong
    conf = np.array([0.9, 0.8, 0.2, 0.1])
    res = macro_f1_at_coverage(y_true, y_pred, conf, 0.5)
    assert res["coverage"] == 0.5 and res["macro_f1"] == pytest.approx(1.0)
    assert macro_f1_at_coverage(y_true, y_pred, conf, 1.0)["macro_f1"] < 1.0
