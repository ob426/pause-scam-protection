import numpy as np
import pandas as pd

from pause.data import GROUP_COLUMNS, GeneratorConfig, generate_payments, generate_tactic_cases
from pause.features import PER_TXN_FEATURES, SEQUENCE_FEATURES, sequence_features

SMALL = GeneratorConfig(n_customers=150, seed=123, victim_rate=0.2)


def test_generator_is_deterministic():
    a = generate_payments(SMALL)
    b = generate_payments(SMALL)
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x, y)


def test_different_seeds_give_different_data():
    a, _, _ = generate_payments(SMALL)
    b, _, _ = generate_payments(GeneratorConfig(n_customers=150, seed=124, victim_rate=0.2))
    assert not a["amount"].equals(b["amount"])


def test_tactic_cases_are_deterministic():
    pd.testing.assert_frame_equal(generate_tactic_cases(50, seed=1), generate_tactic_cases(50, seed=1))


def test_scam_payments_escalate():
    payments, _, cases = generate_payments(SMALL)
    assert len(cases) > 0
    for _, g in payments[payments.is_scam == 1].groupby("customer_id"):
        g = g.sort_values("scam_index")
        assert g["amount"].iloc[-1] > 3 * g["amount"].iloc[0]
        assert g["payee_is_new"].iloc[0] == 1


def test_group_attributes_are_never_features():
    payments, customers, _ = generate_payments(SMALL)
    for col in GROUP_COLUMNS:
        assert col not in payments.columns
        assert col not in SEQUENCE_FEATURES
        assert col in customers.columns
    assert set(PER_TXN_FEATURES) <= set(SEQUENCE_FEATURES)


def test_sequence_features_do_not_look_ahead():
    payments, _, _ = generate_payments(SMALL)
    cid = payments.loc[payments.is_scam == 1, "customer_id"].iloc[0]
    one = payments[payments.customer_id == cid]
    full = sequence_features(one)
    cut = len(one) // 2
    partial = sequence_features(one.iloc[:cut])
    pd.testing.assert_frame_equal(full.iloc[:cut], partial)
    assert np.isfinite(full.drop(columns="typing_z").to_numpy()).all()


def test_risk_model_trains_calibrates_and_explains():
    from pause.risk_model import SCORE_CEILING, SCORE_FLOOR, RiskModel

    payments, customers, _ = generate_payments(GeneratorConfig(n_customers=300, seed=9, victim_rate=0.2))
    X = sequence_features(payments)
    y = payments["is_scam"]
    half = payments["customer_id"].isin(customers["customer_id"].iloc[:150])
    model = RiskModel("sequence", "gbm", random_state=0).fit(X[half], y[half], X[~half], y[~half])
    p = model.predict(X[~half])
    assert ((p >= SCORE_FLOOR) & (p <= SCORE_CEILING)).all()
    assert p[y[~half].to_numpy() == 1].mean() > p[y[~half].to_numpy() == 0].mean()
    expl = model.explain(X[~half].iloc[0])
    assert {a.feature for a in expl} == set(SEQUENCE_FEATURES)
    assert all(a.reason for a in expl)
