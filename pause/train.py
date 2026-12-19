"""Build the synthetic dataset and train every PAUSE model (seeded, repeatable).

SYNTHETIC AND ILLUSTRATIVE DATA ONLY.

Customers are split 60/20/20 into train, calibration and test sets, so no
customer's payments appear in more than one set.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import CASE_SIGNAL_COLUMNS, TACTICS, GeneratorConfig, generate_payments, generate_tactic_cases
from .features import sequence_features
from .risk_model import RiskModel
from .tactics import GO_LIVE_COVERAGE, TacticModel

SEED = 7


@dataclass
class Dataset:
    payments: pd.DataFrame
    customers: pd.DataFrame
    cases: pd.DataFrame
    X: pd.DataFrame
    split: pd.Series  # "train" / "calibration" / "test" per payment


def build_dataset(cfg: GeneratorConfig = GeneratorConfig(seed=SEED)) -> Dataset:
    payments, customers, cases = generate_payments(cfg)
    X = sequence_features(payments)
    rng = np.random.default_rng(cfg.seed + 1)
    u = rng.random(len(customers))
    cust_split = pd.Series(np.where(u < 0.6, "train", np.where(u < 0.8, "calibration", "test")),
                           index=customers["customer_id"])
    split = payments["customer_id"].map(cust_split)
    return Dataset(payments, customers, cases, X, split)


def train_risk_models(ds: Dataset, seed: int = SEED) -> dict[str, RiskModel]:
    tr, cal = ds.split == "train", ds.split == "calibration"
    y = ds.payments["is_scam"]
    specs = {
        "per_transaction_gbm": ("per_transaction", "gbm"),
        "sequence_logistic": ("sequence", "logistic"),
        "sequence_gbm": ("sequence", "gbm"),
    }
    return {name: RiskModel(view, algo, random_state=seed).fit(ds.X[tr], y[tr], ds.X[cal], y[cal])
            for name, (view, algo) in specs.items()}


@dataclass
class TacticData:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def build_tactic_data(n_cases: int = 3000, seed: int = SEED) -> TacticData:
    cases = generate_tactic_cases(n_cases, seed=seed + 100)
    n_train, n_val = int(0.6 * n_cases), int(0.2 * n_cases)
    return TacticData(cases.iloc[:n_train], cases.iloc[n_train:n_train + n_val], cases.iloc[n_train + n_val:])


def train_tactic_model(td: TacticData, seed: int = SEED) -> TacticModel:
    model = TacticModel(random_state=seed).fit(td.train[list(CASE_SIGNAL_COLUMNS)], td.train[list(TACTICS)])
    model.set_threshold_for_coverage(td.val, GO_LIVE_COVERAGE)
    return model
