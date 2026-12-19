"""Feature engineering for the two risk models.

* Per-transaction features describe one payment on its own, which is how most
  published fraud models score payments.
* Sequence features summarise the customer's payment history up to and
  including the payment being scored (never later payments), so the model
  can see an escalating pattern that looks normal one payment at a time.

Group attributes (age band, channel) are never used as features.
The payments these features describe are SYNTHETIC and illustrative.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PER_TXN_FEATURES: list[str] = [
    "log_amount",
    "payee_is_new",
    "payee_crypto",
    "payee_investment",
    "receiving_risk",
    "typing_z",
]

SEQUENCE_ONLY_FEATURES: list[str] = [
    "amount_vs_usual",
    "escalation_slope",
    "growth_vs_last_to_payee",
    "payments_to_payee_before",
    "days_since_payee_first_paid",
    "new_payees_30d",
    "log_new_payee_spend_30d",
    "crypto_share_30d",
    "investment_share_30d",
    "max_receiving_risk_30d",
    "payments_7d_vs_usual",
]

SEQUENCE_FEATURES: list[str] = PER_TXN_FEATURES + SEQUENCE_ONLY_FEATURES

# Plain-English reason for each feature, shown to customers and specialists
# when that feature pushes a payment's risk up. These are fixed, approved
# phrases: nothing is generated.
REASON_PHRASES: dict[str, str] = {
    "log_amount": "A larger payment than most",
    "payee_is_new": "A payment to someone you have not paid before",
    "payee_crypto": "Money going to a cryptocurrency exchange",
    "payee_investment": "A payment to an investment firm",
    "receiving_risk": "The receiving account has been flagged as higher risk",
    "typing_z": "The payment was entered differently from usual",
    "amount_vs_usual": "A much larger payment than you usually make",
    "escalation_slope": "Your payments to new payees keep getting larger",
    "growth_vs_last_to_payee": "A bigger payment than last time to this payee",
    "payments_to_payee_before": "Repeated payments to a recently added payee",
    "days_since_payee_first_paid": "This payee was only added recently",
    "new_payees_30d": "Several new payees in the last 30 days",
    "log_new_payee_spend_30d": "A lot of money sent to new payees in the last 30 days",
    "crypto_share_30d": "Much of your recent spending has gone to cryptocurrency",
    "investment_share_30d": "Much of your recent spending has gone to investments",
    "max_receiving_risk_30d": "A recent payee's account has been flagged as higher risk",
    "payments_7d_vs_usual": "More payments than usual this week",
}


def per_transaction_features(payments: pd.DataFrame) -> pd.DataFrame:
    """Features of each payment on its own."""
    return pd.DataFrame({
        "log_amount": np.log1p(payments["amount"].to_numpy()),
        "payee_is_new": payments["payee_is_new"].to_numpy(),
        "payee_crypto": (payments["payee_type"] == "crypto_exchange").astype(int).to_numpy(),
        "payee_investment": (payments["payee_type"] == "investment_firm").astype(int).to_numpy(),
        "receiving_risk": payments["receiving_risk"].to_numpy(),
        "typing_z": payments["typing_z"].to_numpy(),  # NaN when not available
    }, index=payments.index)


def _slope(y: np.ndarray) -> float:
    if len(y) < 2:
        return 0.0
    x = np.arange(len(y), dtype=float)
    x -= x.mean()
    return float((x * (y - y.mean())).sum() / (x * x).sum())


def _customer_sequence_features(g: pd.DataFrame) -> np.ndarray:
    day = g["day"].to_numpy()
    amt = g["amount"].to_numpy()
    payee = g["payee_id"].to_numpy()
    is_new = g["payee_is_new"].to_numpy().astype(bool)
    ptype = g["payee_type"].to_numpy()
    risk = g["receiving_risk"].to_numpy()
    crypto = ptype == "crypto_exchange"
    invest = ptype == "investment_firm"

    # For each row: the day its payee was first paid in the window, and
    # whether that payee was added during the window (a "new" payee).
    first_day: dict[str, int] = {}
    added_in_window: set[str] = set()
    for i in range(len(g)):
        first_day.setdefault(payee[i], day[i])
        if is_new[i]:
            added_in_window.add(payee[i])
    payee_first = np.array([first_day[p] for p in payee])
    payee_added = np.array([p in added_in_window for p in payee])

    last_amount: dict[str, float] = {}
    count: dict[str, int] = {}
    out = np.zeros((len(g), len(SEQUENCE_ONLY_FEATURES)))

    for i in range(len(g)):
        d, p = day[i], payee[i]
        usual = np.median(amt[:i]) if i > 0 else amt[i]
        last30 = day[: i + 1] >= d - 30
        total30 = amt[: i + 1][last30].sum()
        recent_mask = payee_added[: i + 1] & (payee_first[: i + 1] >= d - 35) & (day[: i + 1] >= d - 35)
        new_payee_amts = amt[: i + 1][recent_mask]

        n7 = np.sum(day[: i + 1] >= d - 6)
        weekly_usual = i / max(d, 7) * 7 if i > 0 else 1.0

        out[i] = [
            np.log(amt[i] / usual),
            _slope(np.log(new_payee_amts)) if p in added_in_window else 0.0,
            np.log(amt[i] / last_amount[p]) if p in last_amount else 0.0,
            count.get(p, 0) if p in added_in_window else 0,
            (d - first_day[p]) if p in added_in_window else 90,
            len(set(payee[: i + 1][recent_mask])),
            np.log1p(new_payee_amts.sum()),
            amt[: i + 1][last30 & crypto[: i + 1]].sum() / total30,
            amt[: i + 1][last30 & invest[: i + 1]].sum() / total30,
            risk[: i + 1][last30].max(),
            n7 / max(weekly_usual, 0.5),
        ]
        last_amount[p] = amt[i]
        count[p] = count.get(p, 0) + 1
    return out


def sequence_features(payments: pd.DataFrame) -> pd.DataFrame:
    """Per-transaction features plus features computed over each customer's history.

    ``payments`` must be sorted by customer and then by time (as produced by
    :func:`pause.data.generate_payments`). Each row only uses that payment
    and earlier ones.
    """
    base = per_transaction_features(payments)
    blocks = []
    for _, g in payments.groupby("customer_id", sort=False):
        blocks.append(pd.DataFrame(_customer_sequence_features(g), index=g.index, columns=SEQUENCE_ONLY_FEATURES))
    seq = pd.concat(blocks).loc[payments.index]
    return pd.concat([base, seq], axis=1)[SEQUENCE_FEATURES]
