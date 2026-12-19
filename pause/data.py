"""Seeded synthetic data generator for PAUSE.

!!! ALL DATA PRODUCED HERE IS SYNTHETIC AND ILLUSTRATIVE !!!
No real customers, payments, banks or scam cases are used or represented.
The distributions below are my own assumptions, chosen to reproduce the
*shape* of the problem described in my design report (small payments that
escalate to large ones, new payees, crypto-exchange routes), not its true
frequencies. In particular the scam rate is deliberately far higher than in
reality so that there are enough positive examples to learn from.

The generator produces three tables:

* ``payments``  - one row per payment over a 90-day window, per customer.
* ``customers`` - one row per customer, including two synthetic group
  attributes (``age_band`` and ``channel``). These are used ONLY for the
  fairness audit and are never passed to any model.
* ``cases``     - one row per scam victim, with the persuasion tactics used
  and the case signals the tactic model sees.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TACTICS: tuple[str, ...] = (
    "high_returns",
    "false_broker",
    "fake_dashboard",
    "time_pressure",
    "coaching",
)

TACTIC_NAMES: dict[str, str] = {
    "high_returns": "Promised high returns",
    "false_broker": "False claim to be a regulated broker",
    "fake_dashboard": "Fake profit dashboard",
    "time_pressure": "Time pressure",
    "coaching": "Coaching to bypass the bank's checks",
}

AGE_BANDS: tuple[str, ...] = ("18-34", "35-54", "55-74", "75+")
GROUP_COLUMNS: tuple[str, ...] = ("age_band", "channel")

# Signals the tactic model sees for a case: some come from the payment
# pattern, some from the customer's answers in the payment journey.
CASE_SIGNAL_COLUMNS: tuple[str, ...] = (
    "escalation_per_payment",
    "median_gap_days",
    "crypto_share",
    "on_call_signal",
    "typing_z_mean",
    "ans_claims_regulated",
    "ans_expected_return_pct",
    "ans_sees_profits_online",
    "ans_told_to_act_quickly",
    "ans_purpose_mismatch",
    "ans_changed_answer",
)


@dataclass(frozen=True)
class GeneratorConfig:
    """Settings for one synthetic population."""

    n_customers: int = 5000
    days: int = 90
    victim_rate: float = 0.05  # deliberately inflated; real rates are far lower
    seed: int = 7
    scam_style: str = "standard"  # "standard" or "shifted" (robustness test)


# --------------------------------------------------------------------------
# Scam cases
# --------------------------------------------------------------------------

def sample_tactics(rng: np.random.Generator) -> dict[str, int]:
    """Draw the (synthetic) set of persuasion tactics used in one scam."""
    hr = rng.random() < 0.75
    fb = rng.random() < 0.50
    fd = rng.random() < (0.55 if hr else 0.20)
    tp = rng.random() < 0.45
    co = rng.random() < 0.40
    tactics = dict(zip(TACTICS, (int(hr), int(fb), int(fd), int(tp), int(co))))
    if not any(tactics.values()):
        tactics[TACTICS[rng.integers(len(TACTICS))]] = 1
    return tactics


def scam_schedule(
    tactics: dict[str, int], rng: np.random.Generator, style: str = "standard"
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Day offsets, amounts and payee types for one escalating scam.

    Payments start small (around £250) and escalate geometrically. Time
    pressure shortens the gaps; a fake profit dashboard encourages steeper
    escalation ("reinvest your profits"). The ``shifted`` style is a
    deliberately different scam pattern used to test robustness.
    """
    n = int(rng.integers(4, 8))  # 4 to 7 scam payments
    if style == "shifted":
        lo, hi = 5, 10
        growth = rng.uniform(5, 10)
    else:
        lo, hi = (2, 4) if tactics["time_pressure"] else (4, 9)
        growth = rng.uniform(30, 45) if tactics["fake_dashboard"] else rng.uniform(15, 30)
    gaps = rng.integers(lo, hi + 1, size=n - 1)
    offsets = np.concatenate([[0], np.cumsum(gaps)])
    start = rng.lognormal(np.log(250), 0.35)
    step = growth ** (1 / (n - 1))
    amounts = start * step ** np.arange(n) * rng.lognormal(0, 0.15, size=n)
    amounts = np.round(amounts, 2)

    route_probs = [0.15, 0.6, 0.1, 0.15] if style == "shifted" else [0.35, 0.25, 0.2, 0.2]
    route = rng.choice(["firm", "crypto", "switch", "personal"], p=route_probs)
    if route == "firm":
        types = ["investment_firm"] * n
    elif route == "personal":  # paid to an "account manager's" personal account
        types = ["individual"] * n
    elif route == "crypto":
        types = ["crypto_exchange"] * n
    else:
        k = int(rng.integers(1, n))
        types = ["investment_firm"] * k + ["crypto_exchange"] * (n - k)
    return offsets, amounts, types


def _slope(y: np.ndarray) -> float:
    if len(y) < 2:
        return 0.0
    x = np.arange(len(y), dtype=float)
    x -= x.mean()
    return float((x * (y - y.mean())).sum() / (x * x).sum())


def case_signals(
    tactics: dict[str, int],
    offsets: np.ndarray,
    amounts: np.ndarray,
    payee_types: list[str],
    rng: np.random.Generator,
) -> dict[str, float]:
    """Noisy, synthetic signals that a specialist or the tactic model could see.

    The answers stand in for the payment-purpose questions banks already ask.
    Each tactic makes some answers more likely, but never certain, and
    offenders coach some victims to answer "safely".
    """
    co, tp = tactics["coaching"], tactics["time_pressure"]
    expected_return = rng.lognormal(np.log(25 if tactics["high_returns"] else 10), 0.8)
    if rng.random() < 0.4:
        expected_return = np.nan  # customer did not say
    signals = {
        "escalation_per_payment": _slope(np.log(amounts)),
        "median_gap_days": float(np.median(np.diff(offsets))) if len(offsets) > 1 else np.nan,
        "crypto_share": float(np.mean([t == "crypto_exchange" for t in payee_types])),
        "on_call_signal": float(rng.random() < (0.45 if co else 0.3 if tp else 0.15)),
        "typing_z_mean": float(rng.normal(-0.7 if co else -0.3, 0.7)),
        "ans_claims_regulated": float(rng.random() < (0.65 if tactics["false_broker"] else 0.2)),
        "ans_expected_return_pct": float(expected_return),
        "ans_sees_profits_online": float(rng.random() < (0.6 if tactics["fake_dashboard"] else 0.2)),
        "ans_told_to_act_quickly": float(rng.random() < (0.5 if tp else 0.2)),
        "ans_purpose_mismatch": float(rng.random() < (0.45 if co else 0.15)),
        "ans_changed_answer": float(rng.random() < (0.30 if co else 0.10)),
    }
    if rng.random() < 0.2:  # some customers were never asked or did not answer
        for k in signals:
            if k.startswith("ans_"):
                signals[k] = np.nan
    return signals


def generate_tactic_cases(n_cases: int = 3000, seed: int = 11, style: str = "standard") -> pd.DataFrame:
    """Synthetic confirmed scam cases with tactic labels, for the tactic model.

    SYNTHETIC AND ILLUSTRATIVE. In the design, labels would come from two
    fraud specialists independently identifying the tactics in confirmed
    scams; here they are simply the tactics the generator chose.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_cases):
        tactics = sample_tactics(rng)
        offsets, amounts, types = scam_schedule(tactics, rng, style)
        rows.append({"case_id": f"T{i:05d}", **case_signals(tactics, offsets, amounts, types, rng), **tactics})
    return pd.DataFrame(rows)


def simulate_specialist_labels(labels: np.ndarray, flip_rate: float, rng: np.random.Generator) -> np.ndarray:
    """One simulated specialist's tactic labels: the truth with random flips.

    Used only to illustrate the Cohen's kappa part of the go-live rule; the
    resulting agreement is set by ``flip_rate`` and is not evidence of anything.
    """
    flips = rng.random(labels.shape) < flip_rate
    return np.where(flips, 1 - labels, labels)


# --------------------------------------------------------------------------
# Customers and payments
# --------------------------------------------------------------------------

_APP_SHARE = {"18-34": 0.92, "35-54": 0.82, "55-74": 0.62, "75+": 0.40}
_INVESTOR_SHARE = {"18-34": 0.15, "35-54": 0.10, "55-74": 0.06, "75+": 0.03}


def _new_payee_risk(rng: np.random.Generator, payee_type: str) -> float:
    a, b = {
        "individual": (1.5, 9),
        "retailer": (1.2, 14),
        "utility": (1.1, 18),
        "investment_firm": (1.5, 12),  # a legitimate firm
        "crypto_exchange": (2.0, 10),  # exchanges look the same for genuine and scam payments
    }[payee_type]
    return float(rng.beta(a, b))


def generate_payments(cfg: GeneratorConfig = GeneratorConfig()) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate synthetic 90-day payment histories.

    SYNTHETIC AND ILLUSTRATIVE. Returns ``(payments, customers, cases)``.
    The same ``cfg`` (including ``seed``) always gives identical output.
    """
    rng = np.random.default_rng(cfg.seed)
    pay_rows: list[dict] = []
    cust_rows: list[dict] = []
    case_rows: list[dict] = []

    for c in range(cfg.n_customers):
        cid = f"C{c:05d}"
        age = str(rng.choice(AGE_BANDS, p=[0.30, 0.35, 0.25, 0.10]))
        channel = "app" if rng.random() < _APP_SHARE[age] else "web"
        weekly_rate = rng.gamma(4, 1.25) * (0.7 if age == "75+" else 1.0)
        typical = rng.lognormal(np.log(60), 0.6)
        investor = rng.random() < _INVESTOR_SHARE[age]
        typing_available = rng.random() < (0.75 if channel == "app" else 0.45)
        is_victim = rng.random() < cfg.victim_rate
        cust_rows.append({"customer_id": cid, "age_band": age, "channel": channel, "is_victim": int(is_victim)})

        # Known payees (paid before the window starts).
        n_regular = int(rng.integers(4, 13))
        regular = []
        for j in range(n_regular):
            ptype = str(rng.choice(["individual", "retailer", "utility"], p=[0.35, 0.45, 0.20]))
            regular.append((f"{cid}-P{j}", ptype, float(rng.beta(1.2, 14))))
        if investor:
            regular.append((f"{cid}-X0", "crypto_exchange", _new_payee_risk(rng, "crypto_exchange")))
        weights = 1 / np.arange(1, len(regular) + 1)
        weights /= weights.sum()

        def add(day, amount, payee, ptype, risk, scam=0, idx=0, typing_shift=0.0):
            typing = rng.normal(typing_shift, 1.0) if typing_available else np.nan
            pay_rows.append({
                "customer_id": cid, "day": int(day), "amount": round(float(amount), 2),
                "payee_id": payee, "payee_type": ptype,
                "receiving_risk": float(np.clip(risk + rng.normal(0, 0.02), 0, 1)),
                "typing_z": float(typing), "is_scam": int(scam), "scam_index": int(idx),
                "_known": payee in known_ids, "_order": rng.random(),
            })

        known_ids = {p[0] for p in regular}
        new_count = 0
        # Everyday payments.
        counts = rng.poisson(weekly_rate / 7, size=cfg.days)
        for day, k in enumerate(counts):
            for _ in range(k):
                if rng.random() < 0.08:
                    ptype = str(rng.choice(["individual", "retailer", "investment_firm", "crypto_exchange"],
                                           p=[0.50, 0.32, 0.10, 0.08]))
                    payee = f"{cid}-N{new_count}"
                    new_count += 1
                    risk = _new_payee_risk(rng, ptype)
                    add(day, typical * rng.lognormal(0.3, 0.8), payee, ptype, risk)
                    if rng.random() < 0.3:  # some new payees become regular ones
                        regular.append((payee, ptype, risk))
                        weights = np.append(weights, weights.mean())
                        weights /= weights.sum()
                else:
                    payee, ptype, risk = regular[rng.choice(len(regular), p=weights)]
                    add(day, typical * rng.lognormal(0, 0.7), payee, ptype, risk)

        # Large genuine one-off purchases (car, deposit, builder) to new payees.
        if rng.random() < 0.12:
            for _ in range(int(rng.integers(1, 4))):
                ptype = str(rng.choice(["individual", "retailer", "investment_firm"], p=[0.45, 0.4, 0.15]))
                payee = f"{cid}-N{new_count}"
                new_count += 1
                add(rng.integers(0, cfg.days), np.exp(rng.uniform(np.log(500), np.log(15000))), payee, ptype,
                    _new_payee_risk(rng, ptype))

        # Deposit-then-balance payments to a new payee (builder, wedding venue,
        # car dealer): a genuine pattern that also grows, a hard negative.
        if rng.random() < 0.12:
            ptype = str(rng.choice(["individual", "retailer"]))
            payee = f"{cid}-D0"
            risk = _new_payee_risk(rng, ptype)
            n_parts = int(rng.integers(2, 4))
            amt = np.exp(rng.uniform(np.log(150), np.log(1500)))
            day = int(rng.integers(0, cfg.days - 12 * n_parts))
            for _ in range(n_parts):
                add(day, amt, payee, ptype, risk)
                amt *= rng.uniform(1.5, 5)
                day += int(rng.integers(5, 13))

        # Genuine investors; some have only just opened the account and some
        # escalate their top-ups. These are deliberately hard negatives.
        if investor or rng.random() < 0.08:
            ptype = "crypto_exchange" if investor else "investment_firm"
            if investor and rng.random() < 0.5:
                payee, risk = f"{cid}-X0", regular[-1][2]
            else:
                payee, risk = f"{cid}-X1", _new_payee_risk(rng, ptype)
            n_buys = int(rng.integers(2, 6))
            start_day = int(rng.integers(0, cfg.days - 5 * n_buys))
            base = typical * rng.lognormal(np.log(4), 0.6)
            escalating = rng.random() < 0.3
            for b in range(n_buys):
                amt = base * (2 ** b if escalating else rng.lognormal(0, 0.4))
                add(start_day + 5 * b + int(rng.integers(0, 4)), amt, payee, ptype, risk)

        # Scam victims: escalating payments to new payees.
        if is_victim:
            tactics = sample_tactics(rng)
            offsets, amounts, types = scam_schedule(tactics, rng, cfg.scam_style)
            start = int(rng.integers(25, cfg.days - offsets[-1]))
            firm_risk = float(rng.beta(1.8, 6) if cfg.scam_style == "shifted" else rng.beta(2.2, 5))
            payees = {"investment_firm": (f"{cid}-S1", firm_risk),
                      "individual": (f"{cid}-S3", float(rng.beta(2.2, 5))),
                      "crypto_exchange": (f"{cid}-S2", _new_payee_risk(rng, "crypto_exchange"))}
            shift = -0.5 if tactics["coaching"] else -0.2
            for i, (off, amt, ptype) in enumerate(zip(offsets, amounts, types), start=1):
                payee, risk = payees[ptype]
                add(start + off, amt, payee, ptype, risk, scam=1, idx=i, typing_shift=shift)
            case_rows.append({
                "customer_id": cid, "n_scam_payments": len(amounts), "total_loss": float(amounts.sum()),
                "first_day": start, "last_day": int(start + offsets[-1]),
                **case_signals(tactics, offsets, amounts, types, rng), **tactics,
            })

    payments = pd.DataFrame(pay_rows).sort_values(["customer_id", "day", "_order"], kind="stable")
    first_seen = ~payments.duplicated(["customer_id", "payee_id"])
    payments["payee_is_new"] = (first_seen & ~payments["_known"]).astype(int)
    payments = payments.drop(columns=["_known", "_order"]).reset_index(drop=True)
    payments.insert(0, "payment_id", [f"PM{i:07d}" for i in range(len(payments))])
    return payments, pd.DataFrame(cust_rows), pd.DataFrame(case_rows)
