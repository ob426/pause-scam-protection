"""Walk one synthetic customer's escalating scam payments through PAUSE.

Run with ``python -m pause.demo``. It mirrors Figure 3 of my design: over
four weeks a customer pays a (fictional) firm, "TradeMax", £250, then £900,
then £2,500, then £8,000. At each step it prints the response level, what
the customer would see and the audit record. At Hold it opens the
specialist workbench (evidence first, own judgement, then the AI score).

!!! The customer, the firm and every payment are SYNTHETIC. !!!
The levels shown are whatever the trained prototype models produce for this
scripted customer; they are not hand-set.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import TACTICS, _slope
from .features import sequence_features
from .router import PAUSE_WAIT_SECONDS, Level, Thresholds
from .system import SYNTHETIC_START_DATE, PaymentContext, PauseSystem
from .tactics import GO_LIVE_COVERAGE, GO_LIVE_MIN_MACRO_F1, case_confidence
from .train import SEED, build_dataset, build_tactic_data, train_risk_models, train_tactic_model
from .metrics import macro_f1_at_coverage
from .workbench import SpecialistWorkbench

ROOT = Path(__file__).resolve().parents[1]
CUSTOMER = "DEMO-0001"
SCAM_PAYEE = "TradeMax (fictional firm)"
SCAM_STEPS = [(60, 250.00), (67, 900.00), (74, 2500.00), (81, 8000.00)]  # (day, £)
PAUSE_ANSWERS = {"can_withdraw": "not_sure", "told_to_keep_secret": "no"}  # as in Figure 3

def case_signals_for_week(week: int) -> dict:
    """What the tactic model can see by a given week (synthetic).

    The payment-pattern signals are computed from the scam payments so far.
    From the Pause screen in week 3 onwards, the customer has told the bank
    the firm says it is FCA-regulated; before that there are no answers.
    """
    amounts = np.array([a for _, a in SCAM_STEPS[:week]])
    signals = {"escalation_per_payment": _slope(np.log(amounts)), "median_gap_days": 7.0,
               "crypto_share": 0.0, "on_call_signal": 0.0, "typing_z_mean": -0.3}
    if week >= 3:
        signals.update(ans_claims_regulated=1.0, ans_expected_return_pct=np.nan, ans_sees_profits_online=0.0,
                       ans_told_to_act_quickly=0.0, ans_purpose_mismatch=0.0, ans_changed_answer=0.0)
    return signals


def demo_customer_payments(seed: int = 3) -> pd.DataFrame:
    """A scripted synthetic customer: ordinary spending, then the escalating scam."""
    rng = np.random.default_rng(seed)
    regular = [("Supermarket", "retailer"), ("Energy supplier", "utility"), ("Mobile network", "utility"),
               ("Sister", "individual"), ("Online shop", "retailer"), ("Gym", "retailer")]
    rows = []
    for day in range(90):
        for _ in range(rng.poisson(0.6)):
            name, ptype = regular[rng.choice(len(regular), p=[0.4, 0.1, 0.1, 0.15, 0.2, 0.05])]
            rows.append({"day": day, "amount": round(float(45 * rng.lognormal(0, 0.6)), 2), "payee_id": name,
                         "payee_type": ptype, "receiving_risk": 0.04, "typing_z": float(rng.normal(0, 1)),
                         "is_scam": 0, "_new": 0})
    for i, (day, amount) in enumerate(SCAM_STEPS):
        rows.append({"day": day, "amount": amount, "payee_id": SCAM_PAYEE, "payee_type": "investment_firm",
                     "receiving_risk": 0.08, "typing_z": -0.3, "is_scam": 1, "_new": int(i == 0)})
    df = pd.DataFrame(rows).sort_values("day", kind="stable").reset_index(drop=True)
    df["customer_id"] = CUSTOMER
    df["payee_is_new"] = df.pop("_new")
    df.insert(0, "payment_id", [f"DEMO-PM{i:04d}" for i in range(len(df))])
    return df


class _BrokenModel:
    """Stands in for a risk model that has failed (e.g. a feature service outage)."""

    version = "risk-sequence-gbm-v0.1"

    def predict(self, X):
        raise TimeoutError("feature service did not respond")


def _customer_view(decision) -> list[str]:
    w = decision.warning
    if decision.level == Level.PROCEED:
        return ["    Customer sees: nothing. The payment goes through."]
    lines = [f"    Customer sees [{decision.level.label}, layout {w['layout_variant']}]:",
             f"      \"{w['headline']}\"", f"      {w['message']}"]
    if w["reasons"]:
        lines.append("      Why we flagged it: " + "; ".join(w["reasons"]))
    lines.append(f"      One thing to do: {w['action']}  [{w['action_button']}]")
    if decision.level == Level.WARN:
        lines.append("      Buttons: Continue · Cancel")
    elif decision.level == Level.PAUSE:
        lines.append(f"      A {PAUSE_WAIT_SECONDS}-second wait, then two questions:")
        lines += [f"        - {q}" for q in decision.questions.values()]
        lines.append("      Buttons: Continue · Wait · Call me · Contest")
    else:
        lines.append("      Held for a specialist. Buttons: Call me · Contest")
    lines.append(f"      ({w['disclaimer']})")
    return lines


def main(argv: list[str] | None = None) -> None:
    out: list[str] = []

    def say(s: str = "") -> None:
        print(s)
        out.append(s)

    say("PAUSE prototype demo: one SYNTHETIC customer's payments over four weeks")
    say("=" * 74)
    say("Training the prototype models on synthetic data (about 30 seconds) ...")
    ds = build_dataset()
    risk = train_risk_models(ds)["sequence_gbm"]
    td = build_tactic_data(seed=SEED)
    tactic = train_tactic_model(td, seed=SEED)
    val_p = tactic.predict_proba(td.val)
    val_f1 = macro_f1_at_coverage(td.val[list(TACTICS)].to_numpy(), (val_p >= 0.5).astype(int),
                                  case_confidence(val_p), GO_LIVE_COVERAGE)["macro_f1"]
    live = val_f1 >= GO_LIVE_MIN_MACRO_F1
    say(f"Tactic model go-live check on validation cases: macro-F1 {val_f1:.2f} at 70% coverage "
        f"-> {'tactic-specific warnings ON' if live else 'general warnings only'}")
    thresholds = Thresholds()
    system = PauseSystem(risk, tactic, thresholds, tactic_model_live=live)

    payments = demo_customer_payments()
    X = sequence_features(payments)
    scam_rows = payments.index[payments["is_scam"] == 1].tolist()

    audits, hold_decision, hold_idx = [], None, None
    for week, idx in enumerate(scam_rows, start=1):
        row = payments.loc[idx]
        ctx = PaymentContext(
            payment_id=row["payment_id"], customer_ref=CUSTOMER, day=int(row["day"]), amount=float(row["amount"]),
            payee=SCAM_PAYEE, payee_is_new=bool(row["payee_is_new"]), features=X.loc[idx],
            case_signals=case_signals_for_week(week), warnings_shown_before=week - 1,
        )
        first = system.decide(ctx)
        answers = PAUSE_ANSWERS if first.level == Level.PAUSE else None
        decision = system.decide(ctx, answers=answers) if answers else first
        say()
        say(f"Week {week} · £{row['amount']:,.0f} to {SCAM_PAYEE}  ->  {decision.level.label.upper()}")
        out_lines = _customer_view(decision)
        for line in out_lines:
            say(line)
        if answers:
            say(f"    Customer answers: can withdraw? not sure · told to keep it secret? no "
                f"-> level stays {decision.level.label} (answers can raise the level, never lower it)")
            alt = system.decide(ctx, answers={"can_withdraw": "not_sure", "told_to_keep_secret": "yes"})
            say(f"    (Had they said 'yes, I was told to keep it secret', the level would be {alt.level.label}.)")
        say("    Audit record:")
        say("      " + json.dumps(decision.audit, ensure_ascii=False))
        audits.append(decision.audit)
        if decision.level == Level.HOLD and hold_decision is None:
            hold_decision, hold_idx = decision, idx

    # --- specialist workbench --------------------------------------------
    if hold_decision is not None:
        say()
        say("Specialist workbench (cognitive forcing: evidence -> own judgement -> AI score)")
        say("-" * 74)
        hist = payments.loc[[i for i in scam_rows if i <= hold_idx]].copy()
        hist["date"] = [(SYNTHETIC_START_DATE + pd.Timedelta(days=int(d))).isoformat() for d in hist["day"]]
        hist["payee"] = SCAM_PAYEE
        wb = SpecialistWorkbench("4471", hold_decision, hist, answers=PAUSE_ANSWERS, hold_threshold=thresholds.hold)
        say(wb.evidence_markdown())
        try:
            wb.reveal_ai_view()
        except Exception as exc:
            say(f"\n[Tried to see the AI score first -> blocked: {exc}]")
        wb.record_judgement("likely_scam", "payments to a new firm are escalating; customer unsure they can withdraw")
        view = wb.reveal_ai_view()
        wb.decide("stop", report_to_police=True)
        say(f"\nAI score, shown after the judgement: {view['score']:.2f} · {view['band']} · {view['agreement']}")
        say("Decision: stop the payment and report to police; contact only via the app or the card number.")
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results" / "example_workbench_case.md").write_text(
            "# Example specialist case (synthetic)\n\n" + wb.case_markdown() + "\n")
    else:
        say("\n(No payment reached Hold in this run.)")

    # --- model failure -----------------------------------------------------
    say()
    say("What if the risk model fails? (simulated outage on the week-4 payment)")
    say("-" * 74)
    broken = PauseSystem(_BrokenModel(), tactic, thresholds, tactic_model_live=live)
    idx = scam_rows[-1]
    row = payments.loc[idx]
    ctx = PaymentContext(row["payment_id"], CUSTOMER, int(row["day"]), float(row["amount"]), SCAM_PAYEE,
                         bool(row["payee_is_new"]), X.loc[idx], case_signals_for_week(4), 3)
    fb = broken.decide(ctx)
    say(f"  Level: {fb.level.label} (bank rules; PAUSE never blocks a payment because a model failed)")
    say(f"  fallback_used={fb.audit['fallback_used']} · reason: {fb.audit['fallback_reason']}")

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "example_audit_records.json").write_text(json.dumps(audits, indent=2, ensure_ascii=False))
    (ROOT / "results" / "demo_transcript.txt").write_text("\n".join(out) + "\n")
    say("\nWrote results/demo_transcript.txt, results/example_audit_records.json, results/example_workbench_case.md")


if __name__ == "__main__":
    main(sys.argv[1:])
