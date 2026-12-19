"""The PAUSE decision pipeline, end to end, with an audit record per decision.

    payment + 90-day history  ->  risk model  ->  router  ->  (tactic model)
    ->  approved warning  ->  customer / specialist decides  ->  audit record

Group attributes (age band, channel) never enter this pipeline; they are
kept apart and used only in the offline fairness audit.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import date, timedelta

import pandas as pd

from .data import TACTIC_NAMES
from .risk_model import RiskModel
from .router import (
    FALLBACK_RULES_VERSION, PAUSE_QUESTIONS, Level, Thresholds,
    apply_answers, fallback_level, level_from_score,
)
from .tactics import TacticInference, TacticModel
from .warning_library import LIBRARY_VERSION, select_warning

AUDIT_SCHEMA_VERSION = "audit-v1"
SYNTHETIC_START_DATE = date(2026, 1, 5)  # day 0 of the synthetic window
MIN_REASON_CONTRIBUTION = 0.1  # log-odds; smaller pushes are not shown as reasons

AUDIT_FIELDS = (
    "schema_version", "decision_id", "synthetic_date", "payment_id", "customer_ref",
    "amount_gbp", "payee", "model_versions", "risk_score", "thresholds", "level_from_score",
    "pause_questions_asked", "answers", "answer_effect", "final_level", "decided_by",
    "payment_status", "tactic_inference", "warning_id", "reasons_shown", "top_attributions",
    "fallback_used", "fallback_reason", "tactic_model_error", "data_note",
)

_STATUS = {
    Level.PROCEED: "paid",
    Level.WARN: "awaiting customer: continue or cancel",
    Level.PAUSE: "awaiting customer after a short wait: continue, wait, call or contest",
    Level.HOLD: "held for a fraud specialist (target: decision within 2 hours)",
}
_DECIDED_BY = {
    Level.PROCEED: "no interruption",
    Level.WARN: "customer",
    Level.PAUSE: "customer",
    Level.HOLD: "fraud specialist",
}


@dataclass
class PaymentContext:
    """Everything PAUSE may see about one payment (no protected attributes)."""

    payment_id: str
    customer_ref: str
    day: int
    amount: float
    payee: str
    payee_is_new: bool
    features: pd.Series                      # risk-model features for this payment
    case_signals: dict | None = None         # tactic-model signals, if available
    warnings_shown_before: int = 0


@dataclass
class Decision:
    level: Level
    risk_score: float | None
    warning: dict | None
    tactic: TacticInference | None
    audit: dict
    questions: dict = field(default_factory=dict)


class PauseSystem:
    def __init__(self, risk_model: RiskModel, tactic_model: TacticModel | None,
                 thresholds: Thresholds = Thresholds(), tactic_model_live: bool = True):
        self.risk_model = risk_model
        self.tactic_model = tactic_model
        self.thresholds = thresholds
        # If the tactic model fails its go-live rule, every warning stays general.
        self.tactic_model_live = tactic_model_live

    def decide(self, ctx: PaymentContext, answers: dict | None = None) -> Decision:
        """Route one payment. ``answers`` are the customer's Pause answers, if any."""
        fallback_reason = None
        score = None
        attributions = []
        try:
            score = float(self.risk_model.predict(ctx.features.to_frame().T)[0])
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"risk model returned {score!r}")
            level = level_from_score(score, self.thresholds)
            attributions = self.risk_model.explain(ctx.features, top=3)
            reasons = [a.reason for a in attributions if a.contribution >= MIN_REASON_CONTRIBUTION]
        except Exception as exc:  # any model failure: fall back, never block
            fallback_reason = f"risk model failed: {type(exc).__name__}: {exc}"
            score = None
            level, reasons = fallback_level(ctx.amount, ctx.payee_is_new)
        level_from_model = level

        tactic = None
        tactic_error = None
        if level >= Level.WARN and fallback_reason is None and self.tactic_model is not None:
            try:
                if ctx.case_signals is not None:
                    tactic = self.tactic_model.infer(ctx.case_signals)
            except Exception as exc:
                tactic_error = f"tactic model failed: {type(exc).__name__}: {exc}"
                tactic = None

        questions = dict(PAUSE_QUESTIONS) if level == Level.PAUSE else {}
        level, answer_effect = apply_answers(level, answers if questions else None)

        warning = None
        if level >= Level.WARN:
            use_tactic = tactic.primary if (tactic and self.tactic_model_live) else None
            shown_reasons = list(reasons)
            if use_tactic:
                shown_reasons = shown_reasons[:1] + [f"Signs of: {TACTIC_NAMES[use_tactic].lower()}"]
            warning = select_warning(use_tactic, shown_reasons, ctx.warnings_shown_before)

        audit = {
            "schema_version": AUDIT_SCHEMA_VERSION,
            "decision_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"pause/{ctx.payment_id}/{level.name}")),
            "synthetic_date": (SYNTHETIC_START_DATE + timedelta(days=int(ctx.day))).isoformat(),
            "payment_id": ctx.payment_id,
            "customer_ref": ctx.customer_ref,
            "amount_gbp": round(float(ctx.amount), 2),
            "payee": ctx.payee,
            "model_versions": {
                "risk": self.risk_model.version,
                "tactic": self.tactic_model.version if self.tactic_model else None,
                "tactic_model_live": self.tactic_model_live,
                "warnings": LIBRARY_VERSION,
                "fallback_rules": FALLBACK_RULES_VERSION if score is None else None,
            },
            "risk_score": None if score is None else round(score, 4),
            "thresholds": {"warn": self.thresholds.warn, "pause": self.thresholds.pause,
                           "hold": self.thresholds.hold},
            "level_from_score": level_from_model.label,
            "pause_questions_asked": bool(questions),
            "answers": dict(answers) if (questions and answers) else None,
            "answer_effect": answer_effect or None,
            "final_level": level.label,
            "decided_by": _DECIDED_BY[level],
            "payment_status": _STATUS[level],
            "tactic_inference": None if tactic is None else {
                "abstained": tactic.abstained, "tactics": tactic.tactics,
                "confidence": round(tactic.confidence, 3),
            },
            "warning_id": warning["warning_id"] if warning else None,
            "reasons_shown": warning["reasons"] if warning else [],
            "top_attributions": [
                {"feature": a.feature, "log_odds_contribution": round(a.contribution, 3)} for a in attributions
            ],
            "fallback_used": score is None,
            "fallback_reason": fallback_reason,
            "tactic_model_error": tactic_error,
            "data_note": "SYNTHETIC prototype decision; not a real customer or payment",
        }
        return Decision(level=level, risk_score=score, warning=warning, tactic=tactic,
                        audit=audit, questions=questions)
