"""Specialist workbench for held payments, with cognitive forcing.

The order is enforced in code:

1. EVIDENCE first: the payment sequence, the likely tactic and the
   customer's answers.
2. The specialist RECORDS their own judgement and reason.
3. Only then is the AI score revealed, with whether it agrees.
4. The specialist releases or stops the payment.

In a study of fraud analysts that my design draws on, seeing a model's score
first lowered their accuracy; asking for a judgement before showing the
score is meant to reduce over-reliance. Disagreements are logged so that
reliance can be checked later.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .data import TACTIC_NAMES
from .system import Decision

JUDGEMENTS = ("likely_scam", "unsure", "genuine")
ACTIONS = ("release", "stop")


class CognitiveForcingError(RuntimeError):
    """Raised when a step is attempted out of order."""


@dataclass
class SpecialistWorkbench:
    case_id: str
    decision: Decision
    history: pd.DataFrame  # recent payments to new payees: day, amount, payee
    answers: dict | None = None
    hold_threshold: float = 0.6
    log: list[dict] = field(default_factory=list)
    judgement: str | None = None
    judgement_reason: str | None = None
    ai_revealed: bool = False
    outcome: str | None = None

    @property
    def evidence_shown(self) -> bool:
        return any(e["step"] == "evidence_shown" for e in self.log)

    # Step 1 ----------------------------------------------------------------
    def evidence_markdown(self) -> str:
        audit = self.decision.audit
        lines = [
            f"## Case {self.case_id}: £{audit['amount_gbp']:,.0f} to {audit['payee']} held (2 h limit)",
            "",
            "_Synthetic case from the PAUSE prototype._",
            "",
            "### 1. The evidence",
            "",
            "| Date | Amount | Payee |",
            "|---|---:|---|",
        ]
        for _, r in self.history.iterrows():
            lines.append(f"| {r['date']} | £{r['amount']:,.0f} | {r['payee']} |")
        t = self.decision.tactic
        if t is None:
            tactic_text = "not assessed"
        elif t.abstained:
            tactic_text = "model abstained (not confident enough)"
        elif not t.tactics:
            tactic_text = "no specific tactic identified"
        else:
            tactic_text = ", ".join(TACTIC_NAMES[x].lower() for x in t.tactics)
        lines += ["", f"- **Likely tactic:** {tactic_text}"]
        if self.answers:
            pretty = {"yes": "yes", "no": "no", "not_sure": "not sure"}
            lines.append(
                f"- **Customer's answers at Pause:** can withdraw? {pretty[self.answers.get('can_withdraw', 'not_sure')]}"
                f" · told to keep it secret? {pretty[self.answers.get('told_to_keep_secret', 'not_sure')]}"
            )
        if audit["reasons_shown"]:
            lines.append(f"- **Pattern:** {'; '.join(audit['reasons_shown'])}")
        if not self.evidence_shown:
            self.log.append({"step": "evidence_shown"})
        return "\n".join(lines)

    # Step 2 ----------------------------------------------------------------
    def record_judgement(self, judgement: str, reason: str) -> None:
        if judgement not in JUDGEMENTS:
            raise ValueError(f"judgement must be one of {JUDGEMENTS}")
        if not reason.strip():
            raise ValueError("please give a reason")
        if not self.evidence_shown:
            raise CognitiveForcingError("review the evidence before recording a judgement")
        if self.ai_revealed:
            raise CognitiveForcingError("judgement must be recorded before the AI score is shown")
        self.judgement, self.judgement_reason = judgement, reason
        self.log.append({"step": "judgement_recorded", "judgement": judgement, "reason": reason})

    # Step 3 ----------------------------------------------------------------
    def reveal_ai_view(self) -> dict:
        if self.judgement is None:
            raise CognitiveForcingError("record your own judgement before the AI score is revealed")
        score = self.decision.risk_score
        ai_says = "likely_scam" if (score is not None and score >= self.hold_threshold) else "not_high_risk"
        if self.judgement == "unsure":
            agreement = "you were unsure"
        else:
            agreement = "agrees with you" if (ai_says == "likely_scam") == (self.judgement == "likely_scam") \
                else "DISAGREES with you (logged for reliance review)"
        self.ai_revealed = True
        view = {"score": score, "band": "high risk" if ai_says == "likely_scam" else "below hold threshold",
                "agreement": agreement}
        self.log.append({"step": "ai_revealed", **view})
        return view

    # Step 4 ----------------------------------------------------------------
    def decide(self, action: str, report_to_police: bool = False) -> None:
        if action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}")
        if self.judgement is None:
            raise CognitiveForcingError("record your own judgement first")
        self.outcome = action
        self.log.append({"step": "decision", "action": action, "report_to_police": report_to_police,
                         "contact_route": "in-app message or the number on the customer's card"})

    def case_markdown(self) -> str:
        """The full case file in the order the specialist saw it."""
        parts = [self.evidence_markdown(), "", "### 2. Your judgement first", ""]
        if self.judgement is None:
            parts.append("_Not yet recorded. The AI score stays hidden until you record it._")
            return "\n".join(parts)
        parts += [f"- **Judgement:** {self.judgement.replace('_', ' ')}", f"- **Reason:** {self.judgement_reason}"]
        if self.ai_revealed:
            v = next(e for e in self.log if e["step"] == "ai_revealed")
            parts += ["", "### 3. AI score, shown after", "",
                      f"- **{v['score']:.2f}** · {v['band']} · {v['agreement']}"]
        if self.outcome:
            d = next(e for e in reversed(self.log) if e["step"] == "decision")
            parts += ["", "### 4. Decision", "", f"- **{self.outcome.title()}**"
                      + (" and report to police" if d["report_to_police"] else ""),
                      f"- Contact the customer only by {d['contact_route']}."]
        return "\n".join(parts)
