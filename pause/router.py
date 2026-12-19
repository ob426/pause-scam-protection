"""Router: sets one of four response levels from the risk score.

* Proceed - low risk: the payment goes through without interruption.
* Warn    - moderate risk: a tailored warning; the customer can continue with one tap.
* Pause   - higher risk: the warning plus a short wait and two questions.
* Hold    - highest risk: a fraud specialist releases or stops the payment.

Only the risk score sets the level; the likely tactic changes the warning,
never the level. The customer's answers at Pause can RAISE the level to Hold
but can NEVER LOWER it, because offenders coach victims to give the "right"
answers. If a model fails, the router falls back to simple bank rules that
can warn but never block.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum


class Level(IntEnum):
    PROCEED = 0
    WARN = 1
    PAUSE = 2
    HOLD = 3

    @property
    def label(self) -> str:
        return self.name.title()


@dataclass(frozen=True)
class Thresholds:
    """Calibrated-score thresholds between levels (illustrative values)."""

    warn: float = 0.05
    pause: float = 0.25
    hold: float = 0.60

    def __post_init__(self):
        if not 0 < self.warn < self.pause < self.hold <= 1:
            raise ValueError("thresholds must satisfy 0 < warn < pause < hold <= 1")


PAUSE_QUESTIONS = {
    "can_withdraw": "Can you withdraw your money from this investment whenever you want?",
    "told_to_keep_secret": "Has anyone told you to keep this payment secret, or what to tell us?",
}
ANSWER_OPTIONS = ("yes", "no", "not_sure")
PAUSE_WAIT_SECONDS = 60


def level_from_score(score: float, thresholds: Thresholds = Thresholds()) -> Level:
    if score is None or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"invalid risk score: {score!r}")
    if score >= thresholds.hold:
        return Level.HOLD
    if score >= thresholds.pause:
        return Level.PAUSE
    if score >= thresholds.warn:
        return Level.WARN
    return Level.PROCEED


def apply_answers(level: Level, answers: dict | None) -> tuple[Level, list[str]]:
    """Apply the customer's Pause answers. Can only raise the level.

    Answers that point to a scam ("no, I can't withdraw"; "yes, I was told to
    keep it secret") raise Pause to Hold. Reassuring answers change nothing.
    Returns the new level and the reasons for any change.
    """
    if not answers or level != Level.PAUSE:
        return level, []
    for key, value in answers.items():
        if key not in PAUSE_QUESTIONS or value not in ANSWER_OPTIONS:
            raise ValueError(f"unexpected answer {key}={value!r}")
    reasons = []
    if answers.get("can_withdraw") == "no":
        reasons.append("Customer said they cannot withdraw their money")
    if answers.get("told_to_keep_secret") == "yes":
        reasons.append("Customer said they were told to keep the payment secret")
    new_level = Level.HOLD if reasons else level
    return max(level, new_level), reasons


# The bank's existing, simple rules: used only when a model fails.
FALLBACK_RULES_VERSION = "bank-rules-v1"


def fallback_level(amount: float, payee_is_new: bool) -> tuple[Level, list[str]]:
    """Simple rules used if a model fails. They can warn but never block."""
    if payee_is_new and amount >= 1000:
        return Level.WARN, ["A large payment to someone you have not paid before"]
    if amount >= 5000:
        return Level.WARN, ["A larger payment than most"]
    return Level.PROCEED, []
