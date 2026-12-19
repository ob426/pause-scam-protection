"""Warning engine: picks an APPROVED warning; it never generates text.

In the design, every message is co-designed with scam victims, fraud
specialists and accessibility experts, then approved, so it cannot invent
claims and can be audited. Each warning gives (1) the main reasons for the
flag and (2) ONE concrete action that counters the likely tactic. Wording is
deliberately direct, because victims have read hedged official messages as
reassurance. Each message has more than one layout so that its appearance
can vary and reduce habituation.

The wording below is my own placeholder text for the prototype, not tested
with users.
"""

from __future__ import annotations

from dataclasses import dataclass

LIBRARY_VERSION = "warnings-v0.1"
DISCLAIMER = (
    "We cannot spot every scam. If something feels wrong, stop and call us "
    "on the number on the back of your card."
)
LAYOUT_VARIANTS = ("A", "B", "C")
MAX_REASONS = 2


@dataclass(frozen=True)
class ApprovedWarning:
    warning_id: str
    tactic: str | None
    headline: str
    message: str
    action: str
    action_button: str


_WARNINGS = [
    ApprovedWarning(
        "W-HIGH-RETURNS", "high_returns",
        "Real investments do not promise high, guaranteed returns",
        "Being promised large or guaranteed returns is the most common sign of an investment scam.",
        "Search the firm's name on the FCA warning list before you pay anything.",
        "Check the FCA warning list",
    ),
    ApprovedWarning(
        "W-FALSE-BROKER", "false_broker",
        "Check this firm is really regulated",
        "Scammers often say they are FCA-regulated brokers and copy the names of real firms.",
        "Find the firm on the FCA Register yourself and call the phone number listed there, "
        "not a number you were given.",
        "Check the FCA Register",
    ),
    ApprovedWarning(
        "W-FAKE-DASHBOARD", "fake_dashboard",
        "Profits on a website or app can be faked",
        "Scammers show made-up profits so that you send more money.",
        "Try to withdraw a small amount to your own bank account before paying more. "
        "If you cannot, stop.",
        "How to test a withdrawal",
    ),
    ApprovedWarning(
        "W-TIME-PRESSURE", "time_pressure",
        "A real investment will still be there tomorrow",
        "Scammers rush you so that you do not have time to check.",
        "Wait 24 hours and talk to someone you trust before you pay.",
        "Remind me tomorrow",
    ),
    ApprovedWarning(
        "W-COACHING", "coaching",
        "Has someone told you what to say to us?",
        "Criminals tell people to give their bank a false reason or to keep a payment secret. "
        "We will never ask you to do that.",
        "Stop and call us on the number on the back of your card. We will not judge you.",
        "Call us now",
    ),
    ApprovedWarning(
        "W-GENERAL", None,
        "This payment has signs of a scam",
        "Investment scams often start with small payments that grow over a few weeks.",
        "Stop and call us on the number on the back of your card before you pay.",
        "Call us now",
    ),
]

LIBRARY: dict[str, ApprovedWarning] = {w.warning_id: w for w in _WARNINGS}
BY_TACTIC: dict[str | None, ApprovedWarning] = {w.tactic: w for w in _WARNINGS}
GENERAL_WARNING = BY_TACTIC[None]


def select_warning(tactic: str | None, reasons: list[str], times_shown: int = 0) -> dict:
    """Return the approved warning for ``tactic`` (or the general one).

    ``reasons`` must already be approved reason phrases (see
    ``pause.features.REASON_PHRASES``); at most two are shown. Scores,
    thresholds and exact features are never shown to the customer.
    """
    w = BY_TACTIC.get(tactic, GENERAL_WARNING)
    return {
        "warning_id": w.warning_id,
        "library_version": LIBRARY_VERSION,
        "headline": w.headline,
        "message": w.message,
        "reasons": list(reasons)[:MAX_REASONS],
        "action": w.action,
        "action_button": w.action_button,
        "layout_variant": LAYOUT_VARIANTS[times_shown % len(LAYOUT_VARIANTS)],
        "disclaimer": DISCLAIMER,
    }
