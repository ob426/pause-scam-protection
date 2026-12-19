import math

import pandas as pd
import pytest

from pause.data import GROUP_COLUMNS
from pause.features import SEQUENCE_FEATURES
from pause.risk_model import Attribution
from pause.router import Level, Thresholds
from pause.system import AUDIT_FIELDS, PaymentContext, PauseSystem
from pause.tactics import TacticInference
from pause.workbench import CognitiveForcingError, SpecialistWorkbench


class StubRisk:
    version = "stub-risk"

    def __init__(self, score):
        self.score = score

    def predict(self, X):
        return [self.score]

    def explain(self, x, top=None):
        return [Attribution("escalation_slope", 1.0, "Your payments to new payees keep getting larger")]


class BrokenRisk(StubRisk):
    def predict(self, X):
        raise RuntimeError("model unavailable")


class StubTactic:
    version = "stub-tactic"

    def __init__(self, result=None, fail=False):
        self.result, self.fail = result, fail

    def infer(self, signals):
        if self.fail:
            raise RuntimeError("tactic model down")
        return self.result


def ctx(amount=2500.0, is_new=False):
    return PaymentContext("PM1", "C1", 74, amount, "TradeMax", is_new,
                          pd.Series(0.0, index=SEQUENCE_FEATURES), case_signals={"x": 1})


BROKER = TacticInference(abstained=False, tactics=["false_broker"], probabilities={"false_broker": 0.9},
                         confidence=0.8)


def test_audit_record_has_all_fields_and_no_group_attributes():
    d = PauseSystem(StubRisk(0.3), StubTactic(BROKER)).decide(ctx())
    assert set(AUDIT_FIELDS) == set(d.audit)
    text = str(d.audit)
    for col in GROUP_COLUMNS:
        assert col not in text
    assert d.audit["final_level"] == "Pause" and d.audit["risk_score"] == 0.3


def test_pause_answers_raise_to_hold_and_are_audited():
    system = PauseSystem(StubRisk(0.3), StubTactic(BROKER))
    d = system.decide(ctx(), answers={"can_withdraw": "no", "told_to_keep_secret": "no"})
    assert d.level == Level.HOLD
    assert d.audit["level_from_score"] == "Pause" and d.audit["answer_effect"]
    assert d.audit["decided_by"] == "fraud specialist"


def test_reassuring_answers_cannot_lower_hold():
    d = PauseSystem(StubRisk(0.9), StubTactic(BROKER)).decide(
        ctx(), answers={"can_withdraw": "yes", "told_to_keep_secret": "no"})
    assert d.level == Level.HOLD


@pytest.mark.parametrize("risk", [BrokenRisk(0.0), StubRisk(math.nan), StubRisk(7.0)])
def test_model_failure_falls_back_and_never_blocks(risk):
    for amount, is_new in [(50.0, False), (8000.0, False), (2000.0, True)]:
        d = PauseSystem(risk, StubTactic(BROKER)).decide(ctx(amount, is_new))
        assert d.level <= Level.WARN
        assert d.audit["fallback_used"] and d.audit["fallback_reason"]
        assert d.audit["risk_score"] is None


def test_tactic_model_failure_gives_general_warning():
    d = PauseSystem(StubRisk(0.1), StubTactic(fail=True)).decide(ctx())
    assert d.level == Level.WARN and d.warning["warning_id"] == "W-GENERAL"
    assert d.audit["tactic_model_error"]


def test_tactic_changes_warning_not_level():
    with_tactic = PauseSystem(StubRisk(0.1), StubTactic(BROKER)).decide(ctx())
    abstained = PauseSystem(StubRisk(0.1), StubTactic(TacticInference(abstained=True))).decide(ctx())
    assert with_tactic.level == abstained.level == Level.WARN
    assert with_tactic.warning["warning_id"] == "W-FALSE-BROKER"
    assert abstained.warning["warning_id"] == "W-GENERAL"


def test_tactic_model_not_live_means_general_warnings():
    d = PauseSystem(StubRisk(0.1), StubTactic(BROKER), tactic_model_live=False).decide(ctx())
    assert d.warning["warning_id"] == "W-GENERAL"


def _workbench():
    d = PauseSystem(StubRisk(0.8), StubTactic(BROKER), Thresholds()).decide(ctx())
    hist = pd.DataFrame({"date": ["2026-03-27"], "amount": [8000.0], "payee": ["TradeMax"]})
    return SpecialistWorkbench("1", d, hist)


def test_workbench_hides_score_until_judgement_recorded():
    wb = _workbench()
    evidence = wb.evidence_markdown()
    assert "0.8" not in evidence and "score" not in evidence.lower()
    with pytest.raises(CognitiveForcingError):
        wb.reveal_ai_view()
    with pytest.raises(CognitiveForcingError):
        wb.decide("stop")
    wb.record_judgement("genuine", "customer explained the payee")
    view = wb.reveal_ai_view()
    assert view["score"] == pytest.approx(0.8) and "DISAGREES" in view["agreement"]
    with pytest.raises(CognitiveForcingError):
        wb.record_judgement("likely_scam", "changed my mind after seeing the score")
    wb.decide("release")
    assert [e["step"] for e in wb.log] == ["evidence_shown", "judgement_recorded", "ai_revealed", "decision"]


def test_workbench_requires_evidence_before_judgement():
    with pytest.raises(CognitiveForcingError):
        _workbench().record_judgement("likely_scam", "escalating")
