import numpy as np
import pytest

from pause.data import CASE_SIGNAL_COLUMNS, TACTICS, generate_tactic_cases
from pause.tactics import TacticModel, case_confidence
from pause.warning_library import BY_TACTIC, GENERAL_WARNING, LIBRARY, select_warning


@pytest.fixture(scope="module")
def tactic_model():
    cases = generate_tactic_cases(400, seed=5)
    return TacticModel(random_state=0).fit(cases[list(CASE_SIGNAL_COLUMNS)], cases[list(TACTICS)]), cases


def test_case_confidence_is_least_decisive_tactic():
    assert case_confidence(np.array([0.9, 0.1, 0.6, 0.95, 0.02]))[0] == pytest.approx(0.6)


def test_abstains_below_threshold(tactic_model):
    model, cases = tactic_model
    model.threshold = 1.01  # nothing is that confident
    result = model.infer(cases.iloc[0])
    assert result.abstained and result.primary is None and result.tactics == []


def test_answers_above_threshold(tactic_model):
    model, cases = tactic_model
    model.threshold = 0.0
    result = model.infer(cases.iloc[0])
    assert not result.abstained
    assert all(result.probabilities[t] >= 0.5 for t in result.tactics)


def test_threshold_gives_requested_coverage(tactic_model):
    model, cases = tactic_model
    model.set_threshold_for_coverage(cases, 0.7)
    conf = case_confidence(model.predict_proba(cases))
    assert (conf >= model.threshold).mean() == pytest.approx(0.7, abs=0.02)


def test_infer_requires_threshold():
    with pytest.raises(RuntimeError):
        TacticModel().infer({})


def test_every_tactic_has_one_approved_warning_and_one_action():
    for t in TACTICS:
        w = BY_TACTIC[t]
        assert w.action and w.headline and w.warning_id in LIBRARY
    assert GENERAL_WARNING.tactic is None


def test_abstention_or_unknown_tactic_gives_general_warning():
    assert select_warning(None, [])["warning_id"] == "W-GENERAL"
    assert select_warning("not_a_tactic", [])["warning_id"] == "W-GENERAL"


def test_warning_shows_at_most_two_reasons_and_varies_layout():
    w0 = select_warning("false_broker", ["r1", "r2", "r3"], times_shown=0)
    w1 = select_warning("false_broker", ["r1"], times_shown=1)
    assert w0["reasons"] == ["r1", "r2"]
    assert w0["layout_variant"] != w1["layout_variant"]
    assert "score" not in " ".join(str(v) for v in w0.values()).lower()
