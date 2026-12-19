import itertools
import math

import pytest

from pause.router import (
    ANSWER_OPTIONS, Level, Thresholds, apply_answers, fallback_level, level_from_score,
)

TH = Thresholds(warn=0.05, pause=0.25, hold=0.6)


@pytest.mark.parametrize("score,expected", [
    (0.0, Level.PROCEED), (0.049, Level.PROCEED), (0.05, Level.WARN), (0.3, Level.PAUSE),
    (0.6, Level.HOLD), (1.0, Level.HOLD),
])
def test_levels_follow_thresholds(score, expected):
    assert level_from_score(score, TH) == expected


@pytest.mark.parametrize("bad", [math.nan, -0.1, 1.5, None])
def test_invalid_scores_are_rejected(bad):
    with pytest.raises(ValueError):
        level_from_score(bad, TH)


def test_thresholds_must_be_ordered():
    with pytest.raises(ValueError):
        Thresholds(warn=0.3, pause=0.2, hold=0.6)


def test_answers_never_lower_the_level():
    for level in Level:
        for a, b in itertools.product(ANSWER_OPTIONS, repeat=2):
            new, _ = apply_answers(level, {"can_withdraw": a, "told_to_keep_secret": b})
            assert new >= level


def test_reassuring_answers_keep_pause():
    new, reasons = apply_answers(Level.PAUSE, {"can_withdraw": "yes", "told_to_keep_secret": "no"})
    assert new == Level.PAUSE and reasons == []


@pytest.mark.parametrize("answers", [
    {"can_withdraw": "no", "told_to_keep_secret": "no"},
    {"can_withdraw": "yes", "told_to_keep_secret": "yes"},
])
def test_worrying_answers_raise_pause_to_hold(answers):
    new, reasons = apply_answers(Level.PAUSE, answers)
    assert new == Level.HOLD and reasons


def test_answers_only_count_at_pause():
    worrying = {"can_withdraw": "no", "told_to_keep_secret": "yes"}
    assert apply_answers(Level.WARN, worrying)[0] == Level.WARN
    assert apply_answers(Level.HOLD, {"can_withdraw": "yes", "told_to_keep_secret": "no"})[0] == Level.HOLD


def test_unexpected_answers_are_rejected():
    with pytest.raises(ValueError):
        apply_answers(Level.PAUSE, {"can_withdraw": "definitely"})


@pytest.mark.parametrize("amount", [1, 999, 1000, 5000, 50_000])
@pytest.mark.parametrize("is_new", [True, False])
def test_fallback_rules_never_block(amount, is_new):
    level, _ = fallback_level(amount, is_new)
    assert level <= Level.WARN
