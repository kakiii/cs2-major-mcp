from dataclasses import replace

import pytest

from backtest import Match, backtest, load
from benchmark_ml import DATA_FILE, compare, predict_models, vrs_with_form

EVENTS = ["shanghai-2024", "austin-2025", "budapest-2025", "cologne-2026"]


def test_predictions_account_for_team_order_and_equal_ratings():
    rows = load(DATA_FILE)
    training = [row for row in rows if row.event == EVENTS[0]]
    match = next(row for row in rows if row.event == EVENTS[1] and row.gap != 0)
    swapped = replace(match, a=match.b, b=match.a, gap=-match.gap)
    tied = replace(match, gap=0)
    predictions, selected = predict_models(training, [match, swapped, tied], [])

    for series in predictions.values():
        first, reverse, tie = [odds for _, odds in series]
        assert first + reverse == pytest.approx(1)
        assert tie == 0.5
    assert selected == {}
    assert predictions["tuned_logistic"] == predictions["logistic"]
    assert predictions["tuned_boosted_tree"] == predictions["boosted_tree"]


def test_vrs_form_uses_only_completed_rounds():
    first = Match("test", 1, 1, 1, "alpha", "beta", "alpha", 0)
    later = Match("test", 1, 2, 1, "alpha", "gamma", "gamma", 0)
    flipped = replace(first, winner="beta")

    # Reverse the input order to check chronology independently of CSV order.
    won, lost = [vrs_with_form([later, match], 0.26, 2) for match in (first, flipped)]
    assert won[1] == (first, 0.5)
    assert lost[1] == (flipped, 0.5)
    assert won[0][1] > 0.5 > lost[0][1]
    assert vrs_with_form([later, first], 0.26, 0) == [(later, 0.5), (first, 0.5)]


@pytest.mark.parametrize(("forward", "count"), [(False, 363), (True, 297)])
def test_compare_uses_held_out_events_and_the_same_series(forward, count):
    rows = load(DATA_FILE)
    result = compare(rows, forward=forward)
    reference = backtest(rows, forward=forward)["pooled"]["shared"]

    test_events = EVENTS[1:] if forward else EVENTS
    assert [fold["event"] for fold in result["folds"]] == test_events
    for fold in result["folds"]:
        event = fold["event"]
        training = (
            EVENTS[: EVENTS.index(event)]
            if forward
            else [e for e in EVENTS if e != event]
        )
        assert fold["training"] == training
        assert fold["tuning_folds"] == [
            {"training": training[:i], "validation": validation}
            for i, validation in enumerate(training)
            if i > 0
        ]
        if len(training) == 1:
            assert fold["selected_settings"] == {"form_weight": 0}
        rows_in_event = [row for row in rows if row.event == event]
        counts = {
            "overall": len(rows_in_event),
            "bo1": sum(row.best_of == 1 for row in rows_in_event),
            "bo3": sum(row.best_of == 3 for row in rows_in_event),
        }
        assert set(fold["scores"]) == set(counts)
        for group, expected in counts.items():
            assert {score["n"] for score in fold["scores"][group].values()} == {
                expected
            }

    assert result["pooled"]["overall"]["calibrated_vrs"]["n"] == count
    for group, scores in result["pooled"].items():
        assert set(scores) == {
            "calibrated_vrs",
            "logistic",
            "boosted_tree",
            "tuned_logistic",
            "tuned_boosted_tree",
            "vrs_with_form",
        }
        baseline = reference[group]
        for score in scores.values():
            assert score["n"] == baseline["n"]
            assert score["delta_log_loss"] == pytest.approx(
                score["log_loss"] - baseline["log_loss"]
            )
            assert score["delta_brier"] == pytest.approx(
                score["brier"] - baseline["brier"]
            )
