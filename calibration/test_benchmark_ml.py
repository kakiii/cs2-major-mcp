from dataclasses import replace

import pytest

from backtest import backtest, load
from benchmark_ml import DATA_FILE, compare, predict_models

EVENTS = ["shanghai-2024", "austin-2025", "budapest-2025", "cologne-2026"]


def test_predictions_account_for_team_order_and_equal_ratings():
    rows = load(DATA_FILE)
    training = [row for row in rows if row.event == EVENTS[0]]
    match = next(row for row in rows if row.event == EVENTS[1] and row.gap != 0)
    swapped = replace(match, a=match.b, b=match.a, gap=-match.gap)
    tied = replace(match, gap=0)
    predictions = predict_models(training, [match, swapped, tied])

    for series in predictions.values():
        first, reverse, tie = [odds for _, odds in series]
        assert first + reverse == pytest.approx(1)
        assert tie == 0.5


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
        assert set(scores) == {"calibrated_vrs", "logistic", "boosted_tree"}
        baseline = reference[group]
        for score in scores.values():
            assert score["n"] == baseline["n"]
            assert score["delta_log_loss"] == pytest.approx(
                score["log_loss"] - baseline["log_loss"]
            )
            assert score["delta_brier"] == pytest.approx(
                score["brier"] - baseline["brier"]
            )
