from dataclasses import replace

import pytest

from backtest import backtest, load
from benchmark_svm import DATA_FILE, compare, fit_svm, predict_svm

SHANGHAI = "shanghai-2024"
AUSTIN = "austin-2025"
BUDAPEST = "budapest-2025"
COLOGNE = "cologne-2026"


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
def test_svm_probabilities_follow_team_order(kernel):
    rows = load(DATA_FILE)
    training = [match for match in rows if match.event == SHANGHAI]
    calibration = [match for match in rows if match.event == AUSTIN]
    match = next(match for match in rows if match.event == BUDAPEST)
    swapped = replace(match, a=match.b, b=match.a, gap=-match.gap)
    tied = replace(match, gap=0)
    model = fit_svm(training, calibration, kernel, {"C": 1.0})

    predictions = predict_svm(model, [match, swapped, tied])
    assert [row for row, _ in predictions] == [match, swapped, tied]
    assert predictions[0][1] + predictions[1][1] == pytest.approx(1.0)
    assert predictions[2][1] == 0.5


def test_svm_compares_the_same_matches_as_vrs():
    rows = load(DATA_FILE)
    result = compare(rows)
    vrs_reference = backtest(rows, forward=True)["folds"]
    assert list(result["folds"]) == [AUSTIN, BUDAPEST, COLOGNE]
    assert result["pooled_test_events"] == [BUDAPEST, COLOGNE]

    for reference in vrs_reference:
        event = reference["event"]
        scores = result["folds"][event]["scores"]
        baseline = scores["overall"]["calibrated_vrs"]
        assert baseline["log_loss"] == reference["models"]["shared"]["log_loss"]
        assert baseline["brier"] == reference["models"]["shared"]["brier"]
        bo1 = 40 if event == COLOGNE else 60
        for group, count in {"overall": 99, "bo1": bo1, "bo3": 99 - bo1}.items():
            assert {score["n"] for score in scores[group].values()} == {count}

    assert set(result["folds"][AUSTIN]["scores"]["overall"]) == {"calibrated_vrs"}
    for group, count in {"overall": 198, "bo1": 100, "bo3": 98}.items():
        scores = result["pooled"][group]
        assert set(scores) == {
            "calibrated_vrs",
            "linear_strict",
            "linear_refit",
            "rbf_strict",
            "rbf_refit",
        }
        for score in scores.values():
            assert score["n"] == count
            for metric in ("log_loss", "brier"):
                assert score[f"delta_{metric}"] == pytest.approx(
                    score[metric] - scores["calibrated_vrs"][metric]
                )


def test_cologne_results_cannot_change_model_selection():
    rows = load(DATA_FILE)
    flipped = [
        replace(match, winner=match.b if match.outcome else match.a)
        if match.event == COLOGNE
        else match
        for match in rows
    ]
    original = compare(rows)["folds"][COLOGNE]
    changed = compare(flipped)["folds"][COLOGNE]
    assert original["svm_validation"] == BUDAPEST
    assert original["strict"] == {"svm_fit": [SHANGHAI], "svm_calibration": AUSTIN}
    assert original["refit"] == {
        "svm_fit": [SHANGHAI, AUSTIN],
        "svm_calibration": BUDAPEST,
    }
    assert original["selected_settings"] == changed["selected_settings"]
    assert original["scores"] != changed["scores"]
