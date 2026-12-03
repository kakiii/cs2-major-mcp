"""Compare calibrated SVMs with VRS on later Major Swiss series."""

import json
from hashlib import sha256
from statistics import mean

from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from backtest import Match, fit, load, losses, probability
from benchmark_ml import BASELINE_REVISION, DATA_FILE, Predictions, features, summarize

SVM_GRID = {
    "linear": {"C": [1.0, 0.1, 10.0]},
    "rbf": {"C": [1.0, 0.1, 10.0], "gamma": ["scale", 0.1, 1.0]},
}


def fit_svm(
    training: list[Match], calibration: list[Match], kernel: str, settings: dict
):
    rated_training = [match for match in training if match.gap != 0]
    rated_calibration = [match for match in calibration if match.gap != 0]
    model = make_pipeline(StandardScaler(), SVC(kernel=kernel, **settings))
    model.fit(
        [features(match) for match in rated_training],
        [int(match.outcome == (match.gap > 0)) for match in rated_training],
    )
    return CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid").fit(
        [features(match) for match in rated_calibration],
        [int(match.outcome == (match.gap > 0)) for match in rated_calibration],
    )


def predict_svm(model: CalibratedClassifierCV, rows: list[Match]) -> Predictions:
    favorite_odds = model.predict_proba([features(match) for match in rows])[:, 1]
    predictions = []
    for match, odds in zip(rows, favorite_odds, strict=True):
        if match.gap == 0:
            predictions.append((match, 0.5))
            continue
        team_a = float(odds) if match.gap > 0 else 1 - float(odds)
        predictions.append((match, team_a))
    return predictions


def vrs_predictions(training: list[Match], test: list[Match]) -> Predictions:
    scale = fit(training)
    return [(match, probability(match.gap, match.best_of, scale)) for match in test]


def compare(rows: list[Match]) -> dict:
    shanghai, austin, budapest, cologne = (
        "shanghai-2024",
        "austin-2025",
        "budapest-2025",
        "cologne-2026",
    )
    shanghai_rows, austin_rows, budapest_rows, cologne_rows = (
        [match for match in rows if match.event == event]
        for event in (shanghai, austin, budapest, cologne)
    )
    through_austin = shanghai_rows + austin_rows
    austin_scores = summarize(
        {"calibrated_vrs": vrs_predictions(shanghai_rows, austin_rows)}
    )
    budapest_predictions = {
        "calibrated_vrs": vrs_predictions(through_austin, budapest_rows)
    }
    cologne_predictions = {
        "calibrated_vrs": vrs_predictions(through_austin + budapest_rows, cologne_rows)
    }
    pooled = {
        "calibrated_vrs": budapest_predictions["calibrated_vrs"]
        + cologne_predictions["calibrated_vrs"]
    }
    fixed_settings = {}
    selected_settings = {}
    for kernel, grid in SVM_GRID.items():
        candidates = []
        for index, settings in enumerate(ParameterGrid(grid)):
            model = fit_svm(shanghai_rows, austin_rows, kernel, settings)
            validation = predict_svm(model, budapest_rows)
            if index == 0:
                fixed_settings[kernel] = settings
                budapest_predictions[f"{kernel}_fixed"] = validation
            validation_loss = mean(
                losses(match.outcome, p)[0] for match, p in validation
            )
            candidates.append((validation_loss, settings, model))
        validation_loss, settings, strict_model = min(
            candidates, key=lambda result: result[0]
        )
        selected_settings[kernel] = {
            "parameters": settings,
            "log_loss": validation_loss,
        }
        refit_model = fit_svm(through_austin, budapest_rows, kernel, settings)
        for method, model in (("strict", strict_model), ("refit", refit_model)):
            name = f"{kernel}_{method}"
            cologne_predictions[name] = predict_svm(model, cologne_rows)
            pooled[name] = (
                budapest_predictions[f"{kernel}_fixed"] + cologne_predictions[name]
            )

    return {
        "folds": {
            austin: {
                "vrs_fit": [shanghai],
                "svm_status": "Only one prior Major is available for fitting and calibration.",
                "scores": austin_scores,
            },
            budapest: {
                "vrs_fit": [shanghai, austin],
                "svm_fit": [shanghai],
                "svm_calibration": austin,
                "fixed_settings": fixed_settings,
                "scores": summarize(budapest_predictions),
            },
            cologne: {
                "vrs_fit": [shanghai, austin, budapest],
                "svm_validation": budapest,
                "strict": {"svm_fit": [shanghai], "svm_calibration": austin},
                "refit": {"svm_fit": [shanghai, austin], "svm_calibration": budapest},
                "selected_settings": selected_settings,
                "scores": summarize(cologne_predictions),
            },
        },
        "pooled_test_events": [budapest, cologne],
        "pooled": summarize(pooled),
    }


def main() -> None:
    report = {
        "baseline_revision": BASELINE_REVISION,
        "data_sha256": sha256(DATA_FILE.read_bytes()).hexdigest(),
        "features": ["absolute_vrs_gap", "best_of", "stage", "round"],
        "calibration": "sigmoid",
        "tuning_grid": SVM_GRID,
        **compare(load(DATA_FILE)),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
