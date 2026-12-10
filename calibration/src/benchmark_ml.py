import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby
from math import exp
from operator import attrgetter
from pathlib import Path
from statistics import mean

from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backtest import Match, backtest, fit, load, losses, metrics, probability

DATA_FILE = Path(__file__).resolve().parent.parent / "data/swiss.csv"
BASELINE_REVISION = "c44beda545472c8f1e1d6d007fc79054d0d4d349"
LOGISTIC = {"C": 1.0, "solver": "lbfgs", "max_iter": 1000}
BOOSTED_TREE = {
    "n_estimators": 50,
    "learning_rate": 0.05,
    "max_depth": 2,
    "min_samples_leaf": 10,
    "random_state": 0,
}
TUNING_GRID = {
    "logistic": {"logisticregression__C": [0.03, 0.3, 1.0, 3.0]},
    "boosted_tree": {"max_depth": [1, 2], "n_estimators": [25, 50]},
}
FORM_WEIGHTS = (0.0, 0.5, 1.0, 2.0)
FORM_PRIOR_MATCHES = 4

type Predictions = list[tuple[Match, float]]
type TuningFolds = list[tuple[list[str], str]]


def features(match: Match) -> list[int]:
    return [abs(match.gap), match.best_of, match.stage, match.round]


def predict_models(
    training: list[Match], test: list[Match], tuning_folds: TuningFolds
) -> tuple[dict[str, Predictions], dict[str, dict]]:
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(**LOGISTIC)),
        "boosted_tree": GradientBoostingClassifier(**BOOSTED_TREE),
    }
    rated = [match for match in training if match.gap != 0]
    train_features = [features(match) for match in rated]
    favorite_won = [int(match.outcome == (match.gap > 0)) for match in rated]
    test_features = [features(match) for match in test]
    splits = [
        (
            [i for i, match in enumerate(rated) if match.event in earlier],
            [i for i, match in enumerate(rated) if match.event == validation],
        )
        for earlier, validation in tuning_folds
    ]
    if splits:
        models.update(
            {
                f"tuned_{name}": GridSearchCV(
                    clone(model), TUNING_GRID[name], cv=splits, scoring="neg_log_loss"
                )
                for name, model in models.items()
            }
        )

    predictions: dict[str, Predictions] = {}
    selected = {}
    for name, model in models.items():
        model.fit(train_features, favorite_won)
        if isinstance(model, GridSearchCV):
            selected[name] = model.best_params_
        favorite_odds = model.predict_proba(test_features)[:, 1]
        series = []
        for match, favorite in zip(test, favorite_odds, strict=True):
            if match.gap == 0:
                series.append((match, 0.5))
            else:
                team_a = float(favorite) if match.gap > 0 else 1 - float(favorite)
                series.append((match, team_a))
        predictions[name] = series
    if not splits:
        for name in TUNING_GRID:
            predictions[f"tuned_{name}"] = predictions[name]
    return predictions, selected


def vrs_with_form(event_rows: list[Match], scale: float, weight: float) -> Predictions:
    residuals: dict[str, float] = defaultdict(float)
    matches_played: Counter[str] = Counter()
    predictions: dict[Match, float] = {}
    round_key = attrgetter("stage", "round")
    for _, round_matches in groupby(sorted(event_rows, key=round_key), key=round_key):
        expected = [
            (match, probability(match.gap, match.best_of, scale))
            for match in round_matches
        ]
        for match, chance in expected:
            form_a = residuals[match.a] / (FORM_PRIOR_MATCHES + matches_played[match.a])
            form_b = residuals[match.b] / (FORM_PRIOR_MATCHES + matches_played[match.b])
            predictions[match] = chance / (
                chance + (1 - chance) * exp(weight * (form_b - form_a))
            )
        # Record results only after every prediction for this round.
        for match, chance in expected:
            residual = match.outcome - chance
            residuals[match.a] += residual
            residuals[match.b] -= residual
            matches_played.update((match.a, match.b))
    return [(match, predictions[match]) for match in event_rows]


def select_form_weight(training: list[Match], tuning_folds: TuningFolds) -> float:
    scores = dict.fromkeys(FORM_WEIGHTS, 0.0)
    for earlier, validation in tuning_folds:
        scale = fit([match for match in training if match.event in earlier])
        event_rows = [match for match in training if match.event == validation]
        for weight in FORM_WEIGHTS:
            predictions = vrs_with_form(event_rows, scale, weight)
            scores[weight] += mean(
                losses(match.outcome, p)[0] for match, p in predictions
            )
    return min(scores, key=scores.__getitem__)


def summarize(predictions: dict[str, Predictions]) -> dict:
    report = {}
    for label, best_of in (("overall", None), ("bo1", 1), ("bo3", 3)):
        by_model = {
            name: metrics(
                [
                    sample
                    for sample in series
                    if best_of is None or sample[0].best_of == best_of
                ]
            )
            for name, series in predictions.items()
        }
        baseline = by_model["calibrated_vrs"]
        if baseline is None:
            continue
        report[label] = {
            name: {
                **score,
                "delta_log_loss": score["log_loss"] - baseline["log_loss"],
                "delta_brier": score["brier"] - baseline["brier"],
            }
            for name, score in by_model.items()
            if score is not None
        }
    return report


def compare(rows: list[Match], *, forward: bool) -> dict:
    folds = []
    pooled: dict[str, Predictions] = defaultdict(list)
    for fold in backtest(rows, forward=forward)["folds"]:
        events = fold["training"]
        tuning_folds = [(events[:i], event) for i, event in enumerate(events) if i > 0]
        training = [match for match in rows if match.event in events]
        test = [match for match in rows if match.event == fold["event"]]
        scales = fold["models"]["shared"]["scales"]
        ml_predictions, selected = predict_models(training, test, tuning_folds)
        form_weight = select_form_weight(training, tuning_folds)
        predictions = {
            "calibrated_vrs": [
                (match, probability(match.gap, match.best_of, scales[match.best_of]))
                for match in test
            ],
            "vrs_with_form": vrs_with_form(test, scales[1], form_weight),
            **ml_predictions,
        }
        folds.append(
            {
                "event": fold["event"],
                "training": events,
                "vrs_scale": scales[1],
                "tuning_folds": [
                    {"training": earlier, "validation": event}
                    for earlier, event in tuning_folds
                ],
                "selected_settings": {**selected, "form_weight": form_weight},
                "scores": summarize(predictions),
            }
        )
        for name, series in predictions.items():
            pooled[name].extend(series)
    return {"folds": folds, "pooled": summarize(pooled)}


def main() -> None:
    rows = load(DATA_FILE)
    report = {
        "baseline_revision": BASELINE_REVISION,
        "data_sha256": sha256(DATA_FILE.read_bytes()).hexdigest(),
        "features": ["absolute_vrs_gap", "best_of", "stage", "round"],
        "settings": {"logistic": LOGISTIC, "boosted_tree": BOOSTED_TREE},
        "tuning_grid": TUNING_GRID,
        "form_weights": FORM_WEIGHTS,
        "form_prior_matches": FORM_PRIOR_MATCHES,
        "leave_one_major_out": compare(rows, forward=False),
        "forward_only": compare(rows, forward=True),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
