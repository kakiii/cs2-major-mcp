import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backtest import Match, backtest, load, metrics, probability

DATA_FILE = Path(__file__).with_name("swiss.csv")
BASELINE_REVISION = "c44beda545472c8f1e1d6d007fc79054d0d4d349"
LOGISTIC = {"C": 1.0, "solver": "lbfgs", "max_iter": 1000}
BOOSTED_TREE = {
    "n_estimators": 50,
    "learning_rate": 0.05,
    "max_depth": 2,
    "min_samples_leaf": 10,
    "random_state": 0,
}

type Predictions = list[tuple[Match, float]]


def features(match: Match) -> list[int]:
    return [abs(match.gap), match.best_of, match.stage, match.round]


def predict_models(training: list[Match], test: list[Match]) -> dict[str, Predictions]:
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(**LOGISTIC)),
        "boosted_tree": GradientBoostingClassifier(**BOOSTED_TREE),
    }
    rated = [match for match in training if match.gap != 0]
    train_features = [features(match) for match in rated]
    favorite_won = [int(match.outcome == (match.gap > 0)) for match in rated]
    test_features = [features(match) for match in test]

    predictions: dict[str, Predictions] = {}
    for name, model in models.items():
        model.fit(train_features, favorite_won)
        favorite_odds = model.predict_proba(test_features)[:, 1]
        series = []
        for match, favorite in zip(test, favorite_odds, strict=True):
            if match.gap == 0:
                series.append((match, 0.5))
            else:
                team_a = float(favorite) if match.gap > 0 else 1 - float(favorite)
                series.append((match, team_a))
        predictions[name] = series
    return predictions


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
        training = [match for match in rows if match.event in fold["training"]]
        test = [match for match in rows if match.event == fold["event"]]
        scales = fold["models"]["shared"]["scales"]
        predictions = {
            "calibrated_vrs": [
                (match, probability(match.gap, match.best_of, scales[match.best_of]))
                for match in test
            ],
            **predict_models(training, test),
        }
        folds.append(
            {
                "event": fold["event"],
                "training": fold["training"],
                "vrs_scale": scales[1],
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
        "leave_one_major_out": compare(rows, forward=False),
        "forward_only": compare(rows, forward=True),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
