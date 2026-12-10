"""Measure whether earlier non-Major BO3s improve shared VRS calibration."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from backtest import Match, fit, load, probability
from benchmark_ml import Predictions, summarize
from build_coverage import DATA_FILE, EXTERNAL_EVENTS
from build_dataset import EVENTS

MAJOR_DATA = Path(__file__).resolve().parent.parent / "data/swiss.csv"
HOLDOUTS = ("austin-2025", "budapest-2025", "cologne-2026")


def compare(majors: list[Match], external: list[Match]) -> dict:
    pooled: dict[str, Predictions] = defaultdict(list)
    folds = []
    for event in HOLDOUTS:
        cutoff = EVENTS[event][0]
        test = [row for row in majors if row.event == event]
        earlier_majors = [row for row in majors if EVENTS[row.event][0] < cutoff]
        earlier_external = [
            row for row in external if EXTERNAL_EVENTS[row.event].ends < cutoff
        ]
        predictions = {}
        scales = {}
        for model, training in {
            "calibrated_vrs": earlier_majors,
            "major_plus_non_major": earlier_majors + earlier_external,
        }.items():
            try:
                scale = fit(training)
            except ValueError as exc:
                raise ValueError(f"{event} / {model}: {exc}") from exc
            scores = [(row, probability(row.gap, row.best_of, scale)) for row in test]
            scales[model] = scale
            predictions[model] = scores
            pooled[model].extend(scores)
        folds.append(
            {
                "event": event,
                "cutoff": cutoff,
                "major_training": dict(Counter(row.event for row in earlier_majors)),
                "non_major_training": dict(
                    Counter(row.event for row in earlier_external)
                ),
                "vrs_scales": scales,
                "scores": summarize(predictions),
            }
        )
    return {"folds": folds, "pooled": summarize(pooled)}


def main() -> None:
    report = {
        "major_data_sha256": sha256(MAJOR_DATA.read_bytes()).hexdigest(),
        "non_major_data_sha256": sha256(DATA_FILE.read_bytes()).hexdigest(),
        **compare(load(MAJOR_DATA), load(DATA_FILE)),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
