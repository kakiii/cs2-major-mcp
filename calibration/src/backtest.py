"""Fit VRS slope candidates and score out-of-sample Major Swiss series."""

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from build_dataset import EVENTS

EPSILON = 1e-12
RATING_FACTOR = math.log(10) / 800


@dataclass(frozen=True)
class Match:
    event: str
    stage: int
    round: int
    best_of: int
    a: str
    b: str
    winner: str
    gap: int

    @property
    def outcome(self):
        return self.winner == self.a


def load(path: Path) -> list[Match]:
    matches = []
    with path.open(newline="") as f:
        rows = csv.DictReader(f)
        for row in rows:
            a, b, winner = row["team_a"], row["team_b"], row["winner"]
            if not winner or winner not in (a, b):
                raise ValueError(
                    f"{path}:{rows.line_num}: winner {winner!r} is not {a!r} or {b!r}"
                )
            matches.append(
                Match(
                    row["event"],
                    int(row["stage"]),
                    int(row["round"]),
                    int(row["best_of"]),
                    a,
                    b,
                    winner,
                    int(row["vrs_a"]) - int(row["vrs_b"]),
                )
            )
    return matches


def probability(gap, best_of, scale=1.0):
    """Match the Go simulator when scale=1; >1 steepens favorite probabilities."""
    p = (1 + math.tanh(RATING_FACTOR * gap * scale)) / 2
    if best_of == 3:
        return p * p * (3 - 2 * p)
    if best_of != 1:
        raise ValueError(f"Unsupported best-of: {best_of}")
    return p


def losses(outcome, p):
    brier = (p - outcome) ** 2
    true_class = p if outcome else 1 - p
    return -math.log(max(EPSILON, true_class)), brier


def fit(rows):
    if not rows:
        raise ValueError("No training matches")

    # Deterministic bounded one-dimensional search; ties prefer the flatter model.
    def objective(scale):
        return mean(
            losses(r.outcome, probability(r.gap, r.best_of, scale))[0] for r in rows
        )

    grid = [i / 100 for i in range(301)]
    best = min(grid, key=objective)
    if best in (0, 3):
        raise ValueError(
            f"Best slope at boundary ({best}); expand grid or inspect data"
        )
    return best


def train(rows):
    shared = fit(rows)
    return {
        "chance": {1: 0.0, 3: 0.0},
        "current": {1: 1.0, 3: 1.0},
        "shared": {1: shared, 3: shared},
        "split": {fmt: fit([r for r in rows if r.best_of == fmt]) for fmt in (1, 3)},
    }


def metrics(predictions):
    if not predictions:
        return None
    vals = [losses(r.outcome, p) for r, p in predictions]
    return {
        "n": len(vals),
        "log_loss": mean(x[0] for x in vals),
        "brier": mean(x[1] for x in vals),
    }


def backtest(rows, forward=False):
    events = sorted({r.event for r in rows}, key=lambda event: EVENTS[event][0])
    totals = {}
    folds = []
    for i, event in enumerate(events):
        training = events[:i] if forward else [e for e in events if e != event]
        if not training:
            continue
        models = train([r for r in rows if r.event in training])
        test = [r for r in rows if r.event == event]
        fold = {"event": event, "training": training, "models": {}}
        for name, scales in models.items():
            preds = [
                (r, probability(r.gap, r.best_of, scales[r.best_of])) for r in test
            ]
            totals.setdefault(name, []).extend(preds)
            fold["models"][name] = dict(scales=scales, **metrics(preds))
        folds.append(fold)
    return {
        "folds": folds,
        "pooled": {
            name: {
                "overall": metrics(preds),
                "bo1": metrics([(r, p) for r, p in preds if r.best_of == 1]),
                "bo3": metrics([(r, p) for r, p in preds if r.best_of == 3]),
                "all_bo3_cologne_stage3": metrics(
                    [
                        (r, p)
                        for r, p in preds
                        if r.event == "cologne-2026" and r.stage == 3
                    ]
                ),
            }
            for name, preds in totals.items()
        },
    }


def vitality_summary(rows):
    out = {}
    for r in rows:
        if "vitality" not in (r.a, r.b):
            continue
        record = out.setdefault(
            r.event,
            {
                "wins": 0,
                "losses": 0,
                "expected_wins_on_actual_pairings": 0.0,
                "round1": None,
            },
        )
        win = r.winner == "vitality"
        gap = r.gap if r.a == "vitality" else -r.gap
        p = probability(gap, r.best_of)
        record["wins" if win else "losses"] += 1
        record["expected_wins_on_actual_pairings"] += p
        if r.round == 1:
            record["round1"] = {"won": win, "baseline": p}
    return out


def evaluate(rows):
    return {
        "matches": len(rows),
        "format_counts": Counter(r.best_of for r in rows),
        "leave_one_major_out": backtest(rows),
        "forward": backtest(rows, forward=True),
        "fit_all": train(rows),
        "vitality": vitality_summary(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data/swiss.csv",
    )
    args = parser.parse_args()
    print(json.dumps(evaluate(load(args.data)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
