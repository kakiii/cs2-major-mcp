"""Evaluate Glicko-1 and Glicko-2 dynamic ratings with uncertainty against calibrated VRS."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from itertools import groupby
from operator import attrgetter
from pathlib import Path
from statistics import mean

from backtest import Match, fit, load, losses, metrics, probability
from benchmark_ml import FORM_PRIOR_MATCHES, FORM_WEIGHTS, Predictions, TuningFolds
from build_dataset import EVENTS
from build_dynamic_history import DATA_FILE as ACTIVITY_DATA
from build_dynamic_history import SWISS_DATA

HOLDOUTS = ("austin-2025", "budapest-2025", "cologne-2026")
CUTOFFS = ("pre_stage", "round_by_round")

# Pre-registered 1D grid for Glicko base uncertainty (locked in brief before running folds).
RD_BASE_GRID = (25.0, 50.0, 100.0, 150.0)
DEFAULT_RD_BASE = 50.0
RD_MIN = 10.0
RD_MAX = 350.0
RECENT_REF_MATCHES = 4.0
DEFAULT_MISSING_IDLE_DAYS = 180

# Standard Glicko-1 / Glicko-2 constants (Glickman 1999, 2012).
GLICKO_Q = math.log(10) / 400.0
GLICKO2_SCALE = 173.7178
GLICKO2_SIGMA_0 = 0.06
GLICKO2_TAU = 0.5
GLICKO2_EPSILON = 1e-6

FEATURED_TEAMS = ("spirit", "falcons", "natus vincere", "vitality")


@dataclass(frozen=True)
class Activity:
    event: str
    team: str
    first_stage: int
    first_stage_start_date: date
    snapshot_date: date
    snapshot_stale_days: int
    invitation_vrs: int
    live_vrs: int
    roster_overlap: int
    matches_last_30d: int
    matches_6m: int
    last_match_date: str
    days_idle_to_snapshot: int | None
    days_idle_to_first_stage: int | None
    detail_file: str


@dataclass
class RatingState:
    mu: float
    rd: float
    sigma: float = GLICKO2_SIGMA_0


def load_activity(path: Path = ACTIVITY_DATA) -> dict[tuple[str, str], Activity]:
    out: dict[tuple[str, str], Activity] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            snap = date.fromisoformat(row["snapshot_date"])
            stage_start = date.fromisoformat(row["first_stage_start_date"])
            if snap >= stage_start:
                raise ValueError(
                    f"{row['event']}/{row['team']}: snapshot {snap} >= stage start {stage_start}"
                )
            idle_snap = (
                int(row["days_idle_to_snapshot"])
                if row["days_idle_to_snapshot"]
                else None
            )
            idle_stage = (
                int(row["days_idle_to_first_stage"])
                if row["days_idle_to_first_stage"]
                else None
            )
            act = Activity(
                event=row["event"],
                team=row["team"],
                first_stage=int(row["first_stage"]),
                first_stage_start_date=stage_start,
                snapshot_date=snap,
                snapshot_stale_days=int(row["snapshot_stale_days"]),
                invitation_vrs=int(row["invitation_vrs"]),
                live_vrs=int(row["live_vrs"]),
                roster_overlap=int(row["roster_overlap"]),
                matches_last_30d=int(row["matches_last_30d"]),
                matches_6m=int(row["matches_6m"]),
                last_match_date=row["last_match_date"],
                days_idle_to_snapshot=idle_snap,
                days_idle_to_first_stage=idle_stage,
                detail_file=row["detail_file"],
            )
            out[(act.event, act.team)] = act
    return out


def with_live_vrs(
    rows: list[Match], activity: dict[tuple[str, str], Activity]
) -> list[Match]:
    live_rows: list[Match] = []
    for row in rows:
        act_a = activity[(row.event, row.a)]
        act_b = activity[(row.event, row.b)]
        live_rows.append(
            Match(
                event=row.event,
                stage=row.stage,
                round=row.round,
                best_of=row.best_of,
                a=row.a,
                b=row.b,
                winner=row.winner,
                gap=act_a.live_vrs - act_b.live_vrs,
            )
        )
    return live_rows


def glicko_g(rd: float) -> float:
    return 1.0 / math.sqrt(1.0 + 3.0 * (GLICKO_Q**2) * (rd**2) / (math.pi**2))


def glicko_series_probability(
    mu_a: float, rd_a: float, mu_b: float, rd_b: float, best_of: int
) -> float:
    combined_rd = math.hypot(rd_a, rd_b)
    exponent = -glicko_g(combined_rd) * (mu_a - mu_b) / 400.0
    if exponent > 60.0:
        p = 0.0
    elif exponent < -60.0:
        p = 1.0
    else:
        p = 1.0 / (1.0 + 10.0**exponent)
    if best_of == 3:
        return p * p * (3.0 - 2.0 * p)
    if best_of != 1:
        raise ValueError(f"Unsupported best-of: {best_of}")
    return p


def initial_rd(act: Activity, rd_base: float) -> float:
    if rd_base <= 0.0:
        return 0.0
    idle_days = (
        act.days_idle_to_snapshot
        if act.days_idle_to_snapshot is not None
        else DEFAULT_MISSING_IDLE_DAYS
    )
    evidence_var = (rd_base**2) / (1.0 + act.matches_last_30d / RECENT_REF_MATCHES)
    inactivity_var = ((0.5 * rd_base) ** 2) * (idle_days / 30.0)
    return min(RD_MAX, max(RD_MIN, math.sqrt(evidence_var + inactivity_var)))


def _conditional_series_stats(
    mu: float, opp_mu: float, opp_rd: float, best_of: int
) -> tuple[float, float]:
    """Return conditional win probability E and series-to-map logit Jacobian."""
    exponent = -glicko_g(opp_rd) * (mu - opp_mu) / 400.0
    if exponent > 60.0:
        p = 0.0
    elif exponent < -60.0:
        p = 1.0
    else:
        p = 1.0 / (1.0 + 10.0**exponent)
    if best_of == 1:
        return p, 1.0
    if best_of == 3:
        series_p = p * p * (3.0 - 2.0 * p)
        jacobian = 6.0 / ((3.0 - 2.0 * p) * (1.0 + 2.0 * p))
        return series_p, jacobian
    raise ValueError(f"Unsupported best-of: {best_of}")


def update_glicko1_period(
    states: dict[str, RatingState],
    period_matches: list[Match],
) -> None:
    by_team: dict[str, list[tuple[RatingState, int, float]]] = defaultdict(list)
    for match in period_matches:
        outcome_a = 1.0 if match.outcome else 0.0
        by_team[match.a].append((states[match.b], match.best_of, outcome_a))
        by_team[match.b].append((states[match.a], match.best_of, 1.0 - outcome_a))

    updated: dict[str, RatingState] = {}
    for team, games in by_team.items():
        st = states[team]
        if st.rd <= 0.0:
            updated[team] = RatingState(st.mu, st.rd, st.sigma)
            continue
        inv_d2 = 0.0
        delta_sum = 0.0
        for opp, best_of, score in games:
            exp_prob, jacobian = _conditional_series_stats(
                st.mu, opp.mu, opp.rd, best_of
            )
            g_eff = glicko_g(opp.rd) * jacobian
            inv_d2 += (GLICKO_Q**2) * (g_eff**2) * exp_prob * (1.0 - exp_prob)
            delta_sum += g_eff * (score - exp_prob)
        denom = 1.0 / (st.rd**2) + inv_d2
        new_mu = st.mu + (GLICKO_Q / denom) * delta_sum
        new_rd = max(RD_MIN, min(RD_MAX, math.sqrt(1.0 / denom)))
        updated[team] = RatingState(new_mu, new_rd, st.sigma)

    states.update(updated)


def _glicko2_new_sigma(phi: float, sigma: float, delta: float, v: float) -> float:
    a = math.log(sigma**2)
    tau2 = GLICKO2_TAU**2

    def f(x: float) -> float:
        ex = math.exp(x)
        num = ex * (delta**2 - phi**2 - v - ex)
        den = 2.0 * ((phi**2 + v + ex) ** 2)
        return num / den - (x - a) / tau2

    low = a
    if delta**2 > phi**2 + v:
        high = math.log(delta**2 - phi**2 - v)
    else:
        k = 1
        while f(a - k * GLICKO2_TAU) < 0.0:
            k += 1
        high = a - k * GLICKO2_TAU

    f_low = f(low)
    f_high = f(high)
    for _ in range(100):
        if abs(high - low) <= GLICKO2_EPSILON:
            break
        c = low + (low - high) * f_low / (f_high - f_low)
        f_c = f(c)
        if f_c * f_high <= 0.0:
            low = high
            f_low = f_high
        else:
            f_low /= 2.0
        high = c
        f_high = f_c
    return math.exp(low / 2.0)


def update_glicko2_period(
    states: dict[str, RatingState],
    period_matches: list[Match],
) -> None:
    by_team: dict[str, list[tuple[RatingState, int, float]]] = defaultdict(list)
    for match in period_matches:
        outcome_a = 1.0 if match.outcome else 0.0
        by_team[match.a].append((states[match.b], match.best_of, outcome_a))
        by_team[match.b].append((states[match.a], match.best_of, 1.0 - outcome_a))

    updated: dict[str, RatingState] = {}
    for team, games in by_team.items():
        st = states[team]
        if st.rd <= 0.0:
            updated[team] = RatingState(st.mu, st.rd, st.sigma)
            continue
        mu2 = (st.mu - 1500.0) / GLICKO2_SCALE
        phi = st.rd / GLICKO2_SCALE
        inv_v = 0.0
        score_sum = 0.0
        for opp, best_of, score in games:
            exp_prob, jacobian = _conditional_series_stats(
                st.mu, opp.mu, opp.rd, best_of
            )
            phi_opp = opp.rd / GLICKO2_SCALE
            g_phi = 1.0 / math.sqrt(1.0 + 3.0 * (phi_opp**2) / (math.pi**2))
            g_eff = g_phi * jacobian
            inv_v += (g_eff**2) * exp_prob * (1.0 - exp_prob)
            score_sum += g_eff * (score - exp_prob)
        if inv_v <= 0.0:
            updated[team] = RatingState(st.mu, st.rd, st.sigma)
            continue
        v = 1.0 / inv_v
        delta = v * score_sum
        new_sigma = _glicko2_new_sigma(phi, st.sigma, delta, v)
        phi_star = math.hypot(phi, new_sigma)
        new_phi = 1.0 / math.sqrt(1.0 / (phi_star**2) + inv_v)
        new_mu2 = mu2 + (new_phi**2) * score_sum
        new_mu = 1500.0 + GLICKO2_SCALE * new_mu2
        new_rd = max(RD_MIN, min(RD_MAX, GLICKO2_SCALE * new_phi))
        updated[team] = RatingState(new_mu, new_rd, new_sigma)

    states.update(updated)


def predict_vrs_with_form(
    event_rows: list[Match], scale: float, weight: float, cutoff: str
) -> Predictions:
    residuals: dict[str, float] = defaultdict(float)
    matches_played: Counter[str] = Counter()
    predictions: dict[Match, float] = {}
    if cutoff == "pre_stage":
        for _, stage_iter in groupby(
            sorted(event_rows, key=attrgetter("stage", "round")),
            key=attrgetter("stage"),
        ):
            stage_matches = list(stage_iter)
            # Predict the entire stage strictly from prior stages before updating.
            for match in stage_matches:
                chance = probability(match.gap, match.best_of, scale)
                form_a = residuals[match.a] / (
                    FORM_PRIOR_MATCHES + matches_played[match.a]
                )
                form_b = residuals[match.b] / (
                    FORM_PRIOR_MATCHES + matches_played[match.b]
                )
                predictions[match] = chance / (
                    chance + (1.0 - chance) * math.exp(weight * (form_b - form_a))
                )
            for match in stage_matches:
                chance = probability(match.gap, match.best_of, scale)
                residual = match.outcome - chance
                residuals[match.a] += residual
                residuals[match.b] -= residual
                matches_played.update((match.a, match.b))
    elif cutoff == "round_by_round":
        round_key = attrgetter("stage", "round")
        for _, round_iter in groupby(sorted(event_rows, key=round_key), key=round_key):
            round_matches = list(round_iter)
            expected = [
                (match, probability(match.gap, match.best_of, scale))
                for match in round_matches
            ]
            for match, chance in expected:
                form_a = residuals[match.a] / (
                    FORM_PRIOR_MATCHES + matches_played[match.a]
                )
                form_b = residuals[match.b] / (
                    FORM_PRIOR_MATCHES + matches_played[match.b]
                )
                predictions[match] = chance / (
                    chance + (1.0 - chance) * math.exp(weight * (form_b - form_a))
                )
            for match, chance in expected:
                residual = match.outcome - chance
                residuals[match.a] += residual
                residuals[match.b] -= residual
                matches_played.update((match.a, match.b))
    else:
        raise ValueError(f"Unknown cutoff: {cutoff}")
    return [(match, predictions[match]) for match in event_rows]


def predict_glicko(
    event_rows: list[Match],
    activity: dict[tuple[str, str], Activity],
    scale: float,
    rd_base: float,
    *,
    variant: str,
    cutoff: str,
    trace: list[dict] | None = None,
) -> Predictions:
    if variant not in ("glicko1", "glicko2"):
        raise ValueError(f"Unknown Glicko variant: {variant}")
    updater = update_glicko1_period if variant == "glicko1" else update_glicko2_period

    states: dict[str, RatingState] = {}
    for match in event_rows:
        for team in (match.a, match.b):
            if team not in states:
                act = activity[(match.event, team)]
                states[team] = RatingState(
                    mu=scale * act.live_vrs,
                    rd=initial_rd(act, rd_base),
                    sigma=GLICKO2_SIGMA_0,
                )

    predictions: dict[Match, float] = {}
    if cutoff == "pre_stage":
        for _, stage_iter in groupby(
            sorted(event_rows, key=attrgetter("stage", "round")),
            key=attrgetter("stage"),
        ):
            stage_matches = list(stage_iter)
            for match in stage_matches:
                sa, sb = states[match.a], states[match.b]
                p = glicko_series_probability(sa.mu, sa.rd, sb.mu, sb.rd, match.best_of)
                predictions[match] = p
                if trace is not None:
                    trace.append(
                        {
                            "event": match.event,
                            "stage": match.stage,
                            "round": match.round,
                            "best_of": match.best_of,
                            "team_a": match.a,
                            "team_b": match.b,
                            "winner": match.winner,
                            "vrs_live_prob_a": probability(
                                match.gap, match.best_of, scale
                            ),
                            "prob_a": p,
                            "pre_a": {
                                "mu": round(sa.mu, 2),
                                "rd": round(sa.rd, 2),
                                "sigma": round(sa.sigma, 5),
                            },
                            "pre_b": {
                                "mu": round(sb.mu, 2),
                                "rd": round(sb.rd, 2),
                                "sigma": round(sb.sigma, 5),
                            },
                        }
                    )
            # Update the completed stage as a single rating period before the next stage.
            updater(states, stage_matches)
    elif cutoff == "round_by_round":
        round_key = attrgetter("stage", "round")
        for _, round_iter in groupby(sorted(event_rows, key=round_key), key=round_key):
            round_matches = list(round_iter)
            round_traces: list[dict] = []
            for match in round_matches:
                sa, sb = states[match.a], states[match.b]
                p = glicko_series_probability(sa.mu, sa.rd, sb.mu, sb.rd, match.best_of)
                predictions[match] = p
                if trace is not None:
                    entry = {
                        "event": match.event,
                        "stage": match.stage,
                        "round": match.round,
                        "best_of": match.best_of,
                        "team_a": match.a,
                        "team_b": match.b,
                        "winner": match.winner,
                        "vrs_live_prob_a": probability(match.gap, match.best_of, scale),
                        "prob_a": p,
                        "pre_a": {
                            "mu": round(sa.mu, 2),
                            "rd": round(sa.rd, 2),
                            "sigma": round(sa.sigma, 5),
                        },
                        "pre_b": {
                            "mu": round(sb.mu, 2),
                            "rd": round(sb.rd, 2),
                            "sigma": round(sb.sigma, 5),
                        },
                    }
                    trace.append(entry)
                    round_traces.append(entry)
            updater(states, round_matches)
            if trace is not None:
                for entry in round_traces:
                    post_a = states[entry["team_a"]]
                    post_b = states[entry["team_b"]]
                    entry["post_a"] = {
                        "mu": round(post_a.mu, 2),
                        "rd": round(post_a.rd, 2),
                        "sigma": round(post_a.sigma, 5),
                    }
                    entry["post_b"] = {
                        "mu": round(post_b.mu, 2),
                        "rd": round(post_b.rd, 2),
                        "sigma": round(post_b.sigma, 5),
                    }
    else:
        raise ValueError(f"Unknown cutoff: {cutoff}")
    return [(match, predictions[match]) for match in event_rows]


def select_form_weight_for_cutoff(
    live_training: list[Match], tuning_folds: TuningFolds, cutoff: str
) -> float:
    if not tuning_folds:
        return FORM_WEIGHTS[0]
    scores = dict.fromkeys(FORM_WEIGHTS, 0.0)
    for earlier, validation in tuning_folds:
        scale = fit([m for m in live_training if m.event in earlier])
        val_rows = [m for m in live_training if m.event == validation]
        for weight in FORM_WEIGHTS:
            preds = predict_vrs_with_form(val_rows, scale, weight, cutoff)
            scores[weight] += mean(losses(m.outcome, p)[0] for m, p in preds)
    return min(scores, key=scores.__getitem__)


def select_rd_base(
    live_training: list[Match],
    activity: dict[tuple[str, str], Activity],
    tuning_folds: TuningFolds,
    *,
    variant: str,
    cutoff: str,
) -> float:
    if not tuning_folds:
        return DEFAULT_RD_BASE
    scores = dict.fromkeys(RD_BASE_GRID, 0.0)
    for earlier, validation in tuning_folds:
        scale = fit([m for m in live_training if m.event in earlier])
        val_rows = [m for m in live_training if m.event == validation]
        for rd_base in RD_BASE_GRID:
            preds = predict_glicko(
                val_rows, activity, scale, rd_base, variant=variant, cutoff=cutoff
            )
            scores[rd_base] += mean(losses(m.outcome, p)[0] for m, p in preds)
    return min(scores, key=scores.__getitem__)


def summarize_against(predictions: dict[str, Predictions], baseline_name: str) -> dict:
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
        baseline = by_model[baseline_name]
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


def build_rust_audit(
    live_preds: Predictions,
    activity: dict[tuple[str, str], Activity],
) -> dict:
    # Exclude budapest-2025 (21-day snapshot gap) from 30-day inactivity audit.
    first_match_seen: set[tuple[str, str]] = set()
    opening_entries: list[dict] = []
    excluded_events: set[str] = set()
    included_events: set[str] = set()
    for match, prob_a in sorted(
        live_preds,
        key=lambda item: (
            EVENTS[item[0].event][0],
            item[0].stage,
            item[0].round,
            item[0].a,
            item[0].b,
        ),
    ):
        for team, prob, won in (
            (match.a, prob_a, match.outcome),
            (match.b, 1.0 - prob_a, not match.outcome),
        ):
            key = (match.event, team)
            if key in first_match_seen:
                continue
            first_match_seen.add(key)
            act = activity[key]
            if act.snapshot_stale_days > 7:
                excluded_events.add(match.event)
                continue
            included_events.add(match.event)
            opening_entries.append(
                {
                    "event": match.event,
                    "stage": match.stage,
                    "round": match.round,
                    "team": team,
                    "opponent": match.b if team == match.a else match.a,
                    "won": won,
                    "vrs_live_prob": prob,
                    "matches_last_30d": act.matches_last_30d,
                    "days_idle_to_snapshot": act.days_idle_to_snapshot,
                    "days_idle_to_first_stage": act.days_idle_to_first_stage,
                }
            )

    def agg(items: list[dict]) -> dict:
        if not items:
            return {"n": 0}
        return {
            "n": len(items),
            "actual_win_rate": mean(int(x["won"]) for x in items),
            "expected_win_rate": mean(x["vrs_live_prob"] for x in items),
            "win_rate_diff": mean(int(x["won"]) - x["vrs_live_prob"] for x in items),
            "teams": [
                {
                    "event": x["event"],
                    "team": x["team"],
                    "opponent": x["opponent"],
                    "stage": x["stage"],
                    "won": x["won"],
                    "vrs_live_prob": round(x["vrs_live_prob"], 4),
                    "matches_last_30d": x["matches_last_30d"],
                    "days_idle_to_first_stage": x["days_idle_to_first_stage"],
                }
                for x in items
            ],
        }

    zero_30d = [x for x in opening_entries if x["matches_last_30d"] == 0]
    idle_30d_stage = [
        x
        for x in opening_entries
        if x["days_idle_to_first_stage"] is None or x["days_idle_to_first_stage"] >= 30
    ]
    active_30d = [x for x in opening_entries if x["matches_last_30d"] >= 1]
    return {
        "note": "Excludes events with snapshot_stale_days > 7; descriptive audit only, not tuned.",
        "excluded_events": sorted(excluded_events, key=lambda ev: EVENTS[ev][0]),
        "heldout_events_included": sorted(
            included_events, key=lambda ev: EVENTS[ev][0]
        ),
        "zero_matches_last_30d": agg(zero_30d),
        "idle_at_least_30d_to_first_stage": agg(idle_30d_stage),
        "active_at_least_1_match_30d": {
            "n": len(active_30d),
            "actual_win_rate": mean(int(x["won"]) for x in active_30d),
            "expected_win_rate": mean(x["vrs_live_prob"] for x in active_30d),
            "win_rate_diff": mean(
                int(x["won"]) - x["vrs_live_prob"] for x in active_30d
            ),
        },
    }


def build_team_volatility_audit(live_preds: Predictions) -> dict:
    by_team: dict[str, list[tuple[bool, float]]] = defaultdict(list)
    for match, prob_a in live_preds:
        by_team[match.a].append((match.outcome, prob_a))
        by_team[match.b].append((not match.outcome, 1.0 - prob_a))

    def team_row(team: str) -> dict:
        samples = by_team.get(team, [])
        n = len(samples)
        if n == 0:
            return {"team": team, "n": 0}
        brier = mean((int(y) - p) ** 2 for y, p in samples)
        exp_var = mean(p * (1.0 - p) for _, p in samples)
        return {
            "team": team,
            "n": n,
            "wins": sum(int(y) for y, _ in samples),
            "expected_wins": round(sum(p for _, p in samples), 2),
            "observed_brier": round(brier, 4),
            "expected_bernoulli_var": round(exp_var, 4),
            "brier_to_expected_ratio": round(brier / exp_var, 3) if exp_var > 0 else 0,
        }

    top_teams = [
        team
        for team, samples in sorted(
            by_team.items(), key=lambda kv: (-len(kv[1]), kv[0])
        )[:10]
    ]
    return {
        "note": "Descriptive audit on 297 held-out matches using calibrated_vrs_live. Ratio > 1 means more upset/residual variance than expected under perfect calibration; small n makes single-team ratios noisy.",
        "featured_teams": [team_row(team) for team in FEATURED_TEAMS],
        "most_played_teams": [team_row(team) for team in top_teams],
    }


def build_replay_cases(
    traces_g1: list[dict],
    traces_g2: list[dict],
    activity: dict[tuple[str, str], Activity],
) -> dict:
    g2_by_key = {
        (t["event"], t["stage"], t["round"], t["team_a"], t["team_b"]): t
        for t in traces_g2
    }
    candidates: dict[str, list[tuple[str, str]]] = {
        "inactive": [],
        "few_results": [],
        "active": [],
    }
    seen_pairs: set[tuple[str, str]] = set()
    for t in traces_g1:
        ev = t["event"]
        if ev == "budapest-2025":
            continue
        for team in (t["team_a"], t["team_b"]):
            key = (ev, team)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            act = activity[key]
            if act.matches_last_30d == 0:
                candidates["inactive"].append(key)
            elif 1 <= act.matches_last_30d <= 3:
                candidates["few_results"].append(key)
            elif act.matches_last_30d >= 8:
                candidates["active"].append(key)

    selected_keys = {
        "inactive": min(candidates["inactive"]),
        "few_results": min(candidates["few_results"]),
        "active": min(candidates["active"]),
    }

    replays = {}
    for label, (ev, team) in selected_keys.items():
        act = activity[(ev, team)]
        steps = []
        for t in traces_g1:
            if t["event"] != ev or team not in (t["team_a"], t["team_b"]):
                continue
            g2 = g2_by_key[
                (t["event"], t["stage"], t["round"], t["team_a"], t["team_b"])
            ]
            is_a = t["team_a"] == team
            vrs_p = t["vrs_live_prob_a"] if is_a else 1.0 - t["vrs_live_prob_a"]
            g1_p = t["prob_a"] if is_a else 1.0 - t["prob_a"]
            g2_p = g2["prob_a"] if is_a else 1.0 - g2["prob_a"]
            steps.append(
                {
                    "stage": t["stage"],
                    "round": t["round"],
                    "best_of": t["best_of"],
                    "opponent": t["team_b"] if is_a else t["team_a"],
                    "won": t["winner"] == team,
                    "vrs_live_prob": round(vrs_p, 4),
                    "glicko1_prob": round(g1_p, 4),
                    "glicko2_prob": round(g2_p, 4),
                    "glicko1_shift": round(g1_p - vrs_p, 4),
                    "glicko2_shift": round(g2_p - vrs_p, 4),
                    "glicko1_pre": t["pre_a"] if is_a else t["pre_b"],
                    "glicko1_post": t["post_a"] if is_a else t["post_b"],
                    "glicko2_pre": g2["pre_a"] if is_a else g2["pre_b"],
                    "glicko2_post": g2["post_a"] if is_a else g2["post_b"],
                }
            )
        replays[label] = {
            "event": ev,
            "team": team,
            "live_vrs": act.live_vrs,
            "matches_last_30d": act.matches_last_30d,
            "days_idle_to_snapshot": act.days_idle_to_snapshot,
            "days_idle_to_first_stage": act.days_idle_to_first_stage,
            "steps": steps,
        }
    return replays


def compare(majors: list[Match], activity: dict[tuple[str, str], Activity]) -> dict:
    live_majors = with_live_vrs(majors, activity)
    events = sorted({m.event for m in majors}, key=lambda ev: EVENTS[ev][0])

    by_cutoff: dict[str, dict] = {}
    heldout_live_preds: Predictions = []
    rbr_traces_g1: list[dict] = []
    rbr_traces_g2: list[dict] = []

    for cutoff in CUTOFFS:
        pooled: dict[str, Predictions] = defaultdict(list)
        folds = []
        for idx, event in enumerate(events):
            if event not in HOLDOUTS:
                continue
            train_events = events[:idx]
            tuning_folds: TuningFolds = [
                (train_events[:i], val) for i, val in enumerate(train_events) if i > 0
            ]
            inv_train = [m for m in majors if m.event in train_events]
            inv_test = [m for m in majors if m.event == event]
            live_train = [m for m in live_majors if m.event in train_events]
            live_test = [m for m in live_majors if m.event == event]

            inv_scale = fit(inv_train)
            live_scale = fit(live_train)
            form_weight = select_form_weight_for_cutoff(
                live_train, tuning_folds, cutoff
            )
            g1_rd = select_rd_base(
                live_train, activity, tuning_folds, variant="glicko1", cutoff=cutoff
            )
            g2_rd = select_rd_base(
                live_train, activity, tuning_folds, variant="glicko2", cutoff=cutoff
            )

            live_baseline = [
                (m, probability(m.gap, m.best_of, live_scale)) for m in live_test
            ]
            if cutoff == "round_by_round":
                heldout_live_preds.extend(live_baseline)

            g1_trace = rbr_traces_g1 if cutoff == "round_by_round" else None
            g2_trace = rbr_traces_g2 if cutoff == "round_by_round" else None

            predictions = {
                "calibrated_vrs_invitation": [
                    (m, probability(m.gap, m.best_of, inv_scale)) for m in inv_test
                ],
                "calibrated_vrs_live": live_baseline,
                "vrs_with_form_live": predict_vrs_with_form(
                    live_test, live_scale, form_weight, cutoff
                ),
                "glicko1": predict_glicko(
                    live_test,
                    activity,
                    live_scale,
                    g1_rd,
                    variant="glicko1",
                    cutoff=cutoff,
                    trace=g1_trace,
                ),
                "glicko2": predict_glicko(
                    live_test,
                    activity,
                    live_scale,
                    g2_rd,
                    variant="glicko2",
                    cutoff=cutoff,
                    trace=g2_trace,
                ),
            }
            for name, series in predictions.items():
                pooled[name].extend(series)

            folds.append(
                {
                    "event": event,
                    "training": train_events,
                    "tuning_folds": [
                        {"training": earlier, "validation": val}
                        for earlier, val in tuning_folds
                    ],
                    "snapshot_stale_days": activity[
                        (event, live_test[0].a)
                    ].snapshot_stale_days,
                    "vrs_scales": {
                        "invitation": inv_scale,
                        "live": live_scale,
                    },
                    "selected": {
                        "form_weight": form_weight,
                        "glicko1_rd_base": g1_rd,
                        "glicko2_rd_base": g2_rd,
                    },
                    "scores_vs_live": summarize_against(
                        predictions, "calibrated_vrs_live"
                    ),
                }
            )

        by_cutoff[cutoff] = {
            "folds": folds,
            "pooled_vs_live": summarize_against(pooled, "calibrated_vrs_live"),
            "pooled_vs_invitation": summarize_against(
                pooled, "calibrated_vrs_invitation"
            ),
        }

    return {
        "cutoffs": by_cutoff,
        "replay_cases_round_by_round": build_replay_cases(
            rbr_traces_g1, rbr_traces_g2, activity
        ),
        "rust_audit": build_rust_audit(heldout_live_preds, activity),
        "team_volatility_audit": build_team_volatility_audit(heldout_live_preds),
    }


def main() -> None:
    majors = load(SWISS_DATA)
    activity = load_activity(ACTIVITY_DATA)
    report = {
        "swiss_data_sha256": sha256(SWISS_DATA.read_bytes()).hexdigest(),
        "activity_data_sha256": sha256(ACTIVITY_DATA.read_bytes()).hexdigest(),
        **compare(majors, activity),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
