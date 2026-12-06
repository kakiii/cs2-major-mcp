from collections import Counter
from datetime import date

import pytest

from backtest import Match, backtest, load, probability
from benchmark_dynamic import (
    ACTIVITY_DATA,
    CUTOFFS,
    FEATURED_TEAMS,
    HOLDOUTS,
    SWISS_DATA,
    Activity,
    RatingState,
    compare,
    glicko_series_probability,
    initial_rd,
    load_activity,
    predict_glicko,
    predict_vrs_with_form,
    update_glicko1_period,
    update_glicko2_period,
)
from benchmark_ml import vrs_with_form
from build_dataset import EVENTS
from build_dynamic_history import (
    match_standing_row,
    parse_detail_matches,
    parse_major_rosters,
)


def _sample_activity(
    team: str,
    live_vrs: int,
    matches_30d: int,
    days_idle: int | None,
) -> Activity:
    return Activity(
        event="austin-2025",
        team=team,
        first_stage=1,
        first_stage_start_date=date(2025, 6, 3),
        snapshot_date=date(2025, 6, 2),
        snapshot_stale_days=1,
        invitation_vrs=live_vrs,
        live_vrs=live_vrs,
        roster_overlap=5,
        matches_last_30d=matches_30d,
        matches_6m=matches_30d,
        last_match_date="2025-05-20" if days_idle is not None else "",
        days_idle_to_snapshot=days_idle,
        days_idle_to_first_stage=(days_idle + 1) if days_idle is not None else None,
        detail_file="details/test.md",
    )


def test_committed_activity_csv_integrity_and_zero_leakage():
    majors = load(SWISS_DATA)
    activity = load_activity(ACTIVITY_DATA)
    assert len(activity) == 120
    assert Counter(ev for ev, _ in activity) == {
        "shanghai-2024": 24,
        "austin-2025": 32,
        "budapest-2025": 32,
        "cologne-2026": 32,
    }
    for row in majors:
        for team in (row.a, row.b):
            act = activity[(row.event, team)]
            major_start = date.fromisoformat(EVENTS[row.event][0])
            assert act.snapshot_date < major_start
            assert act.snapshot_date < act.first_stage_start_date
            assert act.roster_overlap >= 4
            if act.last_match_date:
                assert date.fromisoformat(act.last_match_date) <= act.snapshot_date
                assert act.days_idle_to_snapshot is not None
                assert act.days_idle_to_snapshot >= 0
    assert all(
        act.snapshot_stale_days == 21
        for (ev, _), act in activity.items()
        if ev == "budapest-2025"
    )


def test_glicko_matches_calibrated_vrs_at_zero_rd_and_attenuates_with_uncertainty():
    scale = 0.26
    for best_of in (1, 3):
        for vrs_a, vrs_b in ((1900, 1500), (1600, 1600), (1400, 1750)):
            want = probability(vrs_a - vrs_b, best_of, scale)
            got = glicko_series_probability(
                scale * vrs_a, 0.0, scale * vrs_b, 0.0, best_of
            )
            assert got == pytest.approx(want, abs=1e-12)

        fav_low_rd = glicko_series_probability(
            scale * 1900, 20.0, scale * 1500, 20.0, best_of
        )
        fav_high_rd = glicko_series_probability(
            scale * 1900, 150.0, scale * 1500, 150.0, best_of
        )
        assert 0.5 < fav_high_rd < fav_low_rd

        dog_low_rd = glicko_series_probability(
            scale * 1500, 20.0, scale * 1900, 20.0, best_of
        )
        dog_high_rd = glicko_series_probability(
            scale * 1500, 150.0, scale * 1900, 150.0, best_of
        )
        assert dog_low_rd < dog_high_rd < 0.5

        equal_p = glicko_series_probability(
            scale * 1600, 150.0, scale * 1600, 30.0, best_of
        )
        assert equal_p == pytest.approx(0.5, abs=1e-12)


def test_initial_rd_and_glicko1_update_direction():
    inactive = _sample_activity("a", 1600, matches_30d=0, days_idle=40)
    few = _sample_activity("b", 1600, matches_30d=2, days_idle=12)
    active = _sample_activity("c", 1600, matches_30d=12, days_idle=3)
    assert initial_rd(active, 50.0) < initial_rd(few, 50.0) < initial_rd(inactive, 50.0)

    states = {
        "a": RatingState(mu=500.0, rd=60.0),
        "b": RatingState(mu=500.0, rd=60.0),
    }
    m = Match("austin-2025", 1, 1, 1, "a", "b", "a", 0)
    update_glicko1_period(states, [m])
    assert states["a"].mu > 500.0
    assert states["b"].mu < 500.0
    assert states["a"].rd < 60.0
    assert states["b"].rd < 60.0

    # Exact BO3 Jacobian carries 2.25x Fisher info at 50/50, shrinking RD more than BO1.
    bo3_states = {
        "a": RatingState(mu=500.0, rd=60.0),
        "b": RatingState(mu=500.0, rd=60.0),
    }
    update_glicko1_period(bo3_states, [Match("austin-2025", 1, 1, 3, "a", "b", "a", 0)])
    assert bo3_states["a"].rd < states["a"].rd
    assert bo3_states["a"].mu > states["a"].mu


def test_glicko1_and_glicko2_match_glickman_worked_examples():
    # Glickman (1999, 2012) reference example:
    # Player (1500, RD=200, sigma=0.06) plays (1400,30)->W, (1550,100)->L, (1700,300)->L.
    matches = [
        Match("austin-2025", 1, 1, 1, "p", "o1", "p", 100),
        Match("austin-2025", 1, 1, 1, "p", "o2", "o2", -50),
        Match("austin-2025", 1, 1, 1, "p", "o3", "o3", -200),
    ]
    g1 = {
        "p": RatingState(1500.0, 200.0),
        "o1": RatingState(1400.0, 30.0),
        "o2": RatingState(1550.0, 100.0),
        "o3": RatingState(1700.0, 300.0),
    }
    update_glicko1_period(g1, matches)
    assert g1["p"].mu == pytest.approx(1464.06, abs=0.2)
    assert g1["p"].rd == pytest.approx(151.4, abs=0.2)

    g2 = {
        "p": RatingState(1500.0, 200.0, 0.06),
        "o1": RatingState(1400.0, 30.0, 0.06),
        "o2": RatingState(1550.0, 100.0, 0.06),
        "o3": RatingState(1700.0, 300.0, 0.06),
    }
    update_glicko2_period(g2, matches)
    assert g2["p"].mu == pytest.approx(1464.06, abs=0.05)
    assert g2["p"].rd == pytest.approx(151.52, abs=0.05)
    assert g2["p"].sigma == pytest.approx(0.05999, abs=1e-4)


def test_team_order_symmetry_and_vrs_form_parity():
    for best_of in (1, 3):
        p_ab = glicko_series_probability(480.0, 45.0, 410.0, 80.0, best_of)
        p_ba = glicko_series_probability(410.0, 80.0, 480.0, 45.0, best_of)
        assert p_ab + p_ba == pytest.approx(1.0, abs=1e-12)

    majors = load(SWISS_DATA)
    austin = [m for m in majors if m.event == "austin-2025"]
    assert predict_vrs_with_form(austin, 0.26, 1.0, "round_by_round") == vrs_with_form(
        austin, 0.26, 1.0
    )


def test_future_major_results_cannot_change_earlier_folds():
    majors = load(SWISS_DATA)
    activity = load_activity(ACTIVITY_DATA)
    base = compare(majors, activity)
    flipped_cologne = [
        Match(
            m.event,
            m.stage,
            m.round,
            m.best_of,
            m.a,
            m.b,
            m.b if m.winner == m.a else m.a,
            m.gap,
        )
        if m.event == "cologne-2026"
        else m
        for m in majors
    ]
    mutated = compare(flipped_cologne, activity)
    for cutoff in CUTOFFS:
        assert (
            base["cutoffs"][cutoff]["folds"][:2]
            == mutated["cutoffs"][cutoff]["folds"][:2]
        )


def test_cutoffs_have_zero_within_stage_and_within_round_leakage():
    act = {
        ("austin-2025", team): _sample_activity(team, vrs, 4, 10)
        for team, vrs in (("a", 1700), ("b", 1500), ("c", 1650), ("d", 1550))
    }
    base = [
        Match("austin-2025", 1, 1, 1, "a", "b", "a", 200),
        Match("austin-2025", 1, 1, 1, "c", "d", "c", 100),
        Match("austin-2025", 1, 2, 1, "a", "c", "a", 50),
        Match("austin-2025", 2, 1, 3, "a", "d", "a", 150),
    ]
    flipped_r1 = [
        Match("austin-2025", 1, 1, 1, "a", "b", "b", 200),
        Match("austin-2025", 1, 1, 1, "c", "d", "c", 100),
        Match("austin-2025", 1, 2, 1, "a", "c", "a", 50),
        Match("austin-2025", 2, 1, 3, "a", "d", "a", 150),
    ]

    for variant in ("glicko1", "glicko2"):
        p_pre = predict_glicko(
            base, act, 0.3, 50.0, variant=variant, cutoff="pre_stage"
        )
        p_pre_flip = predict_glicko(
            flipped_r1, act, 0.3, 50.0, variant=variant, cutoff="pre_stage"
        )
        # In pre_stage, flipping Stage 1 Round 1 must NOT alter Stage 1 Round 2,
        # but MUST alter Stage 2 Round 1.
        assert p_pre[2][1] == p_pre_flip[2][1]
        assert p_pre[3][1] != p_pre_flip[3][1]

        p_rbr = predict_glicko(
            base, act, 0.3, 50.0, variant=variant, cutoff="round_by_round"
        )
        p_rbr_flip = predict_glicko(
            flipped_r1, act, 0.3, 50.0, variant=variant, cutoff="round_by_round"
        )
        # In round_by_round, flipping match 0 in Round 1 must NOT alter match 1 in Round 1,
        # but MUST alter Stage 1 Round 2.
        assert p_rbr[1][1] == p_rbr_flip[1][1]
        assert p_rbr[2][1] != p_rbr_flip[2][1]

    f_pre = predict_vrs_with_form(base, 0.3, 1.0, "pre_stage")
    f_pre_flip = predict_vrs_with_form(flipped_r1, 0.3, 1.0, "pre_stage")
    assert f_pre[2][1] == f_pre_flip[2][1]
    assert f_pre[3][1] != f_pre_flip[3][1]


def test_benchmark_reproduces_invitation_baseline_and_audits():
    majors = load(SWISS_DATA)
    activity = load_activity(ACTIVITY_DATA)
    reference = backtest(majors, forward=True)
    report = compare(majors, activity)
    report_again = compare(majors, activity)
    assert report == report_again

    for cutoff in CUTOFFS:
        section = report["cutoffs"][cutoff]
        assert [fold["event"] for fold in section["folds"]] == list(HOLDOUTS)
        for fold, orig in zip(section["folds"], reference["folds"], strict=True):
            assert (
                fold["vrs_scales"]["invitation"]
                == orig["models"]["shared"]["scales"][1]
            )
            inv_overall = fold["scores_vs_live"]["overall"]["calibrated_vrs_invitation"]
            assert inv_overall["n"] == 99
            assert inv_overall["log_loss"] == pytest.approx(
                orig["models"]["shared"]["log_loss"], abs=1e-12
            )
            assert inv_overall["brier"] == pytest.approx(
                orig["models"]["shared"]["brier"], abs=1e-12
            )
        for group in ("overall", "bo1", "bo3"):
            inv_pooled = section["pooled_vs_invitation"][group][
                "calibrated_vrs_invitation"
            ]
            ref_pooled = reference["pooled"]["shared"][group]
            assert inv_pooled["n"] == ref_pooled["n"]
            assert inv_pooled["log_loss"] == pytest.approx(
                ref_pooled["log_loss"], abs=1e-12
            )
            assert inv_pooled["brier"] == pytest.approx(ref_pooled["brier"], abs=1e-12)

    assert set(report["replay_cases_round_by_round"]) == {
        "inactive",
        "few_results",
        "active",
    }
    assert report["rust_audit"]["excluded_events"] == ["budapest-2025"]
    assert [
        row["team"] for row in report["team_volatility_audit"]["featured_teams"]
    ] == list(FEATURED_TEAMS)


def test_builder_parsers_handle_dnp_standins_and_reject_future_dates():
    wikitext = """==Participants==
{{TeamCard
|team=FaZe Clan
|p1=rain
|p2=broky|p2dnp=true
|p3=karrigan
|p4=frozen
|p5=EliGE
|s1=s1mple|s1result=true
}}
"""
    assert parse_major_rosters(wikitext) == {
        "faze": frozenset({"rain", "karrigan", "frozen", "elige", "s1mple"})
    }

    bad_detail = "| Match Played | Match ID | Date | Opponent | W/L |\n| 1 | 99 | 2025-06-03 | MOUZ | W | 1.000 |\n"
    with pytest.raises(ValueError, match="post-snapshot match date"):
        parse_detail_matches(bad_detail, date(2025, 6, 2))

    with pytest.raises(ValueError, match="table header"):
        parse_detail_matches("no table here", date(2025, 6, 2))

    standings = [
        {
            "standing": 10,
            "points": 1609,
            "raw_team": "FaZe",
            "team": "faze",
            "roster": frozenset({"elige", "frozen", "karrigan", "s1mple", "skullz"}),
            "detail_file": "a.md",
        },
        {
            "standing": 110,
            "points": 760,
            "raw_team": "FaZe",
            "team": "faze",
            "roster": frozenset({"broky", "frozen", "karrigan", "rain", "ropz"}),
            "detail_file": "b.md",
        },
    ]
    matched, overlap = match_standing_row(
        "austin-2025",
        "faze",
        standings,
        {"faze": frozenset({"rain", "karrigan", "frozen", "elige", "s1mple"})},
    )
    assert matched["standing"] == 10
    assert overlap == 4

    with pytest.raises(
        ValueError, match="missing verified Liquipedia participant roster"
    ):
        match_standing_row("austin-2025", "faze", standings, {})
