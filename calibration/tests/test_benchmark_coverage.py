from collections import Counter

import pytest
from mwparserfromhell import parse

from backtest import backtest, load
from benchmark_coverage import HOLDOUTS, MAJOR_DATA, compare
from build_coverage import (
    DATA_FILE,
    coverage_result,
    opening_rosters,
    ratings_for_rosters,
    substitute_pairs,
)
from build_dataset import series_result


def test_forfeit_has_an_administrative_winner_only_when_explicit():
    (match,) = parse("""{{Match
|opponent1={{TeamOpponent|faze|score=FF}}
|opponent2={{TeamOpponent|wildcard|score=W}}
}}""").filter_templates(recursive=False)
    assert coverage_result(match) == (None, "faze", "wildcard", "wildcard")
    with pytest.raises(ValueError):
        series_result(match)

    (incomplete,) = parse("""{{Match
|opponent1={{TeamOpponent|faze}}
|opponent2={{TeamOpponent|wildcard}}
}}""").filter_templates(recursive=False)
    with pytest.raises(ValueError, match="Unexpected series score"):
        coverage_result(incomplete)


def test_vrs_join_requires_one_exact_five_player_row():
    roster = {"the mongolz": frozenset({"b", "c", "d", "e", "techno"})}
    wrong = "| 1 | 2000 | The MongolZ | a, b, c, d, e |\n"
    exact = "| 2 | 1200 | The MongolZ | b, c, d, e, Techno4K |\n"
    assert ratings_for_rosters(wrong + exact, roster) == {"the mongolz": 1200}
    assert ratings_for_rosters(wrong, roster) == {}
    assert ratings_for_rosters(exact + exact, roster) == {}


def test_opening_roster_uses_the_astana_stand_in():
    markup = parse("""==Participants==
{{TeamCard|team=paiN Gaming|p1=biguzera|p2=nqz|p3=snow|p4=dav1deuS|p5=dgt}}
""")
    assert opening_rosters(markup, "astana-2025") == {
        "pain": frozenset({"biguzera", "nqz", "snow", "dav1deus", "rikz"})
    }


def test_substitution_is_read_from_the_match_opponent():
    markup = parse("""{{Match
|opponent1={{TeamOpponent|aurora}}
|opponent2={{TeamOpponent|astralis
|substitutes={{PlayerSubstitutions|{{Substitution|in=ruggah|out=dev1ce}}}}
}}
}}""")
    assert substitute_pairs(markup) == {frozenset({"aurora", "astralis"})}


def test_pinned_sample_and_matched_test_folds():
    majors, external = load(MAJOR_DATA), load(DATA_FILE)
    assert Counter(row.event for row in external) == {
        "astana-2025": 17,
        "masters-bucharest-2025": 22,
        "bucharest-2026": 10,
    }
    assert all(
        row.best_of == 3 and not {row.a, row.b} & {"voca", "wildcard"}
        for row in external
    )
    assert all(
        {row.a, row.b} != {"aurora", "astralis"}
        for row in external
        if row.event == "masters-bucharest-2025"
    )

    reference = backtest(majors, forward=True)
    report = compare(majors, external)
    assert [fold["event"] for fold in report["folds"]] == list(HOLDOUTS)
    for fold, original, external_n in zip(
        report["folds"], reference["folds"], (17, 39, 49), strict=True
    ):
        assert sum(fold["non_major_training"].values()) == external_n
        assert (
            fold["vrs_scales"]["calibrated_vrs"]
            == original["models"]["shared"]["scales"][1]
        )
        overall = fold["scores"]["overall"]
        assert {score["n"] for score in overall.values()} == {99}
        for metric in ("log_loss", "brier"):
            assert (
                overall["calibrated_vrs"][metric]
                == original["models"]["shared"][metric]
            )
    for group in ("overall", "bo1", "bo3"):
        scores = report["pooled"][group]
        baseline = reference["pooled"]["shared"][group]
        assert {score["n"] for score in scores.values()} == {baseline["n"]}
        for metric in ("log_loss", "brier"):
            assert scores["calibrated_vrs"][metric] == baseline[metric]
