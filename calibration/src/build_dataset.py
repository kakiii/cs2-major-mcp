"""Rebuild the factual Swiss results/VRS CSV from pinned source revisions."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlencode
from urllib.request import Request, urlopen

if TYPE_CHECKING:
    from mwparserfromhell.nodes import Template

VRS_COMMIT = "f8c55f250fdef796d708aa32814587932154fa04"
VRS_BASE = (
    "https://raw.githubusercontent.com/ValveSoftware/counter-strike_regional_standings/"
)
WIKI = "https://liquipedia.net/counterstrike/api.php"
EVENTS = {
    # Date of first Swiss match, pre-event monthly VRS snapshot, stage revisions.
    "shanghai-2024": ("2024-11-30", "2024_11_06", (3012581, 3013677)),
    "austin-2025": ("2025-06-03", "2025_05_05", (3147837, 3147516, 3151532)),
    "budapest-2025": ("2025-11-24", "2025_11_03", (3296139, 3299146, 3301671)),
    "cologne-2026": ("2026-06-02", "2026_05_04", (3413160, 3413161, 3413157)),
}
ALIASES = {
    "c9": "cloud9",
    "col": "complexity",
    "fnc": "fnatic",
    "fq": "flyquest",
    "gl": "gamerlegion",
    "imp": "imperial",
    "imperial esports": "imperial",
    "lvg": "lynn vision",
    "gaimin": "gaimin gladiators",
    "navi": "natus vincere",
    "huns": "the huns",
    "mongolz": "the mongolz",
    "pain gaming": "pain",
    "tl": "liquid",
    "vit": "vitality",
    "vp": "virtus.pro",
    "faze clan": "faze",
    "thunderdownunder": "thunder downunder",
    "nip": "ninjas in pyjamas",
}
FIELDS = (
    "event",
    "stage",
    "round",
    "best_of",
    "team_a",
    "team_b",
    "winner",
    "vrs_a",
    "vrs_b",
    "source_revision",
    "vrs_date",
)
ROUND_TITLE = re.compile(r"Round ([1-5]) (?:High |Mid |Low )?Matches")
SCORE = re.compile(r"(?:o\d+)?t([12])(?:ct|t)")


def get(url):
    request = Request(
        url,
        headers={
            "User-Agent": "cs2-major-mcp/0.1 (contact: https://github.com/kakiii/cs2-major-mcp/issues)",
            "Accept-Encoding": "gzip",
        },
    )
    with urlopen(request, timeout=30) as response:
        data = response.read()
        return (
            gzip.decompress(data)
            if response.headers.get("Content-Encoding") == "gzip"
            else data
        )


def team_key(name):
    name = " ".join(name.lower().split())
    return ALIASES.get(name, name)


def vrs_path(snapshot):
    return f"invitation/{snapshot[:4]}/standings_global_{snapshot}.md"


def ratings_from_markdown(markdown):
    values = {}
    for row in markdown.splitlines():
        fields = [p.strip() for p in row.split("|")]
        if len(fields) >= 5 and fields[1].isdigit() and fields[2].isdigit():
            # Valve can assign one org label to multiple historical rosters;
            # keep the highest-ranked row, not whichever happens to come last.
            values.setdefault(team_key(fields[3]), int(fields[2]))
    if not values:
        raise ValueError("VRS has no rating rows")
    return values


def get_template(parent: Template, field: str, name: str) -> Template:
    if parent.has(field):
        templates = parent.get(field).value.filter_templates(recursive=False)
        if len(templates) == 1 and templates[0].name.matches(name):
            return templates[0]
    raise ValueError(f"{parent.name.strip()}: expected {name} in {field}")


def series_result(match: Template) -> tuple[int, str, str, str]:
    a, b = [
        team_key(get_template(match, field, "TeamOpponent").get(1).value.strip())
        for field in ("opponent1", "opponent2")
    ]
    maps = [
        get_template(match, field, "Map")
        for field in ("map1", "map2", "map3")
        if match.has(field)
    ]
    map_wins = [0, 0]
    for map_template in maps:
        scores = set()
        totals = [0, 0]
        for param in map_template.params:
            field = param.name.strip()
            score = SCORE.fullmatch(field)
            if score is None:
                continue
            value = param.value.strip_code().strip()
            if field in scores or not value.isdecimal():
                raise ValueError(f"Invalid map score: {a} vs {b}: {field}={value!r}")
            scores.add(field)
            totals[int(score[1]) - 1] += int(value)
        if not scores:
            finished = (
                map_template.get("finished").value.strip()
                if map_template.has("finished")
                else ""
            )
            if map_template.has("map") and (
                finished == "skip"
                or (not finished and not map_template.has("map", ignore_empty=True))
            ):
                continue
            raise ValueError(f"Missing map score: {a} vs {b}")
        if totals[0] == totals[1]:
            raise ValueError(f"Invalid map score: {a} vs {b}: {totals}")
        map_wins[int(totals[1] > totals[0])] += 1
    best_of = len(maps)
    if best_of not in (1, 3) or max(map_wins) != (best_of + 1) // 2:
        raise ValueError(f"Unexpected series score: {a} vs {b}: {map_wins}")
    return best_of, a, b, a if map_wins[0] > map_wins[1] else b


def parse_matches(wikitext, *, result_for=series_result):
    from mwparserfromhell import parse

    markup = parse(wikitext)
    rounds = Counter()
    participants = set()
    prior_round = 0
    records = {}
    wins, losses = Counter(), Counter()
    teams, seen_pairs, matches = set(), set(), []
    for group in markup.ifilter_templates(
        matches=lambda template: template.name.matches("Matchlist")
    ):
        title = group.get("title").value.strip() if group.has("title") else ""
        round_title = ROUND_TITLE.fullmatch(title)
        if round_title is None:
            continue
        rd = int(round_title[1])
        if rd != prior_round:
            if rd != prior_round + 1:
                raise ValueError(f"Swiss rounds out of order: {rd}")
            participants.clear()
            records = {t: (wins[t], losses[t]) for t in teams}
            prior_round = rd
        group_matches = (
            match
            for param in group.params
            if not param.showkey
            for match in param.value.ifilter_templates(
                recursive=False, matches=lambda template: template.name.matches("Match")
            )
        )
        for match in group_matches:
            best_of, a, b, winner = result_for(match)
            pair = frozenset((a, b))
            if len(pair) != 2 or pair in seen_pairs:
                raise ValueError(f"Invalid or repeated pairing: {a} vs {b}")
            if participants & pair:
                raise ValueError(f"Team appears twice in round {rd}: {a} vs {b}")
            a_record, b_record = (records.get(t, (0, 0)) for t in (a, b))
            if a_record != b_record or max(a_record) >= 3:
                raise ValueError(f"Invalid pre-match records in round {rd}: {a} vs {b}")
            participants.update(pair)
            seen_pairs.add(pair)
            loser = b if winner == a else a
            rounds[rd] += 1
            wins[winner] += 1
            losses[loser] += 1
            teams.update(pair)
            matches.append((rd, best_of, a, b, winner))
    if (
        rounds != {1: 8, 2: 8, 3: 8, 4: 6, 5: 3}
        or len(teams) != 16
        or sum(wins[t] == 3 for t in teams) != 8
        or sum(wins[t] == 3 and losses[t] == 0 for t in teams) != 2
        or sum(losses[t] == 3 and wins[t] == 0 for t in teams) != 2
        or any(max(wins[t], losses[t]) != 3 for t in teams)
    ):
        raise ValueError(f"Invalid completed Swiss stage: round counts {rounds}")
    return matches


def build(wiki, rankings):
    pages = {}
    for page in wiki["query"]["pages"]:
        for rev in page["revisions"]:
            pages[rev["revid"]] = rev["slots"]["main"]["content"]
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)
    for event, (start, snapshot, revisions) in EVENTS.items():
        if date.fromisoformat(snapshot.replace("_", "-")) >= date.fromisoformat(start):
            raise ValueError(f"{event}: expected a pre-event snapshot")
        ranking = ratings_from_markdown(rankings[snapshot])
        for stage, rev in enumerate(revisions, 1):
            matches = parse_matches(pages[rev])
            for rd, bo, a, b, winner in matches:
                if a not in ranking or b not in ranking:
                    raise ValueError(
                        f"{event}: missing rating: {[(team, ranking.get(team)) for team in (a, b)]}"
                    )
                writer.writerow(
                    (
                        event,
                        stage,
                        rd,
                        bo,
                        a,
                        b,
                        winner,
                        ranking[a],
                        ranking[b],
                        rev,
                        snapshot,
                    )
                )
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, help="Read/write pinned source files in this directory."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data/swiss.csv",
    )
    args = parser.parse_args()
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)

    def cached(name, url):
        path = args.cache / name if args.cache else None
        if path and path.is_file():
            return path.read_bytes()
        data = get(url)
        if path:
            path.write_bytes(data)
        return data

    revisions = "|".join(str(r) for _, _, revs in EVENTS.values() for r in revs)
    qs = urlencode(
        {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "prop": "revisions",
            "revids": revisions,
            "rvprop": "ids|content",
            "rvslots": "main",
        }
    )
    wiki = json.loads(cached("wikitext.json", WIKI + "?" + qs))
    rankings = {
        snapshot: cached(
            snapshot + ".md", VRS_BASE + VRS_COMMIT + "/" + vrs_path(snapshot)
        ).decode()
        for _, snapshot, _ in EVENTS.values()
    }
    data = build(wiki, rankings)
    args.output.write_bytes(data.encode())


if __name__ == "__main__":
    main()
