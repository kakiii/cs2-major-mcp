"""Build the pinned non-Major BO3 sample for the VRS coverage pilot."""

import argparse
import csv
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urlencode

from mwparserfromhell import parse

from build_dataset import (
    FIELDS,
    VRS_BASE,
    VRS_COMMIT,
    WIKI,
    get,
    get_template,
    parse_matches,
    series_result,
    team_key,
    vrs_path,
)

DATA_FILE = Path(__file__).resolve().parent.parent / "data/non_major_swiss.csv"


@dataclass(frozen=True)
class Event:
    starts: str
    ends: str
    snapshot: str
    revision: int


EXTERNAL_EVENTS = {
    "astana-2025": Event("2025-05-10", "2025-05-14", "2025_05_05", 3474965),
    "masters-bucharest-2025": Event("2025-10-26", "2025-10-30", "2025_10_06", 3411909),
    "bucharest-2026": Event("2026-04-04", "2026-04-08", "2026_03_02", 3418406),
}
EXCLUDED_TEAMS = {"bucharest-2026": {"voca", "wildcard"}}
TEAM_ALIASES = {
    "aurora gaming": "aurora",
    "bc.game esports": "bc.game",
    "betboom team": "betboom",
    "fut esports": "fut",
    "g2 esports": "g2",
    "inner circle esports": "inner circle",
    "team liquid": "liquid",
    "team spirit": "spirit",
    "team voca": "voca",
}
PLAYER_ALIASES = {
    "dev1ce": "device",
    "martinez": "martinezsa",
    "techno4k": "techno",
}


def entrant_key(name: str) -> str:
    name = team_key(name)
    return TEAM_ALIASES.get(name, name)


def player_keys(names: list[str]) -> frozenset[str]:
    keys = [name.strip().casefold() for name in names]
    return frozenset(PLAYER_ALIASES.get(key, key) for key in keys if key)


def opening_rosters(markup, event_name: str) -> dict[str, frozenset[str]]:
    participants = next(
        section
        for section in markup.get_sections(levels=[2], include_lead=False)
        if str(section.nodes[0].title).strip() == "Participants"
    )
    cards = participants.filter_templates(matches=lambda t: t.name.matches("TeamCard"))
    if cards:
        rosters = {
            entrant_key(card.get("team").value.strip()): player_keys(
                [card.get(f"p{i}").value.strip() for i in range(1, 6)]
            )
            for card in cards
        }
    else:
        rosters = {}
        for opponent in participants.ifilter_templates(
            matches=lambda t: t.name.matches("Opponent") and t.has("players")
        ):
            people = get_template(opponent, "players", "Persons")
            players = [
                person.get(1).value.strip()
                for param in people.params
                if not param.showkey
                for person in param.value.ifilter_templates(
                    recursive=False, matches=lambda t: t.name.matches("Person")
                )
                if not person.has("role") or person.get("role").value.strip() != "coach"
            ]
            rosters[entrant_key(opponent.get(1).value.strip())] = player_keys(players)
    if event_name == "astana-2025":
        # The pinned participant notes identify rikz as paiN's opening stand-in.
        rosters["pain"] = (rosters["pain"] - {"dgt"}) | {"rikz"}
    return rosters


def ratings_for_rosters(
    markdown: str, rosters: dict[str, frozenset[str]]
) -> dict[str, int]:
    candidates: dict[str, list[int]] = defaultdict(list)
    for row in markdown.splitlines():
        fields = [part.strip() for part in row.split("|")]
        if len(fields) < 5 or not fields[1].isdigit() or not fields[2].isdigit():
            continue
        team = entrant_key(fields[3])
        players = rosters.get(team, frozenset())
        if len(players) == 5 and players == player_keys(fields[4].split(",")):
            candidates[team].append(int(fields[2]))
    return {team: points[0] for team, points in candidates.items() if len(points) == 1}


def coverage_result(match):
    opponents = [
        get_template(match, field, "TeamOpponent")
        for field in ("opponent1", "opponent2")
    ]
    scores = [
        opponent.get("score").value.strip() if opponent.has("score") else ""
        for opponent in opponents
    ]
    if "FF" not in scores and "W" not in scores:
        return series_result(match)
    if set(scores) != {"FF", "W"}:
        raise ValueError(f"Invalid administrative result: {opponents}")
    a, b = [team_key(opponent.get(1).value.strip()) for opponent in opponents]
    return None, a, b, (a, b)[scores.index("W")]


def substitute_pairs(group_stage) -> set[frozenset[str]]:
    pairs = set()
    for match in group_stage.ifilter_templates(
        matches=lambda t: t.name.matches("Match")
    ):
        opponents = [
            get_template(match, field, "TeamOpponent")
            for field in ("opponent1", "opponent2")
        ]
        if any(
            opponent.has("substitutes", ignore_empty=True) for opponent in opponents
        ):
            pairs.add(
                frozenset(
                    team_key(opponent.get(1).value.strip()) for opponent in opponents
                )
            )
    return pairs


def build(wiki: dict, rankings: dict[str, str]) -> tuple[str, dict]:
    revisions = {
        revision["revid"]: revision["slots"]["main"]["content"]
        for page in wiki["query"]["pages"]
        for revision in page["revisions"]
    }
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(FIELDS)
    audit = {}
    for name, event in EXTERNAL_EVENTS.items():
        if date.fromisoformat(event.snapshot.replace("_", "-")) >= date.fromisoformat(
            event.starts
        ):
            raise ValueError(f"{name}: expected a pre-event VRS snapshot")
        markup = parse(revisions[event.revision])
        group_stage = next(
            section
            for section in markup.get_sections(levels=[3], include_lead=False)
            if str(section.nodes[0].title).strip()
            in {"Group Stage", "{{Stage|Group Stage}}"}
        )
        matches = parse_matches(str(group_stage), result_for=coverage_result)
        changed_lineups = substitute_pairs(group_stage)
        rosters = opening_rosters(markup, name)
        ratings = ratings_for_rosters(rankings[event.snapshot], rosters)
        known_excluded = EXCLUDED_TEAMS.get(name, set())
        forfeits, agreed_drops, roster_drops, substitutions = [], [], [], []
        eligible = 0
        for rd, best_of, a, b, winner in matches:
            if best_of is None:
                forfeits.append([rd, a, b])
            elif best_of != 3:
                raise ValueError(f"{name}: expected a BO3 series, got {a} vs {b}")
            elif known_excluded.intersection((a, b)):
                agreed_drops.append([rd, a, b])
            elif frozenset((a, b)) in changed_lineups:
                substitutions.append([rd, a, b])
            elif a not in ratings or b not in ratings:
                roster_drops.append([rd, a, b])
            else:
                writer.writerow(
                    (
                        name,
                        1,
                        rd,
                        best_of,
                        a,
                        b,
                        winner,
                        ratings[a],
                        ratings[b],
                        event.revision,
                        event.snapshot,
                    )
                )
                eligible += 1
        entrants = {team for _, _, a, b, _ in matches for team in (a, b)}
        audit[name] = {
            "source_revision": event.revision,
            "vrs_snapshot": event.snapshot,
            "vrs_commit": VRS_COMMIT,
            "roster_source": f"https://liquipedia.net/counterstrike/Special:PermanentLink/{event.revision}#Participants",
            "scheduled": len(matches),
            "eligible": eligible,
            "forfeits": forfeits,
            "agreed_exclusions": agreed_drops,
            "roster_exclusions": roster_drops,
            "substitution_exclusions": substitutions,
            "verified_rosters": {
                team: {
                    "opening_five": sorted(rosters[team]),
                    "vrs_points": ratings[team],
                }
                for team in sorted(entrants & ratings.keys())
            },
            "unmatched_rosters": {
                team: sorted(rosters.get(team, ()))
                for team in sorted(entrants - ratings.keys())
            },
        }
    return output.getvalue(), audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, help="Use these pinned source files if present."
    )
    parser.add_argument("--output", type=Path, default=DATA_FILE)
    args = parser.parse_args()
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)

    def cached(name: str, url: str) -> bytes:
        path = args.cache / name if args.cache else None
        if path and path.is_file():
            return path.read_bytes()
        data = get(url)
        if path:
            path.write_bytes(data)
        return data

    query = urlencode(
        {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "prop": "revisions",
            "revids": "|".join(
                str(event.revision) for event in EXTERNAL_EVENTS.values()
            ),
            "rvprop": "ids|content",
            "rvslots": "main",
        }
    )
    wiki = json.loads(cached("non-major-wikitext.json", WIKI + "?" + query))
    rankings = {
        event.snapshot: cached(
            event.snapshot + ".md",
            VRS_BASE + VRS_COMMIT + "/" + vrs_path(event.snapshot),
        ).decode()
        for event in EXTERNAL_EVENTS.values()
    }
    data, audit = build(wiki, rankings)
    args.output.write_bytes(data.encode())
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
