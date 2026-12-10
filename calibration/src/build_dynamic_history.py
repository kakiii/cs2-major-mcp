"""Build pinned pre-Major Valve live VRS and activity metadata for dynamic rating tests."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlencode

from mwparserfromhell import parse

from build_coverage import entrant_key, player_keys
from build_dataset import (
    EVENTS,
    ROUND_TITLE,
    VRS_BASE,
    VRS_COMMIT,
    WIKI,
    get,
    get_template,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_FILE = DATA_DIR / "pre_major_activity.csv"
SWISS_DATA = DATA_DIR / "swiss.csv"

# Latest Valve live snapshot strictly before each Major start date at VRS_COMMIT.
LIVE_SNAPSHOTS = {
    "shanghai-2024": "2024_11_25",
    "austin-2025": "2025_06_02",
    "budapest-2025": "2025_11_03",
    "cologne-2026": "2026_06_01",
}

# Pinned Liquipedia main event revisions providing the Participants TeamCard rosters.
MAIN_PAGE_REVISIONS = {
    "shanghai-2024": 3464519,
    "austin-2025": 3464510,
    "budapest-2025": 3447756,
    "cologne-2026": 3473592,
}

FIELDS = (
    "event",
    "team",
    "first_stage",
    "first_stage_start_date",
    "snapshot_date",
    "snapshot_stale_days",
    "invitation_vrs",
    "live_vrs",
    "roster_overlap",
    "matches_last_30d",
    "matches_6m",
    "last_match_date",
    "days_idle_to_snapshot",
    "days_idle_to_first_stage",
    "detail_file",
)

DETAILS_LINK = re.compile(r"\[details\]\(([^)]+)\)")
MATCH_DATE = re.compile(r"([A-Z][a-z]+ \d{1,2}, \d{4})")
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


EXTRA_TEAM_ALIASES = {
    "9z team": "9z",
    "complexity gaming": "complexity",
    "furia esports": "furia",
    "lynn vision gaming": "lynn vision",
    "nemiga gaming": "nemiga",
    "sharks esports": "sharks",
    "sinners esports": "sinners",
    "team falcons": "falcons",
    "team vitality": "vitality",
    "the huns esports": "the huns",
}


def major_team_key(name: str) -> str:
    key = entrant_key(name)
    return EXTRA_TEAM_ALIASES.get(key, key)


def parse_major_rosters(wikitext: str) -> dict[str, frozenset[str]]:
    markup = parse(wikitext)
    participants = next(
        section
        for section in markup.get_sections(levels=[2], include_lead=False)
        if str(section.nodes[0].title).strip() == "Participants"
    )
    cards = participants.filter_templates(matches=lambda t: t.name.matches("TeamCard"))
    rosters: dict[str, frozenset[str]] = {}
    if cards:
        for card in cards:
            if not card.has("team"):
                continue
            name = major_team_key(card.get("team").value.strip())
            players: list[str] = []
            for i in range(1, 6):
                if (
                    card.has(f"p{i}dnp")
                    and card.get(f"p{i}dnp").value.strip().lower() == "true"
                ):
                    continue
                if card.has(f"p{i}"):
                    val = card.get(f"p{i}").value.strip()
                    if val:
                        players.append(val)
            for i in range(1, 4):
                if (
                    card.has(f"s{i}")
                    and card.has(f"s{i}result")
                    and card.get(f"s{i}result").value.strip().lower() == "true"
                ):
                    val = card.get(f"s{i}").value.strip()
                    if val:
                        players.append(val)
            rosters[name] = player_keys(players)
        return rosters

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
            if (
                (not person.has("role") or person.get("role").value.strip() != "coach")
                and (
                    not person.has("dnp")
                    or person.get("dnp").value.strip().lower() != "true"
                )
            )
        ]
        rosters[major_team_key(opponent.get(1).value.strip())] = player_keys(players)
    return rosters


def live_standings_path(snapshot: str) -> str:
    return f"live/{snapshot[:4]}/standings_global_{snapshot}.md"


def parse_live_standings(markdown: str) -> list[dict]:
    rows = []
    for line in markdown.splitlines():
        fields = [part.strip() for part in line.split("|")]
        if len(fields) < 6 or not fields[1].isdigit() or not fields[2].isdigit():
            continue
        link = DETAILS_LINK.search(fields[5])
        if link is None:
            raise ValueError(f"Missing details link in standings row: {line!r}")
        raw_players = [p.strip() for p in fields[4].split(",") if p.strip()]
        rows.append(
            {
                "standing": int(fields[1]),
                "points": int(fields[2]),
                "raw_team": fields[3],
                "team": major_team_key(fields[3]),
                "roster": player_keys(raw_players),
                "detail_file": link.group(1),
            }
        )
    if not rows:
        raise ValueError("Live standings markdown has no rating rows")
    return rows


def parse_stage_start_date(wikitext: str) -> date:
    markup = parse(wikitext)
    dates: list[date] = []
    for group in markup.ifilter_templates(
        matches=lambda t: t.name.matches("Matchlist")
    ):
        title = group.get("title").value.strip() if group.has("title") else ""
        if ROUND_TITLE.fullmatch(title) is None:
            continue
        for param in group.params:
            if param.showkey:
                continue
            for match in param.value.ifilter_templates(
                recursive=False, matches=lambda t: t.name.matches("Match")
            ):
                if not match.has("date"):
                    continue
                raw = match.get("date").value.strip_code().strip()
                m = MATCH_DATE.search(raw)
                if m is not None:
                    dates.append(datetime.strptime(m.group(1), "%B %d, %Y").date())
    if not dates:
        raise ValueError("No match dates found in Swiss stage wikitext")
    return min(dates)


def parse_detail_matches(markdown: str, snapshot_day: date) -> tuple[int, int, str]:
    if not any(
        "| Match Played |" in line and "| Match ID |" in line and "| Date" in line
        for line in markdown.splitlines()
    ):
        raise ValueError("Detail file is missing the Valve match history table header")
    match_dates: dict[str, date] = {}
    for line in markdown.splitlines():
        fields = [part.strip() for part in line.split("|")]
        if (
            len(fields) < 6
            or not fields[1].isdigit()
            or not fields[2].isdigit()
            or not ISO_DATE.fullmatch(fields[3])
        ):
            continue
        match_id = fields[2]
        day = date.fromisoformat(fields[3])
        if day > snapshot_day:
            raise ValueError(
                f"Detail file contains post-snapshot match date {day} > {snapshot_day}"
            )
        match_dates[match_id] = day
    if not match_dates:
        return 0, 0, ""
    last_day = max(match_dates.values())
    recent_30d = sum((snapshot_day - day).days <= 30 for day in match_dates.values())
    return recent_30d, len(match_dates), last_day.isoformat()


def match_standing_row(
    event: str,
    team: str,
    standings: list[dict],
    event_rosters: dict[str, frozenset[str]],
) -> tuple[dict, int]:
    same_name = [row for row in standings if row["team"] == team]
    roster = event_rosters.get(team)
    if roster is None:
        raise ValueError(
            f"{event} / {team}: missing verified Liquipedia participant roster"
        )
    if same_name:
        ranked = sorted(
            same_name,
            key=lambda row: (-len(row["roster"] & roster), row["standing"]),
        )
        best = ranked[0]
        overlap = len(best["roster"] & roster)
        if overlap >= 3:
            return best, overlap
        core_matches = [row for row in standings if len(row["roster"] & roster) >= 3]
        if len(core_matches) == 1:
            chosen = core_matches[0]
            return chosen, len(chosen["roster"] & roster)
        raise ValueError(
            f"{event} / {team}: same-name row {best['raw_team']!r} has only "
            f"{overlap}/5 roster overlap (expected {sorted(roster)}, got {sorted(best['roster'])})"
        )
    core_matches = [row for row in standings if len(row["roster"] & roster) >= 3]
    if len(core_matches) == 1:
        chosen = core_matches[0]
        return chosen, len(chosen["roster"] & roster)
    raise ValueError(
        f"{event} / {team}: no standings row by name and {len(core_matches)} core matches"
    )


def swiss_entrants(swiss_path: Path) -> dict[tuple[str, str], tuple[int, int]]:
    entrants: dict[tuple[str, str], tuple[int, int]] = {}
    with swiss_path.open(newline="") as f:
        for row in csv.DictReader(f):
            event = row["event"]
            stage = int(row["stage"])
            for team_col, vrs_col in (("team_a", "vrs_a"), ("team_b", "vrs_b")):
                key = (event, row[team_col])
                vrs = int(row[vrs_col])
                if key not in entrants or stage < entrants[key][0]:
                    entrants[key] = (stage, vrs)
    return entrants


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("/tmp/cs2-major-dynamic-sources"),
        help="Read/write pinned source files in this directory.",
    )
    parser.add_argument("--output", type=Path, default=DATA_FILE)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)

    def cached(rel_name: str, url: str) -> bytes:
        path = args.cache / rel_name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            return path.read_bytes()
        data = get(url)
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
    pages = {
        rev["revid"]: rev["slots"]["main"]["content"]
        for page in wiki["query"]["pages"]
        for rev in page["revisions"]
    }

    roster_revs = "|".join(str(r) for r in MAIN_PAGE_REVISIONS.values())
    roster_qs = urlencode(
        {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "prop": "revisions",
            "revids": roster_revs,
            "rvprop": "ids|content",
            "rvslots": "main",
        }
    )
    roster_wiki = json.loads(cached("rosters_wikitext.json", WIKI + "?" + roster_qs))
    roster_pages = {
        rev["revid"]: rev["slots"]["main"]["content"]
        for page in roster_wiki["query"]["pages"]
        for rev in page["revisions"]
    }

    entrants = swiss_entrants(SWISS_DATA)
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FIELDS)

    audit: dict[str, dict] = {}
    for event, (major_start_str, _, stage_revs) in EVENTS.items():
        major_start = date.fromisoformat(major_start_str)
        snapshot = LIVE_SNAPSHOTS[event]
        snapshot_day = date.fromisoformat(snapshot.replace("_", "-"))
        if snapshot_day >= major_start:
            raise ValueError(
                f"{event}: live snapshot {snapshot_day} >= major start {major_start}"
            )
        stale_days = (major_start - snapshot_day).days

        stage_starts: dict[int, date] = {}
        for stage_num, rev in enumerate(stage_revs, 1):
            stage_starts[stage_num] = parse_stage_start_date(pages[rev])
        for s in range(1, len(stage_revs)):
            if stage_starts[s] > stage_starts[s + 1]:
                raise ValueError(
                    f"{event}: stage start dates out of order: {stage_starts}"
                )
        event_rosters = parse_major_rosters(roster_pages[MAIN_PAGE_REVISIONS[event]])

        standings_md = cached(
            f"live_{snapshot}.md",
            VRS_BASE + VRS_COMMIT + "/" + live_standings_path(snapshot),
        ).decode()
        standings = parse_live_standings(standings_md)

        event_teams = sorted(t for ev, t in entrants if ev == event)
        unmatched_rosters = []
        partial_overlaps = []
        for team in event_teams:
            first_stage, invitation_vrs = entrants[(event, team)]
            first_stage_start = stage_starts[first_stage]
            if snapshot_day >= first_stage_start:
                raise ValueError(
                    f"{event}/{team}: snapshot {snapshot_day} >= stage {first_stage} start {first_stage_start}"
                )
            matched, overlap = match_standing_row(event, team, standings, event_rosters)
            if overlap == -1:
                unmatched_rosters.append(team)
            elif overlap < 5:
                partial_overlaps.append(
                    {
                        "team": team,
                        "overlap": overlap,
                        "vrs_row": matched["raw_team"],
                        "detail_file": matched["detail_file"],
                    }
                )

            detail_rel = f"live/{snapshot[:4]}/{matched['detail_file']}"
            detail_md = cached(
                f"details/{snapshot}/{Path(matched['detail_file']).name}",
                VRS_BASE + VRS_COMMIT + "/" + detail_rel,
            ).decode()
            recent_30d, total_6m, last_match_str = parse_detail_matches(
                detail_md, snapshot_day
            )
            if last_match_str:
                last_day = date.fromisoformat(last_match_str)
                idle_snap = str((snapshot_day - last_day).days)
                idle_stage = str((first_stage_start - last_day).days)
            else:
                idle_snap = ""
                idle_stage = ""

            writer.writerow(
                (
                    event,
                    team,
                    first_stage,
                    first_stage_start.isoformat(),
                    snapshot_day.isoformat(),
                    stale_days,
                    invitation_vrs,
                    matched["points"],
                    overlap,
                    recent_30d,
                    total_6m,
                    last_match_str,
                    idle_snap,
                    idle_stage,
                    matched["detail_file"],
                )
            )

        audit[event] = {
            "snapshot": snapshot_day.isoformat(),
            "stale_days": stale_days,
            "stage_starts": {str(k): v.isoformat() for k, v in stage_starts.items()},
            "teams": len(event_teams),
            "rosters_found_on_main_page": len(event_rosters),
            "teams_without_teamcard": unmatched_rosters,
            "partial_overlaps": partial_overlaps,
        }

    args.output.write_bytes(out.getvalue().encode())
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
