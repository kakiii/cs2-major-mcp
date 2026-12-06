# CS2 Major MCP

Inspect and simulate a 16-team CS2 Major Swiss stage locally. The CLI and the
stdio MCP server use the same Go engine.

## Run

Use the executable for your platform. To build it from source with Go 1.25 or
later:

```sh
go build -o build/cs2-major ./cmd/cs2-major
build/cs2-major status examples/singapore-2026-stage-1.json
build/cs2-major score examples/singapore-2026-stage-1.json examples/pickem-card.json
build/cs2-major simulate examples/singapore-2026-stage-1.json --card examples/pickem-card.json --trials 1000 --seed 42
build/cs2-major simulate examples/singapore-2026-stage-1.json --objective at_least_five --trials 10000 --seed 42
```

For an MCP client that accepts a command and arguments, use the absolute path to
the executable:

```json
{
  "mcpServers": {
    "cs2-major": {
      "command": "/absolute/path/to/cs2-major",
      "args": ["mcp"]
    }
  }
}
```

For Singapore, call `analyze_swiss` with these arguments. Set `stage` to 1, 2 or 3.
You can also set `objective` (`"at_least_five"` by default on 10,000 trials, or
`"expected_score"` on 1,000 trials) and optional `locks`.

```json
{"major": "2026singaporemajor", "stage": 1}
```

The tool gets the seeds and finished series from Liquipedia. It returns the
standings with Buchholz, the remaining matches, per-team outcome estimates and
a suggested Pick'em card. With `"at_least_five"`, it also reports both the
expected-score card and the five-correct card scored on an independent evaluation
seed. It includes the source page, revision and fetch time.
The tool checks for a new stage revision at most once every 30 seconds.
It reports an error if seed data is missing or published matches conflict with
the Swiss rules.

Stage 1 uses equal map odds. Stages 2 and 3 use historically calibrated map odds (VRS gap scale 0.26) from
[Valve's pre-event VRS points](https://github.com/ValveSoftware/counter-strike_regional_standings/blob/f8c55f250fdef796d708aa32814587932154fa04/invitation/2026/standings_global_2026_11_02.md).
All Stage 3 series use best-of-three. The forecast starts each unfinished series
at its initial odds. The schedule and results data comes from [Liquipedia](https://liquipedia.net/counterstrike/PGL/2026/Singapore).

For local data, call `stage_status(stage)`, `score_pickem(stage, card)` or
`simulate_pickem(stage, card?, trials?, seed?, objective?, eval_seed?, max_candidates?, locks?)`.
Pass the stage, card and locks as JSON objects.

## Inputs and outputs

- List 16 unique teams from highest to lowest initial seed. Supply results in
  round order. Each result names the winner and loser of a finished series.
  You can supply some results for the last round and see its remaining matches.
- Set `all_bo3` for a stage that uses best-of-three for all matches. Otherwise,
  advancement and elimination matches are best-of-three and other matches are
  best-of-one. A result outside the generated schedule stops the call and reports
  the conflicting round and pairings.
- A card has two `three_zero` picks, six `advance` picks for teams that finish
  3–1 or 3–2, and two `zero_three` picks. `upper_bound` counts correct and
  pending picks. Pending picks can depend on mutually exclusive outcomes.
- Simulation defaults to 1,000 trials and seed 0. It accepts 1–20,000 trials
  and a signed 64-bit seed. Each release produces the same result for the same
  input and seed. For clients that parse JSON numbers as JavaScript numbers,
  keep the seed within ±9,007,199,254,740,991.
- Supply a numeric rating for every team to use rating-based map odds. If there
  are no ratings, the map odds are equal.
- In `simulate` and `simulate_pickem`, `suggested_card` defaults to
  `objective: "expected_score"`, which maximizes the expected number of correct
  picks. Set `objective: "at_least_five"` to search for a card that maximizes
  the simulated chance of getting at least five correct picks. Use 5,000–10,000
  or more trials with `at_least_five` to reduce selection bias.
- When `at_least_five` runs, the search uses `seed` and evaluates both the
  expected-score card and the five-correct card (plus any supplied `card`) on
  `eval_seed`. If you omit `eval_seed`, the engine derives a deterministic
  non-overlapping seed in the JavaScript safe-integer range. The `optimization`
  object reports `candidates_evaluated`, `max_candidates` (default 5,000, max
  50,000), `complete`, `limit_reached`, and `result_kind` (`"exact_optimum"`
  when all valid locked completions fit within `max_candidates`, otherwise
  `"best_evaluated"`).
- Pass `locks` (`three_zero`, `advance`, `zero_three`) to pin one or more teams
  to slots. To compare two lock choices on the same outcomes, call the tool
  twice with identical `seed` and `eval_seed`. The engine rejects locks that
  already contradict finished results or pending matches.

## Code and tests

- `cmd/cs2-major` contains argument handling, JSON file access and the MCP
  server. Its integration test calls the tools through the built binary.
- `internal/major` contains Swiss pairings, Buchholz, scoring and simulation.
- `internal/singapore` reads Singapore Major data from the Liquipedia API.
- `examples` contains JSON inputs. Engine replay fixtures are in
  `internal/major/testdata`.

Run `go test ./...` from the project directory.

The engine uses the [Valve Swiss rules pinned at 745a407](https://github.com/ValveSoftware/counter-strike_rules_and_regs/blob/745a40758ed7877483d5544605cda6c6e1a1cd65/major-supplemental-rulebook.md#swiss-bracket).
It checks [Singapore Stage 1 results through Round 3 and PGL's published Round 4 bracket](https://esports.gg/news/counter-strike-2/cs2-pgl-singapore-major-2026-stage-1-overview-results/).
The Austin fixture uses [BLAST's Stage 1 match results](https://blast.tv/cs/tournaments/austin-major-2025-finals/match) and the [May 5 Valve standings](https://github.com/ValveSoftware/counter-strike_regional_standings/blob/main/live/2025/standings_global_2025_05_05.md).

See [Historical VRS calibration](calibration/README.md) to reproduce the
dataset and held-out results.
