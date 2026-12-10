# Historical VRS calibration

The Swiss dataset contains 363 completed series across 11 stages: Shanghai
2024 (66), Austin 2025 (99), Budapest 2025 (99), and Cologne 2026 (99). There
are 200 BO1 and 163 BO3 series. Singapore matches are not used in fitting or
evaluation.

## Reproduce

Use uv with Python 3.15. Install the locked tools and run the backtest and tests
from the repository root:

```sh
cd calibration
uv sync --locked
uv run --no-sync python src/backtest.py
uv run --no-sync pytest
```

The backtest and CI tests read the committed `data/swiss.csv` without fetching match
data. To rebuild the CSV, run the following command separately. It fetches the
pinned sources only when they are missing from the cache.

```sh
uv run --no-sync python src/build_dataset.py --cache /tmp/cs2-major-calibration-sources
```

The dataset contains match facts rather than copies of source articles.
The [Liquipedia revision IDs](https://liquipedia.net/counterstrike/Special:PermanentLink/3151532)
and dates of the [Valve global monthly VRS snapshots](https://github.com/ValveSoftware/counter-strike_regional_standings/tree/f8c55f250fdef796d708aa32814587932154fa04/invitation)
are in each CSV row and pinned in the builder. Rankings come from the month
before the event starts, not from later stages. The parser sums regulation and
overtime scores, checks complete Swiss brackets, and the tests independently
cross-check the Austin Stage 1 results against the project's existing replay.
Teams are joined by normalized organization name, using the highest-ranked
row if a name is repeated in a snapshot. This does not resolve roster changes
between the snapshot and the Major.

## What was fitted

The existing engine treats a VRS difference as an Elo-style map log-odds
gap, then converts it to a BO3 series probability using
`p*p*(3-2*p)`. Calibration multiplies the gap by one fitted coefficient
before applying the existing transform. Compare a global coefficient, a
separate coefficient per match format, the existing coefficient of 1, and
constant 50%. The regression minimizes series log loss, not match accuracy
or Pick'em success. Each fold fits only on its training events.

| Model | Leave-one-Major-out log loss | Brier | Forward-only log loss | Brier |
|---|---:|---:|---:|---:|
| Existing (1.00) | 0.848 | 0.264 | 0.877 | 0.270 |
| 50% | 0.693 | 0.250 | 0.693 | 0.250 |
| Shared slope | **0.663** | **0.233** | **0.682** | **0.240** |
| Split BO1/BO3 slopes | 0.665 | 0.234 | 0.688 | 0.241 |

Lower is better. The leave-one-out comparison includes all 363 matches;
forward-only predicts the 297 matches after the first event using only
earlier events. The shared model beats the old model in all four held-out
Majors. On Cologne Stage 3 (33 BO3s, the only all-BO3 stage in this dataset),
the held-out log loss is 0.682 versus 1.017 for the old model and 0.693 for 50%.
The final shared coefficient fitted on all four historical events is 0.26.
The live Singapore analysis uses it for stages 2 and 3 and reports the value.
Stage 1 stays at equal odds. Local JSON inputs retain the original behavior
unless they explicitly provide `vrs_scale`.

Vitality's finishes in chronological order were 3–0, 3–1, 3–1, and 3–1.
Four comparable stages are not enough to fit a team-specific correction.
The sample is small, some snapshots represent different rosters, and the
evaluation is at the series level. It does not establish that the exact
3–0 or Pick'em card probabilities are calibrated, or that the coefficient
will generalize to all other events and formats. Card optimization and
playoff prediction are outside this calibration change.

## Compare the two ML models

Run the benchmark from `calibration` with the locked Python 3.15 environment.

```sh
uv run --locked python src/benchmark_ml.py
```

The benchmark compares the shared VRS calibration, regularized logistic
regression, and shallow gradient-boosted trees. It uses the data from [PR #4 at
`c44beda`](https://github.com/kakiii/cs2-major-mcp/commit/c44beda545472c8f1e1d6d007fc79054d0d4d349).
The two ML models use the absolute VRS gap, series format, stage, and round.
They estimate the higher-rated team's chance of winning. Teams with equal
ratings get equal odds. The original logistic and tree models use the same
settings in every fold.

### Model tuning and recent results

Use the calibrated VRS model as the baseline. Fit its scale on the training
Majors in each fold. For the tuned models, use a small parameter grid and select
by mean validation log loss. Each inner fold trains on earlier Majors and
validates on the next training Major. The outer fold scores a separate Major.
The first forward-only fold has Shanghai as its only training Major. It uses
the original ML settings and zero weight for recent results.

The VRS variant updates each team's form from the difference between its
actual and expected wins. Divide the sum of differences by the number of
completed series plus four before adjusting the next prediction's log odds.
Update form after each full round, starting from zero at each event. This uses
results available before each round of the replay and tests a forecast for an
already known pairing.

Rocha used pre-match team differences, regularized logistic regression, and
chronological evaluation for professional CS2. Groll et al. combined historical
team strength with a second prediction model for international football. This
benchmark borrows the use of pre-match inputs, chronological evaluation, and
a rating as the starting point for an adjustment. The inner and outer splits
follow the distinction between tuning and evaluation in Varma and Simon.
[Rocha (2026)](https://hdl.handle.net/20.500.14289/24370),
[Groll et al. (2019)](https://doi.org/10.1515/jqas-2018-0060),
[Varma and Simon (2006)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/).

The JSON report lists the baseline revision, dataset SHA-256, inner and outer
folds, parameter grid, and each fold's selected settings. It includes sample
counts, log loss, Brier score, and differences from VRS by Major and series
format. Lower scores and negative differences are better.

| Model | Leave-one-Major-out log loss (363) | Brier | Forward-only log loss (297) | Brier |
|---|---:|---:|---:|---:|
| Calibrated VRS | 0.6632 | 0.2330 | **0.6821** | **0.2400** |
| VRS with recent results | 0.6648 | 0.2342 | 0.6863 | 0.2420 |
| Logistic regression | 0.6857 | 0.2420 | 0.7705 | 0.2652 |
| Tuned logistic regression | 0.6679 | 0.2365 | 0.7589 | 0.2597 |
| Shallow boosted trees | 0.6584 | **0.2322** | 0.7291 | 0.2590 |
| Tuned shallow boosted trees | **0.6576** | 0.2324 | 0.7250 | 0.2568 |

Keep the calibrated VRS model. Tuning improved forward-only log loss for both
ML models. Both still scored above VRS. Every fold with inner validation
selected `C=0.03` for logistic regression and 25 depth-one trees for boosting.
The recent-results adjustment helped at Cologne and hurt at Budapest. The
tuned tree lowered leave-one-Major-out log loss by 0.0056, with a larger
improvement in BO3 series. The chronological comparison is the closer match
to predicting a future Major. The results are exploratory because the
benchmark reuses the same four historical Majors.

## Compare calibrated SVMs

```sh
uv run --locked python src/benchmark_svm.py
```

Use the four features, pinned dataset, and calibrated VRS baseline from
the other benchmarks. The SVM fits its feature scaler with the training data
and learns a sigmoid probability mapping on a later Major. A zero VRS
gap gives 50% in every model. VRS fits on all available earlier Majors.

| Test Major | SVM fit | SVM calibration | SVM settings |
|---|---|---|---|
| Austin | — | — | VRS reference only |
| Budapest | Shanghai | Austin | Fixed `C=1`, RBF `gamma=scale` |
| Cologne, strict | Shanghai | Austin | Selected on Budapest |
| Cologne, refit | Shanghai and Austin | Budapest | Same settings as strict |

For the Cologne test, select the candidate with the lowest Budapest log loss
for each kernel. Try `C` values 1, 0.1, and 10. For RBF, also try
`gamma` values `scale`, 0.1, and 1. In a tie, take the first candidate in
grid order. The selected linear `C` was 10. RBF kept both defaults. The
strict and refit runs differ in both fit and calibration data. The Budapest
scores in the pooled report use the fixed settings. The Austin fold has
only one earlier Major and stays outside the SVM comparison.

| Model | Budapest log loss / Brier (99) | Cologne log loss / Brier (99) | Pooled log loss / Brier (198) |
|---|---:|---:|---:|
| Calibrated VRS | **0.6478 / 0.2280** | 0.6580 / 0.2324 | 0.6529 / 0.2302 |
| Linear SVM, strict | 0.6597 / 0.2334 | 0.6650 / 0.2360 | 0.6624 / 0.2347 |
| Linear SVM, refit | 0.6597 / 0.2334 | 0.6562 / 0.2318 | 0.6580 / 0.2326 |
| RBF SVM, strict | 0.6504 / 0.2289 | 0.6625 / 0.2349 | 0.6564 / 0.2319 |
| RBF SVM, refit | 0.6504 / 0.2289 | **0.6527 / 0.2301** | **0.6515 / 0.2295** |

Refitting improved both SVMs at Cologne. Both beat VRS on BO3 log loss and
trailed it on BO1 log loss there. The refitted RBF SVM lowered pooled log loss
by 0.0014 and Brier score by 0.0007. Keep calibrated VRS as the default. The gain
came from one test Major that the project has used in earlier experiments.
The command reports scores and deltas for BO1 and BO3 as well as the pooled scores.

## Test additional non-Major Swiss history

Run the comparison from `calibration` with the locked environment.

```sh
uv run --locked python src/benchmark_coverage.py
```

The comparison fits the same shared VRS scale twice per fold. One fit uses
earlier Majors. The second also uses eligible BO3 results from non-Major Swiss
stages that ended before the test Major started. Both fits score the same 99
series at each of Austin, Budapest, and Cologne.

To rebuild the included CSV and view the roster and match audit:

```sh
uv run --locked python src/build_coverage.py --cache /tmp/cs2-major-coverage-sources
```

The builder checks the full Swiss record before dropping results. It retains
documented forfeits for the round checks. Each eligible team needs one matching
five-player row in the pinned pre-event Valve snapshot. The pinned participant
lists provide lineup evidence, including paiN's opening stand-in at Astana.
The known player aliases are `dev1ce`/`device`, `Martinez`/`MartinezSa`, and
`Techno4K`/`Techno`. The audit lists each verified lineup with its VRS points,
each excluded series, and the unmatched lineups. The Aurora–Astralis series
at Masters Bucharest is excluded because ruggah played
in place of dev1ce. [Event and VRS sources](https://github.com/kakiii/cs2-major-mcp/issues/6) ·
[Aurora–Astralis lineup](https://www.hltv.org/matches/2387344/aurora-vs-astralis-pgl-masters-bucharest-2025).

| Source Swiss stage | Scheduled | Eligible BO3 | Forfeits | Agreed exclusions | Other roster exclusions | Match substitutions |
|---|---:|---:|---:|---:|---:|---:|
| Astana 2025 | 33 | 17 | 0 | 0 | 16 | 0 |
| Masters Bucharest 2025 | 33 | 22 | 0 | 0 | 10 | 1 |
| Bucharest 2026 | 33 | 10 | 2 | 7 | 14 | 0 |

| Test Major | Earlier Major series | Added BO3s | VRS log loss / Brier | With extra BO3s |
|---|---:|---:|---:|---:|
| Austin | 66 | 17 | 0.7405 / 0.2598 | 0.7045 / 0.2512 |
| Budapest | 165 | 39 | 0.6478 / 0.2280 | 0.6503 / 0.2291 |
| Cologne | 264 | 49 | 0.6580 / 0.2324 | 0.6599 / 0.2334 |
| Pooled (297 test series) | | | 0.6821 / 0.2400 | 0.6716 / 0.2379 |

The pooled log loss fell by 0.0105. All the gain came from Austin. Both scores
rose at Budapest and Cologne. The new data lowered the fitted scale in every
fold. The pooled log loss fell by 0.0084 in BO1 (160 test series) and 0.0131
in BO3 (137 test series). This pilot uses historical Majors from earlier
experiments. It supports keeping the current production scale and treating the
Austin gain as a result to verify on a separate event.

## Evaluate dynamic team strength and rating uncertainty

Run the dynamic rating benchmark from `calibration` with the locked environment:

```sh
uv run --locked python src/benchmark_dynamic.py
```

To rebuild `data/pre_major_activity.csv` from the pinned pre-Major Valve `live`
standings, per-team detail pages, and Liquipedia participant rosters:

```sh
uv run --locked python src/build_dynamic_history.py --cache /tmp/cs2-major-dynamic-sources
```

Each Major uses the latest Valve `live` snapshot strictly before its start date
at commit `f8c55f25`: Shanghai (`2024_11_25`, 5 days before), Austin
(`2025_06_02`, 1 day before), Budapest (`2025_11_03`, 21 days before, identical
to its invitation snapshot), and Cologne (`2026_06_01`, 1 day before). All 120
entrants match their Liquipedia lineup with at least 4 of 5 players (116 exact
5-of-5 matches and 4 verified stand-in/swap cases).

To avoid double-counting pre-Major results already embedded in Valve VRS, the
benchmark initializes each team's prior mean from the fold-scaled `live` VRS
(`mu_0 = scale * VRS_live`, which matches standard 400-point Glicko units when
`RD = 0`) and uses the `details/` match table strictly for pre-snapshot activity
counts (`matches_last_30d`, `days_idle_to_snapshot`) to set initial uncertainty
`RD_0`. Glicko-1 and Glicko-2 (`sigma_0 = 0.06`, `tau = 0.5`) update only on
post-snapshot Major matches. `RD_base` is selected strictly on earlier inner
folds from `{25, 50, 100, 150}` (fixed at `50` for Austin, which has no inner
fold). Two cutoffs are evaluated on the same 297 held-out series:

- `pre_stage`: predicts an entire stage before any match in that stage is
  played (matching Pick'em lock time), updating only between stages.
- `round_by_round`: predicts each `(stage, round)` simultaneously before
  updating on that round's results (matching `#1`'s `vrs_with_form`).

| Model (297 held-out series) | `pre_stage` log loss / Brier | `round_by_round` log loss / Brier |
|---|---:|---:|
| Calibrated VRS (`invitation` snapshot) | 0.6821 / 0.2400 | 0.6821 / 0.2400 |
| Calibrated VRS (`live` pre-Major snapshot) | **0.6718 / 0.2350** | **0.6718 / 0.2350** |
| `vrs_with_form` (`live` VRS) | 0.6730 / 0.2355 | 0.6750 / 0.2363 |
| Glicko-1 (`live` VRS prior + `RD_0`) | 0.6758 / 0.2372 | 0.6774 / 0.2380 |
| Glicko-2 (`live` VRS prior + `RD_0` + `sigma`) | 0.6757 / 0.2373 | 0.6766 / 0.2380 |

Switching from the one-month-earlier `invitation` VRS snapshot to the latest
pre-Major `live` VRS snapshot lowered pooled log loss by 0.0103 (0.6821 to
0.6718) and Brier score by 0.0050. Every held-out Major improved overall, and
BO3 log loss dropped from 0.6826 to 0.6502 (-0.0324). Pooled BO1 log loss rose
by 0.0087 (0.6817 to 0.6904), driven by Austin BO1s under Shanghai's steeper
`live` slope (0.52 versus 0.40); Budapest's -0.0060 improvement also came
solely from the training slope (0.28 versus 0.21) because Budapest's `live` and
`invitation` snapshots are identical. On top of the same `live` VRS baseline,
Glicko-1 and Glicko-2 improved slightly at Austin and Cologne, but inner-fold
selection on Austin chose `RD_base = 150` and over-reacted at Budapest.
Updating once per completed stage (`pre_stage`) beat single-round updates
(`round_by_round`) for all three dynamic methods. Note also that single-match
Glicko-2 periods with fixed `sigma_0 = 0.06` add ~10.4 RD points of drift per
round, slightly inflating low initial RDs during `round_by_round` updates.

Two descriptive audits (not tuned or fitted) accompany the benchmark:

- **30-day inactivity audit (Austin and Cologne; Budapest excluded for its
  21-day snapshot gap):** Active teams (`>= 1` match in the 30 days before the
  snapshot, `n = 61`) won 57.4% of opening matches versus 57.8% expected.
  Teams with 0 matches in the 30 days before the snapshot (`n = 3`: Austin
  Complexity, Austin Imperial, Cologne BIG) went 0–3 versus 54.5% expected
  (0–4 versus 45.8% expected when including teams idle `>= 30` days before
  their first stage). The direction matches the inactivity hypothesis, but the
  sample is too small to fit a penalty.
- **Per-team residual volatility (297 held-out series, `calibrated_vrs_live`):**
  Comparing observed Brier score to expected Bernoulli variance `p(1 - p)`:
  Falcons (`n = 13`, ratio `1.895`) and Vitality (`n = 12`, ratio `1.309`) had
  higher residual variance than expected, while NAVI (`n = 17`, ratio `0.755`)
  and Spirit (`n = 12`, 12–0, ratio `0.606`) were steadier. Sample sizes remain
  too small for team-specific volatility parameters.

Keep calibrated VRS as the production model, and prefer the latest pre-event
`live` VRS snapshot over a one-month-old invitation snapshot when available.
