package singapore

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"cs2-major-mcp/internal/major"
)

type fixtureTransport func(*http.Request) (*http.Response, error)

func (f fixtureTransport) RoundTrip(request *http.Request) (*http.Response, error) {
	return f(request)
}

func TestAnalyzeSwiss(t *testing.T) {
	var seeds, rendered strings.Builder
	ids := strings.Fields("fut nemiga g2 1w navi astralis mongolz mibr fq nip tl ef pvision imp m80 100t")
	for index, id := range ids {
		fmt.Fprintf(&seeds, "|{{TeamOpponent|%s|tiebreaker=%d}}\n", id, len(ids)-index)
	}
	const ended = `<div class="brkts-matchlist-match">
		<div class="brkts-matchlist-opponent brkts-matchlist-slot-winner" aria-label="FUT Esports"></div>
		<div class="brkts-matchlist-opponent" aria-label="FlyQuest"></div>
		<span class="timer-object" data-finished="finished"></span></div>`
	const live = `<div class="brkts-matchlist-match">
		<div class="brkts-matchlist-opponent" aria-label="THE ONE"></div>
		<div class="brkts-matchlist-score">1</div>
		<div class="brkts-matchlist-opponent" aria-label="Eternal Fire"></div>
		<span class="timer-object"></span></div>`
	const empty = `<div class="brkts-matchlist-match">
		<div class="brkts-matchlist-opponent"></div><div class="brkts-matchlist-opponent"></div></div>`
	for round, count := range []int{8, 8, 8, 6, 3} {
		fmt.Fprintf(&rendered, `<div class="brkts-matchlist"><b class="general-collapsible-default-title">Round %d Matches</b>`, round+1)
		if round == 0 {
			rendered.WriteString(ended + live)
			count -= 2
		}
		rendered.WriteString(strings.Repeat(empty, count) + "</div>")
	}
	page := pageSnapshot{text: rendered.String(), wikitext: seeds.String()}
	input, _, err := parseStage(2, page)
	if err != nil || input.Ratings["1w Team"] == nil || *input.Ratings["1w Team"] != 1598 {
		t.Fatalf("expected Valve's rating for the 1win roster, got %v (%v)", input.Ratings, err)
	}

	for _, tc := range []struct {
		name             string
		stage            int
		seedOld, seedNew string
		textOld, textNew string
		apiError         bool
		wantError        string
	}{
		{name: "equal odds", stage: 1},
		{name: "VRS odds", stage: 2},
		{name: "VRS odds and all BO3", stage: 3},
		{name: "stage not ready", stage: 2, seedOld: "|m80|", seedNew: "||", wantError: "15 of the 16 seeded teams"},
		{name: "no rating for entrant", stage: 2, seedOld: "|1w|", seedNew: "|another-roster|", wantError: `unknown Liquipedia team "another-roster"`},
		{name: "conflicting result", stage: 2, textOld: "FlyQuest", textNew: "Nemiga Gaming", wantError: "Swiss rules: round 1"},
		{name: "conflicting published pair", stage: 2, textOld: "Eternal Fire", textNew: "Team Liquid", wantError: `round 1: Liquipedia lists "1w Team" vs "Team Liquid"`},
		{name: "incomplete result", stage: 2, textOld: ` data-finished="finished"`, wantError: "incomplete Liquipedia match data"},
		{name: "missing match slot", stage: 2, textOld: empty, wantError: "expected [8 8 8 6 3]"},
		{name: "API rejected request", stage: 2, apiError: true, wantError: `Liquipedia API error "ratelimited": slow down`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				wikitext, markup := page.wikitext, page.text
				if tc.seedOld != "" {
					wikitext = strings.Replace(wikitext, tc.seedOld, tc.seedNew, 1)
				}
				if tc.textOld != "" {
					markup = strings.Replace(markup, tc.textOld, tc.textNew, 1)
				}
				revision, queries, parses, wantStage := 100, 0, 0, tc.stage
				var lastRequest, lastParse time.Time
				client := &Client{
					http: &http.Client{Transport: fixtureTransport(func(req *http.Request) (*http.Response, error) {
						params := req.URL.Query()
						if req.URL.Host != "liquipedia.net" || req.URL.Path != "/counterstrike/api.php" ||
							params.Get("formatversion") != "2" || req.Header.Get("User-Agent") == "" {
							t.Fatalf("invalid Liquipedia request: %v", req)
						}
						now := time.Now()
						if gap := now.Sub(lastRequest); gap < 2*time.Second {
							t.Fatalf("Liquipedia requests are %s apart, want at least 2s", gap)
						}
						lastRequest = now
						var payload bytes.Buffer
						switch params.Get("action") {
						case "query":
							queries++
							if params.Get("titles") != fmt.Sprintf("PGL/2026/Singapore/Stage %d", wantStage) {
								t.Fatalf("invalid Liquipedia title: %s", params.Get("titles"))
							}
							if tc.apiError {
								payload.WriteString(`{"error":{"code":"ratelimited","info":"slow down"}}`)
							} else {
								fmt.Fprintf(&payload, `{"query":{"pages":[{"revisions":[{"revid":%d}]}]}}`, revision)
							}
						case "parse":
							if gap := now.Sub(lastParse); gap < 30*time.Second {
								t.Fatalf("Liquipedia parse requests are %s apart, want at least 30s", gap)
							}
							lastParse = now
							parses++
							if params.Get("oldid") != fmt.Sprint(revision) || params.Get("prop") != "text|wikitext|revid" {
								t.Fatalf("invalid Liquipedia parse request: %s", params)
							}
							data := map[string]any{"revid": revision, "text": markup, "wikitext": wikitext}
							if err := json.NewEncoder(&payload).Encode(map[string]any{"parse": data}); err != nil {
								t.Fatal(err)
							}
						default:
							t.Fatalf("unexpected action: %s", params.Get("action"))
						}
						return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(&payload)}, nil
					})},
				}
				analysis, err := client.Analyze(t.Context(), Event, tc.stage)
				if tc.wantError != "" {
					if err == nil || !strings.Contains(err.Error(), tc.wantError) {
						t.Fatalf("got %v, want error containing %q", err, tc.wantError)
					}
					return
				}
				if err != nil || analysis.Source.Revision != 100 || analysis.Source.FetchedAt == "" ||
					analysis.Status.Round == nil || *analysis.Status.Round != 1 || len(analysis.Status.Matches) != 7 {
					t.Fatalf("unexpected analysis: %+v (%v)", analysis, err)
				}
				if (analysis.RatingsURL != "") != (tc.stage > 1) ||
					(analysis.VRSScale != nil) != (tc.stage > 1) ||
					(analysis.VRSScale != nil && *analysis.VRSScale != 0.26) ||
					(analysis.Status.Matches[0].BestOf == 3) != (tc.stage == 3) {
					t.Fatalf("incorrect model for Stage %d: %s, %v", tc.stage, analysis.Model, analysis.Status.Matches)
				}
				if len(analysis.Simulation.Teams) != 16 || len(analysis.Simulation.SuggestedCard.Advance) != 6 ||
					analysis.Simulation.Trials != DefaultAnalyzeOptimizeTrials ||
					analysis.Simulation.Optimization == nil ||
					analysis.Simulation.Optimization.Objective != major.ObjectiveAtLeastFive {
					t.Fatalf("incomplete default at_least_five simulation: %+v", analysis.Simulation)
				}
				if tc.stage > 1 {
					stage, _, err := parseStage(tc.stage, page)
					if err != nil {
						t.Fatal(err)
					}
					scale := 0.26
					stage.VRSScale = &scale
					want, err := major.SimulateWithOptions(stage, major.SimulateOptions{
						Trials:    DefaultAnalyzeOptimizeTrials,
						Seed:      0,
						Objective: major.ObjectiveAtLeastFive,
					})
					if err != nil {
						t.Fatal(err)
					}
					if !reflect.DeepEqual(analysis.Simulation, want) {
						t.Fatal("analysis did not simulate with the calibrated VRS scale and at_least_five objective")
					}
					expectedOnly, err := client.AnalyzeWithOptions(t.Context(), Event, tc.stage, AnalyzeOptions{
						Objective: major.ObjectiveExpectedScore,
					})
					if err != nil {
						t.Fatal(err)
					}
					wantExpected, err := major.Simulate(stage, major.DefaultTrials, 0, nil)
					if err != nil {
						t.Fatal(err)
					}
					if !reflect.DeepEqual(expectedOnly.Simulation, wantExpected) {
						t.Fatal("expected_score option did not preserve legacy 1000-trial expected_score behavior")
					}
					locked, err := client.AnalyzeWithOptions(t.Context(), Event, tc.stage, AnalyzeOptions{
						Locks: &major.Locks{ThreeZero: []string{"FUT Esports"}},
					})
					if err != nil {
						t.Fatal(err)
					}
					if locked.Simulation.Optimization == nil ||
						locked.Simulation.Optimization.Locks == nil ||
						len(locked.Simulation.Optimization.Locks.ThreeZero) != 1 ||
						locked.Simulation.Optimization.Locks.ThreeZero[0] != "FUT Esports" {
						t.Fatalf("expected FUT Esports lock to be applied: %+v", locked.Simulation.Optimization)
					}
					if _, err := client.AnalyzeWithOptions(t.Context(), Event, tc.stage, AnalyzeOptions{
						Locks: &major.Locks{ThreeZero: []string{"FlyQuest"}},
					}); err == nil || !strings.Contains(err.Error(), "cannot finish 3-0") {
						t.Fatalf("expected impossible FlyQuest 3-0 lock error, got %v", err)
					}
					if _, err := client.AnalyzeWithOptions(t.Context(), Event, tc.stage, AnalyzeOptions{
						Objective: "bogus",
					}); err == nil || !strings.Contains(err.Error(), "objective must be") {
						t.Fatalf("expected invalid objective error, got %v", err)
					}
				}
				again, err := client.Analyze(t.Context(), Event, tc.stage)
				if err != nil || again.Source != analysis.Source || queries != 1 || parses != 1 {
					t.Fatalf("expected cached snapshot, got %+v (%v), %d queries and %d parses", again.Source, err, queries, parses)
				}
				time.Sleep(30 * time.Second)
				checked, err := client.Analyze(t.Context(), Event, tc.stage)
				if err != nil || checked.Source != analysis.Source || queries != 2 || parses != 1 {
					t.Fatalf("expected revision check only, got %+v (%v), %d queries and %d parses", checked.Source, err, queries, parses)
				}
				revision++
				time.Sleep(30 * time.Second)
				updated, err := client.Analyze(t.Context(), Event, tc.stage)
				if err != nil || updated.Source.Revision != 101 || queries != 3 || parses != 2 {
					t.Fatalf("expected updated snapshot, got %+v (%v), %d queries and %d parses", updated.Source, err, queries, parses)
				}
				final, err := client.Analyze(t.Context(), Event, tc.stage)
				if err != nil || final.Source != updated.Source || queries != 3 || parses != 2 {
					t.Fatalf("expected cached snapshot, got %+v (%v), %d queries and %d parses", final.Source, err, queries, parses)
				}
				if tc.stage == 1 {
					wantStage = 2
					delayed, err := client.Analyze(t.Context(), Event, wantStage)
					if err != nil {
						t.Fatal(err)
					}
					time.Sleep(2 * time.Second)
					rechecked, err := client.Analyze(t.Context(), Event, wantStage)
					if err != nil || rechecked.Source != delayed.Source || queries != 5 || parses != 3 {
						t.Fatalf("expected revision check after delayed parse, got %+v (%v), %d queries and %d parses", rechecked.Source, err, queries, parses)
					}
					wantStage = 3
					if _, err := client.Analyze(t.Context(), Event, wantStage); err != nil || queries != 6 || parses != 4 {
						t.Fatalf("expected dedicated Stage 3 snapshot, got %v, %d queries and %d parses", err, queries, parses)
					}
				}
			})
		})
	}
}
