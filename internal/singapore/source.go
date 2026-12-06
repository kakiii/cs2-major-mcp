package singapore

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"sync"
	"time"

	"cs2-major-mcp/internal/major"
)

const (
	Event = "2026singaporemajor"
	// DefaultAnalyzeOptimizeTrials reduces Monte Carlo selection bias when optimizing P(score >= 5).
	DefaultAnalyzeOptimizeTrials int64 = 10_000
	// See calibration/README.md for the held-out comparison and fit.
	calibratedVRSScale = 0.26
	wiki               = "https://liquipedia.net/counterstrike/"
	vrsSnapshot        = "https://github.com/ValveSoftware/counter-strike_regional_standings/blob/f8c55f250fdef796d708aa32814587932154fa04/invitation/2026/standings_global_2026_11_02.md"
)

type AnalyzeOptions struct {
	Objective string
	Locks     *major.Locks
}

type Client struct {
	http        *http.Client
	mu          sync.Mutex
	stages      [3]pageSnapshot
	nextRequest time.Time
	nextParse   time.Time
}

type provenance struct {
	URL       string `json:"url"`
	Revision  int64  `json:"revision"`
	FetchedAt string `json:"fetched_at"`
}

type Analysis struct {
	Major      string           `json:"major"`
	Stage      int              `json:"stage"`
	Source     provenance       `json:"source"`
	Model      string           `json:"model"`
	RatingsURL string           `json:"ratings_url,omitempty"`
	VRSScale   *float64         `json:"vrs_scale,omitempty"`
	Status     major.Status     `json:"status"`
	Simulation major.Simulation `json:"simulation"`
}

type pageSnapshot struct {
	revision  int64
	fetchedAt time.Time
	checkedAt time.Time
	text      string
	wikitext  string
}

type wikiResponse struct {
	Error *struct{ Code, Info string }
	Query struct {
		Pages []struct {
			Revisions []struct{ Revid int64 }
		}
	}
	Parse struct {
		Revid    int64
		Text     string
		Wikitext string
	}
}

func NewClient() *Client {
	return &Client{http: &http.Client{Timeout: 15 * time.Second}}
}

func (c *Client) Analyze(ctx context.Context, event string, stage int) (Analysis, error) {
	return c.AnalyzeWithOptions(ctx, event, stage, AnalyzeOptions{})
}

func (c *Client) AnalyzeWithOptions(ctx context.Context, event string, stage int, opts AnalyzeOptions) (Analysis, error) {
	if event != Event || stage < 1 || stage > 3 {
		return Analysis{}, fmt.Errorf("select major %q and stage 1, 2 or 3", Event)
	}
	objective := opts.Objective
	if objective == "" {
		objective = major.ObjectiveAtLeastFive
	}
	if objective != major.ObjectiveAtLeastFive && objective != major.ObjectiveExpectedScore {
		return Analysis{}, fmt.Errorf("objective must be %q or %q", major.ObjectiveExpectedScore, major.ObjectiveAtLeastFive)
	}
	page, err := c.load(ctx, stage)
	if err != nil {
		return Analysis{}, err
	}
	input, pending, err := parseStage(stage, page)
	if err != nil {
		return Analysis{}, err
	}
	status, err := major.StageStatus(input)
	if err != nil {
		return Analysis{}, fmt.Errorf("Liquipedia results conflict with the Swiss rules: %w", err)
	}
	if status.Round != nil {
		remaining := make(map[[2]string]bool, len(status.Matches))
		for _, match := range status.Matches {
			remaining[[2]string{min(match.TeamA, match.TeamB), max(match.TeamA, match.TeamB)}] = true
		}
		for _, teams := range pending[*status.Round-1] {
			pair := [2]string{min(teams[0], teams[1]), max(teams[0], teams[1])}
			if !remaining[pair] {
				return Analysis{}, fmt.Errorf("round %d: Liquipedia lists %q vs %q, expected pending matches %+v",
					*status.Round, teams[0], teams[1], status.Matches)
			}
			delete(remaining, pair)
		}
	}
	if stage > 1 {
		scale := calibratedVRSScale
		input.VRSScale = &scale
	}
	trials := DefaultAnalyzeOptimizeTrials
	if objective == major.ObjectiveExpectedScore {
		trials = major.DefaultTrials
	}
	simulation, err := major.SimulateWithOptions(input, major.SimulateOptions{
		Trials:    trials,
		Seed:      0,
		Objective: objective,
		Locks:     opts.Locks,
	})
	if err != nil {
		return Analysis{}, err
	}
	out := Analysis{
		Major: event, Stage: stage,
		Source: provenance{
			URL:       fmt.Sprintf("%sPGL/2026/Singapore/Stage_%d", wiki, stage),
			Revision:  page.revision,
			FetchedAt: page.fetchedAt.UTC().Format(time.RFC3339),
		},
		Model: "equal map odds", Status: status, Simulation: simulation,
	}
	if stage > 1 {
		out.Model = "historically calibrated map odds from pre-event VRS points"
		out.VRSScale = input.VRSScale
		out.RatingsURL = vrsSnapshot
	}
	return out, nil
}

func (c *Client) load(ctx context.Context, stage int) (pageSnapshot, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	cached := c.stages[stage-1]
	if time.Since(cached.checkedAt) < 30*time.Second {
		return cached, nil
	}
	var result wikiResponse
	err := c.request(ctx, url.Values{
		"action": {"query"}, "prop": {"revisions"}, "rvprop": {"ids"},
		"titles": {fmt.Sprintf("PGL/2026/Singapore/Stage %d", stage)},
	}, &result)
	if err != nil {
		return pageSnapshot{}, err
	}
	if len(result.Query.Pages) != 1 || len(result.Query.Pages[0].Revisions) != 1 ||
		result.Query.Pages[0].Revisions[0].Revid <= 0 {
		return pageSnapshot{}, fmt.Errorf("Liquipedia did not return a revision for Stage %d", stage)
	}
	revision := result.Query.Pages[0].Revisions[0].Revid
	checkedAt := time.Now()
	if cached.revision == revision {
		cached.checkedAt = checkedAt
		c.stages[stage-1] = cached
		return cached, nil
	}
	var response wikiResponse
	err = c.request(ctx, url.Values{
		"action": {"parse"}, "prop": {"text|wikitext|revid"},
		"oldid": {strconv.FormatInt(revision, 10)},
	}, &response)
	if err != nil {
		return pageSnapshot{}, err
	}
	if response.Parse.Revid != revision || response.Parse.Text == "" || response.Parse.Wikitext == "" {
		return pageSnapshot{}, fmt.Errorf("Liquipedia did not return the requested Stage %d revision", stage)
	}
	cached = pageSnapshot{
		revision: revision, fetchedAt: time.Now(), checkedAt: checkedAt,
		text: response.Parse.Text, wikitext: response.Parse.Wikitext,
	}
	c.stages[stage-1] = cached
	return cached, nil
}

func (c *Client) request(ctx context.Context, values url.Values, result *wikiResponse) error {
	values.Set("format", "json")
	values.Set("formatversion", "2")
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, wiki+"api.php?"+values.Encode(), nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "cs2-major-mcp/0.1 (contact: https://github.com/kakiii/cs2-major-mcp/issues)")
	parse := values.Get("action") == "parse"
	next := c.nextRequest
	if parse && c.nextParse.After(next) {
		next = c.nextParse
	}
	if wait := time.Until(next); wait > 0 {
		timer := time.NewTimer(wait)
		defer timer.Stop()
		select {
		case <-timer.C:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	now := time.Now()
	c.nextRequest = now.Add(2 * time.Second)
	if parse {
		c.nextParse = now.Add(30 * time.Second)
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return fmt.Errorf("get Liquipedia data: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("get Liquipedia data: HTTP %d", resp.StatusCode)
	}
	if err := json.NewDecoder(resp.Body).Decode(result); err != nil {
		return fmt.Errorf("read Liquipedia data: %w", err)
	}
	if result.Error != nil {
		return fmt.Errorf("Liquipedia API error %q: %s", result.Error.Code, result.Error.Info)
	}
	return nil
}
