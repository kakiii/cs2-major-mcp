package major

import (
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"strings"
	"sync"
)

const (
	DefaultTrials        = 1000
	MaxTrials            = 20_000
	DefaultMaxCandidates = 5_000
	MaxCandidatesLimit   = 50_000

	ObjectiveExpectedScore = "expected_score"
	ObjectiveAtLeastFive   = "at_least_five"

	ResultExactOptimum  = "exact_optimum"
	ResultBestEvaluated = "best_evaluated"
)

type Card struct {
	ThreeZero []string `json:"three_zero"`
	Advance   []string `json:"advance"`
	ZeroThree []string `json:"zero_three"`
}

type Locks struct {
	ThreeZero []string `json:"three_zero,omitempty"`
	Advance   []string `json:"advance,omitempty"`
	ZeroThree []string `json:"zero_three,omitempty"`
}

func (l *Locks) isEmpty() bool {
	return l == nil || (len(l.ThreeZero) == 0 && len(l.Advance) == 0 && len(l.ZeroThree) == 0)
}

type SimulateOptions struct {
	Trials        int64  `json:"trials,omitempty"`
	Seed          int64  `json:"seed,omitempty"`
	EvalSeed      *int64 `json:"eval_seed,omitempty"`
	Card          *Card  `json:"card,omitempty"`
	Objective     string `json:"objective,omitempty"`
	Locks         *Locks `json:"locks,omitempty"`
	MaxCandidates int    `json:"max_candidates,omitempty"`
}

type Score struct {
	Picks      map[string]string `json:"picks"`
	Correct    int               `json:"correct"`
	UpperBound int               `json:"upper_bound"`
}

type Simulation struct {
	Trials        int64                         `json:"trials"`
	Seed          int64                         `json:"seed"`
	Teams         map[string]map[string]float64 `json:"teams"`
	SuggestedCard Card                          `json:"suggested_card"`
	Card          *CardOdds                     `json:"card,omitempty"`
	Optimization  *Optimization                 `json:"optimization,omitempty"`
}

type CardOdds struct {
	ScoreProbability       [11]float64 `json:"score_probability"`
	ProbabilityAtLeastFive float64     `json:"probability_at_least_five"`
}

type EvaluatedCard struct {
	Card                   Card    `json:"card"`
	ProbabilityAtLeastFive float64 `json:"probability_at_least_five"`
	ExpectedScore          float64 `json:"expected_score"`
}

type Optimization struct {
	Objective           string         `json:"objective"`
	SearchSeed          int64          `json:"search_seed"`
	EvalSeed            int64          `json:"eval_seed"`
	IndependentEval     bool           `json:"independent_eval"`
	MaxCandidates       int            `json:"max_candidates"`
	CandidatesEvaluated int            `json:"candidates_evaluated"`
	Complete            bool           `json:"complete"`
	LimitReached        bool           `json:"limit_reached"`
	ResultKind          string         `json:"result_kind"`
	Locks               *Locks         `json:"locks,omitempty"`
	ExpectedScoreCard   EvaluatedCard  `json:"expected_score_card"`
	AtLeastFiveCard     EvaluatedCard  `json:"at_least_five_card"`
	SuppliedCard        *EvaluatedCard `json:"supplied_card,omitempty"`
}

const (
	threeZero = iota
	advance
	zeroThree
	eliminated
)

var categories = [...]string{"three_zero", "advance", "zero_three", "eliminated"}
var slots = [...]int{2, 6, 2}

func (s *swiss) cardPicks(c Card) (map[int]int, error) {
	picks := make(map[int]int, 10)
	for category, group := range [3][]string{c.ThreeZero, c.Advance, c.ZeroThree} {
		if len(group) != slots[category] {
			return nil, fmt.Errorf("%s requires %d picks", categories[category], slots[category])
		}
		for _, name := range group {
			i := slices.Index(s.teams[:], strings.TrimSpace(name))
			if _, duplicate := picks[i]; i < 0 || duplicate {
				return nil, fmt.Errorf("unknown or duplicate Pick'em pick: %q", name)
			}
			picks[i] = category
		}
	}
	return picks, nil
}

func (r record) category() int {
	switch {
	case r.wins == 3 && r.losses == 0:
		return threeZero
	case r.wins == 3:
		return advance
	case r.wins == 0:
		return zeroThree
	default:
		return eliminated
	}
}

func ScoreCard(stage Stage, card Card) (Score, error) {
	s, err := replay(stage)
	if err != nil {
		return Score{}, err
	}
	picks, err := s.cardPicks(card)
	if err != nil {
		return Score{}, err
	}
	out := Score{Picks: make(map[string]string, len(picks))}
	for i, pick := range picks {
		r := s.records[i]
		status := "pending"
		switch {
		case max(r.wins, r.losses) == 3 && r.category() == pick:
			status = "correct"
			out.Correct++
		case max(r.wins, r.losses) == 3, pick == threeZero && r.losses > 0, pick == zeroThree && r.wins > 0:
			status = "missed"
		}
		if status != "missed" {
			out.UpperBound++
		}
		out.Picks[s.teams[i]] = status
	}
	return out, nil
}

func seriesWinProbability(gap float64, bestOf int, scale float64) float64 {
	if scale == 0 {
		return 0.5
	}
	p := (1 + math.Tanh(math.Ln10*(gap*scale/800))) / 2
	if bestOf == 3 {
		return p * p * (3 - 2*p)
	}
	return p
}

func Simulate(stage Stage, trials, seed int64, card *Card) (Simulation, error) {
	return SimulateWithOptions(stage, SimulateOptions{
		Trials:    trials,
		Seed:      seed,
		Card:      card,
		Objective: ObjectiveExpectedScore,
	})
}

func SimulateWithOptions(stage Stage, opts SimulateOptions) (Simulation, error) {
	trials := opts.Trials
	if trials < 1 || trials > MaxTrials {
		return Simulation{}, fmt.Errorf("trials must be between 1 and %d", MaxTrials)
	}
	objective := opts.Objective
	if objective == "" {
		objective = ObjectiveExpectedScore
	}
	if objective != ObjectiveExpectedScore && objective != ObjectiveAtLeastFive {
		return Simulation{}, fmt.Errorf("objective must be %q or %q", ObjectiveExpectedScore, ObjectiveAtLeastFive)
	}
	if objective == ObjectiveExpectedScore && (opts.EvalSeed != nil || opts.MaxCandidates != 0) {
		return Simulation{}, fmt.Errorf("eval_seed and max_candidates require objective %q", ObjectiveAtLeastFive)
	}
	maxCandidates := opts.MaxCandidates
	if objective == ObjectiveAtLeastFive {
		if maxCandidates == 0 {
			maxCandidates = DefaultMaxCandidates
		}
		if maxCandidates < 1 || maxCandidates > MaxCandidatesLimit {
			return Simulation{}, fmt.Errorf("max_candidates must be between 1 and %d", MaxCandidatesLimit)
		}
	}

	start, err := replay(stage)
	if err != nil {
		return Simulation{}, err
	}
	var picks map[int]int
	var suppliedVec cardVec
	if opts.Card != nil {
		picks, err = start.cardPicks(*opts.Card)
		if err != nil {
			return Simulation{}, err
		}
		suppliedVec = vecFromPicks(picks)
	}
	lockVec, normalizedLocks, err := start.parseLocks(opts.Locks)
	if err != nil {
		return Simulation{}, err
	}

	matchesLeft := matchesPerStage
	for _, round := range stage.Rounds {
		matchesLeft -= len(round)
	}

	needMatrix := objective == ObjectiveAtLeastFive
	searchRun := runTrials(start, matchesLeft, int(trials), opts.Seed, picks, needMatrix)

	out := Simulation{
		Trials: trials,
		Seed:   opts.Seed,
		Teams:  make(map[string]map[string]float64, teamCount),
	}
	for i, team := range start.teams {
		odds := make(map[string]float64, len(categories))
		for category, name := range categories {
			odds[name] = float64(searchRun.teams[i][category]) / float64(trials)
		}
		out.Teams[team] = odds
	}
	expectedVec := suggestCardVec(searchRun.teams, lockVec)
	out.SuggestedCard = cardFromVec(start.teams, expectedVec)

	if opts.Card != nil {
		out.Card = &CardOdds{}
		atLeastFive := 0
		for correct, count := range searchRun.scores {
			out.Card.ScoreProbability[correct] = float64(count) / float64(trials)
			if correct >= 5 {
				atLeastFive += count
			}
		}
		out.Card.ProbabilityAtLeastFive = float64(atLeastFive) / float64(trials)
	}

	if objective == ObjectiveAtLeastFive {
		evalSeed := DefaultEvalSeed(opts.Seed)
		if opts.EvalSeed != nil {
			evalSeed = *opts.EvalSeed
		}
		searchRes := optimizeAtLeastFive(searchRun.outcomes, searchRun.teams, lockVec, opts.Seed, maxCandidates)

		var evalOutcomes [][teamCount]uint8
		if evalSeed == opts.Seed {
			evalOutcomes = searchRun.outcomes
		} else {
			evalRun := runTrials(start, matchesLeft, int(trials), evalSeed, nil, true)
			evalOutcomes = evalRun.outcomes
		}

		expectedEval := evaluateCardVec(evalOutcomes, start.teams, expectedVec)
		atLeastFiveEval := evaluateCardVec(evalOutcomes, start.teams, searchRes.best)
		var suppliedEval *EvaluatedCard
		if opts.Card != nil {
			ev := evaluateCardVec(evalOutcomes, start.teams, suppliedVec)
			ev.Card = *opts.Card
			suppliedEval = &ev
		}

		resultKind := ResultBestEvaluated
		if searchRes.complete {
			resultKind = ResultExactOptimum
		}
		out.SuggestedCard = atLeastFiveEval.Card
		out.Optimization = &Optimization{
			Objective:           ObjectiveAtLeastFive,
			SearchSeed:          opts.Seed,
			EvalSeed:            evalSeed,
			IndependentEval:     evalSeed != opts.Seed,
			MaxCandidates:       maxCandidates,
			CandidatesEvaluated: searchRes.evaluated,
			Complete:            searchRes.complete,
			LimitReached:        searchRes.limitReached,
			ResultKind:          resultKind,
			Locks:               normalizedLocks,
			ExpectedScoreCard:   expectedEval,
			AtLeastFiveCard:     atLeastFiveEval,
			SuppliedCard:        suppliedEval,
		}
	}
	return out, nil
}

type trialRun struct {
	teams    [teamCount][4]int
	scores   [11]int
	outcomes [][teamCount]uint8
}

func runTrials(start swiss, matchesLeft, trials int, seed int64, picks map[int]int, keepOutcomes bool) trialRun {
	// Each trial uses one draw per remaining match. Keep draws in trial order.
	rng := rand.New(rand.NewPCG(uint64(seed), 0))
	draws := make([]float64, trials*matchesLeft)
	for i := range draws {
		draws[i] = rng.Float64()
	}

	var outcomes [][teamCount]uint8
	if keepOutcomes {
		outcomes = make([][teamCount]uint8, trials)
	}
	type tally struct {
		teams  [teamCount][4]int
		scores [11]int
	}
	workerCount := min(trials, runtime.GOMAXPROCS(0))
	batches := make([]tally, workerCount)
	var workers sync.WaitGroup
	for i := range batches {
		first := trials * i / workerCount
		end := trials * (i + 1) / workerCount
		batchDraws := draws[first*matchesLeft : end*matchesLeft]
		workers.Go(func() {
			batch := &batches[i]
			for t := first; t < end; t++ {
				s := start
				for len(s.pending) > 0 {
					for _, m := range s.pending {
						gap := s.ratings[m.a] - s.ratings[m.b]
						p := seriesWinProbability(gap, m.bestOf, s.vrsScale)
						if batchDraws[0] < p {
							s.recordWin(m.a, m.b)
						} else {
							s.recordWin(m.b, m.a)
						}
						batchDraws = batchDraws[1:]
					}
					s.round++
					s.schedule()
				}
				correct := 0
				for idx, r := range s.records {
					category := r.category()
					batch.teams[idx][category]++
					if keepOutcomes {
						outcomes[t][idx] = uint8(category)
					}
					if pick, present := picks[idx]; present && pick == category {
						correct++
					}
				}
				batch.scores[correct]++
			}
		})
	}
	workers.Wait()

	out := trialRun{outcomes: outcomes}
	for _, batch := range batches {
		for team, counts := range batch.teams {
			for category, count := range counts {
				out.teams[team][category] += count
			}
		}
		for score, count := range batch.scores {
			out.scores[score] += count
		}
	}
	return out
}
