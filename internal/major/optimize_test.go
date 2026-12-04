package major

import (
	"math"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"
)

func TestDistinguishExpectedScoreAndAtLeastFive(t *testing.T) {
	// Construct 10 correlated trials over 16 teams (0..15) with 8 locked slots:
	// - Teams 2..7 locked to advance, teams 8..9 locked to 0-3.
	// - Card A picks (0, 1) for 3-0: hits 4 picks in every trial -> EV = 4.0, P(score >= 5) = 0.0.
	// - Card B picks (10, 11) for 3-0: hits 2 in trials 0..5 and 6 in trials 6..9 -> EV = 3.6, P(score >= 5) = 0.4.
	var outcomes [10][teamCount]uint8
	for tr := range 10 {
		for team := range teamCount {
			outcomes[tr][team] = eliminated
		}
	}
	for tr := 0; tr < 6; tr++ {
		outcomes[tr][0] = threeZero
		outcomes[tr][1] = threeZero
		outcomes[tr][8] = zeroThree
		outcomes[tr][9] = zeroThree
	}
	for tr := 6; tr < 10; tr++ {
		outcomes[tr][2] = advance
		outcomes[tr][3] = advance
		outcomes[tr][4] = advance
		outcomes[tr][5] = advance
		outcomes[tr][10] = threeZero
		outcomes[tr][11] = threeZero
	}

	var counts [teamCount][4]int
	for tr := range 10 {
		for team := range teamCount {
			counts[team][outcomes[tr][team]]++
		}
	}

	locks := unlockedVec()
	for _, team := range []int{2, 3, 4, 5, 6, 7} {
		locks[team] = advance
	}
	locks[8] = zeroThree
	locks[9] = zeroThree

	dpCard := suggestCardVec(counts, locks)
	opt := optimizeAtLeastFive(outcomes[:], counts, locks, 42, DefaultMaxCandidates)
	if !opt.complete || opt.limitReached {
		t.Fatalf("expected exact search with 8 locked slots, got %+v", opt)
	}
	dpScore := scoreCardVec(outcomes[:], dpCard)
	optScore := scoreCardVec(outcomes[:], opt.best)

	if dpCard == opt.best {
		t.Fatalf("expected different cards for expected_score and at_least_five, both picked %v", dpCard)
	}
	if dpScore.scoreSum <= optScore.scoreSum {
		t.Fatalf("expected DP card to have higher expected score: DP=%+v Opt=%+v", dpScore, optScore)
	}
	if optScore.atLeastFive <= dpScore.atLeastFive || dpScore.atLeastFive != 0 || optScore.atLeastFive != 4 {
		t.Fatalf("expected at_least_five card to beat DP on P(>=5): DP=%+v Opt=%+v", dpScore, optScore)
	}
}

func TestOptimizeSwissEndToEndAndDeterminism(t *testing.T) {
	stage := Stage{
		Teams: strings.Fields("T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 T13 T14 T15 T16"),
	}
	prev := runtime.GOMAXPROCS(1)
	t.Cleanup(func() { runtime.GOMAXPROCS(prev) })

	opts := SimulateOptions{
		Trials:        2000,
		Seed:          42,
		Objective:     ObjectiveAtLeastFive,
		MaxCandidates: 2000,
	}
	a, err := SimulateWithOptions(stage, opts)
	if err != nil {
		t.Fatal(err)
	}
	runtime.GOMAXPROCS(4)
	b, err := SimulateWithOptions(stage, opts)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a, b) {
		t.Fatal("at_least_five optimization changed across runs / worker counts")
	}
	if a.Optimization == nil {
		t.Fatal("expected optimization details")
	}
	opt := a.Optimization
	if opt.Objective != ObjectiveAtLeastFive || opt.SearchSeed != 42 ||
		opt.EvalSeed != DefaultEvalSeed(42) || !opt.IndependentEval {
		t.Fatalf("unexpected seed metadata: %+v", opt)
	}
	if opt.Complete || opt.ResultKind != ResultBestEvaluated {
		t.Fatalf("unlocked stage should be incomplete best_evaluated: %+v", opt)
	}
	if opt.CandidatesEvaluated < 1 || opt.CandidatesEvaluated > opts.MaxCandidates {
		t.Fatalf("candidates_evaluated out of bounds: %+v", opt)
	}
	if !reflect.DeepEqual(a.SuggestedCard, opt.AtLeastFiveCard.Card) {
		t.Fatal("suggested_card must equal at_least_five_card when objective is at_least_five")
	}
	if reflect.DeepEqual(opt.ExpectedScoreCard.Card, opt.AtLeastFiveCard.Card) {
		t.Fatal("expected equal-odds opening stage to differentiate expected_score and at_least_five cards")
	}
	if _, err := ScoreCard(stage, opt.ExpectedScoreCard.Card); err != nil {
		t.Fatalf("invalid expected_score_card: %v", err)
	}
	if _, err := ScoreCard(stage, opt.AtLeastFiveCard.Card); err != nil {
		t.Fatalf("invalid at_least_five_card: %v", err)
	}
}

func TestOptimizeExactAndLimitStates(t *testing.T) {
	stage := Stage{
		Teams: strings.Fields("T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 T13 T14 T15 T16"),
	}

	// 8 locked slots -> 8 unlocked teams, need 1 three_zero and 1 zero_three -> 8 * 7 = 56 completions.
	locks8 := &Locks{
		ThreeZero: []string{"T1"},
		Advance:   []string{"T2", "T3", "T4", "T5", "T6", "T7"},
		ZeroThree: []string{"T8"},
	}
	exact, err := SimulateWithOptions(stage, SimulateOptions{
		Trials:        200,
		Seed:          7,
		Objective:     ObjectiveAtLeastFive,
		Locks:         locks8,
		MaxCandidates: 500,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !exact.Optimization.Complete || exact.Optimization.LimitReached ||
		exact.Optimization.CandidatesEvaluated != 56 || exact.Optimization.ResultKind != ResultExactOptimum {
		t.Fatalf("expected exact optimum over 56 cards, got %+v", exact.Optimization)
	}

	// All 10 locked slots -> 1 completion.
	locks10 := &Locks{
		ThreeZero: []string{"T1", "T2"},
		Advance:   []string{"T3", "T4", "T5", "T6", "T7", "T8"},
		ZeroThree: []string{"T9", "T10"},
	}
	one, err := SimulateWithOptions(stage, SimulateOptions{
		Trials:        100,
		Seed:          7,
		Objective:     ObjectiveAtLeastFive,
		Locks:         locks10,
		MaxCandidates: 10,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !one.Optimization.Complete || one.Optimization.CandidatesEvaluated != 1 ||
		!reflect.DeepEqual(one.Optimization.AtLeastFiveCard.Card, one.Optimization.ExpectedScoreCard.Card) {
		t.Fatalf("expected single locked completion, got %+v", one.Optimization)
	}

	// Tiny candidate cap on unlocked stage -> limit reached.
	capped, err := SimulateWithOptions(stage, SimulateOptions{
		Trials:        100,
		Seed:          7,
		Objective:     ObjectiveAtLeastFive,
		MaxCandidates: 10,
	})
	if err != nil {
		t.Fatal(err)
	}
	if capped.Optimization.Complete || !capped.Optimization.LimitReached ||
		capped.Optimization.CandidatesEvaluated != 10 || capped.Optimization.ResultKind != ResultBestEvaluated {
		t.Fatalf("expected limit_reached at 10 candidates, got %+v", capped.Optimization)
	}

	// MaxCandidates = 1 evaluates only the DP start and hits the limit.
	cap1, err := SimulateWithOptions(stage, SimulateOptions{
		Trials:        100,
		Seed:          7,
		Objective:     ObjectiveAtLeastFive,
		MaxCandidates: 1,
	})
	if err != nil {
		t.Fatal(err)
	}
	if cap1.Optimization.Complete || !cap1.Optimization.LimitReached || cap1.Optimization.CandidatesEvaluated != 1 {
		t.Fatalf("expected limit_reached at 1 candidate, got %+v", cap1.Optimization)
	}

	// Large budget lets all 8 starts finish below cap -> incomplete, limit_reached=false.
	finishedStarts, err := SimulateWithOptions(stage, SimulateOptions{
		Trials:        100,
		Seed:          7,
		Objective:     ObjectiveAtLeastFive,
		MaxCandidates: 20_000,
	})
	if err != nil {
		t.Fatal(err)
	}
	if finishedStarts.Optimization.Complete || finishedStarts.Optimization.LimitReached ||
		finishedStarts.Optimization.ResultKind != ResultBestEvaluated {
		t.Fatalf("expected incomplete without limit_reached, got %+v", finishedStarts.Optimization)
	}
}

func TestTieBreakOnCompletedStage(t *testing.T) {
	stage := load[Stage](t, "testdata/austin-2025-stage-1.json")
	sim, err := SimulateWithOptions(stage, SimulateOptions{
		Trials:    100,
		Seed:      1,
		Objective: ObjectiveAtLeastFive,
	})
	if err != nil {
		t.Fatal(err)
	}
	got := sim.Optimization.AtLeastFiveCard
	if got.ProbabilityAtLeastFive != 1 || got.ExpectedScore != 10 {
		t.Fatalf("completed stage tie-breaking returned dominated card: %+v", got)
	}
}

func TestLocksValidationAndPairedComparison(t *testing.T) {
	stage := load[Stage](t, singapore)
	for _, tc := range []struct {
		name  string
		locks Locks
		want  string
	}{
		{"unknown team", Locks{ThreeZero: []string{"NoSuchTeam"}}, "unknown or duplicate"},
		{"duplicate same slot", Locks{ThreeZero: []string{"FlyQuest", "FlyQuest"}}, "unknown or duplicate"},
		{"duplicate across slots", Locks{ThreeZero: []string{"FlyQuest"}, Advance: []string{"FlyQuest"}}, "unknown or duplicate"},
		{"too many 3-0", Locks{ThreeZero: []string{"A", "B", "C"}}, "at most 2"},
		{"too many advance", Locks{Advance: []string{"A", "B", "C", "D", "E", "F", "G"}}, "at most 6"},
		{"too many 0-3", Locks{ZeroThree: []string{"A", "B", "C"}}, "at most 2"},
		{"impossible 3-0 with loss", Locks{ThreeZero: []string{"PVISION"}}, "cannot finish 3-0"},
		{"impossible 0-3 with win", Locks{ZeroThree: []string{"FaZe"}}, "cannot finish 0-3"},
		{"impossible advance eliminated", Locks{Advance: []string{"DENDELE"}}, "cannot finish 3-1 or 3-2"},
		{"impossible advance already 3-0", Locks{Advance: []string{"Ninjas in Pyjamas"}}, "cannot finish 3-1 or 3-2"},
		{"impossible advance 1-2 pair", Locks{Advance: []string{"HEROIC", "FaZe"}}, "play each other at 1-2"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := SimulateWithOptions(stage, SimulateOptions{
				Trials:    50,
				Seed:      1,
				Objective: ObjectiveAtLeastFive,
				Locks:     &tc.locks,
			})
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("got %v, want error containing %q", err, tc.want)
			}
		})
	}

	// Round 3 pending 2-0 and 0-2 pairwise advance conflicts (Singapore after Round 2).
	afterR2 := stage
	afterR2.Rounds = stage.Rounds[:2]
	if _, err := SimulateWithOptions(afterR2, SimulateOptions{
		Trials: 50, Objective: ObjectiveAtLeastFive, Locks: &Locks{Advance: []string{"Ninjas in Pyjamas", "Liquid"}},
	}); err == nil || !strings.Contains(err.Error(), "play each other at 2-0") {
		t.Fatalf("expected pairwise 2-0 advance conflict error, got %v", err)
	}
	if _, err := SimulateWithOptions(afterR2, SimulateOptions{
		Trials: 50, Objective: ObjectiveAtLeastFive, Locks: &Locks{Advance: []string{"9z", "DENDELE"}},
	}); err == nil || !strings.Contains(err.Error(), "play each other at 0-2") {
		t.Fatalf("expected pairwise 0-2 advance conflict error, got %v", err)
	}

	// Round 5 pending 2-2 pairwise advance conflict (Austin after Round 4).
	austinR4 := load[Stage](t, "testdata/austin-2025-stage-1.json")
	austinR4.Rounds = austinR4.Rounds[:4]
	if _, err := SimulateWithOptions(austinR4, SimulateOptions{
		Trials: 50, Objective: ObjectiveAtLeastFive, Locks: &Locks{Advance: []string{"FlyQuest", "TYLOO"}},
	}); err == nil || !strings.Contains(err.Error(), "play each other at 2-2") {
		t.Fatalf("expected pairwise 2-2 advance conflict error, got %v", err)
	}

	// Opening stage pairwise conflict: seed 1 plays seed 9 in Round 1.
	opening := Stage{Teams: strings.Fields("T1 T2 T3 T4 T5 T6 T7 T8 T9 T10 T11 T12 T13 T14 T15 T16")}
	if _, err := SimulateWithOptions(opening, SimulateOptions{
		Trials: 50, Objective: ObjectiveAtLeastFive, Locks: &Locks{ThreeZero: []string{"T1", "T9"}},
	}); err == nil || !strings.Contains(err.Error(), "play each other") {
		t.Fatalf("expected pairwise 3-0 conflict error, got %v", err)
	}
	if _, err := SimulateWithOptions(opening, SimulateOptions{
		Trials: 50, Objective: ObjectiveAtLeastFive, Locks: &Locks{ZeroThree: []string{"T1", "T9"}},
	}); err == nil || !strings.Contains(err.Error(), "play each other") {
		t.Fatalf("expected pairwise 0-3 conflict error, got %v", err)
	}

	// Empty locks object is a no-op and produces identical output to nil locks.
	nilLock, err := SimulateWithOptions(opening, SimulateOptions{Trials: 100, Seed: 5, Objective: ObjectiveExpectedScore})
	if err != nil {
		t.Fatal(err)
	}
	emptyLock, err := SimulateWithOptions(opening, SimulateOptions{Trials: 100, Seed: 5, Objective: ObjectiveExpectedScore, Locks: &Locks{}})
	if err != nil || !reflect.DeepEqual(nilLock, emptyLock) {
		t.Fatalf("empty locks changed simulation: %v", err)
	}

	// Paired lock comparison on identical search/eval seeds uses identical eval trials.
	card := Card{
		ThreeZero: []string{"T1", "T2"},
		Advance:   []string{"T3", "T4", "T5", "T6", "T7", "T8"},
		ZeroThree: []string{"T15", "T16"},
	}
	evalSeed := int64(999)
	lockA, err := SimulateWithOptions(opening, SimulateOptions{
		Trials: 300, Seed: 11, EvalSeed: &evalSeed, Card: &card,
		Objective: ObjectiveAtLeastFive, Locks: &Locks{ThreeZero: []string{"T1"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	lockB, err := SimulateWithOptions(opening, SimulateOptions{
		Trials: 300, Seed: 11, EvalSeed: &evalSeed, Card: &card,
		Objective: ObjectiveAtLeastFive, Locks: &Locks{Advance: []string{"T1"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(lockA.Optimization.AtLeastFiveCard.Card.ThreeZero, "T1") ||
		!slices.Contains(lockA.Optimization.ExpectedScoreCard.Card.ThreeZero, "T1") {
		t.Fatalf("lockA did not satisfy T1 in three_zero: %+v", lockA.Optimization)
	}
	if !slices.Contains(lockB.Optimization.AtLeastFiveCard.Card.Advance, "T1") ||
		!slices.Contains(lockB.Optimization.ExpectedScoreCard.Card.Advance, "T1") {
		t.Fatalf("lockB did not satisfy T1 in advance: %+v", lockB.Optimization)
	}
	if !reflect.DeepEqual(lockA.Optimization.SuppliedCard, lockB.Optimization.SuppliedCard) {
		t.Fatalf("lock comparisons did not share identical eval trials: %+v vs %+v",
			lockA.Optimization.SuppliedCard, lockB.Optimization.SuppliedCard)
	}
	if !reflect.DeepEqual(lockA.Teams, lockB.Teams) || !reflect.DeepEqual(lockA.Card, lockB.Card) {
		t.Fatal("top-level Teams and Card must remain anchored on search seed")
	}

	// Locks also constrain expected_score DP without adding optimization block.
	lockedExp, err := SimulateWithOptions(opening, SimulateOptions{
		Trials: 200, Seed: 11, Objective: ObjectiveExpectedScore, Locks: &Locks{ZeroThree: []string{"T1"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if lockedExp.Optimization != nil || !slices.Contains(lockedExp.SuggestedCard.ZeroThree, "T1") {
		t.Fatalf("expected_score with lock failed: %+v", lockedExp)
	}
}

func TestEvalSeedAndOptionValidation(t *testing.T) {
	seen := make(map[int64]bool)
	for _, seed := range []int64{-1 << 63, -1, 0, 1, 2, 42, 1<<53 - 1, 1<<63 - 1} {
		ev := DefaultEvalSeed(seed)
		if ev == seed {
			t.Fatalf("DefaultEvalSeed(%d) collided with seed", seed)
		}
		if ev < 0 || ev > jsSafeIntMask {
			t.Fatalf("DefaultEvalSeed(%d) = %d outside JS safe integer range", seed, ev)
		}
		if seen[ev] {
			t.Fatalf("DefaultEvalSeed produced duplicate %d", ev)
		}
		seen[ev] = true
	}

	stage := load[Stage](t, singapore)
	card := load[Card](t, "../../examples/pickem-card.json")
	sameSeed := int64(42)
	sim, err := SimulateWithOptions(stage, SimulateOptions{
		Trials: 150, Seed: sameSeed, EvalSeed: &sameSeed, Card: &card, Objective: ObjectiveAtLeastFive,
	})
	if err != nil {
		t.Fatal(err)
	}
	if sim.Optimization.IndependentEval {
		t.Fatal("expected independent_eval=false when eval_seed == search_seed")
	}
	if math.Abs(sim.Card.ProbabilityAtLeastFive-sim.Optimization.SuppliedCard.ProbabilityAtLeastFive) > 1e-12 {
		t.Fatalf("same seed eval mismatch: top=%v opt=%v", sim.Card, sim.Optimization.SuppliedCard)
	}

	// Option validation errors.
	badEval := int64(5)
	for _, tc := range []struct {
		name string
		opts SimulateOptions
		want string
	}{
		{"invalid objective", SimulateOptions{Trials: 10, Objective: "bad"}, "objective must be"},
		{"eval_seed with expected_score", SimulateOptions{Trials: 10, Objective: ObjectiveExpectedScore, EvalSeed: &badEval}, "require objective"},
		{"max_candidates with expected_score", SimulateOptions{Trials: 10, Objective: ObjectiveExpectedScore, MaxCandidates: 100}, "require objective"},
		{"negative max_candidates", SimulateOptions{Trials: 10, Objective: ObjectiveAtLeastFive, MaxCandidates: -1}, "max_candidates must be"},
		{"excessive max_candidates", SimulateOptions{Trials: 10, Objective: ObjectiveAtLeastFive, MaxCandidates: MaxCandidatesLimit + 1}, "max_candidates must be"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := SimulateWithOptions(stage, tc.opts); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("got %v, want error containing %q", err, tc.want)
			}
		})
	}
}
