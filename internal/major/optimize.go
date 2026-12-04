package major

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
)

const (
	slotUnpicked      uint8 = 255
	localSearchStarts       = 8
	jsSafeIntMask           = (1 << 53) - 1
)

type cardVec [teamCount]uint8

type rawScore struct {
	atLeastFive int
	scoreSum    int
}

type optimizeResult struct {
	best         cardVec
	evaluated    int
	complete     bool
	limitReached bool
}

func unlockedVec() cardVec {
	var v cardVec
	for i := range v {
		v[i] = slotUnpicked
	}
	return v
}

func vecFromPicks(picks map[int]int) cardVec {
	v := unlockedVec()
	for team, cat := range picks {
		v[team] = uint8(cat)
	}
	return v
}

func cardFromVec(teams [teamCount]string, v cardVec) Card {
	var picks [3][]string
	for i, cat := range v {
		if cat < 3 {
			picks[cat] = append(picks[cat], teams[i])
		}
	}
	return Card{
		ThreeZero: picks[threeZero],
		Advance:   picks[advance],
		ZeroThree: picks[zeroThree],
	}
}

// DefaultEvalSeed derives a deterministic, non-overlapping evaluation seed
// inside the JavaScript safe-integer range [0, 2^53-1].
func DefaultEvalSeed(seed int64) int64 {
	x := uint64(seed) + 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	x ^= x >> 31
	out := int64(x & jsSafeIntMask)
	if out == seed {
		out ^= 1
	}
	return out
}

func (s *swiss) parseLocks(locks *Locks) (cardVec, *Locks, error) {
	v := unlockedVec()
	if locks.isEmpty() {
		return v, nil, nil
	}
	normalized := &Locks{}
	groups := [3][]string{locks.ThreeZero, locks.Advance, locks.ZeroThree}
	dest := [3]*[]string{&normalized.ThreeZero, &normalized.Advance, &normalized.ZeroThree}
	for category, group := range groups {
		if len(group) > slots[category] {
			return v, nil, fmt.Errorf("%s lock allows at most %d picks", categories[category], slots[category])
		}
		for _, raw := range group {
			name := strings.TrimSpace(raw)
			i := slices.Index(s.teams[:], name)
			if i < 0 || v[i] != slotUnpicked {
				return v, nil, fmt.Errorf("unknown or duplicate Pick'em lock: %q", raw)
			}
			r := s.records[i]
			switch category {
			case threeZero:
				if r.losses > 0 {
					return v, nil, fmt.Errorf("impossible lock: %q (%d-%d) cannot finish 3-0", name, r.wins, r.losses)
				}
			case zeroThree:
				if r.wins > 0 {
					return v, nil, fmt.Errorf("impossible lock: %q (%d-%d) cannot finish 0-3", name, r.wins, r.losses)
				}
			case advance:
				if r.losses == 3 || (r.wins == 3 && r.losses == 0) {
					return v, nil, fmt.Errorf("impossible lock: %q (%d-%d) cannot finish 3-1 or 3-2", name, r.wins, r.losses)
				}
			}
			v[i] = uint8(category)
			*dest[category] = append(*dest[category], name)
		}
	}
	for _, m := range s.pending {
		if v[m.a] == threeZero && v[m.b] == threeZero {
			return v, nil, fmt.Errorf("impossible lock: %q and %q play each other and cannot both finish 3-0", s.teams[m.a], s.teams[m.b])
		}
		if v[m.a] == zeroThree && v[m.b] == zeroThree {
			return v, nil, fmt.Errorf("impossible lock: %q and %q play each other and cannot both finish 0-3", s.teams[m.a], s.teams[m.b])
		}
		if v[m.a] == advance && v[m.b] == advance && (m.before.losses == 2 || (m.before.wins == 2 && m.before.losses == 0)) {
			return v, nil, fmt.Errorf("impossible lock: %q and %q play each other at %d-%d and cannot both finish 3-1 or 3-2",
				s.teams[m.a], s.teams[m.b], m.before.wins, m.before.losses)
		}
	}
	return v, normalized, nil
}

func suggestCardVec(counts [teamCount][4]int, locks cardVec) cardVec {
	rem := slots
	lockedTotal := 0
	for i, cat := range locks {
		if cat < 3 {
			rem[cat]--
			lockedTotal += counts[i][cat]
		}
	}
	type assignment struct {
		valid bool
		total int
		card  cardVec
	}
	// Each state keeps the best assignment for that number of filled unlocked slots.
	var states [3][7][3]assignment
	states[0][0][0] = assignment{valid: true, total: lockedTotal, card: locks}
	for team := range teamCount {
		if locks[team] != slotUnpicked {
			continue
		}
		next := states
		for a := range rem[0] + 1 {
			for b := range rem[1] + 1 {
				for c := range rem[2] + 1 {
					state := states[a][b][c]
					if !state.valid {
						continue
					}
					filled := [3]int{a, b, c}
					for category := range 3 {
						if filled[category] == rem[category] {
							continue
						}
						used := filled
						used[category]++
						dst := &next[used[0]][used[1]][used[2]]
						if points := state.total + counts[team][category]; !dst.valid || points > dst.total {
							*dst = state
							dst.total = points
							dst.card[team] = uint8(category)
						}
					}
				}
			}
		}
		states = next
	}
	return states[rem[0]][rem[1]][rem[2]].card
}

func scoreCardVec(outcomes [][teamCount]uint8, v cardVec) rawScore {
	var out rawScore
	for t := range outcomes {
		row := &outcomes[t]
		correct := 0
		for i := range teamCount {
			if v[i] == row[i] {
				correct++
			}
		}
		out.scoreSum += correct
		if correct >= 5 {
			out.atLeastFive++
		}
	}
	return out
}

func evaluateCardVec(outcomes [][teamCount]uint8, teams [teamCount]string, v cardVec) EvaluatedCard {
	sc := scoreCardVec(outcomes, v)
	n := float64(len(outcomes))
	return EvaluatedCard{
		Card:                   cardFromVec(teams, v),
		ProbabilityAtLeastFive: float64(sc.atLeastFive) / n,
		ExpectedScore:          float64(sc.scoreSum) / n,
	}
}

func betterCandidate(a rawScore, aVec cardVec, b rawScore, bVec cardVec) bool {
	if a.atLeastFive != b.atLeastFive {
		return a.atLeastFive > b.atLeastFive
	}
	if a.scoreSum != b.scoreSum {
		return a.scoreSum > b.scoreSum
	}
	for i := range teamCount {
		if aVec[i] != bVec[i] {
			return aVec[i] < bVec[i]
		}
	}
	return false
}

func comb(n, k int) int {
	if k < 0 || k > n {
		return 0
	}
	if k > n-k {
		k = n - k
	}
	res := 1
	for i := 1; i <= k; i++ {
		res = res * (n - k + i) / i
	}
	return res
}

func countValidCompletions(locks cardVec) int {
	rem := slots
	unlocked := 0
	for _, cat := range locks {
		if cat < 3 {
			rem[cat]--
		} else {
			unlocked++
		}
	}
	return comb(unlocked, rem[0]) * comb(unlocked-rem[0], rem[1]) * comb(unlocked-rem[0]-rem[1], rem[2])
}

func optimizeAtLeastFive(outcomes [][teamCount]uint8, counts [teamCount][4]int, locks cardVec, seed int64, maxCandidates int) optimizeResult {
	var unlocked []int
	rem := slots
	for i, cat := range locks {
		if cat < 3 {
			rem[cat]--
		} else {
			unlocked = append(unlocked, i)
		}
	}

	totalValid := countValidCompletions(locks)
	if totalValid <= maxCandidates {
		var bestVec cardVec
		var bestScore rawScore
		hasBest := false
		evaluated := 0
		cur := locks

		var enumerate func(idx int, r0, r1, r2 int)
		enumerate = func(idx int, r0, r1, r2 int) {
			need := r0 + r1 + r2
			if need == 0 {
				sc := scoreCardVec(outcomes, cur)
				evaluated++
				if !hasBest || betterCandidate(sc, cur, bestScore, bestVec) {
					hasBest = true
					bestScore = sc
					bestVec = cur
				}
				return
			}
			left := len(unlocked) - idx
			if left < need {
				return
			}
			team := unlocked[idx]
			if r0 > 0 {
				cur[team] = threeZero
				enumerate(idx+1, r0-1, r1, r2)
			}
			if r1 > 0 {
				cur[team] = advance
				enumerate(idx+1, r0, r1-1, r2)
			}
			if r2 > 0 {
				cur[team] = zeroThree
				enumerate(idx+1, r0, r1, r2-1)
			}
			if left > need {
				cur[team] = slotUnpicked
				enumerate(idx+1, r0, r1, r2)
			}
			cur[team] = slotUnpicked
		}

		enumerate(0, rem[0], rem[1], rem[2])
		return optimizeResult{
			best:         bestVec,
			evaluated:    evaluated,
			complete:     true,
			limitReached: false,
		}
	}

	dpCard := suggestCardVec(counts, locks)
	cache := make(map[cardVec]rawScore, min(maxCandidates, DefaultMaxCandidates))
	bestVec := dpCard
	bestScore := scoreCardVec(outcomes, dpCard)
	cache[dpCard] = bestScore
	limitReached := false

	trialScores := make([]uint8, len(outcomes))
	rng := rand.New(rand.NewPCG(uint64(seed)^0x9e3779b97f4a7c15, 1))

	hillClimb := func(start cardVec) {
		cur := start
		curScore, ok := cache[cur]
		if !ok {
			if len(cache) >= maxCandidates {
				limitReached = true
				return
			}
			curScore = scoreCardVec(outcomes, cur)
			cache[cur] = curScore
		}
		if betterCandidate(curScore, cur, bestScore, bestVec) {
			bestScore = curScore
			bestVec = cur
		}
		for t := range outcomes {
			row := &outcomes[t]
			sc := uint8(0)
			for i := range teamCount {
				if cur[i] == row[i] {
					sc++
				}
			}
			trialScores[t] = sc
		}

		for !limitReached {
			stepVec := cur
			stepScore := curScore
			swapI, swapJ := -1, -1

			for ui := 0; ui < len(unlocked) && !limitReached; ui++ {
				i := unlocked[ui]
				si := cur[i]
				for uj := ui + 1; uj < len(unlocked) && !limitReached; uj++ {
					j := unlocked[uj]
					sj := cur[j]
					if si == sj {
						continue
					}
					cand := cur
					cand[i], cand[j] = sj, si
					candScore, cached := cache[cand]
					if !cached {
						if len(cache) >= maxCandidates {
							limitReached = true
							break
						}
						var sc rawScore
						for t := range outcomes {
							row := &outcomes[t]
							s := trialScores[t]
							if row[i] == si {
								s--
							}
							if row[j] == sj {
								s--
							}
							if row[i] == sj {
								s++
							}
							if row[j] == si {
								s++
							}
							sc.scoreSum += int(s)
							if s >= 5 {
								sc.atLeastFive++
							}
						}
						candScore = sc
						cache[cand] = candScore
					}
					if betterCandidate(candScore, cand, stepScore, stepVec) {
						stepScore = candScore
						stepVec = cand
						swapI, swapJ = i, j
					}
				}
			}

			if swapI < 0 {
				break
			}
			si, sj := cur[swapI], cur[swapJ]
			for t := range outcomes {
				row := &outcomes[t]
				s := trialScores[t]
				if row[swapI] == si {
					s--
				}
				if row[swapJ] == sj {
					s--
				}
				if row[swapI] == sj {
					s++
				}
				if row[swapJ] == si {
					s++
				}
				trialScores[t] = s
			}
			cur = stepVec
			curScore = stepScore
			if betterCandidate(curScore, cur, bestScore, bestVec) {
				bestScore = curScore
				bestVec = cur
			}
		}
	}

	hillClimb(dpCard)
	var diffBuf [teamCount]int
	for r := 1; r < localSearchStarts && !limitReached; r++ {
		start := dpCard
		swaps := 2 + ((r - 1) % 3)
		for range swaps {
			if len(unlocked) < 2 {
				break
			}
			a := unlocked[rng.IntN(len(unlocked))]
			diff := diffBuf[:0]
			for _, u := range unlocked {
				if start[u] != start[a] {
					diff = append(diff, u)
				}
			}
			if len(diff) == 0 {
				break
			}
			b := diff[rng.IntN(len(diff))]
			start[a], start[b] = start[b], start[a]
		}
		hillClimb(start)
	}

	return optimizeResult{
		best:         bestVec,
		evaluated:    len(cache),
		complete:     false,
		limitReached: limitReached,
	}
}
