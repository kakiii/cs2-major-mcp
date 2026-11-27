package singapore

import (
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"cs2-major-mcp/internal/major"
	"golang.org/x/net/html"
)

var (
	seedRow    = regexp.MustCompile(`(?m)^\|\{\{TeamOpponent\|([^|{}\r\n]*)\|tiebreaker=(\d+)}}[ \t]*$`)
	roundTitle = regexp.MustCompile(`^Round ([1-5]) (?:High |Mid |Low )?Matches$`)
)

type entrant struct {
	name string
	vrs  float64
}

var entrants = map[string]entrant{
	"nip":      {"Ninjas in Pyjamas", 1564},
	"pvision":  {"PARIVISION", 1560},
	"heroic":   {"HEROIC", 1548},
	"faze":     {"FaZe Clan", 1539},
	"tl":       {"Team Liquid", 1528},
	"ef":       {"Eternal Fire", 1513},
	"100t":     {"100 Thieves", 1511},
	"9z":       {"9z Team", 1490},
	"m80":      {"M80", 1489},
	"dendele":  {"DENDELE CS", 1466},
	"imp":      {"Imperial Esports", 1406},
	"wildcard": {"Wildcard", 1391},
	"gosh":     {"BC.Game Esports", 1337},
	"fq":       {"FlyQuest", 1318},
	"chinggis": {"Chinggis Warriors", 1272},
	"lvg":      {"Lynn Vision Gaming", 1267},
	"fut":      {"FUT Esports", 1721},
	"nemiga":   {"Nemiga Gaming", 1650},
	"g2":       {"G2 Esports", 1616},
	"1w":       {"1w Team", 1598},
	"navi":     {"Natus Vincere", 1589},
	"astralis": {"Astralis", 1572},
	"mongolz":  {"The MongolZ", 1554},
	"mibr":     {"MIBR", 1546},
	"mouz":     {"MOUZ", 1960},
	"vit":      {"Team Vitality", 1922},
	"furia":    {"FURIA", 1912},
	"aurora":   {"Aurora Gaming", 1860},
	"spirit":   {"Team Spirit", 1842},
	"bb team":  {"BetBoom Team", 1786},
	"falcons":  {"Team Falcons", 1764},
	"legacy":   {"Legacy", 1662},
}

func parseStage(stage int, page pageSnapshot) (major.Stage, [5][][2]string, error) {
	var results [5][]major.Result
	var pending [5][][2]string
	input := major.Stage{Teams: make([]string, 16), AllBO3: stage == 3}
	rows := seedRow.FindAllStringSubmatch(page.wikitext, -1)
	if len(rows) != len(input.Teams) {
		return input, pending, fmt.Errorf("Stage %d: Liquipedia lists %d seed slots, expected 16", stage, len(rows))
	}
	if stage > 1 {
		input.Ratings = make(map[string]*float64, len(rows))
	}
	var seen [16]bool
	teamCount := 0
	for _, row := range rows {
		priority, err := strconv.Atoi(row[2])
		if err != nil || priority < 1 || priority > len(seen) || seen[priority-1] {
			return input, pending, fmt.Errorf("Stage %d: invalid or duplicate Liquipedia seed priority %q", stage, row[2])
		}
		seen[priority-1] = true
		id := strings.TrimSpace(row[1])
		if id == "" {
			continue
		}
		team, ok := entrants[id]
		if !ok {
			return input, pending, fmt.Errorf("Stage %d: unknown Liquipedia team %q", stage, id)
		}
		input.Teams[len(seen)-priority] = team.name
		if stage > 1 {
			input.Ratings[team.name] = &team.vrs
		}
		teamCount++
	}
	if teamCount != len(input.Teams) {
		return input, pending, fmt.Errorf("Stage %d is not ready: Liquipedia lists %d of the 16 seeded teams", stage, teamCount)
	}

	doc, err := html.Parse(strings.NewReader(page.text))
	if err != nil {
		return input, pending, fmt.Errorf("parse Liquipedia match lists: %w", err)
	}
	var counts [5]int
	for list := range doc.Descendants() {
		if !hasClass(list, "brkts-matchlist") {
			continue
		}
		round := -1
		for node := range list.Descendants() {
			if hasClass(node, "general-collapsible-default-title") && node.FirstChild != nil {
				match := roundTitle.FindStringSubmatch(strings.TrimSpace(node.FirstChild.Data))
				if match != nil {
					round = int(match[1][0] - '1')
					break
				}
			}
		}
		if round < 0 {
			return input, pending, fmt.Errorf("Stage %d: Liquipedia match list has no Swiss round title", stage)
		}
		for node := range list.Descendants() {
			if !hasClass(node, "brkts-matchlist-match") {
				continue
			}
			counts[round]++
			teams, winner, err := parseMatch(node, input.Teams)
			if err != nil {
				return input, pending, fmt.Errorf("Stage %d round %d: %w", stage, round+1, err)
			}
			if winner >= 0 {
				results[round] = append(results[round], major.Result{Winner: teams[winner], Loser: teams[1-winner]})
			} else if teams[0] != "" && teams[1] != "" {
				pending[round] = append(pending[round], teams)
			}
		}
	}
	wantCounts := [5]int{8, 8, 8, 6, 3}
	if counts != wantCounts {
		return input, pending, fmt.Errorf("Stage %d: Liquipedia lists %v matches by round, expected %v", stage, counts, wantCounts)
	}
	for round := len(results) - 1; round >= 0; round-- {
		if len(results[round]) != 0 {
			input.Rounds = results[:round+1]
			break
		}
	}
	return input, pending, nil
}

func parseMatch(match *html.Node, seeded []string) ([2]string, int, error) {
	var teams [2]string
	opponents, winner := 0, -1
	finished := false
	for node := range match.Descendants() {
		if hasClass(node, "timer-object") && attribute(node, "data-finished") == "finished" {
			finished = true
		}
		if !hasClass(node, "brkts-matchlist-opponent") {
			continue
		}
		if opponents == len(teams) {
			return teams, winner, fmt.Errorf("Liquipedia match has more than two opponent slots")
		}
		name := strings.TrimSpace(attribute(node, "aria-label"))
		switch strings.ToLower(name) {
		case "the one":
			name = entrants["1w"].name
		case "gosh":
			name = entrants["gosh"].name
		case "tbd":
			name = ""
		}
		if name != "" {
			index := slices.IndexFunc(seeded, func(team string) bool { return strings.EqualFold(team, name) })
			if index < 0 {
				return teams, winner, fmt.Errorf("Liquipedia match lists unseeded team %q", name)
			}
			teams[opponents] = seeded[index]
		}
		if hasClass(node, "brkts-matchlist-slot-winner") {
			if winner >= 0 {
				return teams, winner, fmt.Errorf("Liquipedia match has two winners")
			}
			winner = opponents
		}
		opponents++
	}
	if opponents != len(teams) || finished != (winner >= 0) || (finished && (teams[0] == "" || teams[1] == "")) {
		return teams, winner, fmt.Errorf("incomplete Liquipedia match data for %q vs %q", teams[0], teams[1])
	}
	return teams, winner, nil
}

func hasClass(node *html.Node, class string) bool {
	return slices.Contains(strings.Fields(attribute(node, "class")), class)
}

func attribute(node *html.Node, key string) string {
	for _, attr := range node.Attr {
		if attr.Key == key {
			return attr.Val
		}
	}
	return ""
}
