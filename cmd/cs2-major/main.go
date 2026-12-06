package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"slices"
	"strconv"

	"cs2-major-mcp/internal/major"
	"github.com/google/jsonschema-go/jsonschema"
)

const usage = "usage: cs2-major {status|score|simulate|mcp} [arguments]"

func main() {
	if err := run(context.Background(), os.Args[1:]); err != nil && !errors.Is(err, flag.ErrHelp) {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
}

func run(ctx context.Context, args []string) error {
	if len(args) == 0 {
		return errors.New(usage)
	}
	command, args := args[0], args[1:]
	switch command {
	case "-h", "--help":
		fmt.Println(usage)
		return nil
	case "mcp":
		if len(args) != 0 {
			return errors.New("usage: cs2-major mcp")
		}
		return serveMCP(ctx)
	case "status", "score", "simulate":
	default:
		return fmt.Errorf("unknown command %q\n%s", command, usage)
	}
	flags := flag.NewFlagSet(command, flag.ContinueOnError)
	flags.SetOutput(io.Discard)
	var cardPath, locksPath string
	trials, seed := int64(major.DefaultTrials), int64(0)
	objective := major.ObjectiveExpectedScore
	var evalSeedVal, maxCandidatesVal int64
	var evalSeedSet, maxCandidatesSet bool
	if command == "simulate" {
		flags.StringVar(&cardPath, "card", "", "Pick'em card JSON file")
		flags.Func("trials", "number of trials", decimalFlag(&trials))
		flags.Func("seed", "random seed", decimalFlag(&seed))
		flags.Func("objective", "optimization objective (expected_score or at_least_five)", func(arg string) error {
			if arg != major.ObjectiveExpectedScore && arg != major.ObjectiveAtLeastFive {
				return fmt.Errorf("objective must be %q or %q", major.ObjectiveExpectedScore, major.ObjectiveAtLeastFive)
			}
			objective = arg
			return nil
		})
		flags.Func("eval-seed", "evaluation seed for at_least_five", optionalDecimalFlag(&evalSeedVal, &evalSeedSet))
		flags.Func("max-candidates", "candidate limit for at_least_five", optionalDecimalFlag(&maxCandidatesVal, &maxCandidatesSet))
		flags.StringVar(&locksPath, "locks", "", "Pick'em locks JSON file")
	}
	commandUsage := map[string]string{
		"status":   "status STAGE.json",
		"score":    "score STAGE.json CARD.json",
		"simulate": "simulate STAGE.json [--card CARD.json] [--trials N] [--seed N] [--objective expected_score|at_least_five] [--eval-seed N] [--max-candidates N] [--locks LOCKS.json]",
	}
	flags.Usage = func() { fmt.Fprintln(os.Stderr, "usage: cs2-major "+commandUsage[command]) }

	var paths []string
	for len(args) > 0 {
		if err := flags.Parse(args); err != nil {
			return err
		}
		rest := flags.Args()
		if len(rest) == 0 {
			break
		}
		if slices.Contains(args[:len(args)-len(rest)], "--") {
			paths = append(paths, rest...)
			break
		}
		paths, args = append(paths, rest[0]), rest[1:]
	}
	wantPaths := 1
	if command == "score" {
		wantPaths = 2
	}
	if len(paths) != wantPaths {
		return fmt.Errorf("usage: cs2-major %s", commandUsage[command])
	}
	if command == "score" {
		cardPath = paths[1]
	}
	var stage major.Stage
	if err := readJSON(paths[0], &stage); err != nil {
		return err
	}
	var card *major.Card
	if command == "score" || cardPath != "" {
		card = new(major.Card)
		if err := readJSON(cardPath, card); err != nil {
			return err
		}
	}
	var locks *major.Locks
	if locksPath != "" {
		locks = new(major.Locks)
		if err := readJSON(locksPath, locks); err != nil {
			return err
		}
	}

	var output any
	var err error
	switch command {
	case "status":
		output, err = major.StageStatus(stage)
	case "score":
		output, err = major.ScoreCard(stage, *card)
	case "simulate":
		opts := major.SimulateOptions{
			Trials:    trials,
			Seed:      seed,
			Card:      card,
			Objective: objective,
			Locks:     locks,
		}
		if evalSeedSet {
			opts.EvalSeed = &evalSeedVal
		}
		if maxCandidatesSet {
			if maxCandidatesVal < 1 || maxCandidatesVal > major.MaxCandidatesLimit {
				return fmt.Errorf("max_candidates must be between 1 and %d", major.MaxCandidatesLimit)
			}
			opts.MaxCandidates = int(maxCandidatesVal)
		}
		output, err = major.SimulateWithOptions(stage, opts)
	}
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(output)
}

func decimalFlag(dest *int64) func(string) error {
	return func(arg string) error {
		value, err := strconv.ParseInt(arg, 10, 64)
		*dest = value
		return err
	}
}

func optionalDecimalFlag(dest *int64, set *bool) func(string) error {
	return func(arg string) error {
		value, err := strconv.ParseInt(arg, 10, 64)
		if err != nil {
			return err
		}
		*dest = value
		*set = true
		return nil
	}
}

func readJSON[T any](path string, dest *T) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	schema, err := jsonschema.For[T](nil)
	if err != nil {
		return err
	}
	disallowNull(schema)
	resolved, err := schema.Resolve(nil)
	if err != nil {
		return err
	}
	if err := decodeJSON(data, dest, resolved); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	return nil
}

func disallowNull(s *jsonschema.Schema) {
	if s == nil {
		return
	}
	if len(s.Types) > 0 {
		filtered := make([]string, 0, len(s.Types))
		for _, typ := range s.Types {
			if typ != "null" {
				filtered = append(filtered, typ)
			}
		}
		if len(filtered) == 1 {
			s.Type = filtered[0]
			s.Types = nil
		} else if len(filtered) > 1 {
			s.Types = filtered
		}
	}
	for _, prop := range s.Properties {
		disallowNull(prop)
	}
	disallowNull(s.AdditionalProperties)
	disallowNull(s.Items)
	for _, def := range s.Defs {
		disallowNull(def)
	}
}

func decodeJSON(data []byte, dest any, schema *jsonschema.Resolved) error {
	var value any
	if err := json.Unmarshal(data, &value); err != nil {
		return err
	}
	if err := schema.Validate(value); err != nil {
		return err
	}
	return json.Unmarshal(data, dest)
}
