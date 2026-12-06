package main

import (
	"context"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"cs2-major-mcp/internal/major"
	"github.com/modelcontextprotocol/go-sdk/mcp"
)

func TestBuiltCLIAndMCP(t *testing.T) {
	binary := filepath.Join(t.TempDir(), "cs2-major")
	if out, err := exec.Command("go", "build", "-o", binary, ".").CombinedOutput(); err != nil {
		t.Fatalf("build: %v\n%s", err, out)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancel()
	const stageFile = "../../examples/singapore-2026-stage-1.json"
	const cardFile = "../../examples/pickem-card.json"
	var stage major.Stage
	var card major.Card
	if err := readJSON(stageFile, &stage); err != nil {
		t.Fatal(err)
	}
	if err := readJSON(cardFile, &card); err != nil {
		t.Fatal(err)
	}
	client := mcp.NewClient(&mcp.Implementation{Name: "test-client", Version: "0.1.0"}, nil)
	command := exec.CommandContext(ctx, binary, "mcp")
	command.Stderr = os.Stderr
	session, err := client.Connect(ctx, &mcp.CommandTransport{Command: command}, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer session.Close()
	for _, input := range []map[string]any{
		{"major": "2026othermajor", "stage": 1},
		{"major": "2026singaporemajor", "stage": 4},
		{"major": "2026singaporemajor"},
		{"major": "2026singaporemajor", "stage": 1, "seed": 42},
		{"major": "2026singaporemajor", "stage": 1, "objective": "bogus"},
		{"major": "2026singaporemajor", "stage": 1, "objective": ""},
		{"major": "2026singaporemajor", "stage": 1, "objective": nil},
		{"major": "2026singaporemajor", "stage": 1, "locks": nil},
		{"major": "2026singaporemajor", "stage": 1, "locks": map[string]any{"three_zero": nil}},
	} {
		result, err := session.CallTool(ctx, &mcp.CallToolParams{Name: "analyze_swiss", Arguments: input})
		if err != nil || !result.IsError {
			t.Fatalf("expected an invalid analyze_swiss argument error for %v: %+v (%v)", input, result, err)
		}
	}

	locksFile := filepath.Join(t.TempDir(), "locks.json")
	locks := major.Locks{Advance: []string{"M80"}}
	locksData, err := json.Marshal(locks)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(locksFile, locksData, 0o600); err != nil {
		t.Fatal(err)
	}
	evalSeed := int64(100)
	maxCandidates := 500

	for _, tc := range []struct {
		args  []string
		tool  string
		input any
	}{
		{[]string{"status", stageFile}, "stage_status", statusInput{Stage: stage}},
		{[]string{"score", stageFile, cardFile}, "score_pickem", scoreInput{Stage: stage, Card: card}},
		{[]string{"simulate", "--trials", "0100", stageFile, "--seed", "042", "--card", cardFile},
			"simulate_pickem", simulateInput{Stage: stage, Card: &card, Trials: 100, Seed: 42}},
		{[]string{"simulate", stageFile, "--trials", "200", "--seed", "42", "--objective", "at_least_five", "--eval-seed", "100", "--max-candidates", "500", "--locks", locksFile, "--card", cardFile},
			"simulate_pickem", simulateInput{
				Stage: stage, Card: &card, Trials: 200, Seed: 42,
				Objective: major.ObjectiveAtLeastFive, EvalSeed: &evalSeed,
				MaxCandidates: &maxCandidates, Locks: &locks,
			}},
	} {
		cli, err := exec.CommandContext(ctx, binary, tc.args...).CombinedOutput()
		if err != nil {
			t.Fatalf("%s: %v\n%s", tc.tool, err, cli)
		}
		result, err := session.CallTool(ctx, &mcp.CallToolParams{Name: tc.tool, Arguments: tc.input})
		if err != nil || result.IsError {
			t.Fatalf("%s: result %+v, error %v", tc.tool, result, err)
		}
		var value any
		if err := json.Unmarshal(cli, &value); err != nil {
			t.Fatal(err)
		}
		want, err := json.Marshal(value)
		if err != nil {
			t.Fatal(err)
		}
		got, err := json.Marshal(result.StructuredContent)
		if err != nil || string(got) != string(want) {
			t.Fatalf("%s: got %s, want %s (%v)", tc.tool, got, want, err)
		}
	}

	for _, invalid := range []struct {
		name  string
		field string
		value any
	}{
		{"wrong field case", "ALL_BO3", true},
		{"null boolean", "all_bo3", nil},
	} {
		t.Run(invalid.name, func(t *testing.T) {
			snapshot := map[string]any{"teams": stage.Teams, invalid.field: invalid.value}
			data, err := json.Marshal(snapshot)
			if err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(t.TempDir(), "stage.json")
			if err := os.WriteFile(path, data, 0o600); err != nil {
				t.Fatal(err)
			}
			out, err := exec.CommandContext(ctx, binary, "status", path).CombinedOutput()
			if err == nil || !strings.Contains(string(out), invalid.field) {
				t.Fatalf("CLI accepted invalid input or omitted the field: %q (%v)", out, err)
			}
			for _, tool := range []string{"stage_status", "score_pickem", "simulate_pickem"} {
				input := map[string]any{"stage": snapshot}
				if tool == "score_pickem" {
					input["card"] = card
				}
				result, err := session.CallTool(ctx, &mcp.CallToolParams{Name: tool, Arguments: input})
				if err != nil || !result.IsError || len(result.Content) != 1 {
					t.Fatalf("%s accepted invalid input: %+v (%v)", tool, result, err)
				}
				content, ok := result.Content[0].(*mcp.TextContent)
				if !ok || !strings.Contains(content.Text, invalid.field) {
					t.Fatalf("%s omitted the invalid field: %+v", tool, result.Content)
				}
			}
		})
	}

	bad := stage
	bad.Rounds = [][]major.Result{{{Winner: stage.Teams[0], Loser: stage.Teams[1]}}}
	result, err := session.CallTool(ctx, &mcp.CallToolParams{Name: "stage_status", Arguments: statusInput{Stage: bad}})
	if err != nil || !result.IsError || len(result.Content) != 1 {
		t.Fatalf("expected a tool error for a conflicting bracket: %+v, %v", result, err)
	}
	if content, ok := result.Content[0].(*mcp.TextContent); !ok || !strings.Contains(content.Text, "round 1: got") {
		t.Fatalf("missing pairing diagnostic: %+v", result.Content)
	}

	for _, seed := range []int64{1<<53 + 1, -1 << 63, 1<<63 - 1} {
		result, err := session.CallTool(ctx, &mcp.CallToolParams{
			Name: "simulate_pickem", Arguments: simulateInput{Stage: stage, Trials: 1, Seed: seed},
		})
		if err != nil || result.IsError || len(result.Content) != 1 {
			t.Fatalf("seed %d: result %+v, error %v", seed, result, err)
		}
		var simulation major.Simulation
		content, ok := result.Content[0].(*mcp.TextContent)
		if !ok {
			t.Fatalf("expected JSON text, got %+v", result.Content[0])
		}
		if err := json.Unmarshal([]byte(content.Text), &simulation); err != nil || simulation.Seed != seed {
			t.Fatalf("seed lost precision: got %d, want %d (%v)", simulation.Seed, seed, err)
		}
	}
	for _, input := range []map[string]any{
		{"stage": stage, "seed": nil},
		{"stage": stage, "trials": nil},
		{"stage": stage, "trials": "100"},
		{"stage": stage, "card": nil},
		{"stage": stage, "objective": nil},
		{"stage": stage, "objective": ""},
		{"stage": stage, "objective": "bogus"},
		{"stage": stage, "eval_seed": nil},
		{"stage": stage, "eval_seed": 99},
		{"stage": stage, "max_candidates": nil},
		{"stage": stage, "max_candidates": 0, "objective": "at_least_five"},
		{"stage": stage, "locks": nil},
		{"stage": stage, "locks": map[string]any{"three_zero": nil}, "objective": "at_least_five"},
		{"stage": stage, "locks": map[string]any{"three_zero": []string{"PVISION"}}, "objective": "at_least_five"},
	} {
		result, err := session.CallTool(ctx, &mcp.CallToolParams{Name: "simulate_pickem", Arguments: input})
		if err != nil || !result.IsError {
			t.Fatalf("expected an invalid argument error for %v: %+v, %v", input, result, err)
		}
	}

	nullLocksFile := filepath.Join(t.TempDir(), "null-locks.json")
	if err := os.WriteFile(nullLocksFile, []byte(`{"three_zero": null}`), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, cliArgs := range [][]string{
		{"simulate", stageFile, "--objective", ""},
		{"simulate", stageFile, "--objective", "at_least_five", "--max-candidates", "0"},
		{"simulate", stageFile, "--eval-seed", "99"},
		{"simulate", stageFile, "--objective", "at_least_five", "--locks", nullLocksFile},
	} {
		if out, err := exec.CommandContext(ctx, binary, cliArgs...).CombinedOutput(); err == nil {
			t.Fatalf("CLI accepted invalid args %v: %s", cliArgs, out)
		}
	}
}
