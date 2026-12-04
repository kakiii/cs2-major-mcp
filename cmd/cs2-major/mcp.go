package main

import (
	"context"
	"encoding/json"
	"fmt"

	"cs2-major-mcp/internal/major"
	"cs2-major-mcp/internal/singapore"
	"github.com/google/jsonschema-go/jsonschema"
	"github.com/modelcontextprotocol/go-sdk/mcp"
)

type statusInput struct {
	Stage major.Stage `json:"stage"`
}

type scoreInput struct {
	Stage major.Stage `json:"stage"`
	Card  major.Card  `json:"card"`
}

type simulateInput struct {
	Stage         major.Stage  `json:"stage"`
	Card          *major.Card  `json:"card,omitempty"`
	Trials        int64        `json:"trials,omitempty"`
	Seed          int64        `json:"seed,omitempty"`
	Objective     string       `json:"objective,omitempty" jsonschema:"Optimization objective: expected_score (default) or at_least_five. Use 5000-10000+ trials with at_least_five to reduce selection bias."`
	EvalSeed      *int64       `json:"eval_seed,omitempty" jsonschema:"Independent evaluation seed for at_least_five. Defaults to a deterministic non-overlapping seed derived from seed."`
	MaxCandidates *int         `json:"max_candidates,omitempty" jsonschema:"Candidate evaluation limit for at_least_five (1 to 50000, default 5000)."`
	Locks         *major.Locks `json:"locks,omitempty" jsonschema:"Optional locked picks constraining three_zero, advance, or zero_three slots."`
}

type analyzeInput struct {
	Major     string       `json:"major" jsonschema:"Must be 2026singaporemajor."`
	Stage     int          `json:"stage" jsonschema:"Swiss stage number, from 1 to 3."`
	Objective string       `json:"objective,omitempty" jsonschema:"Optimization objective: at_least_five (default, 10000 trials) or expected_score (1000 trials)."`
	Locks     *major.Locks `json:"locks,omitempty" jsonschema:"Optional locked picks constraining three_zero, advance, or zero_three slots."`
}

func serveMCP(ctx context.Context) error {
	server := mcp.NewServer(&mcp.Implementation{Name: "CS2 Major", Version: "0.1.0"}, nil)
	if err := addTool(server, &mcp.Tool{
		Name: "stage_status", Description: "Show standings and the remaining matches in the current round.",
	}, statusInput{}, func(_ context.Context, input statusInput) (major.Status, error) {
		return major.StageStatus(input.Stage)
	}); err != nil {
		return err
	}
	if err := addTool(server, &mcp.Tool{
		Name: "score_pickem", Description: "Score a Pick'em card against known results.",
	}, scoreInput{}, func(_ context.Context, input scoreInput) (major.Score, error) {
		return major.ScoreCard(input.Stage, input.Card)
	}); err != nil {
		return err
	}
	if err := addTool(server, &mcp.Tool{
		Name:        "simulate_pickem",
		Description: "Estimate stage outcomes, optional card-score probabilities, and optional at_least_five card optimization with locks.",
	}, simulateInput{Trials: major.DefaultTrials}, func(_ context.Context, input simulateInput) (major.Simulation, error) {
		opts := major.SimulateOptions{
			Trials:    input.Trials,
			Seed:      input.Seed,
			EvalSeed:  input.EvalSeed,
			Card:      input.Card,
			Objective: input.Objective,
			Locks:     input.Locks,
		}
		if input.MaxCandidates != nil {
			if *input.MaxCandidates < 1 || *input.MaxCandidates > major.MaxCandidatesLimit {
				return major.Simulation{}, fmt.Errorf("max_candidates must be between 1 and %d", major.MaxCandidatesLimit)
			}
			opts.MaxCandidates = *input.MaxCandidates
		}
		return major.SimulateWithOptions(input.Stage, opts)
	}); err != nil {
		return err
	}
	source := singapore.NewClient()
	if err := addTool(server, &mcp.Tool{
		Name: "analyze_swiss",
		Description: "Fetch a 2026 Singapore Major Swiss stage. Use finished series to show standings, Buchholz, " +
			"remaining pairings, estimated outcomes and a suggested Pick'em card (defaults to at_least_five on 10,000 trials; supports optional locks and expected_score).",
	}, analyzeInput{}, func(ctx context.Context, input analyzeInput) (singapore.Analysis, error) {
		return source.AnalyzeWithOptions(ctx, input.Major, input.Stage, singapore.AnalyzeOptions{
			Objective: input.Objective,
			Locks:     input.Locks,
		})
	}); err != nil {
		return err
	}
	return server.Run(ctx, &mcp.StdioTransport{})
}

func addTool[In, Out any](server *mcp.Server, tool *mcp.Tool, defaults In, run func(context.Context, In) (Out, error)) error {
	inputSchema, err := jsonschema.For[In](nil)
	if err != nil {
		return err
	}
	disallowNull(inputSchema)
	if obj, ok := inputSchema.Properties["objective"]; ok {
		obj.Enum = []any{major.ObjectiveExpectedScore, major.ObjectiveAtLeastFive}
	}
	resolved, err := inputSchema.Resolve(nil)
	if err != nil {
		return err
	}
	outputSchema, err := jsonschema.For[Out](nil)
	if err != nil {
		return err
	}
	tool.InputSchema, tool.OutputSchema = inputSchema, outputSchema
	server.AddTool(tool, func(ctx context.Context, request *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
		input := defaults
		var result mcp.CallToolResult
		if err := decodeJSON(request.Params.Arguments, &input, resolved); err != nil {
			result.SetError(err)
			return &result, nil
		}
		out, err := run(ctx, input)
		if err != nil {
			result.SetError(err)
			return &result, nil
		}
		data, err := json.Marshal(out)
		if err != nil {
			return nil, err
		}
		result.Content = []mcp.Content{&mcp.TextContent{Text: string(data)}}
		result.StructuredContent = json.RawMessage(data)
		return &result, nil
	})
	return nil
}
