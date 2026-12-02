package major

import (
	"math"
	"reflect"
	"strings"
	"testing"
)

func TestSeriesVRSCalibration(t *testing.T) {
	got := seriesWinProbability(400, 3, 1)
	if math.Abs(got-1300.0/1331) > 1e-12 {
		t.Fatalf("default VRS scale changed formula: %.12f", got)
	}
	if p := seriesWinProbability(400, 3, 0.26); !(p > 0.5 && p < got) {
		t.Fatalf("calibration must flatten the favorite: %.12f", p)
	}
	if p := seriesWinProbability(400, 3, 0); p != 0.5 {
		t.Fatalf("zero scale must give equal odds: %.12f", p)
	}
}

func TestInvalidVRSScale(t *testing.T) {
	stage := Stage{Teams: strings.Fields("A B C D E F G H I J K L M N O P")}
	for _, scale := range []float64{-1, 4, math.NaN(), math.Inf(1)} {
		stage.VRSScale = &scale
		if _, err := StageStatus(stage); err == nil || err.Error() != "vrs_scale must be between 0 and 3" {
			t.Fatalf("vrs_scale %v: want scale validation error, got %v", scale, err)
		}
	}
}

func TestSimulateUsesVRSScale(t *testing.T) {
	stage := Stage{Teams: strings.Fields("A B C D E F G H I J K L M N O P")}
	const trials, seed = 100, 42
	equalOdds, err := Simulate(stage, trials, seed, nil)
	if err != nil {
		t.Fatal(err)
	}
	stage.Ratings = make(map[string]*float64)
	for i, team := range stage.Teams {
		rating := 1e308
		if i >= len(stage.Teams)/2 {
			rating = -rating
		}
		stage.Ratings[team] = &rating
	}
	defaultOdds, err := Simulate(stage, trials, seed, nil)
	if err != nil {
		t.Fatal(err)
	}
	if reflect.DeepEqual(defaultOdds, equalOdds) {
		t.Fatal("default scale ignored the ratings")
	}
	scale := 1.0
	stage.VRSScale = &scale
	unitOdds, err := Simulate(stage, trials, seed, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(defaultOdds, unitOdds) {
		t.Fatal("omitted scale must match scale 1")
	}
	scale = 0
	zeroOdds, err := Simulate(stage, trials, seed, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(equalOdds, zeroOdds) {
		t.Fatal("zero scale must give equal odds even when a ratings gap overflows")
	}
}
