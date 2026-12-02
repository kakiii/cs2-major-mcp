package major

import (
	"math"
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
	for _, scale := range []float64{-1, 4, math.NaN(), math.Inf(1)} {
		if _, err := replay(Stage{VRSScale: &scale}); err == nil {
			t.Fatalf("accepted invalid vrs_scale %v", scale)
		}
	}
}
