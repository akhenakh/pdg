package engine

import (
	"math"
	"testing"
)

// A caller may reuse the same input tensors for several Runs (BenchmarkSynth
// does, and so can a library user). Recycling must never touch them: they are
// marked shared when they enter the environment.
func TestRunReusesInputs(t *testing.T) {
	g, err := LoadFile("../assets/paradee.bin")
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]int64, 60)
	for i := range ids {
		ids[i] = int64(40 + i%70)
	}
	ids[0], ids[len(ids)-1] = 0, 0
	in := map[string]*Tensor{
		"input_ids": {Kind: I64, Shape: []int{1, len(ids)}, I: ids},
		"speed":     {Kind: F32, Shape: []int{1}, F: []float32{1}},
	}
	first, err := g.Run(in, 7)
	if err != nil {
		t.Fatalf("first run: %v", err)
	}
	if got := len(in["speed"].F); got != 1 {
		t.Fatalf("speed tensor was recycled: len(F) = %d", got)
	}
	second, err := g.Run(in, 7)
	if err != nil {
		t.Fatalf("second run with recycled inputs: %v", err)
	}
	a, b := first["waveform"].F, second["waveform"].F
	if len(a) != len(b) {
		t.Fatalf("lengths %d and %d differ", len(a), len(b))
	}
	var maxAbs float64
	for i := range a {
		if d := math.Abs(float64(a[i] - b[i])); d > maxAbs {
			maxAbs = d
		}
	}
	if maxAbs != 0 {
		t.Fatalf("repeated run differs by %g", maxAbs)
	}
}
