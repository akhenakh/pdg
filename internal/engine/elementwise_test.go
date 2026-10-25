package engine

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestMath32Accuracy(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 9))
	const n = 200000
	for i := 0; i < n; i++ {
		x := float32(rng.Float64()*20 - 10)
		if d := math.Abs(float64(erf32(x) - float32(math.Erf(float64(x))))); d > 2e-6 {
			t.Fatalf("erf32(%v) off by %g", x, d)
		}
		if d := math.Abs(float64(exp32(x) - float32(math.Exp(float64(x))))); d > 2e-6*math.Abs(float64(exp32(x))) {
			t.Fatalf("exp32(%v) off by %g", x, d)
		}
		if d := math.Abs(float64(tanh32(x) - float32(math.Tanh(float64(x))))); d > 2e-6 {
			t.Fatalf("tanh32(%v) off by %g", x, d)
		}
		if d := math.Abs(float64(sigmoid32(x) - float32(1/(1+math.Exp(-float64(x)))))); d > 2e-6 {
			t.Fatalf("sigmoid32(%v) off by %g", x, d)
		}
	}
	for i := 0; i < n; i++ {
		// Wider than the graph's +-541 rad, with sub-ulp steps near zero.
		x := float32(rng.Float64()*1200 - 600)
		if i%3 == 0 {
			x = float32(rng.Float64()*2 - 1)
		}
		if d := math.Abs(float64(sin32(x) - float32(math.Sin(float64(x))))); d > 1e-6 {
			t.Fatalf("sin32(%v) = %v, off by %g", x, sin32(x), d)
		}
		if d := math.Abs(float64(cos32(x) - float32(math.Cos(float64(x))))); d > 1e-6 {
			t.Fatalf("cos32(%v) = %v, off by %g", x, cos32(x), d)
		}
	}
}

func TestBinOpF32MatchesGeneric(t *testing.T) {
	cases := []struct{ a, b []int }{
		{[]int{7}, []int{7}},
		{[]int{6, 7}, []int{1, 6, 7}},
		{[]int{6, 7}, []int{6, 1}},
		{[]int{1, 6, 7}, []int{6, 1}},
		{[]int{7}, []int{1, 5, 7}},
		{[]int{2, 3, 4}, []int{2, 1, 4}},
		{[]int{2, 3, 4}, []int{1, 3, 4}},
		{[]int{2, 3, 4}, []int{3, 4}},
		{[]int{2, 3, 4}, []int{2, 3, 1}},
		{[]int{2, 3, 4}, []int{4}},
		{[]int{1, 1}, []int{1, 1}},
		{[]int{5}, []int{}},
		{[]int{}, []int{5}},
		{[]int{2, 3, 4}, []int{1, 1, 1}},
		{[]int{3, 1, 5}, []int{2, 3, 1, 5}},
	}
	rng := rand.New(rand.NewPCG(3, 5))
	fill := func(shape []int) *Tensor {
		out := newF32(shape...)
		for i := range out.F {
			out.F[i] = float32(rng.Float64()*4 - 2)
			if i%11 == 0 {
				out.F[i] = 0
			}
		}
		return out
	}
	for _, c := range cases {
		a, b := fill(c.a), fill(c.b)
		for _, op := range []string{"Add", "Sub", "Mul", "Div"} {
			if op == "Div" {
				for i := range b.F {
					if b.F[i] == 0 {
						b.F[i] = 1
					}
				}
			}
			got, err := binOpF32(op, a, b)
			if err != nil {
				t.Fatalf("%s %v %v: %v", op, c.a, c.b, err)
			}
			want, err := binOp(a, b, arithFunc(op, F32))
			if err != nil {
				t.Fatalf("%s %v %v: %v", op, c.a, c.b, err)
			}
			if !sameShape(got.Shape, want.Shape) || len(got.F) != len(want.F) {
				t.Fatalf("%s %v %v: shape %v, want %v", op, c.a, c.b, got.Shape, want.Shape)
			}
			for i := range got.F {
				if d := math.Abs(float64(got.F[i] - want.F[i])); d > 1e-5 {
					t.Fatalf("%s %v %v: elem %d = %v, want %v", op, c.a, c.b, i, got.F[i], want.F[i])
				}
			}
		}
	}
}
