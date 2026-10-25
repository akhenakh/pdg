package engine

import (
	"math"
	"math/rand/v2"
	"testing"
)

// The fast paths in the shape ops are exercised indirectly by TestReference,
// which replays the real graph; these compare them against a naive reference
// on random shapes so other graphs cannot silently break them.

func ruleData(n int64) []float32 {
	rng := rand.New(rand.NewPCG(11, 13))
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(rng.Float64()*2 - 1)
	}
	return s
}

func odometer(shape []int, f func(idx []int)) {
	n := numel(shape)
	idx := make([]int, len(shape))
	for i := 0; i < n; i++ {
		f(idx)
		for d := len(shape) - 1; d >= 0; d-- {
			idx[d]++
			if idx[d] < shape[d] {
				break
			}
			idx[d] = 0
		}
	}
}

func TestTransposeFastPaths(t *testing.T) {
	cases := []struct {
		shape []int
		perm  []int
	}{
		{[]int{128, 37}, []int{1, 0}},
		{[]int{3, 128, 37}, []int{0, 2, 1}},
		{[]int{2, 5, 7, 3}, []int{0, 2, 1, 3}},
		{[]int{2, 5, 1, 4, 3}, []int{2, 0, 3, 1, 4}},
		{[]int{4, 6, 5}, []int{1, 2, 0}},
	}
	for _, c := range cases {
		src := ruleData(int64(numel(c.shape)))
		outShape := make([]int, len(c.perm))
		for i, p := range c.perm {
			outShape[i] = c.shape[p]
		}
		attrs := map[string]any{"perm": make([]any, len(c.perm))}
		for i, p := range c.perm {
			attrs["perm"].([]any)[i] = float64(p)
		}
		n := &Node{Op: "Transpose", In: []string{"x"}, Out: []string{"y"}, Attrs: attrs}
		env := map[string]*Tensor{
			"x": {Kind: F32, Shape: c.shape, F: src},
		}
		if err := transposeNode(n, env); err != nil {
			t.Fatalf("%v %v: %v", c.shape, c.perm, err)
		}
		dst := env["y"].F
		srcStrides := strides(c.shape)
		want := make([]float32, len(src))
		os := strides(outShape)
		odometer(outShape, func(idx []int) {
			off, lin := 0, 0
			for d := range idx {
				off += idx[d] * srcStrides[c.perm[d]]
				lin += idx[d] * os[d]
			}
			want[lin] = src[off]
		})
		for i := range dst {
			if dst[i] != want[i] {
				t.Fatalf("%v %v: elem %d = %v, want %v", c.shape, c.perm, i, dst[i], want[i])
			}
		}
	}
}

func TestSliceFastPath(t *testing.T) {
	shape := []int{5, 7, 3}
	src := ruleData(int64(numel(shape)))
	start := []int{1, 2, 0}
	step := []int{1, 1, 1}
	outShape := []int{3, 4, 3}
	dst := make([]float32, numel(outShape))
	if !sliceF32(dst, src, shape, outShape, start, step) {
		t.Fatal("fast path declined")
	}
	srcStrides := strides(shape)
	want := make([]float32, len(dst))
	odometer(outShape, func(idx []int) {
		off := 0
		for d := range idx {
			off += (start[d] + idx[d]*step[d]) * srcStrides[d]
		}
		lin := 0
		os := strides(outShape)
		for d := range idx {
			lin += idx[d] * os[d]
		}
		want[lin] = src[off]
	})
	for i := range dst {
		if dst[i] != want[i] {
			t.Fatalf("elem %d = %v, want %v", i, dst[i], want[i])
		}
	}
}

func TestPadLastAxis(t *testing.T) {
	const rows, inner, before, after = 4, 5, 3, 2
	src := ruleData(rows * inner)
	outLen := inner + before + after
	for _, mode := range []string{"constant", "reflect", "edge"} {
		dst := make([]float32, rows*outLen)
		if !padLastAxisF32(dst, src, rows, inner, outLen, before, mode, 0.25) {
			t.Fatalf("%s: declined", mode)
		}
		for r := 0; r < rows; r++ {
			for j := 0; j < outLen; j++ {
				i := j - before
				var want float32
				switch mode {
				case "constant":
					if i < 0 || i >= inner {
						want = 0.25
					} else {
						want = src[r*inner+i]
					}
				case "reflect":
					k := reflectIndex(i, inner)
					want = src[r*inner+k]
				case "edge":
					if i < 0 {
						i = 0
					}
					if i >= inner {
						i = inner - 1
					}
					want = src[r*inner+i]
				}
				if got := dst[r*outLen+j]; got != want {
					t.Fatalf("%s: row %d col %d = %v, want %v", mode, r, j, got, want)
				}
			}
		}
	}
}

func TestExpandF32(t *testing.T) {
	cases := []struct{ from, to []int }{
		{[]int{1, 1, 7}, []int{1, 5, 7}},
		{[]int{1, 5, 1}, []int{1, 5, 7}},
		{[]int{1}, []int{4, 3}},
		{[]int{3, 1}, []int{2, 3, 4}},
	}
	for _, c := range cases {
		src := ruleData(int64(numel(c.from)))
		target := make([]int64, len(c.to))
		for i, d := range c.to {
			target[i] = int64(d)
		}
		n := &Node{Op: "Expand", In: []string{"x", "shape"}, Out: []string{"y"}}
		env := map[string]*Tensor{
			"x":     {Kind: F32, Shape: c.from, F: src},
			"shape": {Kind: I64, Shape: []int{len(c.to)}, I: target},
		}
		if err := expandNode(n, env); err != nil {
			t.Fatalf("%v -> %v: %v", c.from, c.to, err)
		}
		dst := env["y"].F
		srcStrides := broadcastStrides(c.from, c.to)
		want := make([]float32, len(dst))
		odometer(c.to, func(idx []int) {
			off := 0
			for d := range idx {
				off += idx[d] * srcStrides[d]
			}
			lin := 0
			os := strides(c.to)
			for d := range idx {
				lin += idx[d] * os[d]
			}
			want[lin] = src[off]
		})
		for i := range dst {
			if dst[i] != want[i] {
				t.Fatalf("%v -> %v: elem %d = %v, want %v", c.from, c.to, i, dst[i], want[i])
			}
		}
	}
}

func TestResizeNearestLastAxis(t *testing.T) {
	const rows, inLen, outLen = 3, 5, 12
	src := ruleData(rows * inLen)
	dst := make([]float32, rows*outLen)
	if !resizeNearestLastAxis(dst, src, []int{1, rows, inLen}, []int{1, rows, outLen}, []float32{1, 1, float32(outLen) / inLen}, nil, "floor") {
		t.Fatal("fast path declined")
	}
	for r := 0; r < rows; r++ {
		for j := 0; j < outLen; j++ {
			k := int(math.Floor(float64(j) * float64(inLen) / float64(outLen)))
			if k >= inLen {
				k = inLen - 1
			}
			if got, want := dst[r*outLen+j], src[r*inLen+k]; got != want {
				t.Fatalf("row %d col %d = %v, want %v", r, j, got, want)
			}
		}
	}
}
