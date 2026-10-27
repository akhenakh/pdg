package engine

import (
	"fmt"
	"math"
	"math/rand/v2"
	"sync"
	"testing"
)

// intList builds the []any representation the attribute helpers expect.
func intList(v ...int) []any {
	a := make([]any, len(v))
	for i, x := range v {
		a[i] = float64(x)
	}
	return a
}

func mustErr(t *testing.T, name string, fn func() error) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("%s panicked: %v", name, r)
		}
	}()
	if err := fn(); err == nil {
		t.Fatalf("%s: expected an error", name)
	}
}

func refConv(x, w, bias []float32, N, C, L, M, Cg, K, group, stride, dilation, pad int) []float32 {
	Lout := (L+2*pad-dilation*(K-1)-1)/stride + 1
	if Lout < 0 {
		Lout = 0
	}
	out := make([]float32, N*M*Lout)
	for n := 0; n < N; n++ {
		for oc := 0; oc < M; oc++ {
			g := oc / (M / group)
			for o := 0; o < Lout; o++ {
				sum := bias[oc]
				for ic := 0; ic < Cg; ic++ {
					for k := 0; k < K; k++ {
						p := o*stride - pad + k*dilation
						if p < 0 || p >= L {
							continue
						}
						sum += x[(n*C+g*Cg+ic)*L+p] * w[(oc*Cg+ic)*K+k]
					}
				}
				out[(n*M+oc)*Lout+o] = sum
			}
		}
	}
	return out
}

func TestConvGroupedBatch(t *testing.T) {
	const N = 2
	cases := []struct {
		name                                    string
		C, L, M, Cg, K, group, stride, dil, pad int
	}{
		// The generic grouped path, which used to ignore the batch offset.
		{"grouped-dilated", 4, 7, 4, 2, 3, 2, 1, 2, 1},
		{"depthwise-dilated", 4, 8, 4, 1, 3, 4, 1, 2, 1},
		// group=1 with stride 2 also takes the generic path.
		{"strided", 3, 9, 2, 3, 3, 1, 2, 1, 2},
	}
	for _, c := range cases {
		x := ruleData(int64(N * c.C * c.L))
		w := ruleData(int64(c.M * c.Cg * c.K))
		b := ruleData(int64(c.M))
		n := &Node{Op: "Conv", In: []string{"x", "w", "b"}, Out: []string{"y"}, Attrs: map[string]any{
			"group":     float64(c.group),
			"strides":   intList(c.stride),
			"dilations": intList(c.dil),
			"pads":      intList(c.pad, c.pad),
		}}
		env := map[string]*Tensor{
			"x": {Kind: F32, Shape: []int{N, c.C, c.L}, F: x},
			"w": {Kind: F32, Shape: []int{c.M, c.Cg, c.K}, F: w},
			"b": {Kind: F32, Shape: []int{c.M}, F: b},
		}
		if err := convNode(n, env); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		want := refConv(x, w, b, N, c.C, c.L, c.M, c.Cg, c.K, c.group, c.stride, c.dil, c.pad)
		got := env["y"].F
		if len(got) != len(want) {
			t.Fatalf("%s: got %d elements, want %d", c.name, len(got), len(want))
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%s: elem %d = %v, want %v", c.name, i, got[i], want[i])
			}
		}
	}
}

func TestGemmBroadcastC(t *testing.T) {
	const M, K, N = 3, 4, 5
	a := ruleData(M * K)
	b := ruleData(K * N)
	cfull := ruleData(M * N)

	cases := []struct {
		name string
		c    *Tensor
		at   func(i, j int) float32
	}{
		{
			name: "scalar",
			c:    &Tensor{Kind: F32, Shape: []int{}, F: []float32{2}},
			at:   func(i, j int) float32 { return 2 },
		},
		{
			name: "rank1-scalar",
			c:    &Tensor{Kind: F32, Shape: []int{1}, F: []float32{2}},
			at:   func(i, j int) float32 { return 2 },
		},
		{
			name: "row",
			c:    &Tensor{Kind: F32, Shape: []int{N}, F: append([]float32(nil), cfull[:N]...)},
			at:   func(i, j int) float32 { return cfull[j] },
		},
		{
			name: "row-2d",
			c:    &Tensor{Kind: F32, Shape: []int{1, N}, F: append([]float32(nil), cfull[:N]...)},
			at:   func(i, j int) float32 { return cfull[j] },
		},
		{
			name: "col",
			c:    &Tensor{Kind: F32, Shape: []int{M, 1}, F: []float32{cfull[0], cfull[N], cfull[2*N]}},
			at:   func(i, j int) float32 { return cfull[i*N] },
		},
		{
			name: "full",
			c:    &Tensor{Kind: F32, Shape: []int{M, N}, F: append([]float32(nil), cfull...)},
			at:   func(i, j int) float32 { return cfull[i*N+j] },
		},
	}
	const alpha, beta = float32(1.5), float32(0.25)
	for _, c := range cases {
		n := &Node{Op: "Gemm", In: []string{"a", "b", "c"}, Out: []string{"y"}, Attrs: map[string]any{
			"alpha": float64(alpha),
			"beta":  float64(beta),
		}}
		env := map[string]*Tensor{
			"a": {Kind: F32, Shape: []int{M, K}, F: a},
			"b": {Kind: F32, Shape: []int{K, N}, F: b},
			"c": c.c,
		}
		if err := gemmNode(n, env); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		got := env["y"].F
		for i := 0; i < M; i++ {
			for j := 0; j < N; j++ {
				var sum float32
				for k := 0; k < K; k++ {
					sum += a[i*K+k] * b[k*N+j]
				}
				want := alpha*sum + beta*c.at(i, j)
				if got[i*N+j] != want {
					t.Fatalf("%s: [%d,%d] = %v, want %v", c.name, i, j, got[i*N+j], want)
				}
			}
		}
	}

	// A C that does not broadcast to [M,N] is a model error, not a panic.
	bad := &Tensor{Kind: F32, Shape: []int{M}, F: cfull[:M]}
	n := &Node{Op: "Gemm", In: []string{"a", "b", "c"}, Out: []string{"y"}, Attrs: map[string]any{
		"beta": 0.5,
	}}
	env := map[string]*Tensor{
		"a": {Kind: F32, Shape: []int{M, K}, F: a},
		"b": {Kind: F32, Shape: []int{K, N}, F: b},
		"c": bad,
	}
	mustErr(t, "gemm bad C", func() error { return gemmNode(n, env) })

	// beta=0 means C is ignored, so an incompatible C must not be read.
	n.Attrs["beta"] = 0.0
	if err := gemmNode(n, env); err != nil {
		t.Fatalf("beta=0 with unused C: %v", err)
	}
}

func lstmEnv(x, w, r, b []float32, dirs, T, batch, input, hidden int) map[string]*Tensor {
	env := map[string]*Tensor{
		"x": {Kind: F32, Shape: []int{T, batch, input}, F: x},
		"w": {Kind: F32, Shape: []int{dirs, 4 * hidden, input}, F: w},
		"r": {Kind: F32, Shape: []int{dirs, 4 * hidden, hidden}, F: r},
		"b": {Kind: F32, Shape: []int{dirs, 8 * hidden}, F: b},
	}
	return env
}

func runLSTM(t *testing.T, direction string, env map[string]*Tensor, hidden int) map[string]*Tensor {
	t.Helper()
	n := &Node{Op: "LSTM", In: []string{"x", "w", "r", "b"}, Out: []string{"y", "yh", "yc"}, Attrs: map[string]any{
		"hidden_size": float64(hidden),
		"direction":   direction,
	}}
	if err := lstmNode(n, env); err != nil {
		t.Fatalf("%s: %v", direction, err)
	}
	return env
}

func reverseTime(x []float32, T, batch, input int) []float32 {
	out := make([]float32, len(x))
	for t := 0; t < T; t++ {
		copy(out[t*batch*input:(t+1)*batch*input], x[(T-1-t)*batch*input:(T-t)*batch*input])
	}
	return out
}

func TestLSTMReverse(t *testing.T) {
	const T, batch, input, hidden = 3, 2, 2, 2
	x := ruleData(T * batch * input)
	w := ruleData(4 * hidden * input)
	r := ruleData(4 * hidden * hidden)
	b := ruleData(8 * hidden)

	fwd := runLSTM(t, "forward", lstmEnv(x, w, r, b, 1, T, batch, input, hidden), hidden)
	xr := reverseTime(x, T, batch, input)
	fwdRev := runLSTM(t, "forward", lstmEnv(xr, w, r, b, 1, T, batch, input, hidden), hidden)
	rev := runLSTM(t, "reverse", lstmEnv(x, w, r, b, 1, T, batch, input, hidden), hidden)

	yF, yR := fwd["y"].F, rev["y"].F
	for ti := 0; ti < T; ti++ {
		for d := 0; d < 1; d++ {
			for bi := 0; bi < batch; bi++ {
				for j := 0; j < hidden; j++ {
					got := yR[((ti*1+d)*batch+bi)*hidden+j]
					want := fwdRev["y"].F[(((T-1-ti)*1+d)*batch+bi)*hidden+j]
					if got != want {
						t.Fatalf("reverse Y[%d,%d,%d,%d] = %v, want %v", ti, d, bi, j, got, want)
					}
				}
			}
		}
	}
	for _, name := range []string{"yh", "yc"} {
		want := fwdRev[name].F
		got := rev[name].F
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("reverse %s elem %d = %v, want %v", name, i, got[i], want[i])
			}
		}
	}

	// Bidirectional: dir 0 is forward, dir 1 is reverse of the same weights.
	w2 := append(append([]float32(nil), w...), w...)
	r2 := append(append([]float32(nil), r...), r...)
	b2 := append(append([]float32(nil), b...), b...)
	bi2 := runLSTM(t, "bidirectional", lstmEnv(x, w2, r2, b2, 2, T, batch, input, hidden), hidden)
	yB := bi2["y"].F
	for ti := 0; ti < T; ti++ {
		for bi := 0; bi < batch; bi++ {
			for j := 0; j < hidden; j++ {
				if got, want := yB[((ti*2+0)*batch+bi)*hidden+j], yF[((ti*1+0)*batch+bi)*hidden+j]; got != want {
					t.Fatalf("bidir forward [%d,%d,%d] = %v, want %v", ti, bi, j, got, want)
				}
				if got, want := yB[((ti*2+1)*batch+bi)*hidden+j], yR[((ti*1+0)*batch+bi)*hidden+j]; got != want {
					t.Fatalf("bidir reverse [%d,%d,%d] = %v, want %v", ti, bi, j, got, want)
				}
			}
		}
	}
}

func TestLSTMValidation(t *testing.T) {
	const T, batch, input, hidden = 2, 1, 2, 2
	x := ruleData(T * batch * input)
	w := ruleData(4 * hidden * input)
	r := ruleData(4 * hidden * hidden)
	b := ruleData(8 * hidden)
	mk := func(mut func(*Node, map[string]*Tensor)) func() error {
		return func() error {
			n := &Node{Op: "LSTM", In: []string{"x", "w", "r", "b"}, Out: []string{"y"}, Attrs: map[string]any{
				"hidden_size": float64(hidden),
			}}
			env := lstmEnv(x, w, r, b, 1, T, batch, input, hidden)
			mut(n, env)
			return lstmNode(n, env)
		}
	}
	mustErr(t, "bad W", mk(func(n *Node, env map[string]*Tensor) {
		env["w"] = &Tensor{Kind: F32, Shape: []int{1, 4 * hidden, input + 1}, F: ruleData(4 * hidden * (input + 1))}
	}))
	mustErr(t, "sequence_lens", mk(func(n *Node, env map[string]*Tensor) {
		n.In = []string{"x", "w", "r", "b", "seq"}
	}))
	mustErr(t, "peepholes", mk(func(n *Node, env map[string]*Tensor) {
		n.In = []string{"x", "w", "r", "b", "", "", "", "p"}
	}))
	mustErr(t, "direction", mk(func(n *Node, env map[string]*Tensor) {
		n.Attrs["direction"] = "sideways"
	}))
	mustErr(t, "layout", mk(func(n *Node, env map[string]*Tensor) {
		n.Attrs["layout"] = 1.0
	}))
	mustErr(t, "clip", mk(func(n *Node, env map[string]*Tensor) {
		n.Attrs["clip"] = 1.0
	}))
	mustErr(t, "initial_h", mk(func(n *Node, env map[string]*Tensor) {
		n.In = append(n.In, "", "h0")
		env["h0"] = &Tensor{Kind: F32, Shape: []int{1, batch, hidden + 1}, F: ruleData(batch * (hidden + 1))}
	}))
}

func TestConcurrentRunSharedInputs(t *testing.T) {
	g := &Graph{
		Inputs:  []string{"x"},
		Outputs: []string{"y"},
		Nodes: []Node{
			{Op: "Reshape", In: []string{"w", "shape"}, Out: []string{"w2"}},
			{Op: "Add", In: []string{"w2", "x"}, Out: []string{"y"}},
		},
		init: map[string]*Tensor{
			"w":     {Kind: F32, Shape: []int{2, 2}, F: []float32{1, 2, 3, 4}},
			"shape": {Kind: I64, Shape: []int{1}, I: []int64{4}},
		},
	}
	g.computeLastUse()
	x := &Tensor{Kind: F32, Shape: []int{4}, F: []float32{10, 20, 30, 40}}
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for w := 0; w < 8; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				out, err := g.Run(map[string]*Tensor{"x": x}, 1)
				if err != nil {
					errs <- err
					return
				}
				got := out["y"].F
				want := []float32{11, 22, 33, 44}
				for j := range want {
					if got[j] != want[j] {
						errs <- fmt.Errorf("y[%d] = %v, want %v", j, got[j], want[j])
						return
					}
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
}

func TestEmptyTensorOps(t *testing.T) {
	// ReduceMean over an empty reduced axis used to divide 0/0 as integers.
	env := map[string]*Tensor{
		"x":    {Kind: F32, Shape: []int{0, 5}},
		"axes": {Kind: I64, Shape: []int{1}, I: []int64{1}},
	}
	if err := reduceNode(&Node{Op: "ReduceMean", In: []string{"x", "axes"}, Out: []string{"y"}}, env, reduceMean); err != nil {
		t.Fatalf("f32 reduce: %v", err)
	}
	if len(env["y"].F) != 0 {
		t.Fatalf("f32 reduce produced %d elements", len(env["y"].F))
	}

	env = map[string]*Tensor{
		"x":    {Kind: F64, Shape: []int{0, 5}},
		"axes": {Kind: I64, Shape: []int{1}, I: []int64{1}},
	}
	if err := reduceNode(&Node{Op: "ReduceMean", In: []string{"x", "axes"}, Out: []string{"y"}}, env, reduceMean); err != nil {
		t.Fatalf("f64 reduce: %v", err)
	}
	if len(env["y"].F64) != 0 {
		t.Fatalf("f64 reduce produced %d elements", len(env["y"].F64))
	}

	// A zero-size non-reduced axis still has outputs: the mean over nothing is NaN.
	env = map[string]*Tensor{
		"x":    {Kind: F32, Shape: []int{2, 0}},
		"axes": {Kind: I64, Shape: []int{1}, I: []int64{1}},
	}
	if err := reduceNode(&Node{Op: "ReduceMean", In: []string{"x", "axes"}, Out: []string{"y"}}, env, reduceMean); err != nil {
		t.Fatalf("empty reduce axis: %v", err)
	}
	for i, v := range env["y"].F {
		if !math.IsNaN(float64(v)) {
			t.Fatalf("mean over empty axis [%d] = %v, want NaN", i, v)
		}
	}

	// Resize of an empty tensor keeps the empty axis with scales, and rejects
	// sizes that would create elements from nothing.
	env = map[string]*Tensor{
		"x":      {Kind: F32, Shape: []int{2, 0}},
		"scales": {Kind: F32, Shape: []int{2}, F: []float32{1, 2}},
	}
	if err := resizeNode(&Node{Op: "Resize", In: []string{"x", "", "scales"}, Out: []string{"y"}}, env); err != nil {
		t.Fatalf("resize scales: %v", err)
	}
	if got := env["y"].Shape; !sameShape(got, []int{2, 0}) {
		t.Fatalf("resize scales shape = %v, want [2 0]", got)
	}
	for _, sizes := range [][]int64{{2, 0}, {2, 3}} {
		env = map[string]*Tensor{
			"x":     {Kind: F32, Shape: []int{2, 0}},
			"sizes": {Kind: I64, Shape: []int{2}, I: sizes},
		}
		mustErr(t, "resize empty", func() error {
			return resizeNode(&Node{Op: "Resize", In: []string{"x", "", "", "sizes"}, Out: []string{"y"}}, env)
		})
	}

	// Constant pad can fill an empty axis; edge/reflect cannot sample it.
	env = map[string]*Tensor{
		"x":    {Kind: F32, Shape: []int{2, 0}},
		"pads": {Kind: I64, Shape: []int{4}, I: []int64{0, 1, 0, 0}},
		"val":  {Kind: F32, Shape: []int{}, F: []float32{0.5}},
	}
	if err := padNode(&Node{Op: "Pad", In: []string{"x", "pads", "val"}, Out: []string{"y"}}, env); err != nil {
		t.Fatalf("constant pad: %v", err)
	}
	for i, v := range env["y"].F {
		if v != 0.5 {
			t.Fatalf("constant pad [%d] = %v, want 0.5", i, v)
		}
	}
	for _, mode := range []string{"edge", "reflect"} {
		env = map[string]*Tensor{
			"x":    {Kind: F32, Shape: []int{2, 0}},
			"pads": {Kind: I64, Shape: []int{4}, I: []int64{0, 1, 0, 0}},
		}
		n := &Node{Op: "Pad", In: []string{"x", "pads"}, Out: []string{"y"}, Attrs: map[string]any{"mode": mode}}
		mustErr(t, mode+" pad empty", func() error { return padNode(n, env) })
	}
	// The generic (non-F32) path must not read a negative index either.
	env = map[string]*Tensor{
		"x":    {Kind: F64, Shape: []int{2, 0}},
		"pads": {Kind: I64, Shape: []int{4}, I: []int64{0, 1, 0, 0}},
	}
	n := &Node{Op: "Pad", In: []string{"x", "pads"}, Out: []string{"y"}, Attrs: map[string]any{"mode": "constant"}}
	if err := padNode(n, env); err != nil {
		t.Fatalf("f64 constant pad: %v", err)
	}
}

func TestOpInputValidation(t *testing.T) {
	f32 := &Tensor{Kind: F32, Shape: []int{2, 3}, F: ruleData(6)}
	i64 := func(v ...int64) *Tensor { return &Tensor{Kind: I64, Shape: []int{len(v)}, I: v} }

	mustErr(t, "cumsum no axis", func() error {
		return cumsumNode(&Node{Op: "CumSum", In: []string{"x"}, Out: []string{"y"}},
			map[string]*Tensor{"x": f32})
	})
	mustErr(t, "cumsum float axis", func() error {
		return cumsumNode(&Node{Op: "CumSum", In: []string{"x", "a"}, Out: []string{"y"}},
			map[string]*Tensor{"x": f32, "a": {Kind: F32, Shape: []int{1}, F: []float32{0}}})
	})
	mustErr(t, "slice no starts", func() error {
		return sliceNode(&Node{Op: "Slice", In: []string{"x"}, Out: []string{"y"}},
			map[string]*Tensor{"x": f32})
	})
	mustErr(t, "slice short axes", func() error {
		return sliceNode(&Node{Op: "Slice", In: []string{"x", "s", "e", "a"}, Out: []string{"y"}},
			map[string]*Tensor{"x": f32, "s": i64(0), "e": i64(1), "a": i64(0, 1)})
	})
	mustErr(t, "slice float starts", func() error {
		return sliceNode(&Node{Op: "Slice", In: []string{"x", "s", "e"}, Out: []string{"y"}},
			map[string]*Tensor{"x": f32, "s": {Kind: F32, Shape: []int{1}, F: []float32{0}}, "e": i64(1)})
	})
	mustErr(t, "pad no pads", func() error {
		return padNode(&Node{Op: "Pad", In: []string{"x"}, Out: []string{"y"}},
			map[string]*Tensor{"x": f32})
	})
	mustErr(t, "reduce float axes", func() error {
		return reduceNode(&Node{Op: "ReduceSum", In: []string{"x", "a"}, Out: []string{"y"}},
			map[string]*Tensor{"x": f32, "a": {Kind: F32, Shape: []int{1}, F: []float32{0}}}, reduceSum)
	})
	mustErr(t, "reduce axis range", func() error {
		return reduceNode(&Node{Op: "ReduceSum", In: []string{"x", "a"}, Out: []string{"y"}},
			map[string]*Tensor{"x": f32, "a": i64(-3)}, reduceSum)
	})
	mustErr(t, "gatherElements float indices", func() error {
		return gatherElementsNode(&Node{Op: "GatherElements", In: []string{"x", "i"}, Out: []string{"y"}},
			map[string]*Tensor{"x": f32, "i": {Kind: F32, Shape: []int{2, 3}, F: ruleData(6)}})
	})
	mustErr(t, "gatherElements axis", func() error {
		return gatherElementsNode(&Node{Op: "GatherElements", In: []string{"x", "i"}, Out: []string{"y"}, Attrs: map[string]any{"axis": 2.0}},
			map[string]*Tensor{"x": f32, "i": {Kind: I64, Shape: []int{2, 3}, I: make([]int64, 6)}})
	})
	mustErr(t, "gatherElements shape", func() error {
		return gatherElementsNode(&Node{Op: "GatherElements", In: []string{"x", "i"}, Out: []string{"y"}, Attrs: map[string]any{"axis": 1.0}},
			map[string]*Tensor{"x": f32, "i": {Kind: I64, Shape: []int{4, 3}, I: make([]int64, 12)}})
	})
	mustErr(t, "resize float sizes", func() error {
		return resizeNode(&Node{Op: "Resize", In: []string{"x", "", "", "s"}, Out: []string{"y"}},
			map[string]*Tensor{"x": f32, "s": {Kind: F32, Shape: []int{2}, F: []float32{2, 2}}})
	})
	mustErr(t, "resize negative sizes", func() error {
		return resizeNode(&Node{Op: "Resize", In: []string{"x", "", "", "s"}, Out: []string{"y"}},
			map[string]*Tensor{"x": f32, "s": i64(2, -1)})
	})
	mustErr(t, "concat dims", func() error {
		return concatNode(&Node{Op: "Concat", In: []string{"a", "b"}, Out: []string{"y"}, Attrs: map[string]any{"axis": 0.0}},
			map[string]*Tensor{
				"a": {Kind: F32, Shape: []int{2, 3}, F: ruleData(6)},
				"b": {Kind: F32, Shape: []int{2, 4}, F: ruleData(8)},
			})
	})
	mustErr(t, "split negative", func() error {
		return splitNode(&Node{Op: "Split", In: []string{"x", "s"}, Out: []string{"a", "b"}},
			map[string]*Tensor{"x": f32, "s": i64(-1, 7)})
	})
	mustErr(t, "expand negative", func() error {
		return expandNode(&Node{Op: "Expand", In: []string{"x", "s"}, Out: []string{"y"}},
			map[string]*Tensor{"x": f32, "s": i64(-1, 3)})
	})
	mustErr(t, "constantOfShape negative", func() error {
		return constantOfShapeNode(&Node{Op: "ConstantOfShape", In: []string{"s"}, Out: []string{"y"}},
			map[string]*Tensor{"s": i64(-1)})
	})
	mustErr(t, "range non-scalar", func() error {
		return rangeNode(&Node{Op: "Range", In: []string{"s", "l", "d"}, Out: []string{"y"}},
			map[string]*Tensor{
				"s": i64(0),
				"l": i64(2, 3),
				"d": i64(1),
			})
	})
	mustErr(t, "conv group 0", func() error {
		return convNode(&Node{Op: "Conv", In: []string{"x", "w"}, Out: []string{"y"}, Attrs: map[string]any{"group": 0.0}},
			map[string]*Tensor{
				"x": {Kind: F32, Shape: []int{1, 1, 4}, F: ruleData(4)},
				"w": {Kind: F32, Shape: []int{1, 1, 2}, F: ruleData(2)},
			})
	})
	mustErr(t, "matmul no b", func() error {
		return matmulNode(&Node{Op: "MatMul", In: []string{"a"}, Out: []string{"y"}},
			map[string]*Tensor{"a": f32})
	})
	mustErr(t, "gemm no c", func() error {
		a := &Tensor{Kind: F32, Shape: []int{1, 1}, F: []float32{1}}
		b := &Tensor{Kind: F32, Shape: []int{1, 1}, F: []float32{1}}
		return gemmNode(&Node{Op: "Gemm", In: []string{"a", "b", "c"}, Out: []string{"y"}, Attrs: map[string]any{"beta": 1.0}},
			map[string]*Tensor{"a": a, "b": b})
	})

	g := &Graph{}
	rng := rand.New(rand.NewPCG(1, 2))
	mustErr(t, "add missing operand", func() error {
		return g.exec(&Node{Op: "Add", In: []string{"a"}, Out: []string{"y"}},
			map[string]*Tensor{"a": f32}, rng)
	})
	mustErr(t, "where missing branch", func() error {
		return g.exec(&Node{Op: "Where", In: []string{"c", "x"}, Out: []string{"y"}},
			map[string]*Tensor{
				"c": {Kind: I64, Shape: []int{1}, I: []int64{1}},
				"x": {Kind: F32, Shape: []int{1}, F: []float32{1}},
			}, rng)
	})
	mustErr(t, "equal missing operand", func() error {
		return g.exec(&Node{Op: "Equal", In: []string{"a"}, Out: []string{"y"}},
			map[string]*Tensor{"a": f32}, rng)
	})
	mustErr(t, "where incompatible", func() error {
		return g.exec(&Node{Op: "Where", In: []string{"c", "x", "y"}, Out: []string{"z"}},
			map[string]*Tensor{
				"c": {Kind: I64, Shape: []int{2, 2}, I: make([]int64, 4)},
				"x": {Kind: F32, Shape: []int{2, 3}, F: ruleData(6)},
				"y": {Kind: F32, Shape: []int{3, 2}, F: ruleData(6)},
			}, rng)
	})
}
