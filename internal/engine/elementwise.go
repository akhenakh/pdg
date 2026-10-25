package engine

import "math"

// Elementwise float32 kernels.
//
// The generic path (binOp/unaryNode in tensor.go and exec.go) converts every
// element to float64, applies an indirect call, and converts back. That is
// fine for the shape-only and integer ops, but on this model Add/Mul/Div/Sub
// and the unary activations are together the largest single cost of a
// sentence, so they get float32 fast paths with the broadcast pattern
// resolved once per node instead of once per element.
//
// The patterns that actually occur in the Paradee graph are:
//
//	[76 49] op [1 76 49]   trailing tensor repeated as contiguous blocks
//	[1 150 49] op [150 1]  one scalar per innermost row
//	[192] op [1 500 192]   one scalar per innermost row
//	[75 4997] op [75 4997] plain elementwise
//	[3 239808] op []       scalar

type epMode uint8

const (
	epFull epMode = iota
	epGeneric
	epScalarB // b holds a single value
	epScalarA // a holds a single value
	epBlockB  // b is one contiguous block of p elements, repeated
	epBlockA
	epRowB // b holds one value per innermost row of length p
	epRowA
)

type epPlan struct {
	mode epMode
	p    int
}

// newPlan classifies a pair of operands against the broadcast output shape.
func newPlan(a, b *Tensor, out []int) epPlan {
	on, an, bn := numel(out), a.Numel(), b.Numel()
	switch {
	case an == on && bn == on:
		return epPlan{mode: epFull}
	case an == on && bn == 1:
		return epPlan{mode: epScalarB}
	case bn == on && an == 1:
		return epPlan{mode: epScalarA}
	case an == on:
		if p, ok := blockPeriod(b, out); ok {
			return epPlan{mode: epBlockB, p: p}
		}
		if p, ok := rowPeriod(b, out, on); ok {
			return epPlan{mode: epRowB, p: p}
		}
	case bn == on:
		if p, ok := blockPeriod(a, out); ok {
			return epPlan{mode: epBlockA, p: p}
		}
		if p, ok := rowPeriod(a, out, on); ok {
			return epPlan{mode: epRowA, p: p}
		}
	}
	return epPlan{mode: epGeneric}
}

// blockPeriod reports whether t tiles out as contiguous blocks of t.Numel()
// elements: its trailing dimensions must equal out's, any leading dimensions
// of t must be 1, and the missing leading dimensions of out just repeat the
// block.
func blockPeriod(t *Tensor, out []int) (int, bool) {
	tr := t.Shape
	if len(tr) > len(out) {
		return 0, false
	}
	off := len(out) - len(tr)
	k := 0
	for i := len(tr) - 1; i >= 0; i-- {
		if tr[i] != out[off+i] {
			break
		}
		k++
	}
	if k == 0 {
		return 0, false
	}
	for i := 0; i < len(tr)-k; i++ {
		if tr[i] != 1 {
			return 0, false
		}
	}
	p := 1
	for i := len(out) - k; i < len(out); i++ {
		p *= out[i]
	}
	if p != t.Numel() {
		return 0, false
	}
	return p, true
}

// rowPeriod reports whether t supplies one scalar per innermost row of out,
// in row order.
func rowPeriod(t *Tensor, out []int, on int) (int, bool) {
	rank := len(out)
	rowLen := out[rank-1]
	if rowLen < 2 || on%rowLen != 0 || t.Numel()*rowLen != on {
		return 0, false
	}
	tr := t.Shape
	if len(tr) == rank {
		if tr[rank-1] != 1 {
			return 0, false
		}
		tr = tr[:rank-1]
	}
	lead := out[:rank-1]
	off := len(lead) - len(tr)
	if off < 0 {
		return 0, false
	}
	for i := range tr {
		if tr[i] != lead[off+i] {
			return 0, false
		}
	}
	return rowLen, true
}

// ewOp selects the operation of the vectorized elementwise helpers.
type ewOp uint8

const (
	ewAdd ewOp = iota
	ewSub
	ewMul
	ewDiv
)

// The "B" modes (the repeating operand is b) are the ones the graph uses; the
// "A" modes only occur for Sub and Div, because Add and Mul are normalized by
// swapping their operands in binOpF32.

func applyAdd(dst, a, b []float32, pl epPlan) {
	switch pl.mode {
	case epFull:
		ewFull(ewAdd, dst, a, b)
	case epScalarB:
		ewConst(ewAdd, dst, a, b[0])
	case epBlockB:
		ewBlock(ewAdd, dst, a, b, pl.p)
	case epRowB:
		ewRow(ewAdd, dst, a, b, pl.p)
	case epScalarA:
		s := a[0]
		for i := range dst {
			dst[i] = s + b[i]
		}
	case epBlockA:
		for base := 0; base < len(dst); base += pl.p {
			d := dst[base : base+pl.p]
			for i := range d {
				d[i] = a[i] + b[base+i]
			}
		}
	case epRowA:
		for r := 0; r*pl.p < len(dst); r++ {
			s := a[r]
			d := dst[r*pl.p : (r+1)*pl.p]
			for i := range d {
				d[i] = s + b[r*pl.p+i]
			}
		}
	}
}

func applySub(dst, a, b []float32, pl epPlan) {
	switch pl.mode {
	case epFull:
		ewFull(ewSub, dst, a, b)
	case epScalarB:
		ewConst(ewSub, dst, a, b[0])
	case epBlockB:
		ewBlock(ewSub, dst, a, b, pl.p)
	case epRowB:
		ewRow(ewSub, dst, a, b, pl.p)
	case epScalarA:
		s := a[0]
		for i := range dst {
			dst[i] = s - b[i]
		}
	case epBlockA:
		for base := 0; base < len(dst); base += pl.p {
			d := dst[base : base+pl.p]
			for i := range d {
				d[i] = a[i] - b[base+i]
			}
		}
	case epRowA:
		for r := 0; r*pl.p < len(dst); r++ {
			s := a[r]
			d := dst[r*pl.p : (r+1)*pl.p]
			for i := range d {
				d[i] = s - b[r*pl.p+i]
			}
		}
	}
}

func applyMul(dst, a, b []float32, pl epPlan) {
	switch pl.mode {
	case epFull:
		ewFull(ewMul, dst, a, b)
	case epScalarB:
		ewConst(ewMul, dst, a, b[0])
	case epBlockB:
		ewBlock(ewMul, dst, a, b, pl.p)
	case epRowB:
		ewRow(ewMul, dst, a, b, pl.p)
	case epScalarA:
		s := a[0]
		for i := range dst {
			dst[i] = s * b[i]
		}
	case epBlockA:
		for base := 0; base < len(dst); base += pl.p {
			d := dst[base : base+pl.p]
			for i := range d {
				d[i] = a[i] * b[base+i]
			}
		}
	case epRowA:
		for r := 0; r*pl.p < len(dst); r++ {
			s := a[r]
			d := dst[r*pl.p : (r+1)*pl.p]
			for i := range d {
				d[i] = s * b[r*pl.p+i]
			}
		}
	}
}

func applyDiv(dst, a, b []float32, pl epPlan) {
	switch pl.mode {
	case epFull:
		ewFull(ewDiv, dst, a, b)
	case epScalarB:
		ewConst(ewDiv, dst, a, b[0])
	case epBlockB:
		ewBlock(ewDiv, dst, a, b, pl.p)
	case epRowB:
		ewRow(ewDiv, dst, a, b, pl.p)
	case epScalarA:
		s := a[0]
		for i := range dst {
			dst[i] = s / b[i]
		}
	case epBlockA:
		for base := 0; base < len(dst); base += pl.p {
			d := dst[base : base+pl.p]
			for i := range d {
				d[i] = a[i] / b[base+i]
			}
		}
	case epRowA:
		for r := 0; r*pl.p < len(dst); r++ {
			s := a[r]
			d := dst[r*pl.p : (r+1)*pl.p]
			for i := range d {
				d[i] = s / b[r*pl.p+i]
			}
		}
	}
}

// binOpF32 applies a float32 binary op, using the generic path for the
// broadcast patterns it does not cover.
func binOpF32(op string, a, b *Tensor) (*Tensor, error) {
	shape, err := broadcastShape(a.Shape, b.Shape)
	if err != nil {
		return nil, err
	}
	pl := newPlan(a, b, shape)
	if pl.mode == epGeneric {
		return binOp(a, b, arithFunc(op, F32))
	}
	if (op == "Add" || op == "Mul") && (pl.mode == epScalarA || pl.mode == epBlockA || pl.mode == epRowA) {
		// Commutative: put the repeating operand in b so there is one kernel
		// per pattern instead of two.
		a, b = b, a
		switch pl.mode {
		case epScalarA:
			pl.mode = epScalarB
		case epBlockA:
			pl.mode = epBlockB
		case epRowA:
			pl.mode = epRowB
		}
	}
	out := newF32(shape...)
	switch op {
	case "Add":
		applyAdd(out.F, a.F, b.F, pl)
	case "Sub":
		applySub(out.F, a.F, b.F, pl)
	case "Mul":
		applyMul(out.F, a.F, b.F, pl)
	default:
		applyDiv(out.F, a.F, b.F, pl)
	}
	return out, nil
}

// arithFunc returns the float64 closure the generic path uses.
func arithFunc(op string, kind Kind) func(float64, float64) float64 {
	if kind == I64 {
		switch op {
		case "Add":
			return func(x, y float64) float64 { return float64(int64(x) + int64(y)) }
		case "Sub":
			return func(x, y float64) float64 { return float64(int64(x) - int64(y)) }
		case "Mul":
			return func(x, y float64) float64 { return float64(int64(x) * int64(y)) }
		default:
			return func(x, y float64) float64 {
				if int64(y) == 0 {
					return 0
				}
				return float64(int64(x) / int64(y))
			}
		}
	}
	switch op {
	case "Add":
		return func(x, y float64) float64 { return x + y }
	case "Sub":
		return func(x, y float64) float64 { return x - y }
	case "Mul":
		return func(x, y float64) float64 { return x * y }
	default:
		return func(x, y float64) float64 { return x / y }
	}
}

// unaryFunc returns the float64 closure the generic path uses.
func unaryFunc(op string) func(float64) float64 {
	switch op {
	case "Neg":
		return func(x float64) float64 { return -x }
	case "Abs":
		return math.Abs
	case "Sin":
		return math.Sin
	case "Cos":
		return math.Cos
	case "Exp":
		return math.Exp
	case "Sqrt":
		return math.Sqrt
	case "Reciprocal":
		return func(x float64) float64 { return 1 / x }
	case "Tanh":
		return math.Tanh
	case "Erf":
		return math.Erf
	default: // Sigmoid
		return func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	}
}

// unaryF32 applies a float32 unary op. Ops it does not cover return nil.
func unaryF32(op string, t *Tensor) *Tensor {
	out := newTensor(F32, t.Shape)
	dst, src := out.F, t.F
	switch op {
	case "Neg":
		for i, v := range src {
			dst[i] = -v
		}
	case "Abs":
		for i, v := range src {
			if v < 0 {
				v = -v
			}
			dst[i] = v
		}
	case "Sin":
		for i, v := range src {
			dst[i] = sin32(v)
		}
	case "Cos":
		for i, v := range src {
			dst[i] = cos32(v)
		}
	case "Exp":
		for i, v := range src {
			dst[i] = exp32(v)
		}
	case "Sqrt":
		for i, v := range src {
			dst[i] = sqrt32(v)
		}
	case "Reciprocal":
		for i, v := range src {
			dst[i] = 1 / v
		}
	case "Tanh":
		for i, v := range src {
			dst[i] = tanh32(v)
		}
	case "Erf":
		for i, v := range src {
			dst[i] = erf32(v)
		}
	case "Sigmoid":
		for i, v := range src {
			dst[i] = sigmoid32(v)
		}
	default:
		return nil
	}
	return out
}

func clipF32(t *Tensor, lo, hi float32) *Tensor {
	out := newTensor(F32, t.Shape)
	for i, v := range t.F {
		if v < lo {
			v = lo
		} else if v > hi {
			v = hi
		}
		out.F[i] = v
	}
	return out
}

func leakyReluF32(t *Tensor, alpha float32) *Tensor {
	out := newTensor(F32, t.Shape)
	for i, v := range t.F {
		if v < 0 {
			v *= alpha
		}
		out.F[i] = v
	}
	return out
}

// whereF32 selects between two float32 tensors by a 0/1 int64 condition.
func whereF32(c, x, y *Tensor) (*Tensor, bool) {
	if x.Kind != F32 || y.Kind != F32 || c.Kind != I64 {
		return nil, false
	}
	if !sameShape(x.Shape, y.Shape) || !sameShape(c.Shape, x.Shape) {
		return nil, false
	}
	out := newF32(x.Shape...)
	for i, cv := range c.I {
		if cv != 0 {
			out.F[i] = x.F[i]
		} else {
			out.F[i] = y.F[i]
		}
	}
	return out, true
}

// compareF32 compares two float32 tensors into 0/1 int64s.
func compareF32(op string, a, b *Tensor) (*Tensor, bool) {
	if a.Kind != F32 || b.Kind != F32 {
		return nil, false
	}
	if !sameShape(a.Shape, b.Shape) {
		if b.Numel() != 1 {
			return nil, false
		}
	}
	out := newI64(a.Shape...)
	if b.Numel() == 1 && a.Numel() != 1 {
		s := b.F[0]
		for i, v := range a.F {
			out.I[i] = b2i(cmpF32(op, v, s))
		}
		return out, true
	}
	for i, v := range a.F {
		out.I[i] = b2i(cmpF32(op, v, b.F[i]))
	}
	return out, true
}

func cmpF32(op string, x, y float32) bool {
	switch op {
	case "Equal":
		return x == y
	case "Less":
		return x < y
	case "Greater":
		return x > y
	default:
		return x >= y
	}
}

func b2i(b bool) int64 {
	if b {
		return 1
	}
	return 0
}
