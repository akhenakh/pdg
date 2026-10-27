package engine

import (
	"fmt"
	"math"
	"math/rand/v2"
)

func padNode(n *Node, env map[string]*Tensor) error {
	x, err := requiredInput(n, env, 0)
	if err != nil {
		return err
	}
	padsT, err := requiredInput(n, env, 1)
	if err != nil {
		return err
	}
	if padsT.Kind != I64 || len(padsT.I) != 2*len(x.Shape) {
		return fmt.Errorf("Pad: pads must be int64 with %d values, got %v", 2*len(x.Shape), padsT.Shape)
	}
	mode := n.stringAttr("mode", "constant")
	switch mode {
	case "constant", "reflect", "edge":
	default:
		return fmt.Errorf("Pad: unsupported mode %q", mode)
	}
	if mode != "constant" {
		for _, d := range x.Shape {
			if d == 0 {
				return fmt.Errorf("Pad: %s mode needs non-empty input axes", mode)
			}
		}
	}
	var cval float32
	if len(n.In) > 2 && n.In[2] != "" {
		v, err := scalarF32(env[n.In[2]])
		if err != nil {
			return err
		}
		cval = v
	}
	rank := len(x.Shape)
	outShape := make([]int, rank)
	before := make([]int, rank)
	for i := 0; i < rank; i++ {
		before[i] = int(padsT.I[i])
		after := int(padsT.I[rank+i])
		if before[i] < 0 || after < 0 {
			return fmt.Errorf("Pad: negative padding is not supported")
		}
		outShape[i] = x.Shape[i] + before[i] + after
		if outShape[i] < 0 {
			return fmt.Errorf("Pad: negative output dimension")
		}
	}
	out := newTensor(x.Kind, outShape)
	if x.Kind == F32 && rank >= 1 {
		inner := x.Shape[rank-1]
		rows := 1
		for _, d := range x.Shape[:rank-1] {
			rows *= d
		}
		outLen := outShape[rank-1]
		if padLastAxisF32(out.F, x.F, rows, inner, outLen, before[rank-1], mode, cval) {
			env[n.Out[0]] = out
			return nil
		}
	}
	xs := strides(x.Shape)
	pos := make([]int, rank)
	for i := 0; i < out.Numel(); i++ {
		off := 0
		ok := true
		for d := 0; d < rank; d++ {
			src := pos[d] - before[d]
			switch mode {
			case "constant":
				if src < 0 || src >= x.Shape[d] {
					ok = false
				}
			case "reflect":
				src = reflectIndex(src, x.Shape[d])
			case "edge":
				if src < 0 {
					src = 0
				}
				if src >= x.Shape[d] {
					src = x.Shape[d] - 1
				}
			default:
				return fmt.Errorf("Pad: unsupported mode %q", mode)
			}
			if ok {
				off += src * xs[d]
			}
		}
		if ok {
			out.set(i, x.at(off))
		} else {
			out.set(i, float64(cval))
		}
		for d := rank - 1; d >= 0; d-- {
			pos[d]++
			if pos[d] < outShape[d] {
				break
			}
			pos[d] = 0
		}
	}
	env[n.Out[0]] = out
	return nil
}

// padLastAxisF32 pads only the innermost axis of a tensor, one contiguous row
// at a time. It reports whether it handled the pad.
func padLastAxisF32(dst, src []float32, rows, inner, outLen, before int, mode string, cval float32) bool {
	after := outLen - inner - before
	if after < 0 || rows*inner != len(src) || rows*outLen != len(dst) {
		return false
	}
	switch mode {
	case "constant", "reflect", "edge":
	default:
		return false
	}
	for r := 0; r < rows; r++ {
		s := src[r*inner : (r+1)*inner]
		d := dst[r*outLen : (r+1)*outLen]
		for j := 0; j < before; j++ {
			switch mode {
			case "constant":
				d[j] = cval
			case "reflect":
				d[j] = s[reflectIndex(j-before, inner)]
			default:
				d[j] = s[0]
			}
		}
		copy(d[before:before+inner], s)
		for j := 0; j < after; j++ {
			switch mode {
			case "constant":
				d[before+inner+j] = cval
			case "reflect":
				d[before+inner+j] = s[reflectIndex(inner+j, inner)]
			default:
				d[before+inner+j] = s[inner-1]
			}
		}
	}
	return true
}

func reflectIndex(i, n int) int {
	if n <= 1 {
		return 0
	}
	period := 2 * (n - 1)
	i %= period
	if i < 0 {
		i += period
	}
	if i >= n {
		i = period - i
	}
	return i
}

func resizeNode(n *Node, env map[string]*Tensor) error {
	x, err := requiredInput(n, env, 0)
	if err != nil {
		return err
	}
	rank := len(x.Shape)
	var scales []float32
	var sizes []int
	if len(n.In) > 2 && n.In[2] != "" {
		t, err := requiredInput(n, env, 2)
		if err != nil {
			return err
		}
		if t.Numel() != rank {
			return fmt.Errorf("Resize: %d scales for rank %d", t.Numel(), rank)
		}
		scales = make([]float32, rank)
		for i := range scales {
			switch t.Kind {
			case F32:
				scales[i] = t.F[i]
			case F64:
				scales[i] = float32(t.F64[i])
			default:
				return fmt.Errorf("Resize: scales must be float")
			}
			if !(scales[i] > 0) || math.IsInf(float64(scales[i]), 0) {
				return fmt.Errorf("Resize: invalid scale %v", scales[i])
			}
		}
	} else if len(n.In) > 3 && n.In[3] != "" {
		t, err := requiredInput(n, env, 3)
		if err != nil {
			return err
		}
		if t.Kind != I64 {
			return fmt.Errorf("Resize: sizes must be int64")
		}
		if t.Numel() != rank {
			return fmt.Errorf("Resize: %d sizes for rank %d", t.Numel(), rank)
		}
		sizes = make([]int, rank)
		for i := range sizes {
			sizes[i] = int(t.I[i])
			if sizes[i] < 1 {
				return fmt.Errorf("Resize: sizes must be positive, got %d", sizes[i])
			}
		}
	} else {
		return fmt.Errorf("Resize: neither scales nor sizes given")
	}
	mode := n.stringAttr("mode", "nearest")
	if mode != "nearest" {
		return fmt.Errorf("Resize: only nearest is supported, got %q", mode)
	}
	nearestMode := n.stringAttr("nearest_mode", "floor")
	outShape := make([]int, rank)
	for i := 0; i < rank; i++ {
		if sizes != nil {
			outShape[i] = sizes[i]
			continue
		}
		if x.Shape[i] == 0 {
			outShape[i] = 0
			continue
		}
		outShape[i] = int(math.Floor(float64(float32(x.Shape[i]) * scales[i])))
		if outShape[i] < 1 {
			outShape[i] = 1
		}
	}
	if x.Numel() == 0 {
		if numel(outShape) != 0 {
			return fmt.Errorf("Resize: cannot resize empty tensor %v to %v", x.Shape, outShape)
		}
		env[n.Out[0]] = newTensor(x.Kind, outShape)
		return nil
	}
	out := newTensor(x.Kind, outShape)
	if x.Kind == F32 {
		if resizeNearestLastAxis(out.F, x.F, x.Shape, outShape, scales, sizes, nearestMode) {
			env[n.Out[0]] = out
			return nil
		}
	}
	xs := strides(x.Shape)
	ratio := make([]float64, rank)
	for d := range ratio {
		if sizes != nil {
			ratio[d] = float64(x.Shape[d]) / float64(outShape[d])
		} else {
			ratio[d] = 1 / float64(scales[d])
		}
	}
	pos := make([]int, rank)
	srcIdx := make([]int, rank)
	for i := 0; i < out.Numel(); i++ {
		for d := 0; d < rank; d++ {
			v := float64(pos[d]) * ratio[d]
			switch nearestMode {
			case "floor":
				srcIdx[d] = int(math.Floor(v))
			case "round_prefer_floor":
				srcIdx[d] = int(math.Floor(v + 0.5))
				if math.Abs(v-math.Floor(v)-0.5) < 1e-9 {
					srcIdx[d] = int(math.Floor(v))
				}
			case "round_prefer_ceil":
				srcIdx[d] = int(math.Floor(v + 0.5))
			case "ceil":
				srcIdx[d] = int(math.Ceil(v))
			default:
				srcIdx[d] = int(math.Floor(v))
			}
			if srcIdx[d] < 0 {
				srcIdx[d] = 0
			}
			if srcIdx[d] >= x.Shape[d] {
				srcIdx[d] = x.Shape[d] - 1
			}
		}
		off := 0
		for d := 0; d < rank; d++ {
			off += srcIdx[d] * xs[d]
		}
		out.set(i, x.at(off))
		for d := rank - 1; d >= 0; d-- {
			pos[d]++
			if pos[d] < outShape[d] {
				break
			}
			pos[d] = 0
		}
	}
	env[n.Out[0]] = out
	return nil
}

// resizeNearestLastAxis handles the graph's nearest-neighbour upsampling: only
// the innermost axis changes size, so the source index per output column is
// computed once and every row is a gather along it.
func resizeNearestLastAxis(dst, src []float32, inShape, outShape []int, scales []float32, sizes []int, nearestMode string) bool {
	rank := len(inShape)
	if rank == 0 {
		return false
	}
	for i := 0; i < rank-1; i++ {
		if outShape[i] != inShape[i] {
			return false
		}
	}
	inLen, outLen := inShape[rank-1], outShape[rank-1]
	if inLen <= 0 || outLen <= 0 {
		return false
	}
	rows := len(src) / inLen
	if rows*outLen != len(dst) {
		return false
	}
	var scale float64
	if sizes != nil {
		scale = float64(inLen) / float64(outLen)
	} else {
		if scales[rank-1] <= 0 {
			return false
		}
		scale = 1 / float64(scales[rank-1])
	}
	// Integer repeat factor: emit each source element `rep` times.
	if scale*float64(outLen) == float64(inLen) {
		rep := float64(inLen) / float64(outLen)
		if rep == math.Trunc(rep) && rep >= 1 {
			n := int(rep)
			for r := 0; r < rows; r++ {
				s := src[r*inLen : (r+1)*inLen]
				d := dst[r*outLen : (r+1)*outLen]
				for i, v := range s {
					for j := 0; j < n; j++ {
						d[i*n+j] = v
					}
				}
			}
			return true
		}
	}
	idx := make([]int, outLen)
	for j := range idx {
		v := float64(j) * scale
		var k int
		switch nearestMode {
		case "round_prefer_floor":
			k = int(math.Floor(v + 0.5))
			if math.Abs(v-math.Floor(v)-0.5) < 1e-9 {
				k = int(math.Floor(v))
			}
		case "round_prefer_ceil":
			k = int(math.Floor(v + 0.5))
		case "ceil":
			k = int(math.Ceil(v))
		default:
			k = int(math.Floor(v))
		}
		if k < 0 {
			k = 0
		}
		if k >= inLen {
			k = inLen - 1
		}
		idx[j] = k
	}
	for r := 0; r < rows; r++ {
		s := src[r*inLen : (r+1)*inLen]
		d := dst[r*outLen : (r+1)*outLen]
		for j, k := range idx {
			d[j] = s[k]
		}
	}
	return true
}

func randomUniformLikeNode(n *Node, env map[string]*Tensor, rng *rand.Rand, override *float32) error {
	x := env[n.In[0]]
	low := float32(n.floatAttr("low", 0))
	high := float32(n.floatAttr("high", 1))
	dtype := n.intAttr("dtype", 1)
	shape := append([]int(nil), x.Shape...)
	if dtype == 1 || dtype == 10 || dtype == 11 {
		out := newF32(shape...)
		for i := range out.F {
			if override != nil {
				out.F[i] = *override
			} else {
				out.F[i] = low + (high-low)*rng.Float32()
			}
		}
		env[n.Out[0]] = out
		return nil
	}
	out := newI64(shape...)
	for i := range out.I {
		out.I[i] = int64(low + (high-low)*rng.Float32())
	}
	env[n.Out[0]] = out
	return nil
}
