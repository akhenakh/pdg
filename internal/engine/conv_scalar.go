//go:build !goexperiment.simd

package engine

func depthwiseConv1D(out, x, w, bias []float32, N, C, L, Lout, K, padL int) {
	for n := 0; n < N; n++ {
		for c := 0; c < C; c++ {
			var b float32
			if bias != nil {
				b = bias[c]
			}
			orow := out[(n*C+c)*Lout : (n*C+c+1)*Lout]
			xrow := x[(n*C+c)*L : (n*C+c+1)*L]
			wrow := w[c*K : (c+1)*K]
			for o := range orow {
				orow[o] = b
			}
			for k := 0; k < K; k++ {
				wk := wrow[k]
				shift := k - padL
				o0, o1 := 0, Lout
				if o0 < -shift {
					o0 = -shift
				}
				if o1 > L-shift {
					o1 = L - shift
				}
				for o := o0; o < o1; o++ {
					orow[o] += xrow[o+shift] * wk
				}
			}
		}
	}
}

// denseConvChannel computes one output channel of a group-1, stride-1,
// dilation-1 1-D convolution, accumulating the output row in a local block
// across the whole (ic, k) reduction instead of read-modify-writing it per
// tap.
func denseConvChannel(out, x, w, bias []float32, n, oc, N, C, L, Lout, M, K, padL int) {
	const nb = 32
	var acc [nb]float32
	orow := out[(n*M+oc)*Lout : (n*M+oc+1)*Lout]
	var b float32
	if bias != nil {
		b = bias[oc]
	}
	lo, hi := padL, L-K+padL+1
	if lo < 0 {
		lo = 0
	}
	if hi > Lout {
		hi = Lout
	}
	o := lo
	for ; o+nb <= hi; o += nb {
		for i := range acc {
			acc[i] = b
		}
		for ic := 0; ic < C; ic++ {
			xrow := x[(n*C+ic)*L : (n*C+ic+1)*L]
			wrow := w[oc*(C*K)+ic*K : oc*(C*K)+ic*K+K]
			for k := 0; k < K; k++ {
				wk := wrow[k]
				if wk == 0 {
					continue
				}
				xo := xrow[o+k-padL : o+k-padL+nb]
				for i, v := range xo {
					acc[i] += v * wk
				}
			}
		}
		copy(orow[o:o+nb], acc[:])
	}
	done := o
	// Edges, plus whatever the block loop could not cover.
	for o = 0; o < Lout; o++ {
		if o >= lo && o < done {
			continue
		}
		sum := b
		for ic := 0; ic < C; ic++ {
			xrow := x[(n*C+ic)*L : (n*C+ic+1)*L]
			wrow := w[oc*(C*K)+ic*K : oc*(C*K)+ic*K+K]
			for k := 0; k < K; k++ {
				if p := o + k - padL; p >= 0 && p < L {
					sum += xrow[p] * wrow[k]
				}
			}
		}
		orow[o] = sum
	}
}
