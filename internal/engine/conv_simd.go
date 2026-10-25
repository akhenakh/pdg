//go:build goexperiment.simd

package engine

import "simd"

func depthwiseConv1D(out, x, w, bias []float32, N, C, L, Lout, K, padL int) {
	var zero simd.Float32s
	vl := zero.Len()
	for n := 0; n < N; n++ {
		for c := 0; c < C; c++ {
			var b float32
			if bias != nil {
				b = bias[c]
			}
			orow := out[(n*C+c)*Lout : (n*C+c+1)*Lout]
			xrow := x[(n*C+c)*L : (n*C+c+1)*L]
			wrow := w[c*K : (c+1)*K]
			vb := simd.BroadcastFloat32s(b)
			o := 0
			for ; o+vl <= Lout; o += vl {
				vb.Store(orow[o:])
			}
			for ; o < Lout; o++ {
				orow[o] = b
			}
			for k := 0; k < K; k++ {
				wk := wrow[k]
				if wk == 0 {
					continue
				}
				shift := k - padL
				o0, o1 := 0, Lout
				if o0 < -shift {
					o0 = -shift
				}
				if o1 > L-shift {
					o1 = L - shift
				}
				vw := simd.BroadcastFloat32s(wk)
				o = o0
				for ; o+vl <= o1; o += vl {
					vc := simd.LoadFloat32s(orow[o:])
					vx := simd.LoadFloat32s(xrow[o+shift:])
					vc = vx.MulAdd(vw, vc)
					vc.Store(orow[o:])
				}
				for ; o < o1; o++ {
					orow[o] += xrow[o+shift] * wk
				}
			}
		}
	}
}

// denseConvChannel computes one output channel of a group-1, stride-1,
// dilation-1 1-D convolution.
//
// The output row is accumulated in vector registers over the whole (ic, k)
// reduction and stored once. Doing it per tap (read-modify-write the row for
// every tap) costs two extra memory operations per multiply and runs at ~5% of
// NEON's FMA peak on an M1.
func denseConvChannel(out, x, w, bias []float32, n, oc, N, C, L, Lout, M, K, padL int) {
	var zero simd.Float32s
	vl := zero.Len()
	const regs = 8
	nb := regs * vl
	orow := out[(n*M+oc)*Lout : (n*M+oc+1)*Lout]
	var b float32
	if bias != nil {
		b = bias[oc]
	}
	vb := simd.BroadcastFloat32s(b)

	// Output positions where every tap is inside the input; the rest is edge.
	lo, hi := padL, L-K+padL+1
	if lo < 0 {
		lo = 0
	}
	if hi > Lout {
		hi = Lout
	}

	o := lo
	for ; o+nb <= hi; o += nb {
		a0, a1, a2, a3 := vb, vb, vb, vb
		a4, a5, a6, a7 := vb, vb, vb, vb
		for ic := 0; ic < C; ic++ {
			xrow := x[(n*C+ic)*L : (n*C+ic+1)*L]
			wrow := w[(oc*C+ic)*K : (oc*C+ic+1)*K]
			for k := 0; k < K; k++ {
				wk := wrow[k]
				if wk == 0 {
					continue
				}
				vw := simd.BroadcastFloat32s(wk)
				xo := xrow[o+k-padL:]
				a0 = simd.LoadFloat32s(xo).MulAdd(vw, a0)
				a1 = simd.LoadFloat32s(xo[vl:]).MulAdd(vw, a1)
				a2 = simd.LoadFloat32s(xo[2*vl:]).MulAdd(vw, a2)
				a3 = simd.LoadFloat32s(xo[3*vl:]).MulAdd(vw, a3)
				a4 = simd.LoadFloat32s(xo[4*vl:]).MulAdd(vw, a4)
				a5 = simd.LoadFloat32s(xo[5*vl:]).MulAdd(vw, a5)
				a6 = simd.LoadFloat32s(xo[6*vl:]).MulAdd(vw, a6)
				a7 = simd.LoadFloat32s(xo[7*vl:]).MulAdd(vw, a7)
			}
		}
		a0.Store(orow[o:])
		a1.Store(orow[o+vl:])
		a2.Store(orow[o+2*vl:])
		a3.Store(orow[o+3*vl:])
		a4.Store(orow[o+4*vl:])
		a5.Store(orow[o+5*vl:])
		a6.Store(orow[o+6*vl:])
		a7.Store(orow[o+7*vl:])
	}
	for ; o+vl <= hi; o += vl {
		acc := vb
		for ic := 0; ic < C; ic++ {
			xrow := x[(n*C+ic)*L : (n*C+ic+1)*L]
			wrow := w[oc*(C*K)+ic*K : oc*(C*K)+ic*K+K]
			for k := 0; k < K; k++ {
				if wk := wrow[k]; wk != 0 {
					acc = simd.LoadFloat32s(xrow[o+k-padL:]).MulAdd(simd.BroadcastFloat32s(wk), acc)
				}
			}
		}
		acc.Store(orow[o:])
	}
	// Edges, plus whatever the vector loops could not cover: at most a couple
	// of vectors, keep it scalar.
	done := o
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
