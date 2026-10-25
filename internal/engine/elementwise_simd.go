//go:build goexperiment.simd

package engine

import "simd"

// Vectorized elementwise kernels. Each helper handles one broadcast pattern
// for all four binary ops; the switch on op sits outside the inner loop.

func ewFull(op ewOp, dst, a, b []float32) {
	var zero simd.Float32s
	vl := zero.Len()
	i := 0
	switch op {
	case ewAdd:
		for ; i+vl <= len(dst); i += vl {
			simd.LoadFloat32s(a[i:]).Add(simd.LoadFloat32s(b[i:])).Store(dst[i:])
		}
		for ; i < len(dst); i++ {
			dst[i] = a[i] + b[i]
		}
	case ewSub:
		for ; i+vl <= len(dst); i += vl {
			simd.LoadFloat32s(a[i:]).Sub(simd.LoadFloat32s(b[i:])).Store(dst[i:])
		}
		for ; i < len(dst); i++ {
			dst[i] = a[i] - b[i]
		}
	case ewMul:
		for ; i+vl <= len(dst); i += vl {
			simd.LoadFloat32s(a[i:]).Mul(simd.LoadFloat32s(b[i:])).Store(dst[i:])
		}
		for ; i < len(dst); i++ {
			dst[i] = a[i] * b[i]
		}
	default:
		for ; i+vl <= len(dst); i += vl {
			simd.LoadFloat32s(a[i:]).Div(simd.LoadFloat32s(b[i:])).Store(dst[i:])
		}
		for ; i < len(dst); i++ {
			dst[i] = a[i] / b[i]
		}
	}
}

func ewConst(op ewOp, dst, a []float32, s float32) {
	var zero simd.Float32s
	vl := zero.Len()
	vs := simd.BroadcastFloat32s(s)
	i := 0
	switch op {
	case ewAdd:
		for ; i+vl <= len(dst); i += vl {
			simd.LoadFloat32s(a[i:]).Add(vs).Store(dst[i:])
		}
		for ; i < len(dst); i++ {
			dst[i] = a[i] + s
		}
	case ewSub:
		for ; i+vl <= len(dst); i += vl {
			simd.LoadFloat32s(a[i:]).Sub(vs).Store(dst[i:])
		}
		for ; i < len(dst); i++ {
			dst[i] = a[i] - s
		}
	case ewMul:
		for ; i+vl <= len(dst); i += vl {
			simd.LoadFloat32s(a[i:]).Mul(vs).Store(dst[i:])
		}
		for ; i < len(dst); i++ {
			dst[i] = a[i] * s
		}
	default:
		for ; i+vl <= len(dst); i += vl {
			simd.LoadFloat32s(a[i:]).Div(vs).Store(dst[i:])
		}
		for ; i < len(dst); i++ {
			dst[i] = a[i] / s
		}
	}
}

// ewBlock applies dst[i] = a[i] op b[i%p], with p a multiple of the vector
// length in practice, so the block body vectorizes.
func ewBlock(op ewOp, dst, a, b []float32, p int) {
	for base := 0; base < len(dst); base += p {
		ewFull(op, dst[base:base+p], a[base:base+p], b[:p])
	}
}

// ewRow applies dst[r*L+j] = a[r*L+j] op b[r]: one scalar per row.
func ewRow(op ewOp, dst, a, b []float32, L int) {
	var zero simd.Float32s
	vl := zero.Len()
	for r := 0; r*L < len(dst); r++ {
		off := r * L
		d := dst[off : off+L]
		s := a[off : off+L]
		vb := simd.BroadcastFloat32s(b[r])
		i := 0
		switch op {
		case ewAdd:
			for ; i+vl <= L; i += vl {
				simd.LoadFloat32s(s[i:]).Add(vb).Store(d[i:])
			}
			for ; i < L; i++ {
				d[i] = s[i] + b[r]
			}
		case ewSub:
			for ; i+vl <= L; i += vl {
				simd.LoadFloat32s(s[i:]).Sub(vb).Store(d[i:])
			}
			for ; i < L; i++ {
				d[i] = s[i] - b[r]
			}
		case ewMul:
			for ; i+vl <= L; i += vl {
				simd.LoadFloat32s(s[i:]).Mul(vb).Store(d[i:])
			}
			for ; i < L; i++ {
				d[i] = s[i] * b[r]
			}
		default:
			for ; i+vl <= L; i += vl {
				simd.LoadFloat32s(s[i:]).Div(vb).Store(d[i:])
			}
			for ; i < L; i++ {
				d[i] = s[i] / b[r]
			}
		}
	}
}
