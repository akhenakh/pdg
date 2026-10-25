//go:build !goexperiment.simd

package engine

// Portable elementwise kernels. Each helper handles one broadcast pattern for
// all four binary ops; the switch on op sits outside the inner loop.

func ewFull(op ewOp, dst, a, b []float32) {
	switch op {
	case ewAdd:
		for i := range dst {
			dst[i] = a[i] + b[i]
		}
	case ewSub:
		for i := range dst {
			dst[i] = a[i] - b[i]
		}
	case ewMul:
		for i := range dst {
			dst[i] = a[i] * b[i]
		}
	default:
		for i := range dst {
			dst[i] = a[i] / b[i]
		}
	}
}

func ewConst(op ewOp, dst, a []float32, s float32) {
	switch op {
	case ewAdd:
		for i := range dst {
			dst[i] = a[i] + s
		}
	case ewSub:
		for i := range dst {
			dst[i] = a[i] - s
		}
	case ewMul:
		for i := range dst {
			dst[i] = a[i] * s
		}
	default:
		for i := range dst {
			dst[i] = a[i] / s
		}
	}
}

// ewBlock applies dst[i] = a[i] op b[i%p], i.e. b tiles the output.
func ewBlock(op ewOp, dst, a, b []float32, p int) {
	for base := 0; base < len(dst); base += p {
		ewFull(op, dst[base:base+p], a[base:base+p], b[:p])
	}
}

// ewRow applies dst[r*L+j] = a[r*L+j] op b[r]: one scalar per row.
func ewRow(op ewOp, dst, a, b []float32, L int) {
	switch op {
	case ewAdd:
		for r := 0; r*L < len(dst); r++ {
			off := r * L
			d, s := dst[off:off+L], a[off:off+L]
			v := b[r]
			for i := range d {
				d[i] = s[i] + v
			}
		}
	case ewSub:
		for r := 0; r*L < len(dst); r++ {
			off := r * L
			d, s := dst[off:off+L], a[off:off+L]
			v := b[r]
			for i := range d {
				d[i] = s[i] - v
			}
		}
	case ewMul:
		for r := 0; r*L < len(dst); r++ {
			off := r * L
			d, s := dst[off:off+L], a[off:off+L]
			v := b[r]
			for i := range d {
				d[i] = s[i] * v
			}
		}
	default:
		for r := 0; r*L < len(dst); r++ {
			off := r * L
			d, s := dst[off:off+L], a[off:off+L]
			v := b[r]
			for i := range d {
				d[i] = s[i] / v
			}
		}
	}
}
