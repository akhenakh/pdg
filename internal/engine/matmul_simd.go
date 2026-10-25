//go:build goexperiment.simd

package engine

import "simd"

// matmul2D computes C[M,N] = A[M,K] * B[K,N].
//
// C is blocked over N and accumulated in vector registers across the whole K
// reduction, so each output element is written once instead of being read and
// written again for every k. On the trunk shapes (K=480, N=160) that removes
// most of the load/store traffic the naive loop spent on C.
func matmul2D(A, B, C []float32, M, K, N int) {
	var zero simd.Float32s
	vl := zero.Len()
	const regs = 4
	nb := regs * vl
	doRows := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			a := A[i*K : (i+1)*K]
			c := C[i*N : (i+1)*N]
			j := 0
			for ; j+nb <= N; j += nb {
				var a0, a1, a2, a3 simd.Float32s
				for k, av := range a {
					if av == 0 {
						continue
					}
					va := simd.BroadcastFloat32s(av)
					b := B[k*N+j:]
					a0 = simd.LoadFloat32s(b).MulAdd(va, a0)
					a1 = simd.LoadFloat32s(b[vl:]).MulAdd(va, a1)
					a2 = simd.LoadFloat32s(b[2*vl:]).MulAdd(va, a2)
					a3 = simd.LoadFloat32s(b[3*vl:]).MulAdd(va, a3)
				}
				a0.Store(c[j:])
				a1.Store(c[j+vl:])
				a2.Store(c[j+2*vl:])
				a3.Store(c[j+3*vl:])
			}
			for ; j+vl <= N; j += vl {
				var acc simd.Float32s
				for k, av := range a {
					if av == 0 {
						continue
					}
					acc = simd.LoadFloat32s(B[k*N+j:]).MulAdd(simd.BroadcastFloat32s(av), acc)
				}
				acc.Store(c[j:])
			}
			for ; j < N; j++ {
				var acc float32
				for k, av := range a {
					acc += av * B[k*N+j]
				}
				c[j] = acc
			}
		}
	}
	if M*K*N >= 200000 {
		parallelFor(M, doRows)
	} else {
		doRows(0, M)
	}
}
