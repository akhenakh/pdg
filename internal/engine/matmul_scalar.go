//go:build !goexperiment.simd

package engine

// matmul2D computes C[M,N] = A[M,K] * B[K,N].
//
// C is blocked over N and accumulated in a small buffer across the whole K
// reduction, so each output element is written once instead of being read and
// written again for every k.
func matmul2D(A, B, C []float32, M, K, N int) {
	const nb = 32
	doRows := func(lo, hi int) {
		var acc [nb]float32
		for i := lo; i < hi; i++ {
			a := A[i*K : (i+1)*K]
			c := C[i*N : (i+1)*N]
			j := 0
			for ; j+nb <= N; j += nb {
				for x := range acc {
					acc[x] = 0
				}
				for k, av := range a {
					if av == 0 {
						continue
					}
					b := B[k*N+j : k*N+j+nb]
					for x, bv := range b {
						acc[x] += av * bv
					}
				}
				copy(c[j:j+nb], acc[:])
			}
			for ; j < N; j++ {
				var sum float32
				for k, av := range a {
					sum += av * B[k*N+j]
				}
				c[j] = sum
			}
		}
	}
	if M*K*N >= 200000 {
		parallelFor(M, doRows)
	} else {
		doRows(0, M)
	}
}
