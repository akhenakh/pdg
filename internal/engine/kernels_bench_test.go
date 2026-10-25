package engine

import (
	"math/rand/v2"
	"testing"
)

// Kernel microbenchmarks. Run them with the same GOEXPERIMENT as the build you
// care about:
//
//	GOEXPERIMENT=simd go test ./internal/engine -bench . -benchtime 300ms
//	go test ./internal/engine -bench . -benchtime 300ms          # scalar

var benchSink float32

// benchRange returns n random values in [-r, r], like a model activation.
func benchRange(n int, r float64) []float32 {
	rng := rand.New(rand.NewPCG(1, 2))
	s := make([]float32, n)
	for i := range s {
		s[i] = float32(rng.Float64()*r - r/2)
	}
	return s
}

func benchData(n int) []float32 { return benchRange(n, 1000) }

func benchMap(b *testing.B, f func(float32) float32, r float64) {
	src := benchRange(1<<16, r)
	dst := make([]float32, len(src))
	b.SetBytes(int64(len(src) * 4))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for j, v := range src {
			dst[j] = f(v)
		}
	}
	benchSink = dst[0]
}

// The activations span roughly +-8 (Erf) and +-540 rad (the sine bank).
func BenchmarkErf32(b *testing.B) { benchMap(b, erf32, 16) }
func BenchmarkSin32(b *testing.B) { benchMap(b, sin32, 1080) }
func BenchmarkCos32(b *testing.B) { benchMap(b, cos32, 1080) }
func BenchmarkExp32(b *testing.B) { benchMap(b, exp32, 20) }

func BenchmarkMulFull(b *testing.B) {
	a := benchData(1 << 16)
	c := benchData(1 << 16)
	dst := make([]float32, len(a))
	b.SetBytes(int64(len(a) * 12))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		applyMul(dst, a, c, epPlan{mode: epFull})
	}
	benchSink = dst[0]
}

func BenchmarkMulBlock(b *testing.B) {
	// the head's [76 49] * [1 76 49] shape
	const p = 49 * 76
	a := benchData(1 << 16 / p * p)
	c := benchData(p)
	dst := make([]float32, len(a))
	b.SetBytes(int64(len(a) * 8))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		applyMul(dst, a, c, epPlan{mode: epBlockB, p: p})
	}
	benchSink = dst[0]
}

func BenchmarkMatMulWide(b *testing.B) {
	// a trunk projection: 256x480 times 480x160
	const m, k, n = 256, 480, 160
	a := benchData(m * k)
	bb := benchData(k * n)
	c := make([]float32, m*n)
	b.SetBytes(int64((m*k + k*n + m*n) * 4))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		matmul2D(a, bb, c, m, k, n)
	}
	benchSink = c[0]
}

func BenchmarkMatMulNarrow(b *testing.B) {
	// a decoder-head projection: 150x76 times 76x49
	const m, k, n = 150, 76, 49
	a := benchData(m * k)
	bb := benchData(k * n)
	c := make([]float32, m*n)
	b.SetBytes(int64((m*k + k*n + m*n) * 4))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		matmul2D(a, bb, c, m, k, n)
	}
	benchSink = c[0]
}

func BenchmarkTranspose2D(b *testing.B) {
	const m, n = 128, 5000
	src := benchData(m * n)
	dst := make([]float32, m*n)
	b.SetBytes(int64(len(src) * 8))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		transpose2D(src, dst, 1, m, n)
	}
	benchSink = dst[0]
}

func BenchmarkDenseConv(b *testing.B) {
	// 1x128x1249 convolved with 128 channels of kernel 3
	const N, C, L, M, K = 1, 128, 1249, 128, 3
	x := benchData(N * C * L)
	w := benchData(M * C * K)
	bias := benchData(M)
	out := make([]float32, N*M*L)
	Lout := L - K + 1
	b.SetBytes(int64((N*C*L + M*K*C + N*M*Lout) * 4))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for oc := 0; oc < M; oc++ {
			denseConvChannel(out, x, w, bias, 0, oc, N, C, L, Lout, M, K, 0)
		}
	}
	benchSink = out[0]
}
