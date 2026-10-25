package engine

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// parallelFor runs fn over [0,n) on up to GOMAXPROCS goroutines. Callers must
// only write disjoint output elements.
//
// Work is claimed dynamically in small chunks rather than split once, because
// a statically equal split makes the slowest core the critical path: on a
// 6P+2E Apple Silicon part, one eighth of every node lands on an efficiency
// core and the other seven workers wait for it (measured: GOMAXPROCS=6 gives
// 50x realtime there, GOMAXPROCS=8 only 46x).
func parallelFor(n int, fn func(lo, hi int)) {
	workers := runtime.GOMAXPROCS(0)
	if workers > n {
		workers = n
	}
	if workers < 2 {
		fn(0, n)
		return
	}
	// Four chunks per worker keeps the tail short but amortizes the claim.
	chunk := (n + 4*workers - 1) / (4 * workers)
	if chunk < 1 {
		chunk = 1
	}
	items := (n + chunk - 1) / chunk
	if workers > items {
		workers = items
	}

	var next atomic.Int64
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func() {
			defer wg.Done()
			for {
				lo := int(next.Add(int64(chunk))) - chunk
				if lo >= n {
					return
				}
				hi := lo + chunk
				if hi > n {
					hi = n
				}
				fn(lo, hi)
			}
		}()
	}
	wg.Wait()
}
