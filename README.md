# PDG

`pdg` is a **zero-install, pure-CPU text-to-speech binary**. One static Go
executable turns text into 24 kHz audio: no Python library, no JavaScript
runtime, no ONNX Runtime, no model server, no GPU.

* 24 kHz mono WAV, ~3 M parameter model
* the model, lexicons, vocabulary, and eSpeak NG fallback are embedded; the
  binary has no runtime data files (`internal/assets/assets_test.go` guards
  the core model/lexicons)
* streaming output; playback starts in tens of milliseconds with a streaming player
* Go 1.27 SIMD inference, scalar fallback available
* ~50–70× realtime on a desktop CPU

The model is **Paradee v2g**, the smallest/fastest release.

## Install

Prebuilt archives for **Linux, macOS, and Windows** (amd64 and arm64) are on
the [releases page](https://github.com/akhenak/pdg/releases). They are built
with Go 1.27 SIMD and embed eSpeak NG WASM, so there is nothing else to
install.

Homebrew (macOS):

```sh
brew install akhenakh/tap/pdg
```

On Arch Linux and Arch-based distributions, install the
[`pdg` AUR package](https://aur.archlinux.org/packages/pdg):

```sh
yay -S pdg   # or: paru -S pdg
```

The package builds the shipped configuration (Go 1.27 SIMD with embedded
eSpeak NG). On other Linux distributions, use the release tarball.

### Verifying a release

Release archives carry [build provenance](https://docs.github.com/en/actions/security-guides/using-artifact-attestations-to-establish-provenance-for-builds)
signed by this repository's release workflow. Check a downloaded archive with:

```sh
gh attestation verify pdg_Linux_x86_64.tar.gz --repo akhenakh/pdg
```

## Build

Go 1.27 or newer.

```sh
make build              # shipped build: SIMD + embedded eSpeak NG WASM
make build-noespeak     # SIMD, no GPL eSpeak; uses espeak-ng from PATH
make build-scalar       # portable fallback, no SIMD, no eSpeak WASM
```

or directly:

```sh
GOEXPERIMENT=simd go build -trimpath -tags espeakwasm -o pdg ./cmd/pdg
GOEXPERIMENT=simd go build -trimpath -o pdg ./cmd/pdg   # without eSpeak WASM
go build -trimpath -o pdg ./cmd/pdg                     # scalar
```

`-tags espeakwasm` embeds eSpeak NG and runs it in-process with
[wazero](https://wazero.io); see [Licensing](#licensing). `CGO_ENABLED=0`
works.

## Use

```sh
./pdg "Hello, world."                    # plays on the default device
./pdg -o hello.wav "Hello, world."       # writes a file instead
./pdg -speed 1.25 "A little faster."
./pdg -first 4 -chunk 16 "Lower latency."
echo "Long text..." | ./pdg -o - > out.wav
wl-paste | ./pdg                         # speak the clipboard (Wayland)
pbpaste | ./pdg                          # speak the clipboard (macOS)
./pdg -play=false "Hello."               # writes pdg.wav
./pdg -seed 42 -o a.wav "Deterministic noise."
```

On a headless machine with no audio device, pass `-o FILE` or `-o -`; otherwise
the default is to play.

### Notify when a long command finishes

`pdg` is handy at the end of a long build, test run, or download:

```sh
sleep 20 && pdg "command x finished"
make build && pdg "build finished"
```

Flags: `-o` output file (`-` = stdout; setting it disables playback), `-play`
(default true; set `-play=false` to write `pdg.wav`), `-speed` rate, `-seed`
noise seed (0 = random), `-quiet`, `-version`, `-first`/`-chunk` (frames in the
first and later streaming chunks; 80 fps, 300 samples each).

`-play` streams into `pw-play`, `pw-cat`, `paplay`, `aplay`, or `ffplay` when
one is available. On macOS it falls back to the built-in `afplay`; on Windows
it falls back to PowerShell's `System.Media.SoundPlayer`. Those two need a
complete WAV, so sound starts after synthesis. Install `ffplay` (for example
`brew install ffmpeg`) if you want early playback on macOS or Windows.

## Use as a library

The module root is the public API:

```go
import (
	"context"
	"os"

	"github.com/akhenak/pdg"
)

e, err := pdg.New()
if err != nil {
	panic(err)
}
audio, err := e.Synthesize(context.Background(), "Hello from Go.",
	pdg.WithSpeed(1.1))
if err != nil {
	panic(err)
}
f, _ := os.Create("hello.wav")
defer f.Close()
if err := pdg.WriteWAV(f, audio); err != nil {
	panic(err)
}
```

`Synthesize` returns mono `float32` at `pdg.SampleRate` (24 kHz). For early
playback, stream instead:

```go
err = e.Stream(ctx, text, func(chunk []float32) error {
	_, err := player.Write(pdg.PCM(chunk)) // raw s16le
	return err
}, pdg.WithChunking(8, 24), pdg.WithSeed(1))
```

Options: `WithSpeed`, `WithSeed` (reproducible noise), `WithChunking`
(first/later chunk sizes in 80 fps frames). `pdg.PCM` converts a chunk to
16-bit PCM for a sound device. An `Engine` is safe for concurrent use;
cancellation is checked between chunks. See `examples/hello` for a complete
program.

## Goals

* A **single binary** that does TTS on a fresh machine: no Python packages, no
  Node/Python runtime, no shared inference library to install.
* **Pure CPU inference**, even when that is slower than a GPU path, so there
  are no CUDA/driver/runtime dependencies.
* An **Apache-2.0** build is available; the shipped release additionally
  embeds eSpeak NG as an isolated WASM artifact for names and rare words.

## How it works

```
text ──► misaki-lite G2P ──► phoneme ids ──► Paradee v2g graph ──► 24 kHz WAV
         (Go port)                             (pure-Go executor)
```

* **`tools/convert.py`** folds the released ONNX graph once with ONNX
  Runtime's BASIC optimizer (this expands the int4/int6/int8 weight grids to
  fp32), then writes a compact `PDNG` container: JSON graph + raw tensors.
  The result has 775 dynamic-shape nodes and 12.6 MB of fp32 weights.
* **`internal/engine`** is a small executor for the ~50 ONNX ops used:
  MatMul/Gemm, grouped and depthwise 1-D Conv/ConvTranspose, LayerNorm,
  InstanceNorm, Softmax, Resize, Pad, CumSum, Gather, Slice, the shape
  algebra, and the DSP head. No cgo. Float32 tensors stay in float32: the hot
  elementwise and shape ops have dedicated kernels instead of a generic
  float64 loop.
* **`internal/phonemize`** is a Go port of `misaki-lite` from the Paradee web
  bundle: gold/silver lexicons, stress rules, stemming, numbers, currency,
  tokenizer and subtoken groups. For words outside the lexicons it uses
  eSpeak NG:
  * shipped build (`-tags espeakwasm`): a WASI build of eSpeak NG embedded in
    the binary and executed by wazero, no external command;
  * `build-noespeak` / default build: the installed `espeak-ng`/`espeak`
    command as a subprocess, falling back to letter names if absent.
* **`internal/tts`** handles sentence/clause splitting, chunked synthesis and
  concatenation.

`tools/make_testdata.py` and `internal/engine/engine_test.go` compare the Go
executor against ONNX Runtime sample-for-sample. On the three reference
sentences the waveform differs by 0.007–0.05 % RMS, i.e. float rounding.

### Regenerating `paradee.bin`

`internal/assets/paradee.bin` is not the published ONNX file as-is: it is the
optimized graph re-serialized into the `PDNG` container that `internal/engine`
executes. It is built from **Paradee v2g, fp32 compute**
(`paradee_v2g_noint8.onnx`, the graph the web build runs on WebGPU).

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install onnx onnxruntime numpy
make convert            # = python3 tools/convert.py
```

`tools/convert.py`:

1. downloads `paradee_v2g_noint8.onnx` from
   `https://mesmer.tools/paradee/onnx/` to the `--onnx` path (default
   `paradee_v2g_noint8.onnx` in the current directory) when it does not exist;
2. runs ONNX Runtime's BASIC optimizer once, constant-folding the int4/int6/int8
   weight unpacking and the tokenizer/vocab tables into plain fp32 tensors
   (this writes `<name>_pdg_opt.onnx` next to the source, an ignored build
   artifact);
3. writes `internal/assets/paradee.bin`: `PDNG` magic, format version, a JSON
   header (nodes, tensor directory, streaming split), then the raw tensor
   blob. It prints node/tensor counts and the op histogram.

To convert a graph you already have, or write somewhere else:

```sh
python3 tools/convert.py --onnx ~/Downloads/paradee_v2g_noint8.onnx \
  --out internal/assets/paradee.bin
```

Python, ONNX and ONNX Runtime are build-time only: `internal/assets` embeds the
result with `go:embed`, so pdg still needs nothing at runtime. After
regenerating, run `make test` — the engine tests replay ONNX Runtime fixtures.
If the graph itself changed, refresh those fixtures too with
`PARADEE_ONNX=/path/to/paradee_v2g_noint8.onnx python3 tools/make_testdata.py`
(it also needs the `check.json` from the Paradee web bundle for the reference
token ids).

## Performance

Measured on one AMD Ryzen 9 7900X, CPU only (end to end, including G2P and
WAV writing):

| | scalar | Go 1.27 SIMD |
|---|---|---|
| throughput, one 3.6 s sentence | ~57× realtime | ~64× realtime |
| throughput, one 41 s sentence | ~72× realtime | ~72× realtime |
| first audio, short first sentence | ~24 ms | ~24 ms |
| first audio, one 41 s sentence | ~365 ms | ~353 ms |
| model + lexicons load | ~15 ms | ~15 ms |
| binary | ~21 MB | ~21 MB (28 MB with `espeakwasm`) |

Long single sentences are dominated by the sentence-global prefix, and its
cost sits mostly in code the two builds share: float64 `Erf`/`Sin`/`Cos`
(~39% of prefix time) and the portable shape ops, against ~19% matmul/conv,
so scalar and SIMD converge there. On an
Apple M1 Pro (8 cores, 6P+2E) the 4.3 s reference sentence runs at ~53×
(SIMD) and ~38× (scalar): four NEON lanes instead of sixteen AVX-512 ones.
Both builds claim parallel work dynamically, which matters there — a static
split across 6 performance and 2 efficiency cores costs ~10%.

Dead float32 tensors are recycled by size between nodes and chunks, which
avoids returning ~430 MB of scratch to the OS and mapping it again;
`PDG_NO_POOL=1` disables that, for measuring its effect on a given platform.

The first-sound number is dominated by the sentence-global prefix (text side,
durations, ConvNeXt trunk), not by the decoder head. Long single sentences
therefore take longer to start than paragraphs, where the first sentence is
usually short; the decoder head itself streams in 150-sample subframes, so once
the prefix is done a chunk costs a fraction of a millisecond.

## Streaming

The graph is split where the sentence-global work ends:

```
text side + durations + ConvNeXt trunk + noise   (once per sentence)
        │  uT, uY, v2, wH, wL, wO, wZ, y5
        ▼
per-subframe decoder head                         (chunks of 150 samples)
```

`engine.Prepare` runs the prefix, then `StreamState.Chunk(a,b)` runs the head
on a time slice. Streamed audio is **bit-identical** to one-shot synthesis
(`TestStreamingMatchesFull`, `TestStreamMatchesSynthesize`); each chunk carries
one head subframe of overlap. The first chunk is 8 frames (0.1 s) and later
chunks 24 frames (0.3 s) by default.

`pdg` (or `pdg -play`) pipes 16-bit PCM straight into `pw-play`/`pw-cat`/`paplay`/
`aplay`/`ffplay` as chunks arrive (macOS `afplay` and Windows PowerShell are
buffered fallbacks); `-o -` writes a streaming WAV. The decoder head is already
independent of sentence length; the next latency step is chunking the trunk as
well, plus fusing adjacent elementwise nodes so their intermediates never hit
memory.

## SIMD

The hot inference kernels have two implementations selected at build time:

* `simd` build (`GOEXPERIMENT=simd`, Go 1.27): vectorized `matmul2D`
  (register-blocked over output columns), depthwise convolution, group-1
  convolution, and the binary elementwise ops, using `simd.Float32s`. On amd64
  this uses AVX/AVX-512 when available, NEON on arm64, and the package's
  portable emulation elsewhere.
* scalar build (no experiment): the same loops in portable Go.

The `simd` build is ~1.4× faster end to end than the scalar one; the kernels
are 3–6× faster in isolation, and the rest of the time is arithmetic latency in
the transcendental ops (`Erf` in GELU, `Sin` in the harmonic source) plus the
float32 tensors themselves. Both builds share the same algorithmic fast paths:
float32 elementwise kernels with the broadcast pattern resolved once per node,
blocked matmul, and contiguous-run shape ops (`Transpose`, `Pad`, `Slice`,
`Resize`, `Expand`). `GODEBUG=simd=0` forces emulation at runtime.

## Why not ncnn

ncnn cannot ingest this graph as shipped:

* `pnnx` (ncnn's current converter) aborts on both the int8 and fp32 ONNX
  files (`map::at` in `pass_level3`).
* `onnx2ncnn` no longer exists in current ncnn.
* the graph relies on ONNX-only quantization nodes and a DSP head with
  `CumSum`, `Resize`, `RandomUniformLike`, and a dynamic-shape sine bank.

A hand-written translator plus custom layers was possible but more fragile
than a focused executor, and cgo would cost the static single-binary install.
The model is ~3 M parameters, so the pure-Go kernels are enough.

## Licensing

The Go code in this repository is **Apache-2.0** (see `LICENSE`).

**eSpeak NG is GPL-3.0-or-later.** The shipped release binaries are built with
`-tags espeakwasm` and embed the eSpeak NG WASI module and its data. That WASM
is executed by wazero as an isolated, interpreted module rather than linked
into the Go binary; on that basis the project keeps its own code Apache-2.0
and treats the eSpeak artifact as a separate component. The default
`build-noespeak`/`build-scalar` binaries contain no eSpeak code. This is a
project position, not legal advice: if you redistribute the embedded build,
satisfy yourself about GPL-3.0 obligations first.

## Credits

Paradee v2g is by **[mesmer.tools](https://mesmer.tools/free-tools/tts-generator)**.
In the author's words:

> I started from Paradee v1.1, a small open model distilled from Kokoro-82M,
> and made it 12.9× faster in the browser while it scored slightly better on
> quality.

Paradee-8M v1.1 is by **Sahil Mahendrakar** (Apache-2.0) and was distilled from
**Kokoro-82M** by **hexgrad** (Apache-2.0, `af_heart` voice). The phonemizer
and lexicons come from [misaki](https://github.com/hexgrad/misaki)
(Apache-2.0). The original pdn engine and release files are mesmer.tools'.
See [LICENSES.md](LICENSES.md).

## Releasing

Push a tag (`vX.Y.Z`). `.github/workflows/release.yml` runs GoReleaser for
Linux, macOS, and Windows on amd64/arm64 with Go 1.27 SIMD and embedded eSpeak
NG, then `scripts/brew-bump.sh` updates `akhenakh/homebrew-tap`. Configure a
`TAP_GITHUB_TOKEN` repository secret with `contents: write` on the tap.
