# HfLlama torch-mps decode gap: matmul per-op cost and `ioRerun` cost

HfLlama-3.2-1B greedy decode takes about 5 minutes on torch-mps F32, and PyTorch Python takes 2 s for the same prompt and token budget on the same MPS device (`perf-changes.md`, 2026-05-29 and 2026-05-31 entries). The rank-3 broadcast cost is ruled out: every layer of the stack runs `mul([6,32,32], [6,1,32])` in 15 to 26 µs. This note records two further measurements and what they rule out:

1. **Matmul per-op cost at Llama shapes**: is `x @ Wᵀ` through idris-ml slower than libtorch direct at the attention and FFN shapes?
2. **Per-`ioRerun` cost**: every smart constructor in the forward pass, including `applyLinear2d` in `Transformers/Llama.idr`, is `ioRerun (\_ => let … in MkTensor …)`. Does each one cost a closure or an allocation?

**Answer: neither explains the gap.** `ioRerun` costs nothing: it compiles away. The C wrapper and the Idris and Scheme layers add a fixed few µs per op, and at the projection shapes the idris-ml matmul runs at libtorch-direct speed. Even multiplied by every op in a forward pass, these costs come to a fraction of a second against minutes.

## Machine and build

These measurements ran on 2026-12-13 on a Linux VM: an Intel N150 with 2 cores visible, 4 GB RAM, libtorch CPU from the flake's devShell (`torch::get_num_threads() = 2`), and F32 throughout. **This machine has no MPS device**, so every number here is torch-cpu. This is enough to answer both questions because neither one depends on the device:

- The wrapper's per-op cost is host-side work (`from_tensor`, the intermediates push, the Scheme wrap), and the same work runs before an MPS kernel is queued. The rank-3 ladder measured that layer on MPS at about 1 µs/op, in line with what follows.
- `ioRerun` is an Idris-to-Scheme compilation question and has no device in it.

The builds were `make BACKEND=torch TORCH_DTYPE=F32 backend install-random install-core` (build key `torch-mlxcpu-torchcpu-machlinux-cpu-hwcpu-tdtF32`, `ExampleDType = F32`) for the Idris lane. The C lanes link the same `libidrisml.so`; the first C run used the F64-default build `torch-mlxcpu-torchcpu-machlinux-cpu-hwcpu`, and the bench creates its tensors as F32 `at::Tensor`s directly, so both runs measure F32 kernels. The sources of both benches are at the end of this page.

## Matmul at Llama-3.2-1B shapes

`direct` is `torch::mm(x, W.t())`. `wrapped` is `tensor_mm_torch(x, tensor_transpose_2d_torch(W))`, the two FFI calls `applyLinear2d` makes, with `from_tensor` bookkeeping on both. Each figure is the median of 5 rounds, after 3 warmup calls. The shapes are Llama-3.2-1B's (hidden 2048, intermediate 8192, 8 KV heads of 64, vocab 128256). N is the sequence length: 6 is the prompt "The capital of France is" with BOS, and 13 is the longest no-cache forward in an 8-token decode. `qkᵀ` stands for one head's attention scores, which in HfLlama now run inside `primSdpa2d`.

| op | N | direct µs | wrapped µs | wrapped − direct µs | ratio |
|---|---:|---:|---:|---:|---:|
| qkᵀ `[N,64] @ [64,N]` | 6 | 5.39 | 8.40 | 3.00 | 1.56 |
| q/o proj `[N,2048] @ [2048,2048]ᵀ` | 6 | 1830 | 1881 | 51 | 1.03 |
| k/v proj `[N,2048] @ [512,2048]ᵀ` | 6 | 381 | 398 | 17 | 1.05 |
| gate/up proj `[N,2048] @ [8192,2048]ᵀ` | 6 | 7932 | 8075 | 143 | 1.02 |
| down proj `[N,8192] @ [2048,8192]ᵀ` | 6 | 7682 | 7745 | 63 | 1.01 |
| lm_head `[N,2048] @ [128256,2048]ᵀ` | 6 | 131076 | 128294 | −2782 | 0.98 |
| qkᵀ `[N,64] @ [64,N]` | 13 | 6.65 | 10.85 | 4.20 | 1.63 |
| q/o proj | 13 | 2575 | 2687 | 112 | 1.04 |
| k/v proj | 13 | 524 | 585 | 60 | 1.12 |
| gate/up proj | 13 | 10954 | 11639 | 685 | 1.06 |
| down proj | 13 | 10336 | 10488 | 152 | 1.01 |
| lm_head | 13 | 186004 | 190567 | 4563 | 1.03 |

At every shape above qkᵀ the difference is within run-to-run noise: lm_head at N=6 came out faster wrapped. At the smallest shape the wrapper adds about 3 to 4 µs to a transpose-and-matmul pair. The C wrapper's op counter read 2 per pair in every round, so both calls went through `from_tensor`.

### The full stack, through Idris

The Idris probe runs `applyLinear2d`'s body (`primMm x (primTranspose2d w)`) in a tail-recursive chain, so each output feeds the next call. A second C run used the same shapes in the same session:

| `[6,k] @ [k,k]ᵀ` | direct µs | C wrapper µs | Idris `primMm`, no `ioRerun` µs | Idris inside `ioRerun` µs |
|---|---:|---:|---:|---:|
| k = 64 | 7.09 | 14.61 | 16.3 to 17.3 | 16.6 to 16.9 |
| k = 2048 | 2118 | 2137 | 2120 to 2458 | 2108 to 2236 |

The ranges are three rounds each: 20000 iterations at k = 64 and 200 at k = 2048. The whole stack, from Idris down to libtorch, adds about 9 µs to a two-op linear, or under 5 µs per op. At the projection shape that is lost in the matmul's own variation.

## `ioRerun`

`ioRerun` is `export %inline` in `Ml/Tensor/Core.idr`:

```idris
ioRerun f = primIO (\w => MkIORes (f ()) w)
```

In the probe, a 10-million-step IO loop with each step's `pure (acc + 1)` replaced by `ioRerun (\_ => acc + 1)` ran in the same time, about 23 ns per step either way (three rounds: 23.8/23.0, 22.7/22.8, 32.8/22.7 ns, `pure`/`ioRerun`). The generated Scheme (`build/…-tdtF32/exec/io-rerun-probe_app/io-rerun-probe.ss`) shows why. The two loops compile to the same code, with no `ioRerun` symbol left in the file:

```scheme
(define ExampleC-45IoRerunProbe-loopPure (lambda (arg-0 arg-1) (cond ((equal? arg-0 0) (lambda (eta-0) arg-1))(else (let ((e-0 (- arg-0 1))) (lambda (world-0) (let ((act-1 (bs+ arg-1 1 63))) ((ExampleC-45IoRerunProbe-loopPure e-0 act-1) world-0))))))))
(define ExampleC-45IoRerunProbe-loopRerun (lambda (arg-0 arg-1) (cond ((equal? arg-0 0) (lambda (eta-0) arg-1))(else (let ((e-0 (- arg-0 1))) (lambda (world-0) (let ((act-1 (bs+ arg-1 1 63))) ((ExampleC-45IoRerunProbe-loopRerun e-0 act-1) world-0))))))))
```

The thunk, the `primIO` and the `MkIORes` are all inlined away; what remains is the IO bind's one closure per step, which every IO action pays. The FFI-bearing loop shows the same thing: `loopLinRerun` is `loopLinPure` with that one `world` lambda added, and the two time the same (the table above). The probe is in the examples' source tree; `Transformers/Llama.idr` was not compiled here, but it uses the same exported `%inline` definition.

## What this rules out

A decode forward is 2,634 ops after all-heads RoPE, and fewer after the RMSNorm and SwiGLU fusions (`perf-changes.md`); the 8-token no-cache decode is about 29,400 ops in all. At an upper bound of 5 µs of idris-ml overhead per op, the whole decode carries about 0.15 s of overhead. The `ioRerun` share of that is zero. The gap is about 5 minutes.

The matmul work itself is not the gap either. Summing the direct column, one forward at N=6 is about 0.45 s of projections (16 layers of 28 ms) plus 0.13 s of lm_head on this 2-core CPU; at N=13 it is about 0.8 s. Run through the full Idris stack, these numbers stay the same. idris-ml on torch-mps spends about 38 s per forward (the 2026-05-29 entry), where this CPU spends under 1 s on the matmuls, and PyTorch Python on MPS about 0.25 s on the whole forward.

So the matmul per-op cost and the `ioRerun` cost are both ruled out, and more fusion cannot close the gap on its own either, because op count times per-op cost does not reach minutes: 2,634 ops at the measured 15 to 26 µs/op MPS floor is under 0.1 s per forward. Every microbench so far, on both CPU and MPS, runs one op shape in a tight loop with nothing else alive. The cost is in something only the full decode on MPS does, which a tight loop does not reproduce. Untested candidates:

- **Memory pressure**: the decode accumulates hundreds of live intermediates on top of 5 GB of F32 weights (`gotchas.md` describes about 600 intermediates on the CPU lanes). On unified memory near MPS's allocation cap, that could turn into allocator stalls or swap. `g_torch_peak_live_intermediates` already tracks the count.
- **A host synchronisation per op or per layer**: a hidden `item`, host read or device transfer inside the forward would serialise the MPS queue each time.
- **Per-call weight work**: a dtype cast or device move of a weight on each use would scale with weight size, not op count.

Each of these needs the decode itself measured on MPS, which `make profile-hfllama-decode` does (next section).

## Measuring the full decode

`make profile-hfllama-decode` builds `llama-inference`, greedy-decodes from fixed token ids with no tokenizer, and switches on the torch backend's decode profile (`packages/backends/backend_torch/training/decode_profile.h`). It writes one JSON file and prints a summary table to stderr. On the Mac:

```bash
make BACKEND=torch TORCH_DEVICE=mps TORCH_DTYPE=F32 install
make BACKEND=torch TORCH_DEVICE=mps TORCH_DTYPE=F32 profile-hfllama-decode
make BACKEND=torch TORCH_DEVICE=mps TORCH_DTYPE=F32 profile-hfllama-decode \
	HFLLAMA_PROFILE_MEASURES=ops,sync HFLLAMA_PROFILE_OUT=hfllama-decode-profile-sync.json
```

The first run takes all three measurements and writes `build/<key>/hfllama-decode-profile.json`. The second times each op class with the device synchronised after every tagged op, so a class's time includes the device work it queued. The model comes from `models/unsloth/Llama-3.2-1B`, which the target downloads if it is missing.

| variable | default | meaning |
|---|---|---|
| `HFLLAMA_MODEL_DIR` | `models/unsloth/Llama-3.2-1B` | Hugging Face checkpoint directory |
| `HFLLAMA_PROMPT_IDS` | `128000,791,6864,315,9822,374` | prompt token ids: BOS and "The capital of France is" |
| `HFLLAMA_PROFILE_TOKENS` | `8` | tokens to generate, one decode step each |
| `HFLLAMA_PROFILE_MEASURES` | `all` | the value of `IDRISML_DECODE_PROFILE`: `ops`, `live`, `rss`, `sync`, or `all` (the first three) |
| `HFLLAMA_PROFILE_OUT` | `build/<key>/hfllama-decode-profile.json` | where the JSON goes |

`make test-e2e-llama-generate-roundtrip` writes the tokenizer's ids for the same prompt as the first lines of `build/<key>/llama-tokens-out.txt`, which checks the default ids. Outside this target, any program on the torch backend takes the same measurements when `IDRISML_DECODE_PROFILE` is set: a step is the span between `perfReset` and `perfOpCount`, the pair `genLoopCached` calls around each decode step, and the file goes to `IDRISML_DECODE_PROFILE_OUT` at exit. With the variable unset, each tagged op and each step boundary costs one test of a false flag, and nothing is written.

### The three measurements

1. **Time per op class** (`ops`). The tagged kernels are `matmul` (`tensor_mm`, `tensor_matmul`), `attention` (`tensor_sdpa_2d`), `norm` (`tensor_rms_norm_2d`), `embedding` (`tensor_embedding`, `tensor_embedding_2d`) and `sampling` (`tensor_item_1d`, which in this decode is `argmaxRow` reading back the winning token's index once a step; the descending `argsort` that finds it on the device falls in `other`). `other` is every libtorch op outside those kernels, timed through a libtorch `RecordFunction` observer, and `host` is the rest of the step: Idris, the FFI, and anything not in libtorch. The classes add up to the step's wall time. Each step also counts its host reads (`aten::_local_scalar_dense`, one per `.item()`) and its casts or device moves (`aten::_to_copy`).
2. **Live intermediate tensors** (`live`). For each step: the number of tracked intermediates at its start, their peak, and their number and storage bytes at its end. `genLoopCached` keeps each layer's K and V and sweeps the other intermediates after every step (`keepKVCache`, `sweepIntermediates`), so the count at the end of a step is that step's ops plus the kept cache tensors, flat from step to step. A count that grows by each step's ops means something the step made is not freed.
3. **Resident memory** (`rss`). A thread samples the process's resident memory every 100 ms over the whole run, and every step records it at its end. On macOS each sample also carries `phys_footprint`, which counts Metal buffers that resident size can miss. The series keeps at most 2,048 samples: at the cap it drops every other one and doubles the period.

### Reading them against the three causes

On MPS a kernel call returns once its work is queued, so in the default run a class's time is the time to queue it, and a host read waits for all the work queued before it.

- **A host synchronisation**: in the default run, look at `host_reads` per step and at the class that holds the time. The greedy pick makes one read a step, and `make test-e2e-hfllama-decode-host-reads` fails on any other count; each read is a full device round trip. If `sampling` holds most of the decode, that one read is waiting on the work queued before it, and the sync run says how much of that time is the forward's own device work, now charged to the classes that queued it.
- **Memory pressure**: compare `live_end`, `live_bytes_end` and the footprint with step wall time. If the per-step wall time climbs while `ops` per step stays flat, and the footprint approaches the MPS allocation cap, the live intermediates are the cause.
- **Per-call weight work**: look at `copies` per step and at `matmul` in the sync run. A cast or device move of a weight shows as copies that scale with the layer count, and as matmul time that stays the same from step to step and does not shrink with the cached decode's one-token input.

### CPU smoke run

On 2026-12-14 the target ran on the Linux VM above with libtorch CPU (F64 build), on a tiny random checkpoint that `packages/idris-transformers/scripts/make_tiny_llama.py` writes (2 layers, hidden 64, vocabulary 256):

```bash
make BACKEND=torch profile-hfllama-decode HFLLAMA_MODEL_DIR=build/<key>/tiny-llama \
	HFLLAMA_PROMPT_IDS=1,17,42,99,7,200 HFLLAMA_PROFILE_TOKENS=8
```

```text
=== decode profile: 8 steps on cpu, 93.8 ms ===
op class             ms       %
matmul              3.2    3.4%
attention          35.3   37.7%
norm               17.7   18.9%
embedding          10.7   11.4%
sampling            8.5    9.1%
other              14.1   15.0%
host                4.2    4.5%
host reads 2048, copies 48
 step    wall ms    ops  live peak   live end   live MiB    RSS MiB
    0       63.6    117        117        117        1.7      157.2
    1       12.6    121        238        238        1.7      158.2
    2        3.3    121        359        359        1.8      158.3
    3        3.6    121        480        480        1.8      158.4
    4        2.7    121        601        601        1.8      158.5
    5        2.6    121        722        722        1.9      158.6
    6        2.7    121        843        843        1.9      158.7
    7        2.7    121        964        964        1.9      158.8
resident peak 158.8 MiB (1 samples)
```

The times say nothing about MPS, but two counts carry over to Llama-3.2-1B. The decode makes one host read per vocabulary entry per step (2,048 = 8 × 256), so at a vocabulary of 128,256 each step makes 128,256 host reads. And the live intermediates grow by each step's op count with none freed.

## Bench sources

Neither bench is committed. To re-run on MPS, add a `torch::mps::synchronize()` after each timed loop, as `bench_rank3_broadcast.cpp` does, and build with `TORCH_DEVICE=mps`.

The C++ bench, built against the backend library:

```bash
B=build/torch-mlxcpu-torchcpu-machlinux-cpu-hwcpu-tdtF32
c++ -O2 -std=c++17 -I$LIBTORCH_PATH/include -I$LIBTORCH_PATH/include/torch/csrc/api/include \
	-Ipackages/backends -o bench_llama_matmul bench_llama_matmul.cpp \
	-L$B -lidrisml -Wl,-rpath,$PWD/$B \
	-L$LIBTORCH_PATH/lib -Wl,--no-as-needed -ltorch -ltorch_cpu -lc10 -Wl,--as-needed \
	-Wl,-rpath,$LIBTORCH_PATH/lib
```

```cpp
// Llama-3.2-1B matmul shapes: libtorch direct vs idris-ml torch C wrapper.
// Direct:  torch::mm(x, W.t())
// Wrapped: tensor_mm_torch(x, tensor_transpose_2d_torch(W))  (= applyLinear2d's two FFI calls)
#include <torch/torch.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include "backend.h"
extern "C" {
TensorHandle tensor_mm_torch(TensorHandle a, TensorHandle b);
TensorHandle tensor_transpose_2d_torch(TensorHandle t);
long tensor_perf_op_count_torch(void);
void tensor_perf_reset_torch(void);
}
using clk = std::chrono::steady_clock;
static double us_since(clk::time_point t0) {
	return std::chrono::duration<double, std::micro>(clk::now() - t0).count();
}
struct Shape { const char* name; int m, k, n; int iters; };  // x[m,k] @ W[n,k]^T -> [m,n]
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

int main() {
	torch::NoGradGuard ng;
	std::printf("threads=%d\n", torch::get_num_threads());
	std::vector<Shape> shapes;
	for (int seq : {6, 13}) {
		shapes.push_back({"qk^T  [N,64]@[64,N]", seq, 64, seq, 2000});
		shapes.push_back({"q/o   [N,2048]@[2048,2048]^T", seq, 2048, 2048, 200});
		shapes.push_back({"k/v   [N,2048]@[512,2048]^T", seq, 2048, 512, 500});
		shapes.push_back({"gate/up [N,2048]@[8192,2048]^T", seq, 2048, 8192, 50});
		shapes.push_back({"down  [N,8192]@[2048,8192]^T", seq, 8192, 2048, 50});
		shapes.push_back({"lm_head [N,2048]@[128256,2048]^T", seq, 2048, 128256, 5});
	}
	std::printf("%-34s %3s %12s %12s %10s %8s\n", "op", "N", "direct_us", "wrapped_us", "delta_us", "ratio");
	for (auto& s : shapes) {
		auto opts = torch::TensorOptions().dtype(torch::kFloat32);
		// qk^T: second operand is [N,64] "keys", transposed — same mm(x, K.t()) form.
		auto x = torch::randn({s.m, s.k}, opts);
		auto W = torch::randn({s.n, s.k}, opts);
		TensorHandle hx = new at::Tensor(x);
		TensorHandle hW = new at::Tensor(W);
		for (int i = 0; i < 3; ++i) { (void)torch::mm(x, W.t()); (void)tensor_mm_torch(hx, tensor_transpose_2d_torch(hW)); }
		std::vector<double> d, w;
		long ops = 0;
		for (int r = 0; r < 5; ++r) {
			auto t0 = clk::now();
			for (int i = 0; i < s.iters; ++i) { auto y = torch::mm(x, W.t()); (void)y; }
			d.push_back(us_since(t0) / s.iters);
			tensor_perf_reset_torch();
			t0 = clk::now();
			for (int i = 0; i < s.iters; ++i) (void)tensor_mm_torch(hx, tensor_transpose_2d_torch(hW));
			w.push_back(us_since(t0) / s.iters);
			ops = tensor_perf_op_count_torch();
		}
		double dm = median(d), wm = median(w);
		std::printf("%-34s %3d %12.2f %12.2f %10.2f %8.3f  (wrapper ops/round=%ld)\n", s.name, s.m, dm, wm, wm - dm, wm / dm, ops);
	}
	return 0;
}
```

The Idris probe, placed at `packages/idris-ml-examples/src/Example/IoRerunProbe.idr` and built with the example flags minus the packages it does not use:

```bash
make BACKEND=torch TORCH_DTYPE=F32 --eval='probe: ; $(IDRIS2) --build-dir $(BUILD) --source-dir $(EXAMPLE_SRC) -p contrib -p linear -p elab-util $(IDRIS_JSON_PKGS) -p idris-random -p idris-ml -o io-rerun-probe $(EXAMPLE_SRC)/Example/IoRerunProbe.idr && cp $(LIB) $(BUILD)/exec/io-rerun-probe_app/' probe
./build/torch-mlxcpu-torchcpu-machlinux-cpu-hwcpu-tdtF32/exec/io-rerun-probe
```

```idris
module Example.IoRerunProbe

import Data.String
import System
import System.Clock

import Ml.Executor
import Ml.Tensor

import BuildConfig

diffUs : Clock Monotonic -> Clock Monotonic -> Double
diffUs t1 t0 =
  let totalNs = (seconds t1 - seconds t0) * 1000000000 + (nanoseconds t1 - nanoseconds t0)
  in cast totalNs / 1000.0

buildMatrix : (r, c : Nat) -> AnyPtr
buildMatrix r c =
  let rI = the Int (cast r)
      cI = the Int (cast c)
      buf  = prim__allocDoubles (rI * cI)
      buf' = prim__setDouble buf 0 0.5
  in dtCreateState2d {ex=ExampleExecutor} {t=ExampleDType} rI cI buf' (deviceStreamTag {ex=ExampleExecutor})

forceEval : AnyPtr -> IO ()
forceEval h = do
  let v = primItem {ex=ExampleExecutor} (primSum {ex=ExampleExecutor} h)
  ignore (pure v)

-- Pure IO loop, no ioRerun: baseline for (1).
loopPure : Nat -> Int -> IO Int
loopPure Z acc = pure acc
loopPure (S k) acc = do
  v <- pure (acc + 1)
  loopPure k v

-- Same loop, the step wrapped in ioRerun.
loopRerun : Nat -> Int -> IO Int
loopRerun Z acc = pure acc
loopRerun (S k) acc = do
  v <- ioRerun (\_ => acc + 1)
  loopRerun k v

-- applyLinear2d's two FFI calls, chained without ioRerun (RankBroadcastBench style).
loopLinPure : Nat -> AnyPtr -> AnyPtr -> IO AnyPtr
loopLinPure Z acc _ = pure acc
loopLinPure (S k) acc w = loopLinPure k (primMm {ex=ExampleExecutor} acc (primTranspose2d {ex=ExampleExecutor} w)) w

-- The same calls inside ioRerun, sequenced in IO (applyLinear2d style).
loopLinRerun : Nat -> AnyPtr -> AnyPtr -> IO AnyPtr
loopLinRerun Z acc _ = pure acc
loopLinRerun (S k) acc w = do
  r <- ioRerun (\_ => primMm {ex=ExampleExecutor} acc (primTranspose2d {ex=ExampleExecutor} w))
  loopLinRerun k r w

timeLin : String -> Nat -> Nat -> Nat -> IO ()
timeLin label seqN dim iters = do
  let x = buildMatrix seqN dim
  let w = buildMatrix dim dim
  forceEval !(loopLinPure 3 x w)
  forceEval !(loopLinRerun 3 x w)
  for_ [the Nat 1, 2, 3] $ \_ => do
    t0 <- clockTime Monotonic
    a <- loopLinPure iters x w
    forceEval a
    t1 <- clockTime Monotonic
    b <- loopLinRerun iters x w
    forceEval b
    t2 <- clockTime Monotonic
    putStrLn $ "RESULT\t" ++ label ++ "\titers=" ++ show iters
      ++ "\tpure_us_per_op=" ++ show (diffUs t1 t0 / cast iters)
      ++ "\trerun_us_per_op=" ++ show (diffUs t2 t1 / cast iters)

main : IO ()
main = do
  requireMachine {m = ChosenMachine}
  let n = the Nat 10000000
  for_ [the Nat 1, 2, 3] $ \_ => do
    t0 <- clockTime Monotonic
    a <- loopPure n 0
    t1 <- clockTime Monotonic
    b <- loopRerun n 0
    t2 <- clockTime Monotonic
    putStrLn $ "RESULT\tbare\titers=" ++ show n ++ "\tsum=" ++ show (a + b)
      ++ "\tpure_ns_per_step=" ++ show (diffUs t1 t0 * 1000.0 / cast n)
      ++ "\trerun_ns_per_step=" ++ show (diffUs t2 t1 * 1000.0 / cast n)
  timeLin "linear[6,64]x[64,64]^T" 6 64 20000
  timeLin "linear[6,2048]x[2048,2048]^T" 6 2048 200
```
