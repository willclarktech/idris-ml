# Transformer examples: build time

A measurement record: where the build time of the Hugging Face examples goes (the BERT, GPT-2, Llama and BitNet examples that import `idris-transformers`), and what would cut it. Taken on 2026-12-16 and 2026-12-17 with `idris2 --timing`. It changes no code. Run time is a separate page.

Summary of what the numbers show:

1. Six of the ten examples type-check in 2 to 20 s. Four take minutes or do not finish. `BertClassifySst2Lora` takes 231 s and 1.6 GiB. `BertClassifySst2Finetune`, `BertMlmFinetune` and `Gpt2LmFinetune` run out of memory at a 3.8 GiB cap after 3 to 7 minutes.
2. All four slow examples declare the checkpoint's vocabulary size as a top-level `Nat` constant (`Vocab = 30522` or `50257`) and put it in their model's type. Making that one constant opaque to the type checker takes `BertClassifySst2Lora` from 231 s to 15 s, and each of the other three from out of memory to between 6 and 19 s. The value at run time is unchanged.
3. The inference examples read their sizes from `config.json` at run time, so no large `Nat` reaches a type, and they check in 2 to 19 s.
4. The library and `idris-transformers` are not where the time goes: 76 s and 20 s cold, with no module above 8 s. Code generation is under 1 s per example.
5. A cold `make example-*` spends 387 s of its 567 s `make install` building the examples package, which no transformer example imports.

## Setup

| Item | Value |
| --- | --- |
| Machine | Intel N150, 2 cores, 4.9 GB RAM, Linux, no GPU |
| Compiler | Idris 2 0.8.0-7727b3047 (pack collection `nightly-261215`) |
| Build key | `BACKEND=tape` (`TapeExecutor`, `F64`) |
| Library revision | `7778530e` |

This is the machine of [elaboration-timing.md](elaboration-timing.md), which saw run-to-run variance of up to two times on the same source. Read the tables for ratios and rank order, not for seconds. The `make example-*` targets for the inference examples set the tape dtype to `F32`; these checks use the default `F64`, which changes no example source. The torch and MLX lanes were not measured.

Every run below has an address-space cap of 3800 MiB, so that a run that would fill the machine's memory aborts with `out of memory` instead of taking the machine down. A run that hits the cap is reported with the time and peak resident memory it reached.

## How to reproduce

From the repository root, inside the devShell:

```bash
make install    # 9 min 27 s wall here, cold

BUILD=$PWD/build/$(make --silent print-BUILD_KEY)
export IDRIS2_PREFIX=$BUILD/idris2-prefix
export IDRIS2_PACKAGE_PATH=$IDRIS2_PREFIX/idris2-0.8.0:$(pack package-path)
IDRIS2=$(pack app-path idris2)
PACKAGES="-p contrib -p linear -p elab-util -p parser-json -p parser -p ilex-core -p bytestring -p array -p algebra -p ref1 -p idris-random -p idris-ml -p idris-gym -p idris-transformers"
```

`measure.py` runs one command with the cap and prints its exit code, wall time and peak resident memory:

```python
import os, resource, subprocess, sys, time
cap_mib = int(sys.argv[1]); log = sys.argv[2]; cmd = sys.argv[3:]
def limit():
    resource.setrlimit(resource.RLIMIT_AS, (cap_mib << 20, cap_mib << 20))
    os.nice(19)
start = time.monotonic()
with open(log, "w") as f:
    rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, preexec_fn=limit)
rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024
print(f"rc={rc} wall={time.monotonic() - start:.1f}s peak_rss={rss}MiB")
```

One example, cold (its own `.ttc` deleted first), with one line per module at `--timing 1` or one line per definition at `--timing 10`:

```bash
find $TMPDIR/elab/ttc -path '*Example/BertClassifySst2Lora.tt*' -delete
python3 measure.py 3800 lora.log $IDRIS2 --timing 1 --build-dir $TMPDIR/elab/ttc \
  --source-dir packages/idris-ml-examples/src $PACKAGES \
  --check packages/idris-ml-examples/src/Example/BertClassifySst2Lora.idr
grep 'TIMING + Elaborating' lora.log
# at --timing 10, the slowest spans:
grep 'TIMING +++ Check RHS' lora.log | sed 's/s$//' | awk -F': ' '{print $NF, $0}' | sort --reverse --numeric-sort | head
```

The packages are timed the same way with `--build <package>.ipkg` from the package's directory and a fresh `--build-dir`. A probe is a copy of an example under `$TMPDIR`, in a source tree that links `BuildConfig.idr`, `Generate.idr` and `Example/Common` from the repository and is checked with `--source-dir` pointing at it. The `make` build logs carry no timings, so the split of `make install` comes from the modification times of the `.ttc` files under `build/<BUILD_KEY>/ttc-*`.

## Where a cold build of one example goes

`make example-<name>` runs `make install`, then compiles the example with `-o`. On a clean tree:

| Step | Seconds | Source |
| --- | --- | --- |
| C backend (`libidrisml.so`) | 25 | `.o` and `.so` modification times |
| `idris-ml`, 104 modules | 98 | `.ttc` times; 83.5 s wall and 76.0 s summed elaboration when timed alone, 366 MiB |
| `idris-gym`, 20 modules | 7 | `.ttc` times |
| `idris-transformers`, 12 modules | 24 | `.ttc` times; 22.6 s wall and 19.8 s summed when timed alone, 380 MiB |
| `idris-ml-examples` package, 36 modules | 387 | `.ttc` times; `Example.Mnist` alone is 99 s |
| The example itself | 2 to 231, or out of memory | the next table |
| Code generation | under 1 | `Code generation overall` at `--timing 1` with `-o` |

The examples package is the largest step of the install, and the transformer examples need none of it. They are not in its module list, they pass no `-p idris-ml-examples`, and the shared modules they import (`Example.Common.InferenceHelper`, `Generate`) are compiled from `--source-dir` in under a second.

`idris-transformers`, slowest first: `Transformers.BitNet` 3.97 s, `Llama` 3.56 s, `Bert` 3.24 s, `Gpt2` 2.91 s, `BertLora` 1.39 s, `BertForClassification` 1.11 s; the other six are under 0.9 s each. In `idris-ml`, `Ml.Nn.Lstm` (8.1 s) and `Ml.Nn.Dnc` (4.8 s) are the slowest; no other module exceeds 2.2 s.

## Per example

`--check`, cold, `--timing 1`. "Elaboration" is the example's own `Elaborating` line; the wall time adds loading the installed library and the shared example modules.

| Example | Elaboration (s) | Wall (s) | Peak RSS (MiB) |
| --- | --- | --- | --- |
| `BertInference` | 1.8 | 5.9 | 261 |
| `Gpt2Inference` | 1.8 | 5.5 | 246 |
| `BertClassifyFinetune` | 4.0 | 8.1 | 298 |
| `BitNetInference` | 5.3 | 8.9 | 253 |
| `LlamaCacheGen` | 6.7 | 11.6 | 341 |
| `LlamaInference` | 19.2 | 24.8 | 436 |
| `BertClassifySst2Lora` | 230.6 | 240.9 | 1595 |
| `BertMlmFinetune` | out of memory | 180.2 | 3772 |
| `BertClassifySst2Finetune` | out of memory | 297.8 | 3764 |
| `Gpt2LmFinetune` | out of memory | 402.7 | 3767 |

The three runs out of memory end with `out of memory` and `Aborted` (exit code 134). How much more memory and time they need is not known from this machine.

`BertClassifyFinetune` has the same shape as `BertClassifySst2Finetune` (a `BertForSequenceClassificationState` trained in an `L IO` loop) with toy sizes (`Vocab = 64`, `MaxPos = 8`, `Intermediate = 64`). The two `Sst2` examples and `BertMlmFinetune` use the sizes of `google/bert_uncased_L-2_H-128_A-2` (`Vocab = 30522`, `MaxPos = 512`, `Intermediate = 512`), and `Gpt2LmFinetune` those of `distilgpt2` (`Vocab = 50257`, `Hidden = 768`, `Intermediate = 3072`, `MaxPos = 1024`). The inference examples build their models from sizes read out of `config.json` (`{typeVocab = typeVocabSize cfg}`), so their types hold variables, not literals.

### Hot definitions

`--timing 10`, `BertClassifySst2Lora` (module 262.4 s at this level). Spans nest.

| Span (lines) | Seconds | What it is |
| --- | --- | --- |
| 313–411 | 183.8 | `main` |
| 391 | 91.4 | `(MkBang finalLoss # trainedAdp) <- trainLoopL adapters cfg.epochs 0.0`, in the unqualified `Control.Linear.LIO.run $ do` |
| 392 | 87.1 | `(MkBang finalAcc # trainedAdp') <- heldOutAccuracyL model trainedAdp padDev`, the next bind |
| 384–390 | 15.4 to 18.6, four times | the body of the local `trainLoopL`, checked four times |
| 251–271 | 27.0 | `epochLoraL` |
| 281–291 | 19.5 | `heldOutAccuracyL` |

`LlamaInference` at `--timing 10` (module 16.0 s): `main` 6.2 s, the definition at lines 128–142 3.9 s, nothing else above 1.7 s.

## Probes

Each probe changes a copy of `BertClassifySst2Lora` and is checked cold at `--timing 1`.

| Probe | Elaboration (s) | Wall (s) | Peak RSS (MiB) |
| --- | --- | --- | --- |
| Unchanged | 230.6 | 240.9 | 1595 |
| Outer `run $ do` as `run $ Control.Linear.LIO.do` | 186.7 | 199.2 | 1572 |
| Every `do` qualified: `Control.Linear.LIO.do` on the nine `L IO` blocks, `Prelude.do` on the six `liftIO1` blocks | 122.2 | 134.3 | 1542 |
| `Vocab = 64`, `MaxPos = 32`, `Intermediate = 64` (diagnostic only) | 12.0 | 17.4 | 386 |
| `Vocab = 64` only (diagnostic only) | 15.4 | 20.5 | 384 |
| `Vocab = 64` and every `do` qualified (diagnostic only) | 10.1 | 15.3 | 362 |
| `Vocab = 30522` moved to a module of its own as `export` (not `public export`) | 15.2 | 20.3 | 401 |

The size of one constant accounts for 215 of the 231 s. In Idris a `Nat` in a type is unary, so `30522` stands for 30522 nested `S` constructors whenever the type checker unfolds `Vocab` to its value. An `export` definition cannot be unfolded outside its own module, so the type checker compares `Vocab` by name; the example still passes the value to `hfBertForSequenceClassification` at run time. Which comparison unfolds the constant is not found here: the overloaded binds of `Control.Linear.LIO` make the type checker try several elaborations of the same expression (the `trainLoopL` body is checked four times), and qualifying every `do` removes 108 s of the 215, which suggests the unfolding happens on the rejected attempts. That reading comes from the timings, not from `--log unify`.

With the size opaque, the slowest spans at `--timing 10` are `main` at 6.1 s and lines 390 and 391 at 1.8 s and 1.6 s. Nothing else is above 1 s.

The same change on the examples that ran out of memory, checked cold at `--timing 1`:

| Example | Made opaque | Elaboration (s) | Wall (s) | Peak RSS (MiB) |
| --- | --- | --- | --- | --- |
| `BertClassifySst2Finetune` | `Vocab` | 11.6 | 18.1 | 469 |
| `BertMlmFinetune` | `Vocab` | 6.5 | 12.0 | 398 |
| `Gpt2LmFinetune` | `Vocab` | 19.2 | 26.1 | 807 |
| `Gpt2LmFinetune` | `Vocab`, `Intermediate`, `MaxPos` | 5.1 | 10.2 | 332 |

`Hidden`, `NumHeads` and `HeadDim` stay transparent: the forward functions take an auto-implicit proof `hidden = numHeads * headDim`, which needs their values.

Code generation, `-o` with the example's `.ttc` already built (`Code generation overall` line, then wall): `BertInference` 0.38 s, 4.6 s; `Gpt2LmFinetune` with the three sizes opaque 0.35 s, 10.0 s; `LlamaInference` 0.71 s, 5.5 s.

## Quick wins

| Change | Files | Saving on this machine |
| --- | --- | --- |
| Move each example's large size constants (`Vocab`; for GPT-2 also `Intermediate` and `MaxPos`) into a module of their own as `export` definitions, keeping `Hidden`, `NumHeads` and `HeadDim` transparent | `packages/idris-ml-examples/src/Example/{BertClassifySst2Finetune,BertClassifySst2Lora,BertMlmFinetune,Gpt2LmFinetune}.idr`, and one new sizes module (one per example, or one shared module under `Example/Common/`) | measured: `BertClassifySst2Lora` 231 s to 15 s; the other three from out of memory at 3.8 GiB to 6 to 19 s and under 0.9 GiB. The CI gate `test-integration-lint-hf-finetune` checks all five finetune examples in a row, so it gains the sum. |
| Qualify the `do` blocks of `BertClassifySst2Lora` (`Control.Linear.LIO.do` on the `L IO` blocks, `Prelude.do` on the `liftIO1` blocks) | `Example/BertClassifySst2Lora.idr` | measured with `Vocab = 64` standing in for the opaque size: 15.4 s to 10.1 s. With the size transparent, 231 s to 122 s. |
| Make the HF example targets depend on the packages they import (`install-transformers`, the backend and `BuildConfig.idr`) instead of `install` | `mk/examples.mk` (the `example-*` targets of the HF examples, `test-integration-lint-llama-inference`, `test-integration-lint-bitnet-inference`, `test-integration-lint-hf-finetune`) | estimated from the `.ttc` times: 387 of the 567 s of a cold `make install`. Not timed as a target. |

The first is the change of the size of `Prelude.do`: a few lines per example and a result of minutes. It risks one thing: a proof that needs a constant's value no longer type-checks once the constant is opaque, which shows up as a compile error at the proof, not as a wrong program.

## Bigger adjustments

| Adjustment | Saving | Cost | Risk |
| --- | --- | --- | --- |
| Find what unfolds a size constant in the finetune path (`--log unify` and `--log eval` on a small reproducer that builds a `BertForSequenceClassificationState` with `Vocab = 30522`) and change the library signature or the elaboration order that causes it | every user program with real checkpoint sizes as constants, not only these four examples; makes the opaque-module workaround unnecessary | one to a few days; may end in a report to Idris upstream if the unfolding is in the core's conversion check | none to the examples; a library change goes through the usual tests |
| Read the finetune examples' sizes from `config.json` at run time, as the inference examples do | the same as the first quick win (the inference examples check in 2 to 19 s this way) | a rewrite of four examples' model construction and their PyTorch-reference defaults stay unchanged | the example's code is checked against size variables rather than one checkpoint's sizes, so a mismatch with the checkpoint is found when it loads, not when it compiles |
| A CI budget on the HF examples' elaboration: `--timing 1` and peak memory per example, failing past a generous limit (for example 60 s and 1 GiB) | catches the next size constant or overloaded `do` when it is written, before it costs a CI job | one make target and one CI step | the two-times run-to-run variance forces a loose limit |
| Re-measure the Llama and BitNet checks on the torch lane, and if they agree with tape, drop what CI built around their cost: the separate Llama and BitNet job and the `LlamaCacheGen` pre-pass | CI minutes; the CI comments give 80 minutes of budget for these two | one torch measurement, then a CI edit | torch was not measured here and may elaborate differently |

Splitting large modules and moving type-level `Nat` arithmetic out of hot signatures do not pay on these measurements. No `idris-transformers` module takes more than 4 s, so a split saves at most seconds. The one piece of arithmetic in the hot signatures, the `hidden = numHeads * headDim` proof, multiplies small numbers (2 × 64, 12 × 64), and the hot spans left after the quick wins are under 2 s. No hot span is in the typed surface of `idris-transformers` itself.

## Earlier claims checked

| Claim | Where | What these measurements show |
| --- | --- | --- |
| The HF examples were not measured | [elaboration-timing.md](elaboration-timing.md), per-package totals | measured here |
| `idris-transformers` 13.0 s cold, `Transformers.BitNet` the slowest at 2.6 s | [elaboration-timing.md](elaboration-timing.md) | 19.8 s, `BitNet` still the slowest at 4.0 s, on a newer compiler build; the same rank order |
| A cold `BitNetInference` build takes 22 to 26 minutes on torch-cpu, `LlamaInference` 5 to 7 minutes | [gotchas.md](gotchas.md) | 5.3 s and 19.2 s on tape; torch not measured |
| Elaborating `LlamaInference` cold peaks past the CI runner's memory | the comment above `test-integration-lint-llama-inference` in `mk/examples.mk`, and the CI workflow's comments on the Llama and BitNet checks | 436 MiB on tape for `LlamaInference`, 253 MiB for `BitNetInference`; torch not measured |

[performance-analysis.md](performance-analysis.md), [perf-baseline.md](perf-baseline.md) and [hfllama-decode-gap.md](hfllama-decode-gap.md) make no claim about the build time of these examples.

## Items to file

Each line is filed as the issue it names. None of #72, #74, #78, #160 and #163 to #166 covers any of them; #120, #162 and #180 are closed. #258 is close to #78, but its symptom is a different one.

- #256: Move the large size constants of the four HF finetune examples into opaque `export` definitions; `BertClassifySst2Lora` checks in 15 s instead of 231 s, and the other three stop running out of memory at 3.8 GiB.
- #259: Qualify the `do` blocks of `Example.BertClassifySst2Lora` as `Control.Linear.LIO.do` and `Prelude.do`; a third less elaboration with the size opaque.
- #257: Make the HF example and lint targets depend on `install-transformers` instead of `install`, which builds the 387 s examples package they do not import.
- #258: Find which comparison unfolds a transparent size constant in the HF finetune path and remove it from the library or report it upstream.
- #261: Add a CI budget on the HF examples' elaboration time and peak memory.
- #260: Re-measure the cold `LlamaInference` and `BitNetInference` checks on the torch lane; if they agree with tape (19 s and 5 s, under 450 MiB), correct the gotcha and drop the CI job and pre-pass built around their cost.
