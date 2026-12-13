# Elaboration Timing

A measurement record: where Idris elaboration (type-checking) time goes in this repository, taken on 2026-12-12 with `idris2 --timing`. It changes no code. Each finding names the investigation direction it points to, so that refactors can be chosen from measurements.

Summary of what the numbers show:

1. The core library is not where the time is. All 104 modules elaborate cold in about 60 s.
2. The examples package takes about 22 minutes to type-check, and four modules account for 75% of that.
3. In every slow module probed, one definition takes nearly all of the module's time, and the cost sits in an unqualified `do` block in a module that imports `Control.Linear.LIO`. Qualifying one such block as `Prelude.do` takes `Example.Transformer` from 203 s to 4.2 s.
4. The higher-kinded `Module`/`Params` instances and the `Backend ex dt` dictionary search, the suspects named before measuring, do not appear among the hot definitions.

## Setup

| Item | Value |
| --- | --- |
| Machine | Intel N150, 2 cores, 4.9 GB RAM, Linux |
| Compiler | Idris 2 0.8.0-b2d2cf40d (pack collection `nightly-260604`) |
| Build key | `BACKEND=tape` (`TapeExecutor`, `F64`) |
| Library revision | `1ad81f98` |

The machine is slow, so absolute numbers are upper bounds for a developer laptop. Run-to-run variance is also large: the same `Example.Transformer` source measured 308 s, 203 s and 190 s on three runs. Read the tables for ratios and rank order, not for seconds.

Two timing levels are used. `--timing 1` prints one line per module. `--timing 10` adds one line per definition and per nested right-hand side, and the extra output inflates the totals (`Ml.Nn.Lstm` is 10.9 s at level 1 and 16.2 s at level 10).

## How to reproduce

The Makefile redirects build output to a log and does not pass `--timing`, so the measurements call the compiler directly with the same prefix and package path the Makefile uses. From the repository root, inside the devShell:

```bash
make install-random packages/idris-ml/src/Ml/HwConfig.idr \
     packages/idris-ml/src/Ml/HwExecutors.idr packages/idris-ml/src/Ml/Config.idr

BUILD=$PWD/build/$(make -s print-BUILD_KEY)
export IDRIS2_PREFIX=$BUILD/idris2-prefix
export IDRIS2_PACKAGE_PATH=$IDRIS2_PREFIX/idris2-0.8.0:$(pack package-path)
IDRIS2=$(pack app-path idris2)

# Per-module, cold: a fresh build directory forces every module to elaborate.
(cd packages/idris-ml && $IDRIS2 --timing 1 --build-dir /tmp/elab/ttc --build idris-ml.ipkg) > /tmp/elab/library.log

# Rank the modules.
grep TIMING /tmp/elab/library.log | sed 's/.*Elaborating //; s/s$//' \
  | awk -F': ' '{print $2, $1}' | sort --reverse --numeric-sort | head --lines=20

# Per-definition, one module: delete its .ttc, then check it at level 10.
find /tmp/elab/ttc -name 'Lstm.tt*' -delete
(cd packages/idris-ml && $IDRIS2 --timing 10 --build-dir /tmp/elab/ttc --source-dir src \
   -p contrib -p linear -p elab-util -p parser-json -p parser -p ilex-core -p bytestring \
   -p array -p algebra -p ref1 -p idris-random --check src/Ml/Nn/Lstm.idr) > /tmp/elab/lstm.log
grep 'TIMING +++ Check RHS' /tmp/elab/lstm.log | sed 's/s$//' \
  | awk -F': ' '{print $NF, $0}' | sort --reverse --numeric-sort | head
```

For the downstream packages, run `--install` on the library build first, then repeat with `idris-gym.ipkg`, `idris-transformers.ipkg` and `idris-ml-examples.ipkg` (the last needs `make packages/idris-ml-examples/src/BuildConfig.idr`; single example files also need `-p idris-ml -p idris-gym -p idris-transformers`).

One trap: the compiler's standard output is fully buffered when redirected, so a `--build` that is killed before it exits leaves an empty log. For a long package, check one file per process (`--check`), or read per-module times from the `.ttc` modification times in the build directory.

## Per-package totals

| Package | Modules | Sum of per-module elaboration | Notes |
| --- | --- | --- | --- |
| `idris-ml` | 104 | 59.6 s (67 s wall) | level 1, cold |
| `idris-gym` | 20 | 3.5 s | level 1, cold; slowest module 0.38 s |
| `idris-transformers` | 12 | 13.0 s | level 1, cold; slowest `Transformers.BitNet` 2.6 s |
| `idris-ml-examples` (the ipkg's modules) | 35 | about 1330 s | mixed: 21 modules at level 10, 13 from `.ttc` timestamps of a level-1 build; the generated `BuildConfig` is not timed |

A warm rebuild of the library with nothing changed takes 3.9 s wall.

Not measured: the example files that are built only by their own `make example-*` targets and are not in the ipkg's module list (the BERT, GPT-2, Llama and BitNet examples among them), the test ipkgs, and `idris-ml-notebook`.

## Core library: per-module timings

Cold, `--timing 1`. The 20 slowest of 104 modules; the remaining 84 total 26.4 s and none exceeds 0.71 s.

| Module | Seconds |
| --- | --- |
| `Ml.Nn.Lstm` | 10.93 |
| `Ml.Nn.Dnc` | 3.15 |
| `Ml.Nn.Gru` | 2.30 |
| `Ml.Nn.Recurrent` | 2.19 |
| `Ml.Nn.Ntm` | 1.43 |
| `Ml.Checkpoint` | 1.24 |
| `Ml.Train.Engine` | 1.00 |
| `Ml.Nn.Conv` | 0.99 |
| `Ml.Hpo.LrFinder` | 0.99 |
| `Ml.Nn.RoPE` | 0.97 |
| `Ml.Array` | 0.93 |
| `Ml.Tensor.Construct` | 0.91 |
| `Ml.Math` | 0.91 |
| `Ml.Nn.Transformer` | 0.84 |
| `Ml.Fit` | 0.80 |
| `Ml.Nn.BatchNorm` | 0.78 |
| `Ml.Nn.SwiGLU` | 0.75 |
| `Ml.Nn.Attention` | 0.72 |
| `Ml.Tensor.Ops` | 0.71 |
| `Ml.Nn.Linear` | 0.71 |

The five slowest modules are 20.0 s (34% of the library); `Ml.Nn.Lstm` alone is 18%. The three per-backend executor trees (`Ml.Executor.{Tape,Torch,Mlx}.*`, 18 modules) total 4.7 s.

### Hot definitions in the library

`--timing 10` on the five slowest modules. Times are per right-hand side and nest, so an inner span is part of the outer one.

| Module | Span (lines) | Seconds | What it is |
| --- | --- | --- | --- |
| `Ml.Nn.Lstm` | 86–103 | 8.10 | `lstmWithBias` |
| | 100–103 | 5.54 | its `case sgrad {g} of` (the `SNoGrad` arm binds six `weakenGrad` calls) |
| `Ml.Nn.Lstm` | 115–130 | 7.08 | `lstm` |
| | 127–130 | 4.88 | its `case sgrad {g} of`, same shape |
| `Ml.Nn.Recurrent` | 100–112 | 2.67 | the `Rnn` constructor |
| | 110–112 | 2.02 | its `case sgrad {g} of` (four binds) |
| `Ml.Nn.Gru` | 64–76 | 2.79 | the `Gru` constructor |
| | 74–76 | 1.57 | its `case sgrad {g} of` (four binds) |
| `Ml.Nn.Dnc` | 195 | 0.90 | the `lstmStepIO` call inside the step |
| | 260–276 | 0.73 | `reflect`: about 0.4–0.7 s for each nested `let (MkBang … # …) = reflect …` |
| `Ml.Nn.Ntm` | 118–160 | 0.41 | no span above 0.5 s |

In `Ml.Nn.Lstm` the two constructors are 15.2 s of the module's 15.7 s of declaration processing. The record, its `Params` instance (0.14 s) and its `Recurrent` instance are all under 0.2 s. The `case sgrad {g} of … SNoGrad => do …` shape occurs 19 times across 15 `Ml.Nn.*` modules, and its cost grows faster than linearly with the number of binds in the arm (four binds: 1.6–2.0 s; six binds: 4.9–5.5 s).

## Examples package: per-module timings

| Module | Seconds | Slowest single definition | Source |
| --- | --- | --- | --- |
| `Example.Gpt` | 343.8 | 333.0 (`finalReportL`, lines 477–502) | level 10 |
| `Example.Transformer` | 308.4 | 304.5 (`evalReportL`, lines 323–352) | level 10 |
| `Example.DncAssociativeRecall` | 175.1 | 170.4 (`main`, lines 244–309) | level 10 |
| `Example.NtmAssociativeRecall` | 164.0 | 160.0 (`main`) | level 10 |
| `Example.DncCopy` | 66.8 | 62.1 (`main`, lines 225–286) | level 10 |
| `Example.Mnist` | 57.7 | 39.6 (`mkModel`, lines 130–139) | level 10 |
| `Example.Sac` | 29.8 | 14.7 | level 10 |
| `Example.MountainCarCont` | 29.1 | 14.1 | level 10 |
| `Example.LayersBench` | 23.8 | 12.8 (lines 204–230) | level 10 |
| `Example.NtmCopy` | 15.8 | 12.0 (`main`, lines 230–289) | level 10 |
| `Example.Bench` | 14.1 | 2.5 | level 10 |
| `Example.MountainCar` | 12.5 | | `.ttc` timestamp |
| `Example.SeqClassify` | 11.3 | | `.ttc` timestamp |
| `Example.Dqn` | 11.0 | 3.2 | level 10 |
| `Example.MonteCarlo` | 9.6 | 8.2 (`main`; 7.0 s on line 261 alone) | level 10 |
| `Example.Ppo` | 9.6 | | `.ttc` timestamp |
| `Example.A2c` | 8.9 | 2.3 | level 10 |
| 18 others | 38.2 in total | | each under 6 s |

The four slowest modules are 991 s, 75% of the package. In each of them, and in `DncCopy` and `NtmCopy`, the hot definition is the one that consumes the trained linear model in an `L IO` `do` block and ends with `discard model` followed by `liftIO1 $ do …`, a plain-`IO` block of `putStrLn` lines. The nested timings show the cost is inside the continuation after the last pattern-matching bind, and no smaller span accounts for it.

Building an executable adds little on top of the type-check: `idris2 -o` on `Example.Lstm` reports 4.65 s to load and elaborate and 0.43 s for code generation (8 s wall).

## Probes

Each probe edits a copy of one source file outside the repository and re-checks it at `--timing 10`. Nothing in the tree is changed.

**`Example.NtmCopy`, the final `liftIO1 $ do` block (two `putStrLn` lines with `++ show (x * 100.0)` chains, one `putStrLn ""`, one `putStrLn $ formatResult […]`):**

| Variant | Module seconds |
| --- | --- |
| Unchanged | 17.2 |
| Block replaced by `liftIO1 (putStrLn "")` | 4.3 |
| Only the two `++ show` lines kept | 4.7 |
| Only the `formatResult` line kept | 4.3 |
| All lines kept, `* 100.0` removed | 15.1 |
| Block moved to a top-level function with a full type signature, called as `liftIO1 (report …)` | 5.5 |
| `liftIO1 $ do` changed to `liftIO1 $ Prelude.do` | 4.5 |

Neither half of the block costs anything alone and the two together cost 11–13 s, so the cost grows with the number of statements in the block, not with any one expression in it. The arithmetic inside `show` is not the cause. Either naming the monad (`Prelude.do`) or giving the block its own type signature removes the cost.

**`Example.Transformer`, `evalReportL`:** changing its one `liftIO1 $ do` to `liftIO1 $ Prelude.do` takes the module from 203.1 s (308.4 s on the earlier run) to 4.2 s, and the definition from 304.5 s to 1.25 s.

**`Ml.Nn.Lstm`, both constructors:** changing `SNoGrad => do` to `SNoGrad => Prelude.do` takes the module from 16.3 s to 6.0 s, and each `case` block from about 5 s to 0.06 s. The enclosing `Init` `do` blocks are still unqualified and still take 2.4–2.6 s each.

The reading that fits all three: these modules import `Control.Linear.LIO`, which exports its own `(>>=)` and `(>>)` for `L`, so every statement of an unqualified `do` block has more than one candidate bind, and the elaborator tries the combinations when the block's expected type is not yet fixed. That mechanism is inferred from the probes; it is not confirmed with `--log elab`. `Example.Mnist` already carries a comment about a nested `do` under the linear `run $ do …` reaching the elaborator's ambiguity-depth limit, which is the same condition reported as an error instead of as time.

## What each finding points to

The numbered directions are the ones listed for this investigation: (1) profile per module and per definition; (2) audit interface and constraint resolution cost; (3) find definitions to mark `%inline`/`%noinline` or modules to split; (4) `.ttc` caching; (5) whether the `idris-fmt` round-trip oracle and the typegate scripts reuse warm `.ttc`.

| Finding | Direction | What it suggests |
| --- | --- | --- |
| Four example modules are 75% of all measured elaboration; one definition each | (1) | The first refactor is in the examples, not the library: qualify or hoist the final report blocks in `Gpt`, `Transformer`, `DncAssociativeRecall`, `NtmAssociativeRecall`, `DncCopy`, `NtmCopy`. Expected saving on this machine: roughly 1050 of 1330 s. |
| `case sgrad {g} of … SNoGrad => do` arms are the library's hot spots (19 sites, 15 modules) | (1) | Same change in the library, or one shared helper for the weaken-every-field step so the block is written once. `Ml.Nn.Lstm` alone would drop by about 10 s of the library's 60 s. |
| `Params`/`Module` instances and `Backend ex dt` leaf searches are not among the hot definitions in the five slowest library modules | (2) | No evidence that `%hint` tuning or narrower constraints would pay. The only candidates are in `Ml.Nn.Dnc`: 0.4–0.7 s per nested `reflect` and 0.9 s for one `lstmStepIO` call. Low priority until the items above are done and the library is re-profiled. |
| `Example.Mnist.mkModel` (a `~~>` chain of nine layers with explicit conv and pool dimensions) is 39.6 s | (2) | Not probed. It has no `liftIO1` block, so it may be shape unification through the `Seq` existentials; it needs its own probe (shorten the chain, annotate intermediate dimensions) before any change. |
| `Example.MonteCarlo` spends 7.0 s on one `putStrLn $ … ++ show …` line in a plain `IO` `main`; `Sac` and `MountainCarCont` each have one 14 s definition; `LayersBench` spends 7.4 s and 3.9 s on two `Right … <- runEitherT (…)` binds | (1) | Not probed. Smaller than the items above and possibly the same overload-resolution cost; worth one probe each after the main fix. |
| A typed top-level function removes the cost as well as `Prelude.do` does | (3) | Splitting long `main`/report bodies into small definitions with signatures is a valid alternative where a qualified `do` reads badly. No measurement points to `%inline`/`%noinline`, and no library module is large enough for a module split to matter (the slowest after the fix would be about 3 s). |
| Warm no-op library rebuild is 3.9 s; an example check spends 0.4–0.6 s reading imports and re-elaborates no library module | (4) | The install tree already serves examples precompiled library `.ttc`. No spurious invalidation was observed between consecutive builds. |
| `$(BUILD)/.library-cache-stamp` removes every `ttc-*` tree when any library source file changes (read in `mk/config.mk`, not timed) | (4) | A one-line library edit therefore costs the whole table above, about 23 minutes here, of which the examples are 22. That rule exists to avoid stale inlined code in example `.ttc` files, so narrowing it is a correctness question to settle separately; fixing the slow definitions cuts the cost of the wipe without touching the rule. |
| `idris-fmt` oracle and typegate scripts | (5) | Not measured. By reading: the typegate targets depend on `install` and compile small fixtures against the installed tree, and `idris-fmt` is built by `pack`. Their elaboration cost should be timed the same way before drawing a conclusion. |

A guard worth considering once the slow definitions are fixed: a check that runs `--timing 1` over the examples package and fails when a module exceeds a budget, so that a new unqualified block in a linear `do` is caught when it is written.
