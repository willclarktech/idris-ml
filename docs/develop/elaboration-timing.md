# Elaboration Timing

A measurement record: where Idris elaboration (type-checking) time goes in this repository, taken on 2026-12-12 with `idris2 --timing`. It changes no code. Each finding names the investigation direction it points to, so that refactors can be chosen from measurements.

Summary of what the numbers show:

1. The core library is not where the time is. All 104 modules elaborate cold in about 60 s.
2. The examples package takes about 22 minutes to type-check, and four modules account for 75% of that.
3. In every slow module probed, one definition takes nearly all of the module's time, and the cost sits in an unqualified `do` block in a module that imports `Control.Linear.LIO`. Qualifying one such block as `Prelude.do` takes `Example.Transformer` from 203 s to 4.2 s.
4. The higher-kinded `Module`/`Params` instances and the `Backend ex dt` dictionary search, the suspects named before measuring, do not appear among the hot definitions.
5. Names with several candidates in scope (list and integer literals, `++`, and the `Seq` constructors that share `::` and `Nil` with lists) cost no measurable time in the real modules: hiding the extra candidates leaves every probed module within run-to-run variance.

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

Not measured: the example files that are built only by their own `make example-*` targets and are not in the ipkg's module list (the BERT, GPT-2, Llama and BitNet examples among them), the test ipkgs, and `idris-ml-notebook`. The BERT, GPT-2, Llama and BitNet examples are measured in [transformers-build-time.md](transformers-build-time.md).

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

## Probes of the five smaller sites

Taken on 2026-12-14 on the same machine and build key, after the six largest report blocks and the library's `SNoGrad` arms were qualified as `Prelude.do`. Each module is checked cold at `--timing 10` (its own `.ttc` deleted first); "module" is the `Elaborating` line and "definition" the outer `Check RHS` span. On this run several modules measured about twice their times in the table above, so compare the before and after columns within a row, not against the earlier table.

| Site | Probe | Before (module / definition) | After (module / definition) | Result |
| --- | --- | --- | --- | --- |
| `Example.MonteCarlo`, `main` | the final `liftIO1 $ do` (the block the slow `putStrLn` lines sit in) as `liftIO1 $ Prelude.do` | 24.8 s / 21.0 s | 7.5 s / 4.2 s | overloaded bind; applied |
| `Example.Sac`, `sacStepBatchedL` and `finalReportL` | both `liftIO1 $ do` blocks as `Prelude.do` | 67.9 s / 31.4 s and 8.6 s | 25.4 s / under 1.2 s each | overloaded bind; applied |
| `Example.MountainCarCont`, the same two definitions | the same change | 65.2 s / 32.7 s and 9.8 s | 22.2 s / under 1.1 s each | overloaded bind; applied |
| `Example.LayersBench`, `benchConv2dBlock` | outer `do` as `Prelude.do` | 38.0 s / 20.7 s | 29.5 s / 15.4 s | within run-to-run variance; not the cause |
| | the multi-line `putStrLn $ … ++ show …` report deleted | | 23.4 s / 10.7 s | the report line is about 10 s |
| | the report's `++` chain written as `fastConcat [ … ]` | | 35.9 s / 20.8 s | not operator overloading |
| | the report moved to a top-level `conv2dReport : Double -> String` | | 24.2 s / 11.0 s | applied |
| | that helper plus `Prelude.do` on the outer block | | 24.1 s / 11.5 s | `Prelude.do` adds nothing |
| `Example.Mnist`, `mkModel` | identity-layer widths annotated: `reluA {n = OutC1 * (Conv1Out * Conv1Out)}`, `reluA {n = OutC2 * (Conv2Out * Conv2Out)}`, `dropoutWith {n = AfterPool2}` | 98.2 s / 68.1 s | 426.9 s / 380.7 s | five times slower; not applied |
| | diagnostic only: channel counts 16 and 32 cut to 2 and 4, which divides every width in the chain by 8 | | 59.4 s / 13.4 s | cost scales with the size of the widths |

In `Sac` and `MountainCarCont` the hot span inside `sacStepBatchedL` was the `newRets` line under the unqualified block, checked three or more times at about 4 s each. That repetition is the backtracking the overloaded-bind reading predicts.

`benchConv2dBlock` still takes about 11 s against 2.5 s for `benchLinear`, which has the same shape with a `linear` layer. The probes above do not name the rest of that gap. The candidates left are the conv model's larger type indices (its output width is 16 × 14 × 14 = 3136) and the `step` closure bound with `let` in the `do` block.

`mkModel` has no `do`-bind cost to remove. Its time grows with the widths between layers. They are unary `Nat` values (the first conv's output width is 16 × 24 × 24 = 9216), and the `ChainFits` default hint unifies each layer's output width with the next layer's input width. Annotating the widths gives the elaborator more products to normalize and compare, not fewer. A change that pays would be in the library's `Seq` indices or in how chain widths are compared, not in the example.

## Names with several candidates

Taken on 2026-12-16 on the same machine and build key at library revision `3ef962bf`, after the overloaded-bind fixes. The compiler is the 0.8.0-b2d2cf40d build of collection `nightly-260604`, because the measuring machine did not have the newer collection that `pack.toml` pins. This section measures one source of cost: a name other than `>>=` and `>>` that has more than one candidate in scope where it is used. The elaborator resolves such a name by elaborating each candidate that the expected type does not rule out.

Verdict: it costs no measurable time in this repository. Removing the extra candidates from the modules with the most of them leaves every module's time within run-to-run variance, so no change is proposed. The candidates are expensive only for a literal whose container type is still unsolved (a list literal passed straight to `map`), and that shape is rare here.

### Where it occurs

The library's tensor arithmetic does not reuse a Prelude name: it is `+.`, `-.`, `*.` and `*:` in `Ml.Tensor.Ops`, so no library `+`, `*`, `map` or `pure` competes with Prelude's. The library names that do share a name with Prelude or base are:

- the `Seq` constructors `Ml.Nn.Seq.(::)` and `Ml.Nn.Seq.Nil`, so wherever `Ml.Nn` is imported every list literal is also a candidate model chain;
- `Ml.Array.(++)`, `length`, `replicate`, `index`, `head` and `concat`;
- the `Ml.Floating` methods `exp`, `log`, `sqrt` and `pow`;
- the record `Ml.Nn.Linear.Linear` against the `Usage` constructor `Control.Linear.LIO.Linear`.

Literals get further candidates from other libraries. An integer literal resolves `fromInteger` against `Prelude.Num`, `Data.Fin` and `Control.Linear.LIO` (whose `fromInteger` builds the `Usage` in `L IO {use = 1}`). A list literal resolves `(::)` and `Nil` against Prelude's `List` and `Stream`, `Data.Vect`, the `AsList` view in `Data.String`, `Data.Linear.Copies` (imported by `import Data.Linear`) and `Ml.Nn.Seq`. String and `Double` literals have one candidate each: no imported module defines another `fromString` or `fromDouble`.

The counts come from `--log elab.ambiguous:10`, which prints one `Ambiguous:` line, with its candidates, each time the elaborator looks up a name that has more than one. Each module was checked cold in its own process. Only lines between the module's own `Building` line and the next one are counted, so dependencies built in the same process are excluded. The library column covers 103 modules (`Ml.Simple` failed to load in that sweep) and the examples column the 34 modules of the examples package.

| Candidate | Library: lookups (modules) | Examples: lookups (modules) |
| --- | --- | --- |
| `Data.Fin.fromInteger` | 508 (40) | 1533 (30) |
| `Control.Linear.LIO.fromInteger` | 337 (25) | 1517 (28) |
| `Ml.Nn.Seq.(::)` | 22 (1) | 1349 (23) |
| `Ml.Nn.Seq.Nil` | 17 (1) | 900 (23) |
| `Ml.Array.(++)` | 6 (3) | 451 (15) |
| `Data.Linear.Copies.(++)` | 348 (17) | 0 |
| `Data.Linear.Copies.(::)` | 336 (23) | 0 |
| `Data.Linear.Copies.Nil` | 212 (23) | 0 |
| `Data.Linear.Copies.pure` | 58 (21) | 0 |
| each other library name (`Linear`, the `Ml.Floating` methods, the `Ml.Array` list functions, record field projections) | at most 46 | at most 37 |
| every lookup with more than one candidate, `>>=` and `>>` included | 3072 | 8226 |

Most of these lookups have a known expected type. At level 5 the same log prints one `Ambiguous elaboration at` entry each time the elaborator tries the candidates at a site; the entry's target type was an unsolved metavariable in 245 of 3082 such entries in the examples and in 319 of 1357 in the library. A literal passed straight to a function that is polymorphic in its container (`map f [ … ]`, `sum [ … ]`, `length [ … ]`) occurs on 21 lines across the four Idris packages; 14 are in the examples, and 12 of those are list comprehensions.

### Measurement on a probe module

Each probe module holds 300 copies of one definition, checked cold at `--timing 1`, twice. The imports vary and everything else is the same. "Hidden" means `%hide` on the named candidates after the imports.

| Definition (300 copies) | Prelude only | `Control.Linear.LIO` | same, its `fromInteger` hidden | `Data.Linear` | `Data.Linear.Notation` |
| --- | --- | --- | --- | --- | --- |
| `List Nat` = `[1, 2, 3, 4, 5, 6, 7, 8]` | 3.9 s, 2.7 s | 3.4 s, 2.8 s | 3.4 s, 2.6 s | 3.5 s, 2.7 s | 3.4 s, 3.0 s |
| `String` = `"a" ++ "b" ++ "c" ++ "d" ++ "e"` | 1.2 s, 1.2 s | 1.2 s, 1.4 s | 1.3 s, 1.1 s | 1.2 s, 1.2 s | 1.3 s, 1.1 s |
| `Double` = `1 + 2 * 3 - 4 / 5` | 2.3 s, 2.2 s | 5.8 s, 5.7 s | 2.2 s, 2.0 s | 2.3 s, 2.0 s | 2.4 s, 2.4 s |
| `List Nat` = `map (+ 1) [1, 2, 3] ++ [4, 5] ++ reverse [6, 7]` | 4.0 s, 5.5 s | 8.0 s, 11.1 s | 4.2 s, 5.4 s | 24.1 s, 30.4 s | 4.8 s, 5.3 s |

The last definition, imported alongside one other module each:

| Import | Seconds (two runs) |
| --- | --- |
| Prelude only | 5.7, 5.7 |
| `Ml.Nn.Seq` | 87.3, 80.6 |
| `Ml.Nn.Seq` and `Ml.Array` | 95.4 (one run) |
| `Ml.Array` | 5.8, 5.3 |
| `Data.Linear` | 30.5, 31.6 |
| `Data.Linear`, `Copies.(::)` and `Copies.Nil` hidden | 6.4, 5.2 |
| `Data.Linear`, `Copies.(++)` hidden | 35.4, 30.0 |
| `Data.Vect` | 10.1, 7.6 |
| `Data.String` | 7.0 (one run) |
| `Data.Fin` | 6.3, 5.7 |

Three candidates cost time on the probe. `Control.Linear.LIO.fromInteger` adds about 2.3 ms to each integer literal whose type comes from an interface method (3.5 s over 1500 literals), even when the definition's own type is known. A list literal whose container type is unsolved costs about 0.25 s per definition when `Ml.Nn.Seq` is imported, and about 0.08 s when `Data.Linear.Copies` is; `Ml.Array.(++)` and `Data.Fin.fromInteger` add nothing measurable. The `Seq` constructor carries an implicit layer type and two auto-implicit constraints (`Module l`, `ChainFits h h'`), which would explain why trying and rejecting it costs more than a plain constructor. That explanation is inferred from the timings, not confirmed with a finer log. A literal with a known type costs nothing extra on any import.

### Measurement on the real modules

Each real module was checked cold at `--timing 1` with and without the extra candidates. Where a module builds a `Seq` with list syntax (`… ~~> Nil`, `ln :: Nil`), the probe defines `seqEnd : Seq i i ex dt g` as `Nil` before the `%hide` lines and ends the chain with `~~> seqEnd`. Where it writes `L IO {use = 1}`, the probe spells that `{use = Control.Linear.LIO.Linear}` so the `Usage` literal can be hidden. `%hide` removes a name from every lookup after it; logged runs of the `SeqClassify`, `Bench` and `Ml.Nn.Lstm` probes list none of the hidden candidates.

| Module | Candidates removed | Unchanged (seconds) | Probe (seconds) |
| --- | --- | --- | --- |
| `Example.Mnist` | `Ml.Nn.Seq.(::)`, `Seq.Nil`, `Data.Fin.fromInteger` | 124.7, 130.7 | 127.7, 122.5 |
| `Example.Mnist` | `Data.Fin.fromInteger` (an earlier session) | 57.5 | 56.4 |
| `Example.LayersBench` | `Seq.(::)`, `Seq.Nil` | 17.9 | 17.0 |
| `Example.SeqClassify` | `Seq.(::)`, `Seq.Nil`, `Data.Fin.fromInteger` | 16.6, 13.2, 15.2 | 16.3, 12.8 |
| `Example.Sac` | `Seq.(::)`, `Seq.Nil` | 13.8 | 14.1 |
| `Example.Gpt` | `Seq.(::)`, `Seq.Nil`, `Ml.Array.(++)`, `Data.Fin.fromInteger` | 14.8, 15.8 | 16.0, 15.8 |
| `Example.Bench` | `Seq.(::)`, `Seq.Nil`, `Data.Fin.fromInteger` | 18.2, 18.5 | 17.3, 18.9 |
| `Example.Bench` | `Control.Linear.LIO.fromInteger`, `Data.Fin.fromInteger` | 18.0, 18.4, 18.8, 20.5, 18.1 | 19.1, 21.1, 21.5, 19.1, 17.4 |
| `Ml.Nn.Lstm` | `Copies.(::)`, `Copies.Nil`, `Copies.(++)`, `Copies.pure`, `Data.Fin.fromInteger` | 8.2, 9.3, 7.8, 8.2 | 8.0, 8.3, 8.2 |

`Example.Mnist` measured 57 s in one session and 125–131 s in a later one with no source change, so its rows are comparable only within a session. These modules hold the most idris-ml candidates (`Gpt`: 124 `Seq.(::)` and 115 `Ml.Array.(++)` lookups) and the most `Data.Linear.Copies` lookups (`Ml.Nn.Lstm`: 176 for `(++)`). No row moves by more than the spread of its own unchanged runs. That fits the probe modules, where the extra candidates cost time only when the expected type is unsolved: in the real modules that is 245 of 3082 entries in the examples, as counted above.

### Reproducing these measurements

The commands of [How to reproduce](#how-to-reproduce) apply, with `--timing 1 --check` on one file per process. For the candidate counts, add `--log elab.ambiguous:10` and count the `Ambiguous:` lines after the module's own `Building` line. A probe is a copy of the module, or a generated module, under `$TMPDIR`; `%hide <name>` after its imports removes a candidate. For example, the definition that costs most on the probe:

```idris
module SMixS

import Ml.Nn.Seq

%default total

mix0 : List Nat
mix0 = map (+ 1) [1, 2, 3] ++ [4, 5] ++ reverse [6, 7]
-- … repeated as mix1 … mix299
```

A module that writes the same expression in this shape inside an `Ml.Nn` import would pay about 0.25 s per occurrence. Annotating the literal gives it a known type: with `map (+ 1) (the (List Nat) [1, 2, 3])` the same probe module takes 5.4 s and 4.8 s against 88.9 s and 89.7 s unannotated (5.7 s with Prelude only, in the same session).

## What each finding points to

The numbered directions are the ones listed for this investigation: (1) profile per module and per definition; (2) audit interface and constraint resolution cost; (3) find definitions to mark `%inline`/`%noinline` or modules to split; (4) `.ttc` caching; (5) whether the `idris-fmt` round-trip oracle and the typegate scripts reuse warm `.ttc`.

| Finding | Direction | What it suggests |
| --- | --- | --- |
| Four example modules are 75% of all measured elaboration; one definition each | (1) | The first refactor is in the examples, not the library: qualify or hoist the final report blocks in `Gpt`, `Transformer`, `DncAssociativeRecall`, `NtmAssociativeRecall`, `DncCopy`, `NtmCopy`. Expected saving on this machine: roughly 1050 of 1330 s. |
| `case sgrad {g} of … SNoGrad => do` arms are the library's hot spots (19 sites, 15 modules) | (1) | Same change in the library, or one shared helper for the weaken-every-field step so the block is written once. `Ml.Nn.Lstm` alone would drop by about 10 s of the library's 60 s. |
| `Params`/`Module` instances and `Backend ex dt` leaf searches are not among the hot definitions in the five slowest library modules | (2) | No evidence that `%hint` tuning or narrower constraints would pay. The only candidates are in `Ml.Nn.Dnc`: 0.4–0.7 s per nested `reflect` and 0.9 s for one `lstmStepIO` call. Low priority until the items above are done and the library is re-profiled. |
| `Example.Mnist.mkModel` (a `~~>` chain of nine layers with explicit conv and pool dimensions) is 39.6 s | (2) | Probed (see the probes of the five smaller sites): the cost scales with the unary `Nat` widths unified at each `ChainFits` joint, and annotating them makes it five times worse. Any fix is in the library's `Seq` indices, not in the example. |
| `Example.MonteCarlo` spends 7.0 s on one `putStrLn $ … ++ show …` line in a plain `IO` `main`; `Sac` and `MountainCarCont` each have one 14 s definition; `LayersBench` spends 7.4 s and 3.9 s on two `Right … <- runEitherT (…)` binds | (1) | Probed (see the probes of the five smaller sites). `MonteCarlo`, `Sac` and `MountainCarCont` are the overloaded-bind cost and now use `Prelude.do`. In `LayersBench` the cost is the report line after the binds; a typed helper removes it, and `Prelude.do` does not. |
| A typed top-level function removes the cost as well as `Prelude.do` does | (3) | Splitting long `main`/report bodies into small definitions with signatures is a valid alternative where a qualified `do` reads badly. No measurement points to `%inline`/`%noinline`, and no library module is large enough for a module split to matter (the slowest after the fix would be about 3 s). |
| Warm no-op library rebuild is 3.9 s; an example check spends 0.4–0.6 s reading imports and re-elaborates no library module | (4) | The install tree already serves examples precompiled library `.ttc`. No spurious invalidation was observed between consecutive builds. |
| `$(BUILD)/.library-cache-stamp` removes every `ttc-*` tree when any library source file changes (read in `mk/config.mk`, not timed) | (4) | A one-line library edit therefore costs the whole table above, about 23 minutes here, of which the examples are 22. That rule exists to avoid stale inlined code in example `.ttc` files, so narrowing it is a correctness question to settle separately; fixing the slow definitions cuts the cost of the wipe without touching the rule. |
| Names with several candidates: 8226 such lookups in the examples and 3072 in the library, led by integer and list literals; idris-ml adds `Seq.(::)`, `Seq.Nil` and `Ml.Array.(++)` | (2) | Probed (see names with several candidates): hiding the extra candidates changes no module's time beyond variance, so no change is proposed. The one costly shape, a list literal with an unsolved container type where `Ml.Nn` is imported (about 0.25 s each on a probe), is fixed at the site by annotating the literal. |
| `idris-fmt` oracle and typegate scripts | (5) | Not measured. By reading: the typegate targets depend on `install` and compile small fixtures against the installed tree, and `idris-fmt` is built by `pack`. Their elaboration cost should be timed the same way before drawing a conclusion. |

A guard worth considering once the slow definitions are fixed: a check that runs `--timing 1` over the examples package and fails when a module exceeds a budget, so that a new unqualified block in a linear `do` is caught when it is written.
