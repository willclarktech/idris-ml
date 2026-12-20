# Idris-side per-op overhead: where the time between FFI calls goes

Measurement record, 2026-12-13, tree at `5b344bce`, tape backend, CPU
(linux, 2 cores). Earlier measurements on a now-retired workload put the
Idris VM time between FFI calls at about 7.6 ms per tensor op on every
backend and listed seven suspects: (1) per-layer `Seq` dispatch, (2)
constraint dictionary resolution, (3) `Tensor` record packing, (4) `Vect`
shape arithmetic, (5) per-op closures, (6) Chez foreign-procedure dispatch
(since fixed), and (7) Chez GC pressure. This record measures one current
example with a clean ratio-vs-PyTorch gap (`rnn`), checks the `Seq` path on
a second (`transformer`), and names the hotspot. The measurements used
local, uncommitted instrumentation; no library code changed.

## Result

On `rnn` the time between FFI calls is not a fixed per-op cost. It grows
linearly with the number of timesteps run, and all of the growth is in one
place: `Rnn`'s `activation` field is re-wrapped in a fresh closure every
time `recurStep` or `recurReset` rebuilds the record. Calling the
activation walks the whole chain of wrappers, so step *k* costs O(*k*), and
an epoch costs more the later it runs. None of the seven listed suspects is
the hotspot here; the closest is (5), per-op closures, but it is one
closure that accumulates rather than a constant cost per op. GC is 2 % of
the run. On `transformer`, the `Seq`-based example, `forwardSeq` and its
per-layer `forward` calls cost under 2 µs per op and do not grow.

Removing the wrapper in the generated Scheme (and changing nothing else)
takes the 2000-epoch run from 17.6 s to 3.0 s, with a bit-identical final
loss.

| | before | wrapper removed |
|---|---:|---:|
| `PERF_MS_PER_EP` (mean over 2000 epochs) | 8.73 | 1.43 |
| `recurStep` µs/call, epochs 0-10 | 14.9 | 6.4 |
| `recurStep` µs/call, epochs 1500-2000 | 230.0 | 3.9 |
| tape-profile gap attributed to TANH, µs/call | 130.9 | 0.74 |
| final loss, seed 42 | 0.0012145837133826789 | 0.0012145837133826789 |

The PyTorch reference for `rnn` is recorded at 1.66 ms/epoch in
[perf-baseline.md](perf-baseline.md) (the reference was not re-run here:
`torch` is not installed in this environment). With the wrapper removed the
Idris example runs at 1.43 ms/epoch. The two figures come from different
machines, so the comparison is approximate, but it puts the closure chain
behind the whole recorded 3.08× gap on this example.

## Vehicle

`rnn` (`make example-rnn`, defaults: `--seed 42`, 2000 epochs, run here
with `--patience 100000` so every epoch runs). It has the largest
tape-backend ratio among the paired supervised examples in
[perf-baseline.md](perf-baseline.md) (3.08×), a short build, and it
exercises `recurStep`. One epoch is 8 sequences of length 3 to 10, so 52
`recurStep` calls, 52 head `tlinear` calls and one optimizer step; the tape
records about 372 ops per epoch.

## Instrumentation

Monotonic `clockTime` stamps (`System.Clock`) around three regions in a
local, uncommitted copy of `Example/Rnn.idr`, each duration written to
stderr:

- `STEP`: the `recurStep cell x` call (two `tlinearL`, one `taddL`, the
  activation).
- `HEAD`: the head's `tlinear head.weightT h head.biasT`, a one-op forward
  outside any layer record.
- `OPT`: loss sum, mean and `trainStep` (backward and SGD step).

Mean duration per call, by epoch window, unmodified library:

| epochs | `STEP` µs | `HEAD` µs | `OPT` µs |
|---|---:|---:|---:|
| 0-10 | 14.9 | 2.0 | 106.7 |
| 10-100 | 22.6 | 1.6 | 109.0 |
| 100-500 | 52.7 | 1.7 | 129.8 |
| 500-1000 | 101.4 | 1.7 | 122.0 |
| 1000-1500 | 162.7 | 2.2 | 125.0 |
| 1500-2000 | 230.0 | 2.6 | 124.3 |

`STEP` grows linearly with the number of steps already taken; `HEAD` and
`OPT` stay flat. The same binary with the wrapper removed:

| epochs | `STEP` µs | `HEAD` µs | `OPT` µs |
|---|---:|---:|---:|
| 0-10 | 6.4 | 1.4 | 98.4 |
| 10-100 | 4.6 | 1.5 | 100.4 |
| 100-500 | 3.8 | 1.2 | 99.8 |
| 500-1000 | 3.8 | 1.2 | 95.6 |
| 1000-1500 | 3.8 | 1.2 | 97.0 |
| 1500-2000 | 3.9 | 1.2 | 96.5 |

The tape backend's forward profile, which charges the wall time since the
previous `tape_append` to the next op recorded, points at the same place.
Unmodified, the gap charged to TANH is 141.5 µs/call in an uninstrumented
build (130.9 µs in the instrumented one), against 3.75 µs for LINEAR, 5.95
µs for BCE_LOGITS and 0.74 µs for ADD. The only Idris code between the
`taddL` that records ADD and the TANH op is `liftIO1 (act preact)`.

## The cause in the generated code

`Rnn` stores its activation as a field polymorphic in an erased grad mode:

```idris
activation : {0 g' : GradMode} -> TVec o ex dt g' -> IO (TVec o ex dt g')
```

Rebuilding the record with the bound variable (`MkRnn iw rw ib hb act
(Just out)` in `recurStep`, `MkRnn iw rw ib hb act Nothing` in
`recurReset`) re-elaborates `act` at the field's type, which inserts a
lambda over the erased argument. The Chez backend keeps it, so the rebuilt
record holds a new closure around the old one. From
`build/<key>/exec/rnn_app/rnn.ss`:

```scheme
(vector e-5 e-6 e-7 e-8 (lambda (gC-39-7111) (e-9 'erased)) (box u--out))   ; recurStep
(vector e-5 e-6 e-7 e-8 (lambda (gC-39-7209) (e-9 'erased)) '())             ; recurReset
```

and the call site applies the stored field as `((e-9 'erased) u--preact)`.
After *n* rebuilds the call goes through *n* nested lambdas before reaching
`ttanh`. Over 2000 epochs that is about 104,000 steps plus 16,000 resets.

The probe that removed the wrapper replaced both `(lambda (gC-39-…) (e-9
'erased))` forms with `e-9` in the generated `.ss` and recompiled it with
Chez at `optimize-level 3`. The two are equivalent because the argument is
erased.

`Rnn` is the only `Ml.Nn` layer record with a field of this shape (`grep
"{0 g' : GradMode} ->" packages/idris-ml/src/Ml/Nn`). Other layers still
pay a constant per-op glue cost. The `rnn` numbers above put that at about
4 µs per `recurStep` (four ops) and 1.2 µs for a one-op head forward,
kernel time included. That is three orders of magnitude below the 7.6 ms
per op this investigation started from.

## `forwardSeq` and per-layer `forward`: `transformer`

`rnn` never calls `forward` or `forwardSeq`, so the same stamps went
around `tfmForwardL` in a local copy of `Example/Transformer.idr` (defaults,
`--seed 42`, 1000 epochs of 16 samples):

- `PRE`: embedding lookup, reshape and positional-encoding add.
- `SEQ`: the `forwardSeq` call over two `transformerBlock`s and the final
  `layerNorm`, which dispatches one `Module` `forward` per element.
- `HEAD`: the output projection (`primMm` against `primTranspose2d`).

| region | calls | mean µs | median µs | mean, first quarter | mean, last quarter |
|---|---:|---:|---:|---:|---:|
| `PRE` | 16,001 | 5.6 | 4.0 | 5.1 | 5.4 |
| `SEQ` | 16,001 | 238.1 | 206.4 | 233.8 | 234.5 |
| `HEAD` | 16,001 | 3.8 | 3.5 | 3.8 | 3.7 |

`forwardSeq` does not grow over the run. Each sample records about 145
forward tape ops, nearly all of them inside the chain, so the chain costs
under 2 µs per op with the kernel included. The tape profile agrees: the
gap charged per op is 0.55 to 7.65 µs (MUL_S 0.55, MM 1.01, TRANS_2D 2.20, LN_2D 4.20,
SM_2D 7.65), apart from EMBED at 64.5 µs, which opens each sample and so
absorbs the previous sample's loss and data preparation. The whole run is
8.3 ms/epoch, below the 19.54 ms/epoch recorded for the PyTorch reference
in [perf-baseline.md](perf-baseline.md) (a different machine), so
`transformer` has no Idris-side gap left to localise.

The generated `transformer` Scheme has no accumulating wrapper. The only
wrapper of that shape is in `Control.Linear.LIO.runK`, a continuation that
is applied, not stored in a rebuilt record.

## Chez GC during the run

Chez `(statistics)` read after `main` returns, appended to the generated
`.ss`:

| run | collections | GC cpu ms | total cpu ms | GC share | bytes allocated |
|---|---:|---:|---:|---:|---:|
| `rnn`, unmodified | 131 | 374 | 17,566 | 2.1 % | 1,006,773,808 |
| `rnn`, wrapper removed | 121 | 368 | 2,995 | 12.3 % | 1,001,148,528 |
| `transformer`, unmodified | 150 | 651 | 8,275 | 7.9 % | 1,193,180,656 |

On `rnn`, allocation is about 0.5 MB per epoch either way, and GC time is
the same 370 ms in both runs. The wrapper chain is small in bytes. Its cost
is the call depth, not allocation or collection. On `transformer`, GC is
under 8 % of the run. Suspect (7) is not the hotspot on either workload.

## Reproducing

```bash
make install                                # tape, about 8 minutes from clean
make example-rnn RNN_ARGS="--epochs 1"      # builds build/<key>/exec/rnn
./build/<key>/exec/rnn --seed 42 --epochs 2000 --patience 100000
```

Watch the per-100-epoch progress lines lengthen, and the TANH row of the
profile report. For the probe: copy `exec/rnn_app/`, replace the two
`(lambda (gC-39-…) (e-9 'erased))` forms in `rnn.ss` with `e-9`, recompile
with `(parameterize ([optimize-level 3]) (compile-program "rnn.ss"))` in
`scheme`, and run the resulting `rnn.so` with `LD_LIBRARY_PATH` and
`IDRIS2_INC_SRC` pointed at the copied directory. Appending a
`(statistics)` print after the `ExampleC-45Rnn-main` call gives the GC
figures. The `transformer` figures come the same way, from `make
example-transformer` and its default arguments with `--seed 42`.

## The reinforcement-learning examples

Measurement record, 2026-12-17, tree at `226838a9`, tape backend, CPU
(linux, 2 cores, 4 GB), `--seed 42`. The seven examples are `reinforce`,
`dqn`, `mountain-car`, `mountain-car-cont`, `a2c`, `ppo` and `sac`. As for
`rnn`, the instrumentation was local and uncommitted, and no library code
changed.

### Result

The environment step is at most 3.3 % of any example's training wall, so
none of the seven is bound by environment interactions. On six of them the
largest single cost is a forced Chez major collection. `withNoGradL` in
`Ml.Tensor.Linear` (and `withNoGrad` in `Ml.Tensor.Handle`) calls
`forceMajorGc`, which is `(collect 4)`, every time a no-grad bracket exits, on
every backend. `fit`'s own drain in `Ml.Fit` runs only on mlx. `dqn`,
`mountain-car`, `mountain-car-cont` and `sac` open a bracket for every
action selection, `ppo` opens one per rollout step (nested, so the 256 exits
run back to back when the rollout returns), and `a2c` opens two per epoch.

A major collection traces the whole live heap. Where the heap holds a replay
buffer (`dqn`, `mountain-car`, `mountain-car-cont`, `sac`), the
action-selection step therefore grows with the number of steps taken: from
2.5 to 5.6 ms on `dqn` and from 3.1 to 11.7 ms on `mountain-car`, against
63 to 137 µs once the collection is removed. On `a2c` and `ppo` the heap does
not grow, so the cost is constant per epoch. `reinforce` opens no bracket
during training, and its action selection stays at 13 to 17 µs per step
(about 2 µs per op, kernel included) for the whole run.

Removing the `(collect 4)` call from the generated Scheme, and changing
nothing else, gives the same final loss and evaluation result on all six
examples:

| example | ms/epoch, stamped | ms/epoch, collection removed | GC share, stamped | GC share, removed |
|---|---:|---:|---:|---:|
| `dqn` (300 epochs) | 829.4 | 160.3 | 80.3 % | 3.6 % |
| `mountain-car` (150 epochs) | 2242.0 | 310.5 | 85.1 % | 6.0 % |
| `mountain-car-cont` (14,800 epochs) | 13.70 | 5.73 | 59.9 % | 7.0 % |
| `sac` (12,000 epochs) | 14.25 | 5.79 | 60.7 % | 7.1 % |
| `a2c` (5,000 epochs) | 8.71 | 3.58 | 60.2 % | 5.4 % |
| `ppo` (100 epochs) | 1215.1 | 435.2 | 67.1 % | 11.4 % |
| `reinforce` (2,000 epochs) | 37.85 | no forced collection | 13.2 % | |

The ms/epoch figures are `PERF_MS_PER_EP`. The peak memory the examples
report is 9 to 24 MB higher with the collection removed (`dqn` 313 against
337 MB at epoch 275, `a2c` 82 against 99 MB). The probe measures the cost on
tape only; `fit` keeps its own collection for mlx, which frees device
buffers through the same drain.

What remains after the probe is ordinary glue, plus two structural costs.
`mountain-car` builds its bootstrap targets with one single-row target
forward per sampled transition (`foldTargetsL`, 680 µs per update, 44 % of
the remaining epoch), where `dqn` uses one batched forward (160 to 190 µs).
`mountain-car-cont` and `sac` do the same per transition for the actor and
both target Q networks (`foldTargetValsL`, 2.3 to 2.4 ms per update, 39 %).
On `dqn` and `mountain-car` the optimizer step also grows over the run (250
to 750 µs per call on `dqn`, in both runs). That region is one item read and
one `native_train_step` call, with no Idris code between them, so the growth
is in the C train step and outside this record.

A follow-up measurement on 2026-12-19 (tape, linux, 2 cores, `--seed 42`)
places the growth in the tape optimizer's update, not in backward or
clipping. Parameters with an exactly zero gradient (dead ReLU units) decay
Adam's first moment by 0.9 per step. After about 7,000 steps it is
subnormal, and the smallest subnormal times 0.9 rounds back to itself, so the
moment stays subnormal and every later step does subnormal arithmetic on
those parameters. Timed inside `native_train_step` over 500-call windows on
`dqn`, the update went from 120 to between 520 and 660 µs per call after call
6,500, while backward stayed at 200 to 250 µs. The tape optimizer now sets a
moment entry below the smallest normal double to zero. With that change the
update stays at 119 to 142 µs per call from the first window to the last
(38,880 calls), and the run's per-epoch losses, returns and `RESULT` line are
unchanged.

### Instrumentation

A local module, `Example.Common.Stamp`, accumulated monotonic `clockTime`
durations per region in a Scheme hash table. A flush in the `beforeEpoch`
hook wrote one `STAMP <epoch> <region> <calls> <ns>` line per region to
stderr, and a call after `fit` returned printed `collections`,
`sstats-gc-cpu`, `sstats-cpu` and `sstats-bytes` from Chez `(statistics)`.
Regions, in each example's own step function:

- `ACT`: observation to tensor, the policy or Q forward, readbacks and the
  action draw, including the `withNoGradL` exit where the example opens one
  per action (`dqn`, `mountain-car`, `mountain-car-cont`, `sac`).
- `ENV`: the environment step, auto-reset included.
- `SAMPLE`, `LOSS`, `OPT`: replay sampling, the loss forward, and
  `trainStep`. `L.TARGET` and `U.TARGET` are the bootstrap-target part of
  the loss. `UPDATE` is the whole SAC update (three losses, three
  `trainStep`s, the Polyak sync).
- `ROLLOUT` (`a2c`, `ppo`): the whole rollout, so `ROLLOUT` minus the
  steps' `ACT` and `ENV` is the bracket exits. `BOOT` (`a2c`) is the
  bootstrap forward in its own bracket. `B.FWD`, `B.LOSS` and `B.OPT`
  (`ppo`) are one minibatch's forward, loss expressions and `trainStep`.

The windows split each run at 0.5, 5, 25, 50 and 75 % of its epochs, the
same proportions as the `rnn` windows above. The stamped runs'
`PERF_MS_PER_EP` is within −2 to +10 % of the uninstrumented runs' (`dqn`
842.7 uninstrumented against 829.4 stamped, `ppo` 1145.2 against 1215.1,
`reinforce` 34.3 against 37.8), and the stamps change no result.

The probe copied each stamped `build/<key>/exec/<name>_app/`, replaced the
one `(lambda (dummy) (collect 4) 0)` in `<name>.ss` with `(lambda (dummy)
0)`, recompiled it with `(parameterize ([optimize-level 3])
(compile-program "<name>.ss"))`, and ran `<name>.so` with `LD_LIBRARY_PATH`
and `IDRIS2_INC_SRC` pointed at the copy.

### Per-example timings

Mean µs per call by epoch window. "Steps" are vector-environment steps (all
four environments stepped once) except on `reinforce`, which steps one
environment. Stamped run first, then the run with the collection removed.

**`reinforce`** (`make example-reinforce`, defaults). Environment: 3.3 % of
the wall. Hotspot: none. Episodes lengthen as the policy learns, so an epoch
costs more later, but `ACT` stays at 13 to 17 µs per step:

| epochs | steps/epoch | `ACT` µs | `ENV` µs | `OPT` µs | epoch ms |
|---|---:|---:|---:|---:|---:|
| 0-10 | 284 | 17.0 | 0.9 | 1077.5 | 7.10 |
| 10-100 | 969 | 13.3 | 0.5 | 2974.8 | 18.24 |
| 100-500 | 1664 | 15.7 | 0.7 | 5801.5 | 36.37 |
| 500-1000 | 1909 | 14.3 | 0.7 | 6215.0 | 38.46 |
| 1000-1500 | 1847 | 13.0 | 0.6 | 5509.7 | 33.65 |
| 1500-2000 | 1875 | 12.9 | 0.6 | 5578.2 | 33.78 |

**`dqn`** (defaults, 300 epochs). Environment: 0.1 %. Hotspot: the forced
collection in `ACT`, which grows with the replay buffer.

| epochs | steps/epoch | `ACT` µs | `ENV` µs | `SAMPLE` µs | `LOSS` µs | `OPT` µs | epoch ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0-2 | 17 | 2540.4 | 5.1 | 29.6 | 412.7 | 251.0 | 49.99 |
| 2-15 | 18 | 2773.2 | 6.1 | 29.3 | 403.7 | 277.5 | 63.02 |
| 15-75 | 27 | 3714.6 | 6.3 | 32.1 | 430.7 | 282.1 | 120.24 |
| 75-150 | 99 | 5099.9 | 6.2 | 34.7 | 448.9 | 410.1 | 597.94 |
| 150-225 | 196 | 5125.6 | 6.0 | 34.9 | 447.4 | 664.9 | 1230.41 |
| 225-300 | 199 | 5649.1 | 6.4 | 39.2 | 488.2 | 749.2 | 1379.79 |

| epochs | steps/epoch | `ACT` µs | `ENV` µs | `SAMPLE` µs | `LOSS` µs | `OPT` µs | epoch ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0-2 | 17 | 62.9 | 4.7 | 53.6 | 485.1 | 271.8 | 9.02 |
| 2-15 | 18 | 89.5 | 4.6 | 39.0 | 464.3 | 262.1 | 15.67 |
| 15-75 | 27 | 89.6 | 4.1 | 44.0 | 444.9 | 256.4 | 22.79 |
| 75-150 | 99 | 91.5 | 3.6 | 42.2 | 466.3 | 378.6 | 98.74 |
| 150-225 | 196 | 94.5 | 3.6 | 46.9 | 474.2 | 656.4 | 251.82 |
| 225-300 | 199 | 99.5 | 3.8 | 48.3 | 491.2 | 698.7 | 269.18 |

**`mountain-car`** (`--epochs 150` of the default 1,000, to fit a
10-minute command limit; the buffer holds 30,000 of its 50,000 transitions
by the end). Environment: under 0.1 %. Hotspot: the forced collection, then
the per-transition target forwards in `L.TARGET`.

| epochs | steps/epoch | `ACT` µs | `ENV` µs | `L.TARGET` µs | `LOSS` µs | `OPT` µs | epoch ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0-1 | 200 | 3051.1 | 3.5 | 618.7 | 875.8 | 285.0 | 834.00 |
| 1-8 | 200 | 3662.0 | 4.0 | 634.2 | 902.9 | 296.3 | 982.81 |
| 8-38 | 200 | 6047.9 | 4.6 | 642.0 | 917.3 | 332.8 | 1471.89 |
| 38-75 | 200 | 10293.2 | 4.8 | 670.1 | 954.7 | 504.3 | 2364.74 |
| 75-112 | 200 | 11737.0 | 5.0 | 694.7 | 987.2 | 543.7 | 2668.74 |
| 112-150 | 200 | 11343.9 | 4.8 | 674.7 | 956.1 | 543.1 | 2583.10 |

| epochs | steps/epoch | `ACT` µs | `ENV` µs | `L.TARGET` µs | `LOSS` µs | `OPT` µs | epoch ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0-1 | 200 | 135.3 | 2.2 | 680.1 | 944.8 | 248.1 | 257.51 |
| 1-8 | 200 | 134.8 | 2.2 | 674.4 | 920.8 | 255.4 | 273.12 |
| 8-38 | 200 | 133.9 | 2.2 | 673.9 | 920.8 | 287.9 | 280.37 |
| 38-75 | 200 | 136.8 | 2.6 | 690.3 | 941.3 | 450.2 | 318.40 |
| 75-112 | 200 | 136.3 | 2.3 | 688.2 | 938.7 | 471.1 | 322.19 |
| 112-150 | 200 | 135.1 | 2.2 | 681.6 | 931.8 | 485.7 | 323.32 |

**`mountain-car-cont`** (defaults; converges at epoch 14,800). One epoch is
one step; the first 1,000 steps are warmup with random actions and no
update. Environment: 0.1 %. Hotspot: the forced collection, then
`U.TARGET`. Without the collection, `ACT` still costs 520 to 570 µs. It
includes the guardian drain at the bracket exit, which releases the previous
update's handles; this record does not split it further.

| epochs | steps/epoch | `ACT` µs | `ENV` µs | `U.TARGET` µs | `UPDATE` µs | epoch ms |
|---|---:|---:|---:|---:|---:|---:|
| 0-74 | 1 | 3.4 | 1.7 | – | 0.4 | 0.01 |
| 74-740 | 1 | 4.3 | 2.3 | – | 0.5 | 0.01 |
| 740-3700 | 1 | 5338.7 | 12.4 | 2074.4 | 4498.2 | 9.86 |
| 3700-7400 | 1 | 8271.2 | 14.1 | 2188.2 | 5171.7 | 13.47 |
| 7400-11100 | 1 | 10225.1 | 13.4 | 2074.4 | 5220.0 | 15.47 |
| 11100-14800 | 1 | 12351.1 | 13.4 | 2044.2 | 5220.4 | 17.60 |

| epochs | steps/epoch | `ACT` µs | `ENV` µs | `U.TARGET` µs | `UPDATE` µs | epoch ms |
|---|---:|---:|---:|---:|---:|---:|
| 0-74 | 1 | 2.9 | 1.6 | – | 0.4 | 0.01 |
| 74-740 | 1 | 3.7 | 1.9 | – | 0.5 | 0.01 |
| 740-3700 | 1 | 517.7 | 4.8 | 2350.4 | 4840.5 | 5.37 |
| 3700-7400 | 1 | 566.8 | 5.1 | 2345.6 | 5287.2 | 5.87 |
| 7400-11100 | 1 | 564.9 | 5.1 | 2347.1 | 5607.1 | 6.19 |
| 11100-14800 | 1 | 565.7 | 5.1 | 2334.5 | 5670.4 | 6.25 |

**`sac`** (`--epochs 12000` of the default 30,000; the default run converges
at epoch 27,100 at 20.58 ms/epoch). Same structure and findings as
`mountain-car-cont`. Environment: 0.1 %.

| epochs | steps/epoch | `ACT` µs | `ENV` µs | `U.TARGET` µs | `UPDATE` µs | epoch ms |
|---|---:|---:|---:|---:|---:|---:|
| 0-60 | 1 | 3.0 | 2.0 | – | 0.3 | 0.01 |
| 60-600 | 1 | 4.5 | 2.9 | – | 0.5 | 0.02 |
| 600-3000 | 1 | 5102.8 | 12.6 | 2239.2 | 4368.2 | 9.49 |
| 3000-6000 | 1 | 8350.7 | 14.9 | 2259.3 | 5267.1 | 13.65 |
| 6000-9000 | 1 | 10813.5 | 14.7 | 2232.6 | 5291.3 | 16.13 |
| 9000-12000 | 1 | 13632.0 | 15.0 | 2271.9 | 5584.4 | 19.24 |

| epochs | steps/epoch | `ACT` µs | `ENV` µs | `U.TARGET` µs | `UPDATE` µs | epoch ms |
|---|---:|---:|---:|---:|---:|---:|
| 0-60 | 1 | 3.3 | 2.1 | – | 0.4 | 0.01 |
| 60-600 | 1 | 3.9 | 2.3 | – | 0.4 | 0.01 |
| 600-3000 | 1 | 518.7 | 5.1 | 2446.2 | 4651.3 | 5.18 |
| 3000-6000 | 1 | 615.8 | 5.6 | 2423.3 | 5507.5 | 6.14 |
| 6000-9000 | 1 | 615.9 | 5.7 | 2436.2 | 5637.5 | 6.27 |
| 9000-12000 | 1 | 595.5 | 5.4 | 2367.5 | 5654.8 | 6.27 |

**`a2c`** (defaults). Environment: 0.4 %. Hotspot: the forced collections at
the two bracket exits per epoch (`ROLLOUT` minus 20 × (`ACT` + `ENV`), and
`BOOT`). Constant over the run.

| epochs | steps/epoch | `ACT` µs | `ENV` µs | `ROLLOUT` µs | `BOOT` µs | `LOSS` µs | `OPT` µs | epoch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-25 | 20 | 65.4 | 2.7 | 4760.2 | 2811.4 | 1129.9 | 787.7 | 9.50 |
| 25-250 | 20 | 50.3 | 1.9 | 4183.1 | 2464.4 | 1103.4 | 885.4 | 8.64 |
| 250-1250 | 20 | 51.4 | 1.9 | 4207.3 | 2483.4 | 1120.8 | 885.3 | 8.70 |
| 1250-2500 | 20 | 50.4 | 1.8 | 4257.8 | 2546.8 | 1103.9 | 908.0 | 8.82 |
| 2500-3750 | 20 | 47.2 | 1.7 | 4089.6 | 2432.4 | 1043.1 | 894.3 | 8.47 |
| 3750-5000 | 20 | 47.2 | 1.7 | 4108.0 | 2476.4 | 1042.3 | 895.9 | 8.53 |

| epochs | steps/epoch | `ACT` µs | `ENV` µs | `ROLLOUT` µs | `BOOT` µs | `LOSS` µs | `OPT` µs | epoch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-25 | 20 | 76.6 | 3.0 | 1866.5 | 60.2 | 1191.4 | 718.0 | 3.84 |
| 25-250 | 20 | 58.5 | 2.1 | 1568.1 | 58.4 | 1269.3 | 938.7 | 3.84 |
| 250-1250 | 20 | 54.8 | 1.9 | 1425.3 | 72.5 | 1178.5 | 873.2 | 3.56 |
| 1250-2500 | 20 | 54.3 | 1.7 | 1425.4 | 61.9 | 1166.9 | 896.0 | 3.56 |
| 2500-3750 | 20 | 51.2 | 1.6 | 1356.8 | 66.9 | 1108.9 | 876.7 | 3.42 |
| 3750-5000 | 20 | 51.9 | 1.6 | 1367.0 | 67.5 | 1121.6 | 886.1 | 3.45 |

**`ppo`** (defaults). Environment: 0.2 %. Hotspot: the 256 forced
collections per rollout, about 3 ms each. Constant over the run.

| epochs | steps/epoch | `ACT` µs | `ENV` µs | `ROLLOUT` µs | `B.FWD` µs | `B.LOSS` µs | `B.OPT` µs | epoch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-5 | 256 | 70.7 | 7.9 | 812795.1 | 650.8 | 897.9 | 837.1 | 1214.03 |
| 5-25 | 256 | 75.4 | 8.4 | 838197.0 | 596.5 | 883.1 | 815.2 | 1221.48 |
| 25-50 | 256 | 70.9 | 12.2 | 877641.4 | 599.6 | 918.8 | 842.4 | 1272.44 |
| 50-75 | 256 | 73.2 | 8.7 | 797811.1 | 596.5 | 883.8 | 804.6 | 1179.29 |
| 75-100 | 256 | 66.8 | 14.5 | 788437.7 | 612.5 | 840.3 | 791.8 | 1162.40 |

| epochs | steps/epoch | `ACT` µs | `ENV` µs | `ROLLOUT` µs | `B.FWD` µs | `B.LOSS` µs | `B.OPT` µs | epoch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-5 | 256 | 76.8 | 8.9 | 53713.0 | 631.7 | 742.8 | 806.5 | 424.21 |
| 5-25 | 256 | 77.3 | 9.5 | 64695.0 | 583.6 | 739.9 | 806.5 | 429.16 |
| 25-50 | 256 | 68.6 | 9.5 | 66324.9 | 580.4 | 722.1 | 813.7 | 426.52 |
| 50-75 | 256 | 68.1 | 8.4 | 60604.0 | 615.4 | 743.0 | 816.8 | 430.33 |
| 75-100 | 256 | 74.6 | 10.6 | 64760.4 | 635.8 | 738.7 | 811.9 | 435.53 |

### Per-op gap from the tape profile

The forward profile charges the wall time since the previous `tape_append`
to the next op recorded, in uninstrumented runs. Ops inside a no-grad
bracket are not recorded, so on the bracketed examples the first recorded
`LINEAR_2D` after a bracket absorbs the action selection, the environment
step and the collection.

| example | `LINEAR_2D` µs/call | other ops, µs/call | `LINEAR_2D`, collection removed |
|---|---:|---|---:|
| `reinforce` | 4.13 | TANH 3.50, SELECT 1.30, LOG_SM_2D 0.96, MUL_S 0.51, ADD 0.33 | |
| `dqn` | 942.71 | CLAMP 15.03, MAX_ROWS 5.39, SUB 0.75, SELECT 0.44, ADD 0.31, MUL 0.31 | 72.50 |
| `mountain-car` | 51.91 | CLAMP 1.02, SUB 0.74, SELECT 0.43, ADD 0.31 | 4.40 |
| `mountain-car-cont` | 19.69 | CLAMP 1.23, ADD 0.47, SUB 0.39, MUL 0.28, MUL_S 0.28, SELECT 0.27 | 5.38 |
| `sac` (12,000 epochs) | 20.36 | CLAMP 1.20, NEG 0.54, ADD 0.47, SUB 0.38, MUL 0.27, SELECT 0.27, MUL_S 0.25 | 5.77 |
| `a2c` | 1129.77 | TANH 96.88, MUL_S 0.40, ADD 0.28, MUL 0.28, SELECT 0.24, EXP 0.24 | 299.56 |
| `ppo` | 848.87 | TANH 89.12, SUB 1.17, SELECT 0.48, ADD 0.46, MUL 0.43, EXP 0.43 | 132.82 |

The elementwise and indexing ops (SELECT, ADD, SUB, MUL, MUL_S, EXP) show
0.24 to 1.3 µs per call on every example. The large figures belong to ops
that follow untaped work: the first `LINEAR_2D` after a bracket, and the
first op after the rollout. CLAMP on `dqn` (15.03 µs) and TANH on `a2c` and
`ppo` (89 to 97 µs, the same with the collection removed) are not localised
here. Apart from the collection, the stamps show no Idris region that grows
with the step count. The probe column comes from the stamped copy.

### Against the recorded PyTorch reference

`torch` is not installed here. The PyTorch figures are the 2026-06-04
`perf-baseline.sh` entries in `perf-log.jsonl` (tree `4c7aa76f`, another
machine, two-point timing over `n_long` epochs). The Idris figures are the
mean `EPOCH` stamp over the first `n_long` epochs of this machine's runs, so
the comparison is approximate:

| example | `n_long` | PyTorch ms/epoch (recorded) | stamped ms/epoch | collection removed |
|---|---:|---:|---:|---:|
| `reinforce` | 200 | 50.90 | 24.99 | |
| `dqn` | 80 | 9.15 | 109.53 | 21.05 |
| `mountain-car` | 80 | 68.66 | 1905.05 | 299.40 |
| `mountain-car-cont` | 2,000 | 0.51 | 5.13 | 2.93 |
| `a2c` | 200 | 1.88 | 8.73 | 3.90 |
| `ppo` | 40 | 175.76 | 1207.46 | 426.46 |
| `sac` | 2,000 | 0.77 | 5.56 | 3.14 |

The forced collection was already in `withNoGrad` at `4c7aa76f`. Removing
it closes most of each gap but not all of it; what remains is the
per-transition target folds, the per-sample scalar loss expressions and the
C train step named above.

### Commands

Each figure comes from one of these runs, all logged in `perf-log.jsonl`
on 2026-12-17:

```bash
scripts/perf-run.sh reinforce tape --seed 42                    # uninstrumented, then stamped twice
scripts/perf-run.sh dqn tape --seed 42
scripts/perf-run.sh mountain-car tape --seed 42 --epochs 150
scripts/perf-run.sh mountain-car-cont tape --seed 42
scripts/perf-run.sh sac tape --seed 42                          # converged, then cut off during eval
scripts/perf-run.sh sac tape --seed 42 --epochs 12000
scripts/perf-run.sh a2c tape --seed 42
scripts/perf-run.sh ppo tape --seed 42
<copy>/<name>.so --seed 42 [same --epochs]                      # collection removed, logged with mltools.perf_log append-run
```

The stamp tables are the `STAMP` lines of the stamped runs, grouped by
epoch window; the GC shares are `gc_cpu_ms / cpu_ms` from the `GCSTATS`
line; the per-op gaps are the "Top forward ops" rows of the profile report
that `fit` prints.

## Next

The fix is in `Ml.Nn.Recurrent`: stop the activation field from being
re-wrapped on every rebuild. Neither candidate is tested yet: rebuilding
the record by record update, so the field may be copied rather than
re-elaborated, or a field type with no erased binder (which `castGrad`
then has to account for, since it changes the grad mode). Either needs a
check of the generated `.ss` that no `'erased` wrapper remains. The regression it needs
is a step-time test that fails when `recurStep` cost grows with the step
count. The constant per-op glue measured here (1 to 4 µs per op on both
examples, kernel included) leaves nothing near the 7.6 ms per op this
investigation started from. The remaining recorded gaps in
[perf-baseline.md](perf-baseline.md) (`ntm-*`, `dnc-*`) are worth
re-measuring with the same stamps before any refactor of `Seq` dispatch or
the `Backend` dictionaries.

On the RL examples the lever is the forced major collection at each
no-grad bracket exit, not `Seq` dispatch or the `Backend` dictionaries.
Gating it on the backends that need it, as `fit` does, is untested here; it
needs a check that mlx still releases its buffers and a step-time test that
fails when action selection grows with the replay buffer. After it come
batching the per-transition target forwards in `mountain-car`,
`mountain-car-cont` and `sac`, and the growth of the C train step on `dqn`
and `mountain-car`.
