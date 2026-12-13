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
[perf-baseline.md](perf-baseline.md) (`ntm-*`, `dnc-*`, the RL examples)
are worth re-measuring with the same stamps before any refactor of `Seq`
dispatch or the `Backend` dictionaries.
