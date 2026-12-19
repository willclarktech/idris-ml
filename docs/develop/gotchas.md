# Gotchas Reference

Comprehensive reference for all known pitfalls in the idris-ml codebase. Organized into four categories. See also [design-decisions.md](design-decisions.md) for rationale behind key choices.

> **Note: Path C migration deleted several V1-era gotchas.**
> The V1 entries below referencing `Variable d` (shape-erased), `nameLayer`/`autoName`, `applyDeltas`,
> `toDoubleNetwork`, `Endofunctor.emap`, `DenseOptimizer`, `NtmMemBuf`, `WeightBuf`, scalar-tape
> internals, and the V1 `LayerLike` interface are **no longer applicable** post-migration. They are
> preserved as historical context — see [path-c-migration.md](path-c-migration.md) for what
> superseded them. Elsewhere the rule is: an entry whose heading carries a `(legacy)` tag describes
> a removed surface and is kept verbatim as history; every untagged entry is meant to be current
> for the `Ml.*` / `Nn` code and has its names updated as surfaces are renamed. Captured error
> output is never edited, so old spellings inside quoted errors are expected.

## Idris 2 / Chez Scheme Traps

These are compiler/runtime pitfalls that produce confusing errors or silent misbehavior.

### `total` is a keyword

Idris 2 reserves `total` as a totality annotation keyword. Never use it as a variable/parameter name — produces a cryptic "Couldn't parse declaration" error at the definition clause. Use `numEpochs`, `totalEpochs`, etc. instead.

### Build flags

Forgetting `--source-dir src` or `-p contrib` produces confusing import errors. Examples aren't in the package, so manual flags are needed:

```bash
idris2 --source-dir src -p contrib -o <name> src/Example/<Name>.idr
```

### A restored build cache hides library edits from Idris's mtime check

Idris 2 re-checks a module when its source is newer than its `.ttc`, and a downstream module only when the interface hash of something it imports changed. An edit to a `where` body or another internal leaves the interface hash unchanged, so `Example/*.ttc` are not rebuilt, and that is correct: an executable's code generator reads each library definition from the library's own `.ttc`, so the example binary runs the new code. `make test-integration-build-ttc-invalidation` holds this on a fixture library and program.

What the mtime check cannot see is a tree restored from CI's cross-commit cache, whose `.ttc` files are newer than every source. The `$(BUILD)/.library-cache-stamp` rule in `mk/config.mk` handles it: when the library sources' content changes (the `.library-src-sha` sidecar) or their mtimes move, it deletes the `.ttc` and `.ttm` of every module in `LIBRARY_SRCS`, in every tree under `$(BUILD)`. Each library module is then re-checked, and Idris's interface-hash check decides which examples follow. Every `install-*` target depends on the stamp. If invoking `idris2` directly outside the Makefile on such a tree, delete the library's `.ttc` files yourself.

### Running an example binary directly picks up the dylib copy, not the fresh build

Every `example-<name>` recipe copies `libidrisml.{so,dylib}` into
`build/<key>/exec/<name>_app/`, which is where the binary's rpath resolves it.
Invoking `build/<key>/exec/<name>` by hand runs against whatever copy was left
there by the last `make example-<name>` — not against
`build/<key>/libidrisml.dylib`, however recently `make install` or `make
backend` rebuilt it.

Symptom: you change C-side behavior, rebuild everything, run the binary
directly, and the output is byte-identical to before. `ls -la` on the two
dylib paths shows different timestamps. Nothing errors, because the Idris
side's `%foreign` symbols resolve fine in the stale copy — only the *behavior*
is old.

This is a lying-result trap rather than a crash: a change that should move
every random draw looked like it had no effect at all. Go through
`make example-<name>`, which re-copies. When timing a change, compare only
runs made the same way.

### Multi-binding `let` in a nested `do` reports its parse error at the outer block head

Adding a second binding to a `let` inside a `do` nested under `liftIO1 $ do`,
itself inside `Control.Linear.LIO.run $ do`, fails to parse:

```idris
    liftIO1 $ do
      let total = EvalChunk * EvalChunks
          acc   = cast {to=Double} hits / cast {to=Double} total
      putStrLn $ "Final accuracy (" ++ show total ++ " …"
```

```text
Error: Not the end of a block entry, check indentation.

Example.Mnist:229:3--229:25
 229 |   Control.Linear.LIO.run $ do
         ^^^^^^^^^^^^^^^^^^^^^^
```

The reported location is the *outer* `run $ do` statement, ~15 lines above the
offending `let` and in code that has not been touched — so the natural reading
("I broke the run-block") sends you auditing the wrong thing. Collapsing to a
single binding parses:

```idris
      let acc = cast {to=Double} hits / cast {to=Double} (EvalChunk * EvalChunks)
```

Bisecting is faster than staring at the layout: stub out one suspect at a time
and rebuild. When a parse error points at a `do` statement you did not edit,
suspect the last thing you *did* edit inside that block, not the indentation at
the arrow. Observed 2026-07-31 while chunking the mnist eval; not established
whether the linear `L IO` context is required to trigger it.

### A tuple-pattern `let` bound to an `if` leaves the scrutinee's type unsolved

Binding a pair pattern to an `if` expression inside a `let` block fails to
elaborate, even when both branches obviously have the same type:

```idris
      let (nextS, seedNext) =
            if isDone
              then reset {state=PState} {action=Double} {obs=Vect ObsDim Double} seed
              else (s', seed)
```

```text
Error: While processing right hand side of stepAllAutoResetP. Can't infer type for case scrutinee

Example.Sac:416:11--419:30
 416 |           (nextS, seedNext) =
 417 |             if isDone
 418 |               then reset {state=PState} {action=Double} {obs=Vect ObsDim Double} seed
 419 |               else (s', seed)
```

`if` desugars to a `case`, and the pattern binding gives the elaborator nothing
to solve the result type against — the interface method's return type
(`(state, Seed)`) does not propagate inward through the branch. Pinning it with
`the` fixes it:

```idris
      let (nextS, seedNext) = the (PState, Seed)
            (if isDone
               then reset {state=PState} {action=Double} {obs=Vect ObsDim Double} seed
               else (s', seed))
```

A single-name binding (`let x = if …`) does not trip this; it is specific to
destructuring the result. Observed 2026-08-01 in all three examples that
auto-reset on a per-env step counter (Sac, Ppo, MountainCarCont).

### A `Dataset` record update over an existential size spins the elaborator

Wrapping a `Dataset` to transform each sample looks like the obvious way to add
a preprocessing step:

```idris
normalized : Dataset (Tensor [InputDim] Ex F NoGrad, ...) -> Dataset (...)
normalized ds = { item := \i => do (x, y) <- ds.item i
                                   ...
                                   pure (x', y) } ds
```

`make install` then ran for **41 minutes without finishing** (normally ~5) and
had to be killed. `Dataset` is `{ size : Nat; item : Fin size -> IO sample }`
and `fromIndexed`/`idxDataset` produce it with `size` known only at runtime, so
the record update has to unify a lambda's `Fin size` against an existential.

Transform the *batched stream* instead — a direct `MkDataStream` construction
over an already-collated batch, with no existential in play:

```idris
normalizedStream : {b : Nat} -> DataStream (Tensor [b, InputDim] ..., ...) -> DataStream (...)
normalizedStream st =
  MkDataStream (do (x, y) <- st.next; nx <- normalizeBatch {b} x; pure (nx, y)) st.epochLen
```

That builds in the usual time. It is also the better place for it: one wrap
covers training, eval and the data-manifest dump, so all three see the same
values. (`Example.Mnist`, 2026-07-31, adding the standard MNIST normalisation.)

Watch for the shape of the failure — a build that neither errors nor finishes,
with output buffered so the log looks frozen at the last flush. Check
`pgrep -f idris2` and elapsed time rather than the log.

### Temporary test files

Idris2 requires source files to be in `--source-dir`. Never put test files in `/tmp` — they won't compile. Instead, add temporary test files to `src/Example/` and remove them after debugging.

### Elementwise `(*)`

`Array`'s `Num` instance uses elementwise multiply. For matrix-vector products on the pure-Idris `Array` path, use `matrixVectorMultiply` / `vectorMatrixMultiply` (or the `(<>)` overloads) from Math.idr. The autograd `Tensor` surface has no `Num` instance at all — elementwise arithmetic is the `(+.)` / `(-.)` / `(*.)` aliases on evaluated tensors (`Ml.Tensor.Ops`).

### Arena chunk size must exceed largest single allocation

The arena allocator uses chunked linked-list allocation. If a single `arena_alloc` request matches the chunk size exactly, subsequent allocations after `arena_reset` can hit chunk boundary corruption. Fixed by increasing `ARENA_INIT_SIZE` from 1MB to 4MB. The trigger was embedding output for batch=32 × seqLen=64 × dModel=64 = 131072 doubles = exactly 1MB.

### Arena must size-check a *recycled* `next` chunk (not just allocate-larger on grow)

Bumping `ARENA_INIT_SIZE` to 4MB only covered the case where the **new** chunk is freshly allocated (the grow path correctly sizes `cap = max(bytes, ARENA_INIT_SIZE)`). But `arena_alloc`'s *other* grow branch **recycles a pre-allocated `next` chunk** after `arena_reset` rewinds the bump pointer to the head — and it did so without checking that the recycled chunk was large enough. Any single allocation bigger than a recycled chunk then overran it on the caller's `memcpy` in `make_tensor`. MNIST's conv1 output (`[64,16,24,24]` = 4.5MB) is the only intermediate in any example that exceeds the 4MB default chunk, so it was the only example that tripped it — manifesting downstream (after the next `arena_reset`) as a garbage `e->result` (an overwritten arena-allocated `Tensor` header) in `tensor_backward`'s tape walk, i.e. the campaign-2026-06-17 P1 "invalid memory reference". Fix: reuse `next` only when `next->cap >= bytes`; otherwise splice a correctly-sized chunk in front of it (preserving the undersized tail so `arena_reset`/`arena_free_all` still walk the whole chain). Regression guard: `backend_tape/test_arena_recycle.c` (deterministic, drives the exact head→next chain through the public `tensor_create` API), pinned originally with ASan (`make test-unit-c-asan-tape` → heap-buffer-overflow at `arena.c` `make_tensor`).

### Collated batch tensors are arena intermediates — don't hold one across training

A batch from `DataStream.batched`'s `.next` (catAllTensors + reshape) is **arena-allocated**, so it dies at the next `optimizer_step` → `arena_reset`. Pre-fetching an eval/validation batch *before* the training loop and using it *after* (the original `Example/Mnist.idr`) is a use-after-free: thousands of training-step resets clobber its arena memory, and the eval forward reads a dangling header (garbage `t->data`). The fix is the same discipline `Transformer`/`Gpt` already follow — **construct/fetch eval inputs after training, inside the eval block** (params survive resets because they're malloc'd, not arena'd; data does not). The linear-model type discipline does *not* catch this — tensors are deliberately unrestricted (reverse-mode AD shares them), so this lifetime rule is by-convention.

### Large Nat type-level reduction hangs the compiler

Idris 2 represents `Nat` as Peano numbers at the type level — `2304` becomes `S (S (... (S Z)...))` with 2304 constructors. Type unification walks all of them. This causes the type-checker to **hang indefinitely** when:

- An identity layer (same input/output dim) is used at a large dimension. For example, `DropoutState 2304` or `BatchNormState 16 576` requires proving `2304 = 2304`, which means reducing `16 * (12 * 12)` to a chain of 2304 `S` constructors.
- The network chain (`~>`) gets long (10+ layers), compounding unification cost.

**Practical thresholds observed:**
- Dims ≤ 512: fine (dropout at `AfterPool2 = 32 * (4*4) = 512` compiles instantly)
- Dims ~ 2304: hangs (dropout at `AfterPool1 = 16 * (12*12) = 2304` never completes)
- Dims ~ 9216: hopeless (batch norm at `AfterConv1 = 16 * (24*24) = 9216`)

**Workarounds:**
- Place identity layers (dropout, batch norm) only at smaller dimensions (after pooling, before FC)
- Avoid identity layers at conv output dimensions (which can be thousands)
- For batch norm specifically, consider fusing it into the conv layer (conv-bn fusion) rather than making it a separate network layer

**Root cause:** Idris 2 lacks opaque/machine-backed type-level naturals (like GHC's `TypeLits`). This is the single largest practical limitation for type-safe tensor shapes at scale. This is an open question upstream in Idris 2.

**Update (2026-07-27 audit — the thresholds above no longer reproduce standalone).** On the pack toolchain (`0.8.0-b2d2cf40d`, nightly-260604) against the current `Nn` surface, all of these elaborate in under a second: `Dropout 512/2304/9216`, `Dropout (4 * 576)`, a `Seq` chain with existential hidden dim 2304 (`linear {i=8} {o=2304}` → `dropout` → `linear {i=2304} {o=8}`), and even a raw `Tensor [4 * o]` signature with a free variable. The original observations were on the V1 `Layer` surface + an earlier toolchain, and no specific upstream fix was identified — so treat the hazard as *unconfirmed on the current stack* rather than gone. The *pattern-compilation* sibling below is NOT fixed — it still reproduces on the same nightly.

**Update (2026-07-28 — the in-tree removal experiment passed).** `Ml/Nn/Lstm.idr`'s four multiplicative fields were temporarily de-aliased to raw `Tensor [4 * o, i]` / `Tensor [4 * o]` forms (the exact shape the `TMat` doc comment names as the hanging one) and a full `make install` ran clean: 4 m 15 s wall / 637 MB max RSS across all five packages, indistinguishable from the aliased-baseline rebuild. The routing rule is therefore **advisory, not load-bearing, on the pinned toolchain**: new code MAY write raw multiplicative shape literals; the `TVec`/`TMat` aliases stay in-tree because 95 use sites of churn buys nothing (and `Test/pos/SingleUseCompiles.idr` uses them for a *different* reason — the `[2]`/`[3]` list-literal `(::)` ambiguity). If a hang recurs, capture the module + toolchain pin here and re-tighten the rule.

### Auto-implicit (instance) search refuses to bind goal metavariables — `%defaulthint` may

Surfaced 2026-07-27 wiring the `ChainFits` witness onto `Nn.Seq`'s `(::)`. A
plain implementation `{n : Nat} -> ChainFits n n` fails the search for a goal
like `ChainFits 256 ?h'` — Idris's instance search will not instantiate a
metavariable in the goal, so any chain where a neighbour's dim must FLOW
through the constraint (identity layers: activations, dropout, pools) stopped
elaborating (`Can't find an implementation for ChainFits (C1 * ConvOutDim
SeqLen K 0) ?h'` in SeqClassify). The same provider exposed as a
`%defaulthint` function (`chainFitsRefl : {n : Nat} -> ChainFits n n`) IS
allowed to unify, so `?h'` gets solved to the neighbour's dim — while a
genuinely mismatched goal (`ChainFits 256 128`) still fails, with both
numbers in the message. Lesson: when an empty/equality-shaped constraint
exists to *propagate* information between indices, provide it as a
`%defaulthint`, not a plain instance. See `Ml/Nn/Seq.idr` (`ChainFits`) and
the `test-integration-typegate-seq-shape` gate.

### Pattern-matching `Nat` literals in a case arm OOMs the elaborator at large values

Same Peano-explosion class as the entry above, in the *pattern-compilation* path rather than the type-unification path. Symptom: a case arm like

```idris
case r of
  Left (TokVocabMismatch 12345 30522) => check "..." True   -- BOOM
  Left err                            => putStrLn (show err) >> pure False
  Right _                             => ...
```

OOM-kills `idris2` (SIGKILL during compilation of the surrounding function). The literal patterns `12345` and `30522` get unfolded to Peano `S (S (... Z))` during case-tree construction.

**Workaround**: match the constructor with pattern variables, compare values at runtime via `==`:

```idris
case r of
  Left (TokVocabMismatch claimed onDisk) =>
    if claimed == 12345 && onDisk == 30522
      then check "..." True
      else do { putStrLn ("FAIL: …"); pure False }
  ...
```

`(==)` on `Nat` is fast because `Nat` is stored as `Integer` at runtime — the equality check is O(1) integer comparison, not recursive Peano walk. Only the *type-level* / *pattern-compilation* paths suffer.

**Re-verified 2026-07-27** on the pack nightly (`0.8.0-b2d2cf40d`): a two-literal tuple case arm (`(12345, 30522) => True`) still grinds ≥90 s at `--check` (killed by timeout). Unlike the type-*unification* entry above (whose probes now pass), this pattern-compilation path remains pathological — keep the `==` idiom.

**Investigated and ruled out as a nixpkgs build issue (2026-05-26)**: the nixpkgs idris2 v0.8.0 derivation patches `bootstrap-stage2.sh` to replace `MAKE all` with `MAKE idris2-exec`, which seemed (per the now-replaced "Opaque type-level Nats" TODO row) like it might be the binding constraint. It isn't — the stdlib `.ttc` files are built by the *separate* `mkPrelude.nix`-derived `prelude` / `base` / `contrib` / etc. packages, each invoking the stage-2 `idris2-unwrapped` binary via `IDRIS2=...`. Reverting the patch would only add redundant rebuild work; it does NOT change the stdlib quality. The Nat-pattern OOM is an Idris-2-the-language thing in v0.8.0, not a nix packaging defect — wait for v0.9.0 or use the `==` idiom in pattern arms.

### `Data.Nat` stdlib functions compile to recursive Peano walks at runtime

`Nat` is stored as a GMP `Integer` at runtime (`%builtin Natural`) — checking equality and adding 1 is O(1). But the stdlib `Data.Nat` functions are *defined* by pattern matching on `Z` / `S k` constructors, so the Chez codegen emits recursive decrement code regardless of the underlying representation. Functions affected: `Data.Nat.lte`, `gte`, `lt`, `gt`, `compare`, `divNat`, `modNatNZ`, `divCeilNZ`, and anything that calls them.

**Verified still current upstream (2026-07-27 audit)**: the pinned nightly's `Data/Nat.idr` is byte-identical to `idris-lang/Idris2` `main` — `mod'`/`div'` are fuel-based repeated subtraction with an `lte` per iteration — so no toolchain bump fixes this; it needs an upstream contribution. The standing upstream ask for the comparison half is [Idris2#1182](https://github.com/idris-lang/Idris2/issues/1182) ("Comparison operations on Nat should be O(1)"). Until then: the cast-to-`Int` idiom below.

For `divNat n 2` with `n = 256`, this means **128 recursive `(cond ((equal? arg-0 0) ...) (else (let ((e-0 (- arg-0 1))) (divNat e-0 ...))))` calls**, plus an `lte` call per iteration that itself recurses. A single `posEncVal` call with `dim ∈ [0, 256)` doing `div dim 2` + `modNatNZ dim 2` ran ~400 Nat-recursive operations.

**Found 2026-05-14** in `Layer/Transformer.idr`'s positional encoding (`posEncVal`, now in `Nn/PosEncoding.idr`). 32K `posEncVal` calls per forward × 32 forwards/epoch × ~400 Nat ops each = **3.9 billion `Data.Nat.lte`/`divC-39`/`modC-39` calls per epoch** on GptLarge. Came out as the headline hotspot in a Chez source-level profile (`docs/develop/chez-profiling.md`). Cost: ~8 of 9 wall seconds per epoch, depending on backend.

**Workaround** — cast to `Int` once at the function entry, use `Int div`/`Int mod` thereafter. Single CPU instructions:

```idris
posEncVal : Nat -> Nat -> Nat -> Double
posEncVal dModel pos dim =
  let dimI = the Int (cast dim)              -- O(1): just unwraps Integer
      i = cast {to=Double} (dimI `div` 2)    -- single Int div, not Nat recursion
  in if (dimI `mod` 2) == 0 then sin ... else cos ...
```

Keep the public `Nat` interface — the cast is essentially free. Bit-identical numerics across all backends.

**Comparison gotcha — fast vs slow Nat comparisons**:

```idris
(<) : Nat -> Nat -> Bool       -- Ord_Nat instance — Integer compare, FAST
Data.Nat.lte : Nat -> Nat -> Bool   -- recursive Peano walk, SLOW
```

The Ord-instance comparators (`<`, `<=`, etc.) route through `compare_Ord_Integer`, which is one CPU instruction. The explicit `Data.Nat.lte` / `lt` / `gte` / `gt` functions don't. Use the operators, not the named functions.

**When to care:** any code that does `Nat` arithmetic (div/mod especially) inside a hot loop. Shape arithmetic in layer forward passes is the canonical case. ML-style inner loops touch this every time they index by position, head, channel, etc. — audit with the chez profile recipe (`docs/develop/chez-profiling.md`) if a wall-time hotspot is unexplained.

**Upstream:** the cleaner fix is in the Idris 2 stdlib — define `Data.Nat.divNat` etc. as `fromInteger (cast n `div` cast m)` directly, which preserves the type and proof obligations but compiles to a single GMP `div`. File-level rewrite of ~8 stdlib helpers. Not yet attempted.

### Polymorphic type-parameter slot vs concrete value in method body — exponential metavar accumulation

If a record carries a polymorphic type-parameter slot (`record Tensor ... (0 dt : DType) ...`) but the interface methods that operate on values of that record hardcode a concrete value in the slot (`applyVar : ... -> Tensor [i] ex F64 g -> ...`), Idris-2's elaborator allocates a fresh unification variable for `dt` at every Tensor reference and keeps it alive across the module to support cross-method elaboration. The variable always unifies to F64 trivially — but the metavar state isn't released until the module compiles.

For a small module this is invisible. For a layer with hundreds of Tensor references (the DNC layer is the canonical case — then `Layer/Dnc.idr`, now `Nn/Dnc.idr`; memory + temporal-link matrix + read/write heads = many nested record-update chains), the kept-alive metavars accumulate. Observed on this codebase: 33+ GB resident in Chez Scheme on a single `idris-ml` build, climbing as Layer.Dnc elaboration proceeded. Four parallel idris2 builds during iteration drove the host (iTerm2 + spawned processes) to 99 GB.

**Symptom:** `idris2 --build` builds that exceed ~10 GB resident on a codebase that previously fit in <5 GB, with the slowdown concentrated on the most reference-dense layer files. Examples build fine; the cost is on the library where the polymorphic slot meets the concrete methods.

**Fix:** make the methods polymorphic in the slot too. Interface bodies should bind the type parameter and use it, not hardcode a concrete value:

```idris
-- ❌ Polymorphic record slot, concrete method body:
record Tensor (dims : Vect rank Nat) (0 d : Device) (0 dt : DType) (0 g : GradMode)
interface LayerLike (l : Nat -> Nat -> Device -> DType -> GradMode -> Type) where
  applyVar : ... -> l i o ex F64 g -> Tensor [i] ex F64 g -> ...

-- ✓ Polymorphic record slot, polymorphic method body:
record Tensor (dims : Vect rank Nat) (0 d : Device) (0 dt : DType) (0 g : GradMode)
interface LayerLike (l : Nat -> Nat -> Device -> DType -> GradMode -> Type) where
  applyVar : {0 dt : DType} -> ... -> l i o ex dt g -> Tensor [i] ex dt g -> ...
```

The polymorphic version binds `dt` once per function call instead of per Tensor reference, so each call site allocates one metavar regardless of how many Tensor references the function body contains. Build memory drops back to baseline.

**When you'll hit it:** any refactor that adds a new 0-quantity phantom to `Tensor` and tries to migrate the library "loosely" — leaving methods concrete because they only support one value of the new parameter today. Resist that. Plumb the parameter all the way through methods even when only one instantiation exists; let callers pick the concrete value at the leaf use site.

**Watch signal:** during the refactor, if a single `idris2 --build` exceeds ~10 GB RSS on a module that historically built in <2 GB, that's the warning. Stop and check whether method bodies hardcode the new parameter while the record is polymorphic.

Discovered during the dt-parameter refactor on 2026-05-17. Documented in detail in `docs/develop/dtype-parameter.md` "Lessons learned."

### `%search` / `%hint` limitations — no constrained-polymorphic hints, no composition decomposition

Idris-2 proof search resolves monomorphic `%hint`s (`Diff MyFn`) and unconstrained polymorphic hints (`{a : Type} -> Diff (F {a})`), but **fails** on both of:

- polymorphic hints carrying interface constraints — `%hint d : {a : Type} -> Num a => Diff (F {a})` is never found by `%search` for `Diff (F {a=Int})`; the workaround is one monomorphic hint per concrete instantiation.
- composition — `%search` cannot decompose a goal `Diff (g . f)` into sub-searches for `Diff g` and `Diff f`, even with a `composeDiff` hint in scope; composition must be applied explicitly (e.g. a `>>>` operator).

Consequence: any design of the shape "annotate each primitive with a `%hint`-registered derivative/property and let search assemble the chain" does not work in today's Idris 2. TensorType's autodiff core hit exactly this wall; their `Data/Autodiff/Core/SearchIssues.idr` ([bgavran/TensorType](https://github.com/bgavran/TensorType)) is a runnable catalogue of the four cases. Recorded 2026-06-11 during the Glaive survey (`docs/develop/glaive-survey.md`).

### `Array` Foldable reversal

The `foldr` instance for `Array` (`Ml.Array`) processes elements in reversed order (head into accumulator first). `toList` produces elements backwards. Destructure the `VArray`/`SArray` constructors and recurse over the underlying `Vect` in forward order when element order matters (e.g., packing into C buffers, extracting prediction values for argmax).

This caused a subtle bug in the V1 Transformer example where `toList` reversed prediction logits, making the loss function (which stacked in forward order) show near-zero loss while the argmax (which used `toList` in reversed order) gave wrong classes.

### Zero-arg FFI CSE trap

Idris 2 compiles zero-argument `%noinline` definitions as constants evaluated once at load time. `tapeGeneration` must take a dummy argument (the tape index) passed through to `prim__tapeGen` to prevent the Chez backend from caching the result. This also applies to any other FFI wrapper reading mutable state. Even making it `foo _ = expr` doesn't help — the argument must be passed THROUGH to the FFI call: `foo dummy = cast (prim__ffi (cast dummy))`.

**Passing an argument through is not sufficient if it is the same constant at every call site.** `dropoutSeed 0` threads its argument into the FFI call, but the whole expression is identical everywhere it appears, so it is still one subexpression to eliminate. A dummy argument only helps when it actually varies. When the varying value does not exist (a pure RNG tick), type the FFI `PrimIO a` and bind it with `<-`: the `%World` token orders the call and nothing can fold it. That is what `Ml.Nn.Dropout`'s `prim__dropoutSeed` does — a pure-typed version would collapse to one mask for the whole run.

### `PrimIO Bits64` FFI returns corrupt state in tight loops — use `PrimIO Int`

The `primPerfOpCount` FFI (introduced commit `e9763d0` for the op-submission counter) originally declared `PrimIO Bits64`. The C side returns `long`, which is `int64_t` on macOS — fits both `Bits64` and `Int`. Calling the typeclass-routed `perfOpCount {ex=ExampleExecutor}` in a tight loop (once per decode step in HfLlama's `genLoop`) reliably crashed tape F32 inference with `Exception: invalid memory reference` / `Illegal instruction: 4` after ~8 iterations. Switching the FFI declaration to `PrimIO Int` (and the `Tensor.idr` wrapper to `IO Int`) eliminated the crash — same C function, same workload, full 13-step decode. The exact failure mode of Idris-2's chez codegen for `unsigned-64` returns in a typeclass-dispatched `PrimIO` is unresolved (the other documented hypotheses — typeclass dispatch, FFI marshalling — weren't independently isolated), but the working code uses `Int`. Lesson: for FFI counters / sizes / handle indices returning values that fit in `Int64`, default to `PrimIO Int` not `PrimIO Bits64`. Reserve `Bits64` for cases where the unsigned semantics genuinely matter and the call frequency is low.

### Wrapped-handle ABI — new Tensor FFIs must use the wrap-on-return template

Every `prim__` FFI that touches Tensor handles binds to a Scheme wrapper, not directly to a C function. The wrapper extracts the raw pointer from each Tensor arg via `(vector-ref a<i> 2)` before the C call, and (for Tensor returns) wraps the C result in a fresh Chez vector + registers it with `idris-tensor-guardian` + retains via `tensor_retain_handle_<backend>`. The vector IS the Tensor's runtime identity — Idris-Chez codegen can't elide it without eliding the value itself. See `docs/develop/tensor-lifecycle.md` for the full model and `docs/develop/design-decisions.md` "Tensor lifecycle: wrapped-handle FFI ABI" for the rationale.

**Wrap layout v2** (since 2026-05-19): the wrap is `(vector 'tensor-handle-v2 "TAG" raw_ptr)` — slot 0 is a sentinel symbol, slot 1 is the backend tag string (`"tape"` / `"torch"` / `"mlx"` for per-backend wraps in `Ml/Executor/{Tape,Torch,Mlx}/*.idr`, or `"primary"` for unsuffixed wraps in the `Ml/Tensor/*.idr` modules that call the link-time-aliased unified C symbol), slot 2 is the raw pointer. Retain is symmetric: per-backend wraps call `tensor_retain_handle_<tag>` (suffixed), primary wraps call unified `tensor_retain_handle` (which aliases to primary's). The drain function in `Ml/Tensor/Handle.idr` reads slot 1, builds the matching `tensor_release_handle_<tag>` symbol name at runtime, and dispatches — *this is what makes multi-backend builds correct*. Before v2 the drain always used the link-time-aliased unified release (typically the primary's no-op), so mlx-allocated tensors leaked their refcount and tripped SIGSEGV during exit-time mlx static destructor teardown.

**For new FFIs**: add the C symbol to the `scripts/codegen/ffi_manifest/` package's `MANIFEST` (entries live in its `families/*.py` modules) with arg/return classifiers (`T` = wrapped Tensor handle, `R` = raw AnyPtr, `i`/`d`/`s`/`v` = primitive/void), then run `python3 scripts/codegen/ffi-convert-to-scheme.py <files>` (or hand-edit using its output as a template). The generator derives the backend tag from the C name's suffix (`_tape`/`_torch`/`_mlx`/unsuffixed) — keep the naming convention to get the right tag.

**Do NOT** pass `tensorPtr` to non-FFI Scheme code that expects a raw pointer — it's a Chez vector. Either route through an FFI (which knows to unwrap) or write your own `(vector-ref ... 2)` extraction.

**Linter**: `make check-ffi-wrap-template` runs structural checks across all wrap-handle files (`Ml/Tensor.idr` + `Ml/Tensor/*.idr` + `Ml/Executor/*.idr` + `Ml/Executor/*/*.idr` — the `WRAP_HANDLE_FILES` glob in `scripts/codegen/ffi_manifest/_paths.py`). It catches missing conversions (raw `%foreign "C:..."` for a manifest symbol), missing `(vector-ref a<i> 2)` unwraps on T args, missing `(vector 'tensor-handle-v2 "TAG" …)` wrap on T returns, mismatched tag (e.g. a `_torch`-suffixed C name wrapped as `"mlx"`), missing `tensor_retain_handle_<tag>` retain calls, and the legacy `'tensor-handle` sentinel anywhere (which would silently corrupt slot-1 readers expecting raw pointers). Wired into the CI `check-paired-defaults` preflight — violations fail the build before the long matrix burns minutes.

### A new device-pinning C shim must `try/catch` → NULL, or it re-opens the SIGABRT

The EAFP availability gate (`docs/develop/device-availability-gating.md`) rests on one contract: any C entry point that pins a tensor to a hardware variant (`.to(device)` on torch, a stream switch on mlx, future CUDA/Metal allocators) must wrap the operation in `try/catch` and return a NULL `TensorHandle` on failure — *not* let the backend's exception propagate. An uncaught `c10::Error` (or any C++ exception) crossing the C→Chez FFI boundary becomes `std::terminate`/SIGABRT, which the Idris side cannot recover from. With the catch, the failure surfaces as a NULL handle that `prim__handleIsNull` (reads wrap-v2 slot 2; a NULL `void*` comes back from a `%foreign` as the Chez fixnum `0`) turns into `Left DeviceError` via `attemptOn`. Today all torch device-pinning routes through the single guarded `tensor_to_device` (`backend_torch.cpp`); if you add a *new* device-pinning symbol, guard it the same way or the EAFP gate silently doesn't cover it. tape/mlx `tensor_to_device` are `return t` (never throw), so the gate degrades to "always succeeds" there — correct, but it means the null→`Left` path is only exercisable on a torch build with absent CUDA/MPS (the macOS-only CI lanes can't hit CUDA absence; verify on a real CUDA box via `scripts/test_cuda_colab.sh`).

### `let x = ffiCall` inside `IO do` is hoisted to a module-level constant

Idris-2's Chez codegen treats `let x = expr` inside a `do` block as a pure binding. When the surrounding function's arguments are erased / fully-applied at module load, the *entire* `do` block including the let-bindings can be hoisted into a `csegen-NN` module-level constant — but the **side-effecting lambda body that follows it stays linked to the same allocated buffers**. Every call to the constant re-runs the side effects on the same memory.

Concretely, this `makeVec4` form crashed with `pointer being freed was not allocated` on the second call:

```idris
makeVec4 (a, b, c, d) = do
  let buf  = primAllocHost {ex} 4          -- side effect
  let buf1 = prim__setDouble buf 0 a      -- side effect
  -- ... more sets
  let sh   = primAllocIntHost {ex} 1       -- side effect
  let sh1  = primSetIntHost {ex} sh 0 4
  let ptr  = primCreateFromHost {ex} buf4 sh1 1 1 (dtypeTag {t=dt})
  primIO (\w => MkIORes (primFreeIntHost {ex} sh1)  w)
  primIO (\w => MkIORes (primFreeHost    {ex} buf4) w)
  pure (MkTensor ptr Nothing)
```

The generated Scheme bound `u--buf`, `u--sh`, `u--ptr`, etc. as `let` values **outside** the `(lambda (world-0) …)` that runs the frees. So `csegen-NN = makeVec4 someTypeclassDict 'erased someConstant` allocates the buffers and creates the tensor *once at module load*, and every test that called `csegen-NN ext-0` re-ran the frees on the same pointers.

**Fix**: route every side-effecting step through `primIO`:

```idris
makeVec4 (a, b, c, d) = do
  buf  <- primIO (\w => MkIORes (primAllocHost {ex} 4) w)
  buf1 <- primIO (\w => MkIORes (prim__setDouble buf 0 a) w)
  -- ...
  ptr  <- primIO (\w => MkIORes (primCreateFromHost {ex} buf4 sh1 1 1 (dtypeTag {t=dt})) w)
  primIO (\w => MkIORes (primFreeIntHost {ex} sh1)  w)
  primIO (\w => MkIORes (primFreeHost    {ex} buf4) w)
  pure (MkTensor ptr Nothing)
```

`primIO` binds the result through the `%World` token, which threads through the rest of the IO chain and prevents the let-hoisting. Now each call to the function re-runs the alloc, fill, create, free sequence cleanly. The fix lives in `packages/idris-ml/src/Test/Transfer.idr` and `packages/idris-ml-examples/src/Example/Transfer.idr`; the symptom is a libsystem_malloc abort on the *second* invocation of any code that follows this `let`-chain-with-side-effects pattern. Related: "Zero-arg FFI CSE trap" above.

### FFI side-effect threading

`let _ = ffiCall` is dropped by the compiler since the result is unused. FFI functions with side effects must return a value that is used in subsequent computation. `prim__gradAdd` returns the handle (`AnyPtr`), enabling handle threading through the backward pass. Dense optimizer steps use `prim__seq result st.v` to force evaluation: `let result = prim__rmspropVcStep ... in { v := prim__seq result st.v } st`. Without this, the optimizer call is silently eliminated and raw gradients are applied as deltas (lr/clip/momentum have zero effect).

### `withNoGrad (pure (pure-typed FFI body))` is a footgun

If a function with hidden FFI side effects has a *pure* type, the FFI calls fire during strict argument evaluation — *before* `pure` constructs its IO action, and therefore *before* `noGradBegin` runs. The bracket was effectively a no-op on the eval path.

The library fix (commit `73a5cdc`'s parent and earlier): every Tensor-handle-touching smart constructor + every layer forward path (then `applyVar` / `forwardVar`, today `forward` / `recurStep`) is `IO`-typed. FFI bodies fire when the IO action is sequenced via `<-`, which happens *inside* the bracket. The helper `ioRerun : (() -> a) -> IO a = primIO (\w => MkIORes (f ()) w)` defers a pure body to IO without using the prelude's private `MkIO` constructor; `Lazy a` was rejected because it memoizes (we need re-evaluation per call).

**Sibling trap — `bulkToTensor`-style returns AnyPtr, not Tensor.** `bulkToTensor` is a pre-tensor *staging* helper (it builds the host buffer, fills it, and hands the raw AnyPtr back to the caller for wrapping). Its return type is `AnyPtr`, not `IO AnyPtr`, so the IO-typed-smart-constructor rule doesn't catch it. When multiple let-bound `bulkToTensor` calls feed sibling fields of a tuple/record/argument list, Idris/Chez can reorder or interleave their FFI side effects so one Tensor ends up wrapping a partially-initialised arena slot (kernel sees `rank=0` or `shape=NULL` for a tensor that should be rank-1; the C oracle test, which constructs scalar/x/bias directly with no Idris-side wrapping, is fine — the reorder only happens when Idris evaluates the chain). Fix at the call site: `raw <- ioRerun (\_ => bulkToTensor xs)` per tensor, then thread the AnyPtr into `MkTensor` / `tinput1d`. Bound in the then-`Test.BitLinear` oracle test's `mkVec` / `mkVecNoGrad` (today's `Test.Nn.BitLinear` builds fixtures via the `tensor (FromVect …)` surface instead); the same pattern is the right shape for any future helper that returns a `bulkToTensor`-style raw AnyPtr. Caught while wiring `tBitlinearFwd`'s Idris-side oracle test (commit `10a535b`).

### Per-FFI `ioRerun` overhead amplifies on mlx small-op training

The `ioRerun : (() -> a) -> IO a = primIO (\w => MkIORes (f ()) w)` helper that defers FFI-bearing pure bodies to IO adds one closure construction and one `MkIORes` allocation per FFI call. Tape's per-op cost is so low this is invisible. Torch absorbs it (libtorch's per-op is already heavy enough). mlx-cpu and mlx-gpu pay it visibly: small-net training (rnn/lstm/gru/ntm) regressed ~5× vs pre-IO-refactor on mlx (`perf-changes.md` 2026-05-17 entry). The matmul-bench compute-bound regime (N ≥ 2048) is invisible to the overhead because each op is ms-scale compute; mlx-gpu still hits 4.3 TFLOPS at N=4096. Treat the regression as the cost of correctness; if it ever matters, the lever is streamlining `ioRerun`'s shape (drop the closure or the IORes box).

### Large-model inference needs explicit `releaseAllPersistent` at end of `main`

Inference programs that complete with hundreds of MB of live tensor handles hit a 14-22 minute post-main C-side cleanup tail on the CPU lanes (torch-cpu, mlx-cpu). The work is libtorch's per-`at::Tensor` destructor cascade (`~at::Tensor → ~Storage → CPUAllocator-free`) walking the ~146 params + ~600 forward intermediates accumulated across an 8-token no-cache greedy decode. The GPU lanes (`torch-mps`, `mlx-gpu`) don't show this — MTLBuffer release is async.

Fix: call `releaseAllPersistent {ex=ExampleExecutor}` after `runGenerate` and before `pure ()`. On torch this `free_intermediates()` + walks `param_registry_arr` deleting each `at::Tensor*`; cascade runs inside `main` where it's timed + bounded. Measured on HfLlama-1.2B BF16 torch-cpu (commit `84cd1b5`): **wall 23m22s → 1m21s**.

Pair with `drainManagedHandles + forceMajorGc` immediately before (the standard `withNoGrad` cleanup pair) so any guardian-tracked wraps from the run are popped before the explicit release. mlx-cpu's `releaseAllPersistent` is a no-op today — `mlx_sweep_generation` is static-scoped in `autograd.cpp` and the simpler `param_clear + mx::clear_cache` regressed the mlx-cpu wall; exposing the sweep + walking `all_tensors` is the proper fix and a deferred follow-up.

### Long eval loops need per-sequence `withNoGrad`, not per-batch

Even with the IO refactor, wrapping a 100-sequence × 20-step eval in a single outer `withNoGrad` can OOM mlx on Tart/GHA VMs: forward passes allocate Metal buffers that Chez has no visibility into, so Chez GC doesn't fire before the Metal MTLBuffer ceiling. `withNoGrad`'s exit does `forceMajorGc + drainManagedHandles`, but once-at-end is too late.

Fix: push `withNoGrad` *inside* the loop. NTM eval: `evalOne dp = withNoGrad $ do { ... }` (per-sequence). RL eval: `withNoGrad (evalEp …)` inside `evalN`'s recursive call (per-episode). Tape and torch don't need this — only mlx hits the cap — but the per-sequence pattern is cheap on both, so it lives in the example code uniformly.

### Grad-mode per-epoch eval + the mlx generation sweep = use-after-free

A `cfg.metrics` callback that runs a model forward in grad mode (no `withNoGrad`) builds autograd-tape entries during evaluation that are never consumed or reset. On mlx the per-epoch generation sweep (`tensor_epoch_end`) then deletes `rc==1` tensors created since `epoch_begin` — including eval intermediates the lingering tape still references — so the *next* epoch dereferences freed memory. It surfaces non-deterministically as bogus mlx reshape-size aborts (`[reshape] Cannot reshape array of size N into shape …`, where N drifts run-to-run because the corruption lands at whatever op the reused slot hits first), not a clean error at the eval site. tape/torch are immune: their `tensor_epoch_end` is a no-op (no Metal buffer ceiling to bound). This bit transformer + gpt once the per-epoch generation free landed.

Fix lives in the library: `Train.idr`'s `logEpoch` wraps `cfg.metrics` in `withNoGrad` so eval builds no tape, and `forceMetrics` forces the result strings *inside* that bracket (the metric strings are lazy `show (primItem …)` / `argmaxAtPtr …` thunks that would otherwise dangle when the bracket-exit drain frees the eval tensors — same lazy-FFI footgun as the per-sequence case above). Example `metrics` callbacks therefore need not (and should not) manage no-grad themselves.

### The mlx generation sweep must never `delete` a tensor with a live holder — husk it

Deeper root cause behind the entry above, fixed 2026-05-21. `mlx_sweep_generation` (`backend_mlx.cpp`) used to `delete` every `rc==1` tensor created since the block/epoch start, on the theory that `rc==1` meant "wrap-only, dead intermediate." But `rc==1` *is* the Idris guardian wrap's own retain, and a wrap still at `rc==1` at sweep time is one that has **not yet been drained** (a drained wrap would have dropped the tensor to `rc==0`). Its eventual `drainManagedHandles` calls `tensor_release_handle`, an **unguarded `((Tensor*)h)->refcount--`** (no `all_tensors` probe, unlike `tensor_free`). Once the `delete`d slot's address is recycled by a later allocation — which is the *common* case under training churn — that decrement lands on a *different live tensor*, knocking it toward a premature free → macOS freelist-guard `EXC_BREAKPOINT` (`Trace/BPT trap: 5`, `_xzm_xzone_malloc_freelist_outlined`).

Symptom signature that points here: intermittent SIGTRAP heap corruption that **Guard Malloc suppresses** (it never recycles freed addresses, so the stale decrement can't alias a live object), shows up far more on **F32 than F64** (smaller objects → denser size-class reuse → higher alias probability), and scales with **run length** (more epochs ⇒ more sweeps and more accumulated un-drained wraps released in a batch at the next `withNoGrad`). `withNoGrad` masked it because it does `forceMajorGc + drainManagedHandles` *before* the sweep, so its `rc==1` survivors are genuinely reachable; the training epoch bracket (`tensor_epoch_end`) and `withGenFree` do not GC+drain first, so they hit the bug.

Fix: **husk instead of delete.** For an `rc==1` block-local tensor the sweep releases the heavy `mx::array` buffers (this reclaims the MTLBuffer, the only thing the live-handle ceiling actually cares about) but keeps the lightweight `Tensor` object alive, its address pinned, until the wrap drains it to `rc==0`, when a later sweep frees it via the `rc==0` path. This preserves the no-GC buffer reclamation that `withGenFree`'s per-step RL loops depend on, needs no Idris/wrap-layout changes, and is sound regardless of which holder (wrap or tape) the `rc==1` represents. General rule: **a refcounted Tensor object must not be freed while any holder's release can still touch it** — drop the buffer, keep the husk.

**The husk must release buffers without *allocating* (fixed 2026-05-22).** The first husk used `t->data = t->grad = mx::array(0.0f)`, which *allocates* two fresh scalars per swept tensor. On Apple Silicon every mlx buffer — even 4–8 bytes — routes through `MetalAllocator` (unified memory), so under the paravirt-Metal per-process MTLBuffer ceiling (Tart/GHA VMs) those per-sweep allocations throw `[malloc] Unable to allocate N bytes` (N=4 f32, N=8 f64 — one scalar) *mid-training*. The throw fires before `main` returns (`g_mlx_past_main == false`), so the post-main `set_terminate` mitigation can't swallow it → `Abort trap: 6`. Hit NTM/DNC/mnist/mountain-car/ppo on mlx + mlx-gpu; the old `delete`-sweep never allocated so never tripped it. Fix: assign a single process-wide `static const mx::array g_husk_empty` instead — mx::array is copy-on-write (a shared_ptr to its buffer), so the assignment is a refcount bump, not an allocation, yet still drops the husk's heavy buffer.

**The husk leaked handles on long grad-mode runs — because the drain pump was never primed (fixed 2026-05-22).** The husk's whole contract is "keep the lightweight object until the wrap drains it to `rc==0`, then the next sweep frees it." But the guardian drain helper `idris-drain-once` was installed *only* by `initManagedHandles`, which production calls **nowhere** (only `src/Test/ManagedHandle.idr`). So in every real run the drain epilogues were dormant no-ops: `withNoGrad`'s `drainManagedHandles` returned 0 (its prim guards `(top-level-bound? 'idris-drain-once)` → unbound), and the `(when (top-level-bound? 'idris-drain-once) …)` loop in each `native_train_step_<b>` wrapper never ran. The C sweep still dropped *buffers* (so MTLBuffer count stayed bounded — why `withNoGrad` eval looked fine), but the husk *objects* could never reach `rc==0`, so they accumulated in `all_tensors` forever (~1650/epoch on ntm-copy, linear; the mountain-car DQN run showed `handles=106324` within one episode). Harmless at smoke scale (≤30 epochs) but OOMs 10000-epoch convergence runs.

This reframed the "(a) GC+drain vs (b) generation-tagged wraps" question recorded earlier: the husk is *sound*; the bug was that draining never happened. Fix is **(a)** — make the drain actually run — in two parts. (1) **Prime the drain universally** at first tensor creation: the guardian lazy-init carried by the `INIT_FFI` create wrappers (`GUARDIAN_LAZY_INIT` in `scripts/codegen/ffi_manifest/_skip.py`) now also installs `idris-drain-once`, so every entry point (training, eval, notebook, manual loops) drains. (2) **Reclaim epoch-scope intermediates** in `Train.idr`'s `epochEnd`: mlx-gated `forceMajorGc + drainManagedHandles` *before* `primEpochEnd`, mirroring `withNoGrad`. The per-step `(collect 0)` minor GC in `nativeTrainStep` runs *inside* the epoch fn while intermediates are still reachable, so it can't collect them; the post-return major GC + drain makes their dead wraps unreachable and releases them (`rc 1→0`), and the existing sweep frees the husks. **(b)** generation-tagged wraps (v3 layout) is unnecessary — no ABA risk once draining works as the husk was designed to assume; no wrap-layout change. Verified: `handles=` flat across 100 epochs on ntm-copy (was ~1650/epoch). tape/torch skip the per-epoch GC (gated); their `tensor_release_handle_*` are no-op stubs so universal draining there is harmless (and stops the tiny wrap-vectors leaking in the never-drained guardian — a latent all-backend win).

### `fst`/`snd` re-evaluation trap

When a function with FFI side effects returns a tuple and the caller accesses fields via separate `fst`/`snd` projections (e.g., `fst result`, `snd result`, `fst result` again), Idris 2 compiled to Chez Scheme may re-evaluate the function call for each projection instead of sharing the result. This causes FFI side effects (tape appends, buffer allocations) to execute multiple times. Fix: use `case f args of (a, b, c) => ...` to destructure in a single pattern match. This was a 3x re-evaluation bug in the NTM forward pass — the LSTM controller was called 3 times per timestep instead of once.

### `prim__seq` for evaluation ordering

When two FFI side-effect chains must execute in order but have no data dependency, use `prim__seq a b` (Scheme `(lambda (a b) b)`) to force `a` to evaluate before `b` is used. Chez Scheme evaluates function arguments strictly.

### `foreign-set! 'void*` corrupts memory

Do NOT store C pointers in `foreign-alloc`'d arrays via `foreign-set! 'void*`. It corrupts memory in Chez Scheme — causes "invalid memory reference" crashes with large tape sizes. Use C helper functions (`ext_meta_set`) instead. Similarly, storing C `void*` pointers in Scheme vectors via `vector-set!` works initially but values silently become `#f` (possibly GC-related). Use C-side arrays for pointer storage.

### Chez Scheme output buffering

Stdout is fully buffered when redirected to file/pipe (e.g. background tasks). Use `stdbuf -oL ./build/exec/<name>` to force line-buffering for long-running training.

### C shared library required

`build/libidrisml.dylib` must exist before running any example. Build with `make build/libidrisml.dylib`. The library is loaded by the generated Chez Scheme code at startup. Idris 2 copies the dylib to `build/exec/<name>_app/` at compile time — the Makefile targets also copy it explicitly to ensure the latest version is used. When building manually (not via `make`), you must copy the dylib to the app dir after rebuilding: `cp build/libidrisml.dylib build/exec/<name>_app/`.

### Linear-quantity arguments are consumed by field projections

If you write `f : (1 _ : T) -> IO U` where `T` is a record, the body must use the argument exactly once. Idiomatic field-access syntax inside the body **counts as a use per projection** — `t.foo` and `t.bar` consume `t` twice, fails linearity. Solution: pattern-match-destructure the argument at the binder so each field is a separate ω-quantity binding:

```idris
-- FAILS: two uses of linear `t`
weakenGrad t = do
  primIO (prim__setRequiresGrad t.tensorPtr 0)
  pure (MkTensor t.tensorPtr t.paramId)

-- OK: ptr and pid are ω-bindings, can be used multiple times
weakenGrad (MkTensor ptr pid) = do
  primIO (prim__setRequiresGrad ptr 0)
  pure (MkTensor ptr pid)
```

This trapped `weakenGrad` and every layer's `unfreezeLayer` impl during the GradMode refactor.

### `traverse` doesn't compose with linear functions

`traverse : (Traversable t, Applicative f) => (a -> f b) -> t a -> f (t b)` declares its function argument at unrestricted (ω) quantity. A linear function `(1 _ : a) -> f b` doesn't unify with that type — you get "Mismatch between: (1 _ : T) -> IO U and ?a -> ?f ?b" at the `traverse` call site.

For `Maybe (Tensor ... NoGrad)`, `Vect k (Tensor ... NoGrad)`, etc., you have to write manual recursion that destructures the constructor and applies the linear function inline:

```idris
prev' <- case prev of
  Nothing => pure Nothing
  Just p  => Just <$> weakenGrad p

-- For Vect, manual recursion:
freezeLinearVec : Vect k (LinearState i o d g) -> IO (Vect k (LinearState i o ex NoGrad))
freezeLinearVec [] = pure []
freezeLinearVec (l :: ls) = do
  l' <- freezeLayer l
  ls' <- freezeLinearVec ls
  pure (l' :: ls')
```

Verbose but unavoidable until / unless Idris ships a `LinearTraversable` interface.

### Polymorphic record-field types let you cast 0-quantity parameters without `believe_me`

For a record like `Tensor (dims : Vect rank Nat) (0 d : Device) (0 g : GradMode)` where `g` is 0-quantity (erased), the auto-generated constructor `MkTensor` is polymorphic in `g`:

```
MkTensor : {0 dims : Vect rank Nat} -> {0 d : Device} -> {0 g : GradMode} ->
           AnyPtr -> Maybe String -> Tensor dims d g
```

Destructure-then-reconstruct gives a **fully type-checked cast** between values at different `g`:

```idris
retypeGrad : Tensor dims d g1 -> Tensor dims d g2
retypeGrad (MkTensor ptr pid) = MkTensor ptr pid
```

No `believe_me`. The constructor accepts any `g`, the destructure binds `ptr`/`pid` at the run-time-relevant fields (unrestricted ω), and the reconstruction picks the new `g` from the expected return type. Runtime is identity (same `tensorPtr`, same `paramId`). The technique generalizes to any record where the type parameters you want to cast are 0-quantity.

### Polymorphic function fields in records require explicit higher-rank syntax

When a record stores a function value (e.g. `Rnn.activation` in `Nn/Recurrent.idr`) that needs to operate at any `g`, the field type itself must be polymorphic — *not* the record's `g`. Concretely:

```idris
-- Field is at the record's g; activation fixed once at construction
record Rnn (i o : Nat) (0 ex : Executor) (0 dt : DType) (0 g : GradMode) where
  ...
  activation : TVec o ex dt g -> IO (TVec o ex dt g)     -- ❌ fixed
  ...
```

vs.

```idris
record Rnn (i o : Nat) (0 ex : Executor) (0 dt : DType) (0 g : GradMode) where
  ...
  activation : {0 g' : GradMode} -> TVec o ex dt g' -> IO (TVec o ex dt g')  -- ✓ usable at any g
  ...
```

The fixed-`g` version forces `activation` to be specialized at construction, so after `freeze` retypes the model to `NoGrad`, the stored activation function no longer matches. The polymorphic-`g'` version transports unchanged — standard activations like `ttanh` are already grad-polymorphic, so they unify with this field type automatically.

### Higher-order type parameter doesn't propagate erasure annotations

When you write a `data` declaration whose first parameter is a layer-kind type constructor like `Nat -> Nat -> (0 _ : Device) -> (0 _ : DType) -> (0 _ : GradMode) -> Type`, applying that parameter inside a constructor body **loses the `(0 _ : ...)` multiplicity annotations**. Idris-2's unifier can't propagate erasure from the parameter type to the application site, and you get:

```
Mismatch between: Type -> Type -> GradMode -> Type
and (0 _ : Device) -> (0 _ : DType) -> (0 _ : GradMode) -> Type
```

The natural-looking `LayerLike l => LayerLikeMixed (\i, o, d, _, ct, g => l i o d ct g)` type-level-lambda instance head also doesn't work — the lambda body's argument types lose multiplicity the same way.

Workaround: **wrap the higher-order type through an existing existential**. Instead of `LayerLikeMixed (LambdaOver l)`, define a concrete `data AsMixed` whose constructor takes an `AnyLayer i o ex dt g` (which already has the multiplicity-annotated args bound correctly) and produces an `AsMixed i o ex dt dt g`. Pattern-matching `MkAsMixed (MkAnyLayer l @{dict} layer)` recovers the inner `LayerLike` dict + layer, and your instance methods delegate. (Historical example: the `AsMixed` bridge in the since-removed `Layer/MixedCore.idr` — `Nn/LinearMixed.idr` deliberately avoids the machinery — but the elaborator limitation stands.)

Take-away: layer-kind-to-layer-kind bridges in Idris-2 default to **concrete wrapper data types**, not type-level lambdas.

### Named auto-implicit collision when type parameters unify

If your typeclass method signature has two auto-implicit constraints on different type parameters (e.g. `{auto rdtP : RuntimeDType pDt}` + `{auto rdtC : RuntimeDType cDt}`), and a downstream instance collapses those type parameters (`pDt = cDt`), the two dicts BOTH type-match an inner call's single `RuntimeDType dt` constraint and Idris's resolver can't pick. You'll see:

```
Error: Multiple solutions found in search of:
    RuntimeDType pDt
Possible correct results:
    i_con (implicitly bound at ...)
    i_con (implicitly bound at ...)
```

Fix: **name the auto-implicits in the interface signature** (`{auto rdtP : ...}` + `{auto rdtC : ...}`), then at the call site bind by name and pass explicitly, using `@{%search}` to mark the positions where auto-resolution should still run:

```idris
applyVarMixed {rdtC} {cmpC} (MkAsMixed (MkAnyLayer l @{dict} layer)) input = do
  (layer', out) <- applyVar @{dict} @{%search} @{%search} @{rdtC}
                                    @{%search} @{cmpC} layer input
  ...
```

This pins the slots that need disambiguation while letting unconflicted constraints auto-resolve normally. Pattern recurs anywhere a typeclass collapses two type parameters that an inner call disambiguates by type. (Historical example: the `LayerLikeMixed AsMixed` instance in the since-removed `Layer/MixedCore.idr`; the disambiguation technique is general.)

## Training & Numerics

Gradient flow, numerical stability, and training patterns.

### Parameter init RNG differs per backend — same seed does NOT mean same weights

Random parameter initialization happens C-side, in each backend's own
`training/dtype_init.{c,cpp}`, using three unrelated generators:

| Backend | Generator | Seeded by |
|---|---|---|
| tape | `fill_normal_buf` → hand-written Box-Muller (`normal01`) | `ensure_seeded` |
| torch | `torch::nn::init::normal_` | `torch::manual_seed` |
| mlx | `mx::random::normal` | `mx::random::seed` |

The same `--seed 42` therefore produces three *different* weight tensors, so a
from-scratch run of one example is a different experiment on each backend.
Measured 2026-07-28 (1 epoch, seed 42): `example-supervised` epoch-0 loss is
`0.8479759204519675` on tape and `0.7119292274904563` on torch (a handful of
params); `example-gpt` epoch-0 loss is `4.786383` / `4.749708` / `4.363687`
(tape / torch / mlx) and a `DEBUG_PARAM_GRADS=1` dump after one backward has
all 48 real params 10–256% apart.

**This is not a kernel bug.** The HF roundtrip gates load identical weights
from safetensors and match the Python oracle to 4e-4 on every backend, so the
forward and backward kernels agree when fed the same inputs.

**Opt-in fix (2026-07-29):** set `IDRISML_PORTABLE_INIT=1` and all three
backends fill normal-init params from one shared host-side generator
(`idrisml_portable_fill_normal` in `shared_utils.c`), giving bit-identical
weights for the same seed. Verified end to end: `example-supervised --epochs 1
--seed 42` gives `loss=0.8479759204519675` on tape and `0.7119292274904563` on
torch by default, and `0.8479759204519675` on **both** with the flag set. It is
off by default because torch and mlx use fused in-place init kernels that are
faster than a host buffer upload; tape always uses this generator, so its
numerics are unaffected either way. Only *normal* init needed this — `Uniform`
is filled Idris-side through `randomRIO` (libc `rand`, identical everywhere)
and Const/Zeros/FromVect are deterministic.

**How to apply:**
- Never compare absolute losses, gradient norms, or convergence metrics across
  backends for a from-scratch run *without* `IDRISML_PORTABLE_INIT=1`, and never
  treat such a gap as a bug without first ruling this out (a two-month TODO row
  chased a phantom libtorch backward bug because of exactly this).
- To compare backends numerically, load the *same* checkpoint into both (the
  roundtrip-gate pattern) or compare statistically over ≥5 seeds.
- Per-backend `.expect` thresholds are per-backend seed luck; widen rather than
  tune them tight.
- Introduced 2026-05-23 by `3e2a1b95` / `56b06f48` (migration to the fused
  C-side `tparam2dNormal` in-place init primitives). Whether to offer a
  portable host-side init mode is an open decision on the TODO row.

### `paramId` is required for gradient flow

`Tensor`s without a `paramId` (i.e., `Nothing`) are invisible to the C-side optimizer and won't receive updates. Parameters get their names from the `Init` monad — `runInit` / `runInitL` registers each param under a name derived from the scope path (`scoped` / `scopedChild` / `named` in `Nn.Init`), so layers built outside `runInit` never reach the optimizer:

```idris
model <- runInitL (linear {i=2} {o=3})   -- registers "weight" + "bias" under the scope path
```

For multi-network examples (A2C / PPO / SAC), build each network under a distinct scope (`scoped "actor" ...`, `scoped "critic" ...`, `scoped "q1" ...`) and scope optimizer treatment per network via `Nn.Group.groupOf` + `Train.Freeze` (`restrictTo` / `setGroupLR` / `freezeGroup`, with `namesMatching` for name-pattern groups — `OptimOpts` has no constructor-level `groups` field). The V1 "double `nameLayer` creates stale handles" bug class is structurally impossible since each layer is named exactly once, at construction.

### `logSoftmax` + `nllLoss`

Separate softmax + cross-entropy creates autograd intermediate gradients of 1/pp (up to 1e6) that destabilize recurrent training. Apply `tlogSoftmax1d` to the raw logits and feed the result into `tnllLoss`; do NOT put a softmax layer in the network chain. Note: the aligned NTM uses sigmoid + BCE instead, which doesn't have this issue.

### `pow` zero-base NaN

`pow(0, k)` backward for the exponent computes `0^k * log(0) = 0 * -Inf = NaN`. Fixed by returning 0 when base is 0.

### Detached max in `logSoftmax`

The max subtraction for numerical stability uses a detached constant (`fromDouble . cast`), not a reference to the max Variable. Otherwise the max element receives incorrect gradients.

### Gradient clipping

Clipping lives on `OptimOpts.clip` (`ClipMode = NoClip | ValueClip x | NormClip maxNorm`), read by every optimizer constructor. `ValueClip` clamps each gradient element; `NormClip` clips by global L2 norm (preserves gradient direction). Use `NormClip` for attention/recurrent models where parameters must coordinate — per-element clipping distorts direction and causes periodic loss spikes. `defaultOpts` is `NoClip`; ntm-copy defaults to `NormClip 10.0` (override via `--clip`).

### Weight initialization

Layers are built in the `Init` monad. `linear {i} {o}` defaults to weight std `1/sqrt(fanIn)` with zero bias; `linearWith weightStd biasStd` takes explicit stds (bias is normal with the given std, zero when `biasStd = 0`). Strategy helpers still compose a variance method with a distribution sampler: `Ml.Init` provides `xavier`, `xavierGain`, `he`, `lecun`, `fixedRange`; `Ml.Sampler` provides `uniform` and `normal` (Box-Muller). NTM head FCs use xavier-gain-1.4 stds + `normal(0.01)` bias, the output FC `1/sqrt(fanIn)` + `normal(0.01)` bias (matching PyTorch reference). The learned NTM memory-init param is xavier-normal and passed through `sigmoid` at the first step ≈ values in [0,1] (matching PyTorch's `sigmoid(FC_bias)`). The fixed read-out uses kaiming uniform. See `ntm` in `Nn/Ntm.idr`.

### Hyperparameter tuning

Fix algorithmic issues first (bounded activations, correct clipping, efficient backward pass), then use `scripts/sweep.py` for systematic grid search. Never manually loop over hyperparameters — see `design-decisions.md` for rationale.

### Periodic GC for long training

NTM training (50K+ epochs) OOMs without periodic forced GC. In V1, `forceGC` called Chez `(collect (collect-maximum-generation))` with `(heap-reserve-ratio 1.0)` every 10 epochs in NTM training loops. Today `forceGC` is a no-op stub (`forceGC = pure ()` in `Ml/Tensor/Handle.idr`) kept for API compatibility — do not call it expecting a collection. The real major collection is `forceMajorGc` (same module), which `withNoGrad`'s exit runs on every backend and the epoch loop (`Train.Engine` / `Fit`) runs where the mlx generation hygiene needs it.

### `getRssMB` peak RSS tracking

`getRssMB` (exported from `Ml.Tensor.Handle`) returns peak RSS in MB via C `get_rss_mb` (`getrusage(RUSAGE_SELF).ru_maxrss`). Takes a dummy `Nat` arg to prevent CSE (pass epoch number at call sites). Returns peak (high-water mark) RSS, not current — it only goes up. Division to MB done in C to avoid 64-bit return value issues. Used in training loop logs and bench output.

### `getCurrentRssMB` current RSS

`getCurrentRssMB` (exported from `Ml.Tensor.Handle`) returns current resident memory in MB via `mach_task_info` on macOS. Unlike `getRssMB` (peak), this reflects actual current usage and can decrease after GC. Returns -1 on non-macOS platforms.

### Curriculum learning (legacy — the V1 `Curriculum` module was removed; no `Nn`-era port)

Available via the Curriculum module for staged training. The PyTorch-aligned NTM (LSTM controller + RMSprop) does not require curriculum — it converges directly with two-phase training. Curriculum was previously required for feedforward controllers (ajithcodesit finding).

## NTM-Specific

NTM architecture, training protocol, and convergence behavior.

### NTM dimension calculations

`ReadParamWidth m = (m + ShiftKernelSize) + 3` (key of width m + 3-element shift kernel + 3 dynamic params: β, g, γ). `WriteParamWidth m = ReadParamWidth m + m` (addressing params + add vector of width m). The LSTM controller input is `m + i` (read output + input). The output FC input is `h + m` (hidden + read output). The `ntm` constructor (`Nn/Ntm.idr`) takes `{n, m, h, i, o}` as implicit args.

### NTM head parameters

β (key strength), g (interpolation gate), γ (sharpening) are dynamic — extracted from head FC outputs (fed by LSTM cell state). β uses softplus, g uses sigmoid, γ uses `1 + softplus(x)` (unbounded, [1, ∞)). Add vectors are raw linear (no activation). See the param extraction in `ntmStepIO` and the addressing pipeline in `ntmReadHead`, both in `Nn/Ntm.idr`.

### NTM state flow

`readHeadOutput` from the previous timestep concatenates with current input to form LSTM input (width `m + inputSize`). LSTM cell state feeds head FCs, hidden state + read output feeds output FC. Memory, addressing weights, and read output all update each step.

### NTM batch size

Copy task converges well with batch=16 (uniform encode-then-decode structure, consistent gradient signal across sequences). Recall task requires batch=1 (online learning) — variable item counts (2-6), random query positions, and content-based retrieval create a complex optimization landscape with many local minima. Batch averaging dilutes the per-sequence addressing signal that the NTM needs to learn distinct write slots and query-triggered retrieval. All reference implementations (Graves 2014, Collier & Beel 2018, vlgiitr) use batch=1 for recall and train for 100K+ iterations. The snipsco/ntm-lasagne implementation found recall gets stuck in local minima even at 500K iterations with larger batches. Default: `NtmCopy.idr` uses batch=1 (seed=42 converges at ~9300 epochs; seed=123 does not converge — batch=1 is seed-sensitive), `NtmAssociativeRecall.idr` uses batch=1.

### NTM two-phase training

Copy/recall fold both phases into one loss per sequence (`twoPhaseLossL` in `Example/NtmCopy.idr`, driven through `fit`) — encoding inputs fed with outputs discarded, then zero inputs fed during the output phase with loss on targets. The C-backed `tbceLoss` (wraps `primBceWithLogits`) fuses sigmoid + BCE into a single op per output vector. No output activation layer needed.

### No tanh memory bounding

Interpolation write uses raw interpolation (no tanh) to match the PyTorch reference. The Collier & Beel tanh recommendation was for the original erase+add write mechanism, not interpolation write. Tanh caused cumulative degradation during output phase (near-zero write weights still applied tanh every timestep). The write path is composed from primitives in `Nn/Ntm.idr` (`ntmWrite`: `w·addVec + (1-w)·memory`, row-wise) and applies no memory bounding; the V1 `tanhBound` helper and the C `interp_write_compute` raw-mode kernel are gone.

### NTM initial addressing

Read/write addressing weights are initialized to zeros (the `Maybe` state fields fall back to a zero state tensor until the first step) and read output to Kaiming uniform (non-learnable, matching PyTorch reference). NaN from `pow(negative, non-integer)` during sharpening is prevented in `ntmReadHead` by clamping the shifted weights to `>= 1e-10` (`primClampMin`) before the `pow` (the V1 `projectWeights` simplex projection is gone).

### NTM early stopping

NTM examples (copy/recall) use windowed convergence checking instead of best-loss patience: `windowedPercentileConfig` builds a `WindowedPercentile` early stop (ntm-copy gates on the 10th percentile of the last `esWindow` epochs' losses; a `WindowedAvg` mode also exists — `Train/Engine.idr`). Parameters: `esThreshold` (default 0.01), `esWindow` (default 1000 epochs), `esPatience` (default 3 consecutive checks); stops when the window statistic < threshold for `esPatience` consecutive checks. CLI flags: `--es-threshold`, `--es-window`, `--es-patience`. The LSTM example still uses best-loss patience (`patienceConfig`).

### Controller output clipping (removed)

Previously `applyLayerVar` clamped raw NTM controller output to [-20, 20] via `clampVar`. Removed to match PyTorch reference which has no output clamping. The LSTM controller + RMSprop + value clip ±10 provide sufficient stability without artificial clamping.

### NTM-Copy convergence is highly seed-sensitive at 5K epochs

The aligned NTM-Copy model has high variance in convergence rate across seeds at moderate epoch counts. Both the PyTorch reference and the Idris tape backend show ~1/4 pass rate at 5K epochs (only specific seeds hit 99%+ accuracy at that budget). This is the model itself, not a backend bug.

Measurements at seed=42/7/99/123, batch=1, 5K epochs, threshold-disabled (`acc_short / acc_full`):

| Seed | tape         | PyTorch ref     |
|------|-------------:|----------------:|
| 42   | 75% / 59%    | **100% / 100%** |
| 7    | 82% / 74%    | 74% / 60%       |
| 99   | **99.8% / 99.8%** | 76% / 57%  |
| 123  | 75% / 62%    | 72% / 60%       |

Implication: don't read a single-seed under-budget run as a backend bug. Compare the same seed against PyTorch ref before concluding anything. Final convergence (e.g. 25K+ epochs with `WindowedPercentile` early-stop) is the right gate; 5K epoch snapshots are too noisy. The ≥4/5 multi-seed pass rate gate in the convergence plan should be applied at full convergence budgets, not at fixed-epoch checkpoints.

### NTM tape backward uses Apple Accelerate BLAS — seed=42 trajectory shifted

After commit `3ba8f31` (2026-05-11), `OP_MM` / `OP_BMM` / `OP_MV` /
`OP_LINEAR` / `OP_LINEAR_2D` backward kernels dispatch to
`cblas_dgemm` / `dgemv` / `dger` on Apple. The forward kernels
already used BLAS; the backward switch closes a long-standing
performance gap for matmul-heavy backwards (transformer, DNC).

`dgemm`/`dger` reduce in a different floating-point order than the
hand-rolled triple loops they replaced, so per-step gradients
differ by ~1 ULP from the pre-`3ba8f31` tape. NTM-Copy's
seed-sensitivity is acute enough that this flips seed=42 onto a
slower-converging branch: tape ntm-copy goes from ~4400 ep to
~7000 ep (acc_full=1.0 either way); ntm-recall from ~8500 ep /
k4=0.98 to ~18000 ep / k4=0.91. acc_short / acc_k2 stay at 1.0;
the regression is on the inherently seed-sensitive
length-generalization gates.

Implication: if you're chasing best-case NTM-Copy convergence
runtime, try multiple seeds — the BLAS reduction order may favour
a different seed than seed=42 did pre-`3ba8f31`. For most
workloads (transformer, DNC, supervised/RNN family) the BLAS path
is a clean win and not a tradeoff at all.

### NTM-Copy default seed is per-backend after broadcast adoption

The NTM interpolation write (now `ntmWrite` in `Nn/Ntm.idr`) uses the tape
backend's numpy-style 2D broadcast (`(n,1)*(n,m)`) for the keep term directly
instead of materialising `outer(w, ones_m)`. The change is bit-identical at single-timestep
mathematically, but multi-timestep training trajectories diverge in
ULP-level ways from the workaround chain (different reduction order in
backward sums). Combined with NTM-Copy's seed sensitivity, this flips
which seeds converge per backend:

| Seed | tape (broadcast) | torch (broadcast) | mlx (broadcast) |
|------|---|---|---|
| 42   | ✅ ~4400 ep / 1.0 | ✅ ~5300 ep / 0.99 | ❌ ~9000 ep / 0.65 |
| 99   | ⚠️ 30K-cap / 0.97 | ⚠️ slow            | ✅ ~4400 ep / 0.997 |

The `Makefile` `example-ntm-copy` target now defaults `--seed 42` for tape
and torch, `--seed 99` for mlx. Override with `NTM_COPY_ARGS="--seed N"`.
The in-Idris `defaultConfig` and the paired `torch_ref/scripts/ntm_copy.py`
default both stay at seed=42 (matches the primary tape/torch path).

## Architecture & Infrastructure

C kernels, buffer systems, optimizer internals, and the layer system.

### `__act/` is a reserved paramId prefix (activation-dump scratch space)

The activation-dump path (the V1 `forwardVarTraced` driver; the
register-save-erase mechanics live on the executor interface and are
pinned by `Test/ActivationDump.idr`) registers per-layer activations
into the param registry under `__act/<label>/<i>` synthetic names at
TRACE level, calls `primParamSaveByName` to flush them, then calls
`primParamEraseByPrefix "__act/<label>/"` to remove them BEFORE the
next backward/step. The whole register-save-erase is one bracket;
outside it the registry is exactly as it was.

If a user model also uses `__act/...` as a paramId prefix:
- `saveModelMatching path (isPrefixOf "__act/")` saves everything,
  including the user's "real" weights with that prefix.
- The flush after a TRACE-level dump would also
  pick up the user's weights.
- The post-flush erase would drop the user's weights from the
  registry. **This is the corruption case** — the model would lose
  parameters mid-training.

Treat `__act/` as reserved: don't use it as a paramId prefix for any
parameter that should outlive a single forward pass. The label
component (`<label>`) is also sanitized (non-`[A-Za-z0-9_-]` →
`_`), so synthetic names are guaranteed to start with literal
`__act/`. Two leading underscores match the broader "internal, not
user-facing" naming convention.

### `IDRISML_ACTIVATION_DIR` + `IDRISML_ACTIVATION_EVERY_N` env vars (legacy — read by the V1 `forwardVarTraced` driver, which has no `Nn`-era port yet)

Used by `forwardVarTraced` at TRACE level only:

- `IDRISML_ACTIVATION_DIR` — directory under which to write
  `<label>-<seq>.safetensors` files (default `./activations`).
  `forwardVarTraced` `createDir`s it on first dump; the create
  ignores the "already exists" error.
- `IDRISML_ACTIVATION_EVERY_N` — dump frequency (default `1`,
  meaning every forward). Per-process global counter; value `N` keeps
  one in every N dumps. Useful for long-run debugging where
  `EVERY_N=1` would otherwise fill disk.

The TRACE branch also requires the dylib to be built with
`IDRISML_LOG=trace make backend install` — the build ceiling
(`backends/log.c:30`) clamps the active log level, so a default
`IDRISML_LOG=info` build can't be flipped to TRACE at runtime no
matter what `IDRISML_LOG_LEVEL` env var is set.

Python-side reader: `from safetensors.numpy import load_file; d =
load_file('./activations/<label>-1.safetensors'); print(d.keys())`.

### `tensor_conv2d` requires a rank-3 input (not flat)

`tensor_conv2d` (single-sample) takes a rank-3 input `[inC, H, W]` and
unconditionally reads `input->shape[1]` and `input->shape[2]` for H and
W. Passing a rank-1 flat buffer (e.g. `make_vector(inC*H*W, ...)`) reads
past the populated entries of the shape array into uninitialised memory,
giving garbage H/W. Depending on what's left over on the heap, the
result is either a tiny loop that exits without effect or a runaway
loop that segfaults with no diagnostic. There is no FFI-level rank check
to catch this — the caller is responsible for the correct rank.

For the batched variant (`tensor_conv2d_batched`) the input is rank-4
`[B, inC, H, W]`; the same trap applies one rank up.

This was the actual root cause of the `bench_ops` "conv2d segfaults
after train_step on tape" symptom — the `post-train_step` framing was a
red herring caused by which uninitialised values happened to occupy the
shape slots after a few optimizer steps had run.

### Any new C symbol needs `make rename-headers` regenerated

When you add a new `extern "C"` function to a backend (or to a
shared `.c` that links into a backend's dylib), the Idris-side FFI
binding likely targets the per-backend suffixed name
(`my_func_tape`, `my_func_torch`, `my_func_mlx`) — but those
suffixes are macro renames from `packages/backends/rename_<b>.h`,
auto-generated from `backend.h`. If the new function isn't in the
regenerated rename header, the dylib exports only the un-suffixed
symbol and the Idris binding fails at **link time** with:

```
Exception in foreign-procedure: no entry for "my_func_tape"
```

Fix: add the function declaration to `packages/backends/backend.h`,
then run `make rename-headers` to regenerate the per-backend rename
headers. The `make test-integration-lint-rename-headers` CI gate
catches drift — run it after every backend.h addition.

This bit when `native_train_step_scaled`
was declared in `backend.h` but `rename-headers` wasn't regenerated;
`primNativeTrainStepScaled` linked against `native_train_step_scaled_tape`
which didn't exist as an exported symbol until the rename macro was
added. The fix took one `make rename-headers` command.

### Shared `optimizer.c` only links into tape — torch/mlx need per-backend ports

The `packages/backends/shared/training/optimizer.c` file is gated by
`SHARED_BACKENDS_optimizer := tape` in the Makefile, so it compiles
**only into the tape dylib**. Torch and mlx have their own
`backend_*/training/optimizer.cpp` files that implement
`native_train_step` directly against their respective libraries
(libtorch's `at::Tensor` accessors for torch; mlx's lazy arrays for
mlx).

Consequence: when you add a new train-step variant (like
`native_train_step_scaled`), you need **three implementations**, not
one. The shared file gets the tape version; each per-backend
`optimizer.cpp` gets its own port. The behavioural test then runs
on all three with the same assertion shape, catching per-backend
divergence.

Symptom of forgetting: the test links cleanly only on `BACKEND=tape`;
on torch and mlx the linker fails with `Undefined symbol:
_native_train_step_scaled` because the symbol exists only in tape's
dylib.

This bit once: the initial `native_train_step_scaled`
landed only in the shared file and gated the test with `#ifdef
BACKEND_TAPE`. Three commits later, torch's
`backend_torch/training/optimizer.cpp` and mlx's
`backend_mlx/training/optimizer.cpp` got their own ports and the
gate came off.

### FFI manifest entry required for wrap-on-return

Any C function whose Idris-side `%foreign` binding accepts or returns a
`TensorHandle` (raw `void*` from Idris's perspective, but a Chez
`tensor-handle-v2` vector after the lifecycle machinery wraps it) MUST
have an entry in the `scripts/codegen/ffi_manifest/` package's
`MANIFEST` (entries live in its `families/*.py` modules). The entry is
the `(arg_types, return_type)` shape that drives the auto-generated
Scheme wrapper.

What goes wrong if you forget: the Idris-side declaration stays as
`%foreign "C:tensor_xxx_<backend>,libidrisml"`. The Chez codegen wires
the AnyPtr args straight through, so the C function receives the
**wrapped** Chez vector (a pointer into the Scheme heap pointing at a
3-slot vector `#(tag tag-string raw-ptr)`) as its `TensorHandle` arg
instead of the **unwrapped** raw `Tensor*`. Cast `(Tensor*)hq` in C
then reads garbage at offset 0 (Chez vector header) and crashes with
`Exception: invalid memory reference. Some debugging context lost`.

How to fix: add the entry, then run
`python3 scripts/codegen/ffi-convert-to-scheme.py`. The converter
rewrites the `%foreign` lines in the wrap-handle files (`Ml/Tensor.idr`,
`Ml/Tensor/*.idr`, `Ml/Executor/*.idr`, `Ml/Executor/*/*.idr`)
to the wrap-on-return Scheme template that unwraps each
`T`-typed input via `(vector-ref a<i> 2)` and re-wraps the return
value + registers it with `idris-tensor-guardian`. `make
check-ffi-wrap-template` enforces this and fails CI if it would change
anything.

Surfaced 2026-05-30 wiring `tensor_sdpa_2d`: the
C function received the wrapped vector and crashed on the first
`q->shape[0]` access. Added to MANIFEST, regenerated the wraps, and
the symbol resolved correctly on the next build.


### Per-backend-set build tree (`build/<BUILD_KEY>/`)

All build artifacts (ttc cache, installed library prefix, dylib, example
executables, stamps) live under `build/$(BUILD_KEY)/` where
`BUILD_KEY := <backend-list>-mlx<MLX_DEVICE>-torch<TORCH_DEVICE>-mach<MACHINE>-hw<HARDWARE>`
plus opt-in dtype/ASAN suffixes `-tdt<TORCH_DTYPE>` / `-mdt<MLX_DTYPE>` /
`-tpdt<TAPE_DTYPE>` / `-asan` (mk/config.mk; e.g.
`tape-mlxcpu-torchcpu-machmac-m-series-hwcpu`,
`tape-mlx-torch-mlxcpu-torchcpu-machmac-m-series-hwcpu`). Each distinct
tuple of those knobs gets its own warm cache.

Implications:
- `make clean` removes ALL backend sets' trees + `build-cov/` + the
  per-package `build/` dirs (pack-driven test builds) + legacy
  `.idris2/`. `make clean-set` removes just `$(BUILD)` (active set
  only). `make clean-all` cascades to `clean-models` + `clean-datasets`
  + `clean-venvs` + removes `vendored/` and the run-output dirs.
- Disk usage scales with sets exercised. Each single-backend tree is
  ~200-300 MB; full triple (`tape,torch,mlx`) is larger. Run `du -sh
  build/*` to inspect; `clean-set BACKEND=<key>` to prune a single set.
- Trees are gitignored (`build/` recursive ignore).
- The generated `.idr` files (`Ml/HwConfig.idr`, `Ml/HwExecutors.idr`,
  `Ml/Config.idr`, `BuildConfig.idr`, and the per-package
  `Test/Config.idr`s — see mk/genconfig.mk) still live at their fixed
  `packages/<pkg>/src/...` paths. Cross-set switches *do* rewrite them
  (their content depends on the active set); the per-set ttc cache
  absorbs the cascade — those files re-elaborate (seconds),
  but downstream modules with matching interface hashes don't. The
  cmp-then-mv pattern in the recipes avoids unnecessary mtime bumps
  within a single set's reruns.
- `LIBRARY_SRCS` (the `.library-cache-stamp` dependency list)
  *excludes* the generated `Ml/HwConfig.idr` / `Ml/HwExecutors.idr`.
  Including them would defeat
  the per-set cache: cross-set rewrites would look like "library
  source changed" and delete the active set's library ttc on every
  switch.

### Test suite

Run `make test` for Idris unit tests, `make test-unit-c-{tape,torch,mlx}` for per-backend C tests (criterion). Idris tests live in `src/Test/*.idr` per package, with the shared `packages/idris-test/src/Test/Harness.idr` providing assertion helpers.

### Interface-based layer system (legacy — V1 `LayerLike`/`AnyLayer`, replaced by the `Nn` models-as-records surface)

The `LayerLike` interface + `AnyLayer` existential wrapper eliminates all mutual recursion. Each layer type lives in its own module. `AnyLayer` stores the type constructor as a non-erased parameter (`(l : Nat -> Nat -> Type -> Type)`) for interface dispatch after pattern matching. All interface methods need explicit `{i, o : Nat}` because Idris 2 QTT erases Nat type parameters by default. Instance heads for types with extra parameters (e.g., `NtmState n m h`) use `{n, m, h : Nat} -> LayerLike (NtmState n m h)` to make those Nats accessible. Adding a new layer type = one file implementing `LayerLike`, zero edits elsewhere.

### Hybrid tape architecture (legacy — old Chez Scheme tape, not current C tape backend)

Forward pass uses Scheme `foreign-set!` for scalar tape entries (tags/arg1/arg2/vals into `foreign-alloc` arrays — no FFI crossing) and C `ext_meta_set` for tensor op meta pointers (arena-allocated structs). Backward pass runs entirely in C via `walk_backward_ext`, reading meta from `ext_meta` array. PIDs stored in Scheme vector, looked up after C backward returns indices.

### Chunked arena allocator (legacy — current C tape backend has its own arena)

Meta structs AND tensor op output buffers are arena-allocated via `arena_alloc` (`prim__tensorAllocArena`). The arena uses a linked list of chunks (never `realloc`) to prevent invalidating previously allocated pointers when the arena grows mid-forward-pass. Reset frees old chunks and resets the head chunk. Output buffers are safe to arena-allocate because values are read into Variable records during `buildOutputScalars`/`buildVarsFromBuf` before `arena_reset`. `prim__tensorAlloc` (calloc) is still used for persistent WeightBuf allocations.

### Tape-based backward pass (legacy — see C Tape Backend section for current)

`collectGrads` allocates a mutable gradient array via FFI, seeds it with the initial gradient, then `walk_backward_ext` scans the tape in reverse in C. Scalar ops propagate inline; tensor ops dispatch to C backward kernels. ConstOps with non-zero gradient are collected as (index, grad) pairs. Scheme looks up PIDs and builds `SortedMap`. The tape is reset at the end of `collectGrads` (gen++).

### Scheme-native C memory access (legacy)

Use Chez Scheme's `foreign-ref`/`foreign-set!` for reading/writing C-allocated arrays instead of calling C functions per element. This avoids the Scheme->C boundary crossing overhead. See `prim__gradAdd`/`prim__gradGet` and `prim__setDouble`/`prim__setInt32` in Variable.idr.

### C-backed softmax/logSoftmax

`softmaxVar`/`logSoftmaxVar` in Variable.idr use C kernels and record a single SoftmaxOp/LogSoftmaxOp tape entry per vector instead of ~29 scalar entries. `applyLayerVar` dispatches NormalizationLayer "softmax"/"logSoftmax" to these.

### C-backed NTM memory ops

`batchCosineSimilarityVar`, `readOpVar`, `writeOpVar`, `interpolationWriteVar` in Variable.idr use C kernels (BatchCosSimOp/ReadOpOp/WriteOpOp/InterpolationWriteOp, tags 15-18) to reduce tape entries per NTM timestep. `forwardReadHeadUnboundedVar`/`forwardWriteHeadInterpVar` in Layer.idr wire these into the Variable-specialized NTM forward pass. Generic `forwardReadHeadUnbounded`/`forwardWriteHeadInterp` in Memory.idr remain parameterized on `NormalizationFunction ty` for the Double path.

### C-backed addressing ops

`interpolateVar`, `shiftVar`, `focusVar` in Variable.idr use C kernels (InterpolateOp/ShiftOp/FocusOp, tags 21-23) replacing ~1400 scalar tape entries per head with 3 tensor ops. `shiftVar` takes a pre-softmax'd kernel (apply `softmaxVar` first). Used in both `forwardReadHeadUnboundedVar` and `forwardReadHeadUnboundedVarBuf` in Layer.idr.

### C-backed LSTM cell op

`lstmCellVar` in Variable.idr uses a C kernel (LstmCellOp, tag 24) fusing bias add + gate activations (sigmoid/tanh) + cell/hidden update into a single tape entry. Replaces ~1700 scalar entries per LSTM timestep with 1. The two matmul ops (iW*x, rW*h) remain as separate MatVecOps. `applyLayerVar` in Layer.idr dispatches to `lstmCellVar` for the Variable-specialized LSTM path.

### C-backed BCE with logits

`bceWithLogitsVar` in Variable.idr uses a C kernel (BceWithLogitsOp, tag 26) fusing sigmoid + BCE loss into a single tape entry per output vector. Forward: `(1/n) * sum_i [max(p_i,0) - p_i*y_i + log(1+exp(-|p_i|))]`. Backward: `d_p_i = (1/n) * (sigmoid(p_i) - y_i) * d_loss` (gradients to predictions only, not targets). `epochTwoPhaseDenseBce` in Backprop.idr uses this directly instead of the scalar `binaryCrossEntropyWithLogits`. Meta stored via Scheme-side `ext_meta_set` (NOT C-side `tape_meta`) to match `walk_backward_ext` dispatch.

### Persistent NtmMemBuf

NTM memory matrix kept as persistent `NtmMemBuf` C struct across timesteps. Eliminates 4x per-timestep packMatrix (2560 elements each). Buffer initialized in `nameParams`, synced after `applyDeltas` via `syncLayerBuffers`, epoch-cached tape registration via `prim__ntmMemBufEnsure`. Buffer-aware ops: `batchCosineSimilarityVarBuf`, `readOpVarBuf`, `interpolationWriteVarBuf` in Variable.idr. **Per-sequence reset**: NtmMemBuf stores `initial_vals` (snapshotted at init and after optimizer deltas). `prim__ntmMemBufReset` restores `vals` from `initial_vals` and invalidates cache (forces tape re-registration). `resetNtmMemBufs` in Layer.idr reconstructs the Network with the reset buffer, called before each sequence in `calculateLossTwoPhaseVar`/`VarBce` to prevent cross-sequence mutation.

### Bias WeightBuf

LinearLayer and LstmLayer have bias WeightBuf fields (`bBuf : Maybe AnyPtr`) alongside weight WeightBufs. `nameParams` allocates them, `syncLayerBuffers` syncs after `applyDeltas`. LinearLayer fuses MatVec+Bias in a single C kernel (`matrixVectorMultiplyVarBufBias`). LstmLayer reads bias from WeightBuf in the C LSTM cell kernel (`lstmCellVarBuf`/`lstmCellVarFromBufs`). Eliminates per-timestep bias re-registration (~160K tape entries/epoch).

### Learned LSTM h0/c0

LstmLayer has `h0Buf : Maybe AnyPtr` and `c0Buf : Maybe AnyPtr` fields for learnable initial hidden/cell states. Initialized with Xavier uniform in `lstmLayerWith`. Named as `prefix_h0`/`prefix_c0` in `nameParams`, allocated as WeightBufs. Synced via `applyDeltasAndSyncLayer`/`readFromBuffersLayer`. Matches PyTorch reference's `nn.Parameter(torch.zeros(...))` learnable initial states.

### Buffer-passing MatVec to LstmCell

`matrixVectorMultiplyVarBufOut` returns raw `(AnyPtr, Int)` buffer+tapeStart instead of Variables. `lstmCellVarFromBufs` consumes these directly via `buf_to_meta` C helper, avoiding `buildOutputScalars`+`packVec` roundtrip for 2x4o intermediate elements per LSTM timestep.

### Bulk buildOutputScalars

`prim__appendOutputConstOff` bulk-appends ConstOps from a C buffer with offset in a single Scheme FFI call (internal loop), replacing per-element `tapeAppendConst`. `buildVarsFromBuf` reads values with sequential tape indices. Used by all tensor op output paths.

### Shadow ConstOps (tag=25) (legacy)

Buffer-passing ops (`*BufOut`, `*BufIO`) create shadow ConstOps instead of regular output ConstOps. These provide gradient slots without values/pids — skipped during backward collection (`if (tag == 25) continue`). Tags set via C bulk `tape_set_shadow_tags` instead of per-element Scheme `foreign-set!`. Shadow ConstOps still occupy tape entries; full elimination requires gradient region reservation (not yet implemented).

### C-side pid filtering (legacy)

`walk_backward_ext` filters ConstOps by integer `pid_id` (C-side `tape_pid_ids` array, parallel to tape). Only collects ConstOps with `pid_id >= 0` (named parameters). Dense pid_ids assigned via Scheme `pid-to-id` hash table in `prim__tapeSetParamId`. Set in three paths: `prim__tapeSetParamId` (initial naming), `prim__tapeAppendConst` (stale re-registration), `prim__tapeEnsureBulkConst`/`prim__ntmMemBufEnsure` (WeightBuf/NtmMemBuf). Reset via `tape_pid_ids_reset` after backward.

### `out_tape_start` semantics (legacy)

Tensor op meta structs store `out_tape_start = idx + 1` (first output gradient index, NOT the op entry index). Backward kernels read `meta->out_tape_start` directly without `+1`. Set by `tensor_op_set_out(tag, meta, idx+1)` during `prim__tapeAppendTensorOp`.

### Dense optimizer (legacy)

`DenseOptimizer`/`DenseOptimizerState` in Optimizer.idr use C arrays indexed by integer pid_id instead of `SortedMap String Double`. `collectGradsDense` accumulates gradients into a pre-allocated C array during backward (no per-result FFI calls, no SortedMap inserts). The gradient array is persistent across epochs via `grad_alloc_reuse` (calloc once, memset-zero on reuse). Optimizer step functions (`rmsprop_vc_step`, `sgd_step`, `adam_gc_step`) operate in-place on the array. Dense epoch functions use `applyDeltasAndSyncNetwork` which applies deltas directly to C buffers via `buf_apply_deltas` (bypassing `emap` + `syncLayerBuffers`). NTM examples use this path via `epochTwoPhaseDense`; supervised/LSTM examples still use the original `SortedMap` path. Must call `getNumPids 0` after `autoName` to get the parameter count for `initDenseState`.

### C-bulk delta application (legacy)

`applyDeltasAndSyncLayer`/`applyDeltasAndSyncNetwork` in Layer.idr apply optimizer deltas directly to WeightBuf/NtmMemBuf C arrays via `buf_apply_deltas(vals, pid_ids, count, deltas)`. Each buffer stores a parallel `int *pid_ids` array (populated during `nameParams`). This bypasses the Scheme `emap (applyDeltasDense ...)` + `syncNetworkBuffers` traversals (~63K Variable operations). WeightBuf pid_ids stored in Scheme 6-vector slot [4]; NtmMemBuf pid_ids stored in C struct field. Cache generations are reset to force tape re-registration next epoch. **Important**: Variable.value fields are NOT updated — call `readFromBuffersNetwork` before `toDoubleNetwork` to sync C buffer values back into Variable records for evaluation.

### Multi-axis `primNarrow` on torch + mlx was a silent shape lie (fixed in `69a0597`)

`tensor_narrow(handle, dim, start, len)` is supposed to slice along axis `dim`. From the dawn of multi-backend support through 2026-05-26, the torch and mlx kernels did `(void)dim;` and then `flatten().narrow(0, start, len)` — they ignored `dim` and flattened the input before slicing axis 0. A `primNarrow ... 1 ...` on a `[seq, hidden]` tensor that was supposed to return `[seq, len]` instead returned a rank-1 `[len]`, with values from the FIRST row only. Tape always handled rank-2 axis-1 correctly. The bug hid behind BERT's 1e-3 cross-language tolerance: `Transformers/Bert.idr`'s per-head Q/K/V split runs `primNarrow ... 1 ...`, but the BERT roundtrip gate ran only on tape (the default backend) and the multi-head numerics happened to land within tolerance even when wrong on torch/mlx. Pinned by `linear_shape_narrow::axis1_correctness_rank2` (forward) + `axis1_backward_scatters_columns` (backward gradient scatter) in the common-backend Criterion suite — they pin a `[3, 6]` tensor, narrow axis=1 start=2 length=3, and assert both rank-2 shape and the exact middle columns. Tape had a real implementation in `backend_tape/linear/shape/narrow.c` since the C tape landed; torch + mlx fixes route through `at::Tensor::narrow(dim, start, len)` (torch) and a multi-axis `mx::slice` start/stop bound builder + shape-comparison `dim` recovery at replay time (mlx).

### Per-package param-registry collisions across multi-suite test runs

The C-side param registry accumulates across all tests in a single process. If two test suites each construct a model and assert the registry "has exactly these names", whichever runs second sees the union of both suites' names — by default the second suite's "first N" slice is the FIRST suite's names, not its own. The BERT FFI test (`Test.Bert` in idris-transformers) runs first, registers 39 BERT names; the GPT-2 FFI test (`Test.Gpt2`) then naively reads `registered = readAllParamNames` and compares against 64 GPT-2 names — the first 39 are BERT names from the prior suite, mismatch on element 0. The fix: snapshot the registry count *before* constructing your model and `drop preCount allNames` so you slice off only what your suite added. Mirrors the `param_clear()` pattern the C-side unit tests use, but works in Idris-land without a clear primitive being exposed.

### HF GPT-2 stores `c_attn` / `c_proj` / `mlp.*` as `[in, out]`, not `[out, in]`

HuggingFace's GPT-2 wraps its linear projections in `transformers.pytorch_utils.Conv1D` — which is `nn.Linear` with the weight transposed. On-disk shape for `transformer.h.{i}.attn.c_attn.weight` is `[hidden, 3*hidden]` (in×out), not `[3*hidden, hidden]` (out×in) which a normal `nn.Linear` would write. The `Transformers.Gpt2` module stores the weight HF-natively (matching CONVENTIONS rule 2 — storage shapes match on disk) and computes `y = x @ W + bias` directly via `primMm + primAdd` broadcast, bypassing `tlinear2d` (which expects `[out, in]`). If you accidentally route through `tlinear2d` you'll silently apply an extra transpose; the GPT-2 oracle gate at 1e-6 catches it.

### Fused QKV (`c_attn.weight`) split via axis=1 narrow at forward, not stored split

GPT-2's `attn.c_attn.weight` is one `Tensor [hidden, 3*hidden]` storing Q‖K‖V concatenated along axis=1. `Transformers.Gpt2`'s `applySelfAttn` materialises the post-projection `[seq, 3*hidden]` blob, then takes three `primNarrow ... 1 ...` views (`q = narrow blob 1 0 hidden`, `k = narrow blob 1 hidden hidden`, `v = narrow blob 1 (2*hidden) hidden`) — each a `[seq, hidden]` view. The per-head split is a second nested narrow inside the multi-head loop. Both axes=1 narrows exercise the `69a0597` fix; without it torch/mlx would produce wrong-rank tensors and silent garbage attention. Storage matches HF; the splitting work happens at forward.

### transformers 5.9.0 BitNet CPU-load leaves weights as U8 (the ternary view-cast workaround)

HF transformers 5.9.0's `BitNetDeserialize.convert` (`src/transformers/integrations/bitnet.py`) threads `target_dtype = weight.dtype` (= `uint8`) through `unpack_weights` instead of the model's `torch.bfloat16` dtype. After loading `microsoft/bitnet-b1.58-2B-4T` on CPU each `AutoBitLinear`'s `weight` is left as `uint8 [out, in]` with ternary codes wrap-encoded (`-1 → 255`, `0 → 0`, `+1 → 1`). The next forward dies with `RuntimeError: BFloat16 != unsigned char`. Workaround used in `packages/idris-transformers/scripts/save_oracle_bitnet.py`: walk every module whose class name is `AutoBitLinear` and rewrite the weight in place via `mod.weight.data = mod.weight.data.view(torch.int8).to(torch.bfloat16)`. Viewing the U8 buffer as I8 reinterprets `255` as `-1`, recovering `{-1, 0, +1}`. 210 BitLinears patched on the 2B-4T model (30 layers × 7 = 5 attn projections + 2 MLP projections). Drop the workaround once the upstream bug fix lands (file an issue against `huggingface/transformers` if not already tracked). Also: HF's BitNet quantizer's `validate_environment` raises `ImportError` without `accelerate` — `uv add accelerate` in `packages/pytorch`.

### Idris-side `Compatible` admissibility doesn't track HF dtype storage quirks

The Idris-side `Compatible ex dt` typeclass admits storage on a backend (e.g. `Compatible (TorchExecutor TMps) F32`). What it does NOT track is whether the on-disk HF checkpoint encodes a tensor in some adapter-specific way that needs custom unmarshalling — the BitNet case (uint8 storage of packed ternary, JSON header reporting `U8` but Idris's `loadModel` expecting `Ternary`) is one example. The `safetensors_read_raw_bytes` keystone is the escape hatch: it returns raw bytes, and the per-architecture adapter (e.g. `Transformers.BitNet.loadHfTernaryWeight`) feeds them through whatever decoder fits. If you hit a future HF model whose on-disk dtype differs from what idris-ml wants in memory, look for an existing `tCreate*FromHfPacked*` helper or add one — never try to coerce the standard `param_load*` path; it refuses dtype mismatches by design.

### HF transformers ships two BitLinear classes with different post-quant algebra

`packages/pytorch/.venv/.../transformers/integrations/bitnet.py` has two `nn.Linear`-replacement classes, both named with "BitLinear" prefixes but with subtly different forward algebra:

- **`BitLinear`** (line 124-208, the older one): `output = F.linear(input_quant.to(dtype), w_quant); output = output / (input_scale * weight_scale)`. The dequant DIVIDES by `weight_scale` on int8-quantised inputs.
- **`AutoBitLinear`** (line 257-312, the newer one): `output = F.linear(ActQuant.apply(input), weight); output = output * self.weight_scale`. The dequant MULTIPLIES by `weight_scale` on ActQuant-dequantised inputs.

The two formulas give different results — they differ by a factor of `weight_scale²` per BitLinear call. The model `microsoft/bitnet-b1.58-2B-4T` uses `AutoBitLinear` (verifiable via `type(mod).__name__ == "AutoBitLinear"` after load). Our C-side `tensor_bitlinear_fwd_hf_quant` initially matched the older `BitLinear`'s divide-by-w_scale algebra — fine in isolation but wrong against the on-disk weights, which are scaled assuming the `AutoBitLinear` interpretation. Pre-fix: idris-side logits had ~0.22× the oracle magnitude and `runGenerate("The capital of France is")` decoded as `" the, the, the"` instead of `" Paris"`. Post-fix (commit `491b98c`, three-line edit per backend kernel): logits Pearson 0.9988, top-5 indices match exactly, argmax matches, output decodes `" Paris."`. When porting a new HF quantization-aware model, ALWAYS check which BitLinear class the model uses (`type(mod).__name__`) before transcribing the forward — the class name disambiguates the algebra.

### Roundtrip-gate tolerance for BF16-storage LMs: per-element noise vs argmax-match

The HF transformers `microsoft/bitnet-b1.58-2B-4T` model stores all weights in BF16. After loading + a 30-layer forward, individual logit values accumulate BF16 round-off to ~0.7 max-abs-diff (per-element relative ~5%) vs an F64 Idris-side reference. A 1e-1 max-abs-diff tolerance is structurally infeasible — the noise floor is wider. Idris-side runs at F64 give SHARPER numerics than the BF16 oracle, not blurrier, so tightening Idris precision doesn't help. `make test-e2e-bitnet-roundtrip` gates on `tol=1.0 + --argmax-match` (in `packages/idris-transformers/scripts/compare_inference.py`); the value tolerance is honest about BF16 noise; the argmax-match assertion catches the actual semantic regression class. Tip when wiring a new BF16-storage adapter's gate: start by *measuring* the noise floor — run the kernel-correct forward, get a max-abs-diff number — then set the tolerance just above that, with `--argmax-match` as the meaningful correctness signal.

### Tied embeddings (`tie_word_embeddings=true`) — the LM head is NOT on disk

Several modern LMs (Llama-3.2, BitNet b1.58, Pythia, …) ship with `tie_word_embeddings=true` in `config.json` — the embedding tensor IS the LM-head projection matrix, and there is no separate `lm_head.weight` in the safetensors file. Naively expecting the LM head as a separate param ends in either a missing-key error (if you `param_load` it) or silent garbage output (if your adapter has a parallel `BitNetLmHead` record initialised to zeros). The `3f9ea6e` BitNet fix shows the pattern: drop the LM-head record + field + param-name; let `hfBitnetForwardLm` project against `model.embedTokens.weight` directly. When wiring a new HF adapter, always `grep '"lm_head"'` against the actual `model.safetensors.index.json` (or the file's JSON header) — the `config.py` defaults can lie, and the on-disk shape catalogue is the source of truth.

### Every torch backend tensor creator must honour `g_torch_target_device`

The streamed-creation path (`tensor_create_*_streamed` → `tensor_create_*_{f32,f64}` in `backend_torch/core/lifecycle/create.cpp`) routes new tensors to `g_torch_target_device` — the process-wide pin set at dylib load from `TORCH_DEVICE`. Any *new* tensor creator that calls `torch::empty` / `torch::zeros` / `torch::from_blob` *without* honouring this global silently lands on CPU regardless of `TORCH_DEVICE=mps|cuda`. When the activation tensors land correctly on MPS but the new tensor stays on CPU, the next op that consumes both crashes with `c10::Error: Expected <something>.is_mps() to be true, but got false` (e.g. `addmv_out_mps_impl`). The bitlinear backend had this exact bug — `tensor_create_ternary_packed_2d` + `tensor_create_ternary_from_hf_packed_2d` left the int8 W on CPU, and the make-path BitNet inference run aborted mid-forward on `at::matmul(W_cast, x)`. Fix template: build the buffer on CPU (per-byte loops are fast there), then `if (g_torch_target_device.type() != c10::DeviceType::CPU) { t = t.to(g_torch_target_device); }` before `from_tensor_persistent`. Direct-shell runs without `TORCH_DEVICE` set won't show the bug — the global stays at `at::kCPU` and everything lands on CPU; the gate is `BACKEND=torch TORCH_DEVICE=mps make example-<your-new-op>` or equivalent. (Also: the standard `param_load` path goes through the dtype-streamed creators, so it Just Works — this gotcha only bites bespoke creators that exist outside that pipeline, like the packed-ternary ABI for BitNet weights.)

### Inference-only forwards over many parameter-rich layers must `withNoGrad` on MPS

Each `tensor_bitlinear_fwd_hf_quant` call casts a `[out, in]` int8 weight to float, which materialises a fresh `[out, in]` float tensor on the device. With autograd on, libtorch keeps each of those alive for backward — for the 2B-4T BitNet config (30 layers × 7 BitLinears) that's ~8 GB of dead intermediates on top of the model params, busting MPS's 18 GB watermark with `MPS backend out of memory`. Wrap the example forward in `withNoGradKeep` so each cast tensor drops at matmul return; the resulting logits tensor needs the `Keep` variant because it's created inside the bracket and must survive the exit-drain. The Llama and BERT inference examples don't need this because their weights are already F32 (no per-layer cast intermediate). The pattern generalises: any inference forward whose layers materialise per-layer float intermediates from a smaller-dtype param storage needs the bracket. (The BitNet example has since moved to a `{g=NoGrad}` model type — tape-free by construction, so no runtime bracket; `withNoGradKeep` remains the tool when a `WithGrad` model must run such a forward.)

### Multi-step inference loops on torch-cpu still need `withNoGrad` (same root cause, different watermark)

The `withNoGradKeep` story above was about MPS's 18 GB watermark. On torch-cpu (16 GB RAM), a SINGLE forward fits — but a multi-step greedy decode loop OOMs the kernel after 3–5 forwards. Same root cause (210 per-BitLinear float dequant intermediates × N forward steps × the autograd graph keeping each alive), different victim (Linux kernel OOM killer issuing SIGKILL instead of libtorch's MPS allocator throwing). Wrap the per-step forward in `withNoGrad` (NOT `Keep` — the step's return type is `Maybe (Fin VocabSize)`, no `Tensor` needs to survive the bracket exit). `BitNetInference.idr`'s `genOneStep` used this pattern until the model moved to a `{g=NoGrad}` type (no tape means the dequants are never retained, so the bracket became unnecessary — see the comment in its decode loop). Without one or the other, the example exits with `Killed: 9` after the 3rd or 4th token on 16 GB.

### `applyBitLinearHf2d` row-loop lambdas — lift to top-level when surrounding function has heavy constraints

`applyBitLinearHf2d` originally had two `let`-bound functions (`processRow` + `foldRows`) inside its `ioRerun` body. They closed over the constraint-rich outer scope (the executor training/quant constraints — today's `UserExecutorTraining ex` / `UserExecutorQuant ex` — plus `Compatible ex dt` and the `BitLinearHf i o ex dt g` record), so every reference inside the lambda body re-instantiated those constraints. At BitNet 2B-4T's 210 call sites of `applyBitLinearHf2d` (and 480 sites of `applyRmsNorm2d` with the same pattern), that's a lot of constraint-resolution work — and was a meaningful contributor to the 26-min elaboration of `Example/BitNetInference.idr`. The refactor (`3b23ffa`) lifts each row-loop pair to top-level helpers taking all dependencies as plain `AnyPtr` / `Int` / `Double` args. The helpers elaborate ONCE at module compile, not per call site. Effect: torch-cpu example rebuild dropped from ~26 min to ~22 min (modest but real). Two traps when doing this kind of lift: (i) **picking the right interface for the constraint** — `primNarrow` / `primCat2` / `primReshape*` / `primSum` are on `UserExecutorLinear`, not `UserExecutorCore` (interface hierarchy in `Ml/Executor/Core/Compute.idr`); the first attempt got it wrong and Idris emitted `Can't find an implementation for UserDeviceLinear d` (pre-rename spelling, captured verbatim) on every `prim*` call site. (ii) **threading the erased `{0 ex : Executor}` through recursive calls** — even though `ex` is erased, the recursive call body needs an explicit `{ex}` so the elaborator's instance search has a name to bind. Without it: `Can't find an implementation for UserDeviceLinear ?d` at the recursive call site.

### `Example/BitNetInference.idr` elaboration takes 22-26 min on torch-cpu

Cold (or near-cold) builds of `Example/BitNetInference.idr` take **22 minutes** post-`3b23ffa` refactor; **26 minutes** pre-refactor. The Llama-equivalent (`Example/LlamaInference.idr` with the same `genOneStep` / `genLoop` / `runGenerate` pattern) takes 5-7 min on the same machine. The 3-4× gap reflects BitNet's heavier elaboration surface: (a) one extra typeclass constraint (`UserExecutorQuant ex`) per `hfBitnetForwardLm` call site; (b) `BitLinearHf.weightT : Tensor [o, i] ex Ternary NoGrad` triggering `LosslessTo Ternary dt` / `UpcastableTo Ternary dt` resolution at every BitLinear use (210 sites for the 2B-4T config); (c) the `applyBitLinearHf2d` body being 25+ lines with multiple FFI calls vs Llama's 2-line `applyLinear2d`. Idris emits zero output during the elaboration — silently appearing to hang. Two earlier attempts to add `genOneStep` / `genLoop` / `runGenerate` to the example were killed at the 45-min and 29-min marks under the assumption that the silence was a true hang; the third attempt (commit `2ae8e15`) was left to run and completed in 22-26 min. Lesson: if a future BitNet-style adapter takes >15 min in `idris2` with no output, give it up to 45 min before assuming a real bug. The `genOneStep` / `genLoop` / `runGenerate` pattern works; it's just slow to elaborate. A potential bigger win is captured on the `idris-transformers` adapter DRY-up TODO row (share the inference scaffolding so it elaborates once, not per adapter).

### An unstamped CI ttc-cache restore wedges permanently (idris-fmt, 2026-07-30)

CI's ttc cache (`packages/*/build`, restored by `.github/actions/setup-idris-ml`) is only sound because two steps cooperate: `git restore-mtime` back-dates every source to its last-touching commit's date so unchanged modules stay older than the cached `.ttc`, and "Reconcile source mtimes" then `touch`es whatever changed between the restored tree's stamp (`build/.cache-commit`) and HEAD. Miss the second half and the first half is actively harmful — a back-dated source looks older than a stale `.ttc` built from an earlier version of itself, so idris2 keeps the stale one.

That is what happened to `packages/idris-fmt/build`: a tree restored without a `.cache-commit` hit the old `exit 0` ("cold or pre-v4 tree — nothing to reconcile") path, so `Format/Render.ttc` predating `377ed205`'s `formatWith` / `isFormattedWith` survived. `Main.idr` (which did rebuild) then failed with `Undefined name isFormattedWith` — the tell is a build log that numbers only the modules it rebuilt (`1/7: Building Format.Ipkg`, `7/7: Building Main`) and silently skips the rest. The state is self-sustaining: every failed run re-saved the same poisoned tree under a fresh `<sha>` stamp, so the reconcile step had nothing to touch on the next run. It stayed red across three CI runs (2026-07-26, 07-27, 07-30).

Two fixes, both needed. A missing `.cache-commit` now forces a full rebuild rather than trusting the tree (cold trees have no `.ttc` to skip, so it costs nothing there). And clearing an already-wedged tree needs the cache-key version bump the restore step documents — `v4` → `v5` — since the poisoned entries have a valid stamp and will otherwise be trusted forever.

## C Tape Backend (backend_tape.c)

These gotchas apply to the C tape backend (`BACKEND=tape`), which implements `backend.h` with a flat Wengert list in C.

### `tensor_select` rank-0 identity

`binop_elementwise` produces scalars (rank 0, numel=1) when both inputs have numel==1. If `tensorToScalars` then calls `tensor_select` on the rank-0 result, it must return the tensor itself (identity) to preserve the tape entry. The fallback path (`make_scalar(t->data[index], t->requires_grad)`) creates a copy with NO tape entry, breaking the gradient chain. Affected: any layer with output size 1 (e.g., LSTM example's Linear<1:1>).

### Arena vs calloc for view tensors

`tensor_select` (rank-1 and rank-2) creates view Tensor structs. Use `arena_alloc` (freed on tape reset) not `calloc` (never freed). Each `tensorToScalars(n)` call creates n view tensors; over thousands of epochs this leaks GBs. Exception: `tensor_view_1d`/`tensor_view_2d` are called once in `nameLayer` and must persist — keep as `calloc`.

### Optimizer per-element buffers

RMSprop/Adam velocity and momentum buffers must be sized by total parameter ELEMENTS, not total parameter count. A [400,29] weight matrix needs 11,600 velocity slots, not 1. Index via `param_element_offset(i) + j`. SGD is unaffected (no buffers).

### Fused ops require backward rules — and prefer not to add them at all

Any fused C operation that sets `requires_grad=1` on its output MUST also append tape entries and implement backward cases. Without a backward rule, the gradient chain breaks silently — the op's result gets gradient but it's never propagated to inputs.

The corollary: **don't add architecture-specific fused C ops in the first place.** A `tensor_*` op should be something a PyTorch user would expect at the FFI surface (`F.cosine_similarity`, `nn.LSTMCell`, etc.). Per-paper fusions like NTM's read-head pipeline belong in Idris, composed from primitives. The previous `tensor_ntm_read_head` / `tensor_ntm_interp_write` fusion was rolled back; NTM now composes its addressing in `Nn/Ntm.idr` like DNC always did.

### NTM state is not a parameter

NTM memory, readAddr, writeAddr, readOutput are per-sequence state, NOT learned parameters. Do NOT register them with `prim__paramRegister` — the optimizer will corrupt them with gradient updates. Use `tensor_create_state_2d`/`tensor_create_state_1d` (persistent, `requires_grad=0`, no param registration). The decomposed addressing primitives still propagate gradients to the key, beta, g, gamma, shift inputs (which DO come from FC layers with `requires_grad=1`).

### `tensor_matmul` vector-matrix backward

`tensor_matmul` for [n]×[n,m] → [m] needs `OP_VECMAT` (not `OP_DOT`). The DOT backward only reads `grad[0]`, which is wrong for vector results. The VECMAT backward: `d_a[i] = Σ_j grad[j]*b[i,j]`, `d_b[i,j] = grad[j]*a[i]`.

### Arena never frees chunks

`arena_reset()` resets `.used` pointers but never frees chunks. Memory grows to accommodate the peak forward+backward pass, then stabilizes. For NTM with n=128, the peak is ~8MB (6 chunks). This is by design (avoids realloc invalidation) but means RSS never decreases within a run.

### `tape_reset` must call `arena_reset`

The arena holds all intermediate tensors from the forward+backward pass. `tape_reset()` must call `arena_reset()` to reclaim this memory. Without it, the arena grows by ~1.7MB/epoch indefinitely (the original bug that caused 8.5GB memory usage).

Additionally, `tape_reset` must free: (1) OP_STACK `inputs` arrays (heap-allocated `Tensor**`), and (2) grad arrays on non-persistent tensors (heap-allocated by `ensure_grad` during backward, leaked when arena tensors are reused).

### `fromDouble` persistent scalar leak

`tensor_create_scalar(value, 0)` must heap-allocate (persistent) because Idris may cache `fromDouble` results in Variables across epochs (e.g., `let data = map fromDouble ...` evaluated once, reused). Arena allocation would cause use-after-free when `arena_reset` runs between epochs. The tradeoff: ~56 bytes leaked per `fromDouble` call. For NTM training with fresh data each epoch, this is ~15KB/epoch. Over 50k epochs: ~750MB. A proper fix requires either Idris-level finalizers or an explicit ephemeral tensor pool.

### `toDoubleLayer` must use tensor handles for learned weights

After training with `NativeOptimizer`, the optimizer mutates param tensor data in-place. The scalar Variable `.value` fields are stale (from initial forward pass). `toDoubleLayer` must read from tensor handles (via `buildDoubleMatrix`/`buildDoubleVector` using `prim__item2d`/`prim__item1d`) for learned weights. Exception: non-learnable state (NTM memory, addressing) can use `map value` since those retain initial values.

## MLX Backend (backend_mlx.cpp)

### `tensor_item` BF16/F16 readback — `item<float>()` mis-sizes 2-byte storage

mlx scalar storage is `bfloat16_t` / `float16_t` (2 bytes), not `float`
(4 bytes). The pre-2026-05-31 `tensor_item_mlx_streamed` branched
`f64 → item<double>()`, *default → `item<float>()`* — which on BF16
storage read 16 useful bits + 16 bits of adjacent buffer slot as if
it were a 32-bit float, returning denormal-range garbage like
`2.3e-41` for an actual `1.1` BF16 scalar. The Supervised example on
`MLX_DTYPE=BF16` exhibited this as "loss=2.3e-41 from epoch 1"
(initial random weights, no training yet) — looked like total BF16
training failure but the math was correct; just `tensor_item` lying.
Fix in `core/lifecycle/item.cpp`: explicit branches for
`mx::bfloat16` and `mx::float16` reading via the matching
`item<bfloat16_t>()` / `item<float16_t>()`. Lesson: when adding a
storage dtype, audit every per-element reader for the right-sized
`item<T>()` / `data<T>()` template instantiation; the default arm is
not safe for 2-byte types.

### Tensor lifetime: tape vs non-tape

All `Tensor*` objects self-register in `all_tensors` via the constructor. `tape_reset()` frees non-persistent ones. Unlike the tape backend's arena (which bulk-frees by resetting a pointer), MLX individually `delete`s each tensor. This means:

- **Ephemeral data tensors** (from `tensor_create` with `requires_grad=0`): NOT on the tape, but still tracked in `all_tensors`. Freed at `tape_reset()`.
- **Persistent tensors** (params via `param_register`, state via `tensor_create_state_*`, views via `tensor_view_*`): Marked `persistent=1`, survive `tape_reset()`.
- **TensorPair structs**: Tracked in `all_pairs`, freed at `tape_reset()`.

Without this tracking, non-tape tensors (every `bulkToTensor` call, BCE constants, zero tensors) would leak ~250 objects per NTM epoch × 50K epochs = 2-4GB.

### State tensors must be persistent

`tensor_create_state_1d`/`_2d` must set `persistent=1`. Without it, NTM memory matrix, addressing weights, and read output tensors are freed at the first `tape_reset()`, causing use-after-free. The tape backend uses separate `calloc` with `persistent=1`; torch uses `from_tensor_persistent()`.

### Broadcasting gradient reduction

Binary op backwards (ADD, SUB, MUL, DIV, POW) must call `reduce_grad()` to sum gradients over broadcast-expanded dimensions. Without this, scalar × vector operations (e.g., `g * content_weights` in NTM interpolation) produce vector-shaped gradients for scalar parameters, corrupting the autograd chain.

### RMSprop optimizer must be implemented

`optimizer_step` must have a `case 1:` for RMSprop. Without it, `optimizer_step` falls through to `default: break;` (no-op) and weights are never updated. This silently affects any example using `nativeRmsprop` (NTM Copy, NTM Recall). SGD (case 0) and Adam (case 2) were implemented first; RMSprop was missing until the bug was caught.

### Conv1d circular d_kernel backward shift sign

`OP_CONV1D_CIRC` d_kernel backward must use `shift = j - half_k` (matching forward indexing), not `shift = half_k - j`. The forward computes `result[i] = sum_j(input[(i - half_k + j) % n] * kernel[j])`, so the backward needs `d_kernel[j] = sum_i(grad[i] * input[(i - half_k + j) % n])`. The inverted shift corrupts shift kernel gradients, preventing the NTM from learning memory addressing order.

### Fused OP_NORMALIZE for attention normalization

The attention weight normalization `focused = powered / sum(powered)` must use a fused `OP_NORMALIZE` op, not separate `div + sum + add` ops. The decomposed backward computes `d/d(numerator) = grad/denom` and `d/d(denominator) = -grad*numer/denom²` separately — these are huge values that nearly cancel. With peaked attention (near-converged NTM), catastrophic cancellation produces NaN. The fused formula `d_a[i] = (d_r[i] - dot(d_r, r)) / (sum(a) + eps)` avoids this.

### `mx::transpose` requires explicit axes

`mx::transpose(x)` with no axis argument reverses ALL dimensions — it does NOT swap the last two like PyTorch/NumPy. For a 2D matrix, this gives the wrong result. Use `mx::transpose(x, {1, 0})` for 2D, `mx::transpose(x, {0, 2, 1})` for batched 3D. This bug was the root cause of wrong MM backward gradients, broken NTM read head addressing, and incorrect transpose test values.

### `mx::array(double)` defaults to float32

`mx::array(3.0)` creates a float32 scalar, not float64. Reading it back with `item<double>()` returns 0.0 (reinterpreting float32 bits as float64). Always use `mx::array(value, mx::float64)` for double-precision scalars. This caused `tensor_create_scalar` to produce zero-valued tensors.

### Metal float32 transcendentals

MLX's Metal GPU computes `exp`, `sigmoid`, `tanh`, etc. in float32 even when the input array is float64. Expect ~1e-6 precision for these ops, not 1e-10. Test tolerances for transcendental functions should be 1e-5 or wider on MLX.

### Non-smooth `softplus` stable form gives wrong subgradient at x=0

`tensor_softplus` uses the numerically stable form `max(0,x) + log(1 + exp(-|x|))` to avoid `log(1+exp(x))` overflowing in float32 for `x > ~88`. The naive form is C^∞ smooth and gives correct `sigmoid(x)` backward via mlx's `vjp` everywhere; the stable form is non-smooth at exactly `x=0` (both `max` and `abs` have subgradient ambiguity). At that boundary point mlx's `vjp` picks the 0 subgradient for each → `d_softplus(0)` returns 0 instead of the expected `sigmoid(0) = 0.5`. All non-boundary inputs (|x| > 0 by even a float ulp) get the correct derivative. The permanent fix (commit `46e57ad`): keep the stable composite in the forward but register a custom replay closure that reconstructs the **smooth** form `log(1 + exp(x))` (differentiable everywhere, vjp = `sigmoid(x)`).

`tensor_bce_with_logits` had the **same** kink (its stable form is `max(p,0) - p*y + log(1+exp(-|p|))`, with the `max`/`abs` non-smoothness at `p=0`); the decomposed-primitive path gave `d/dp = -1.0` at the kink instead of `sigmoid(0)-y = -0.5`. Fixed identically: one `OP_BCE_WITH_LOGITS` tape entry whose replay uses the smooth `mean(log(1+exp(p)) - p*y)`, so its vjp gives `(sigmoid(p)-y)/n` everywhere. Tape (closed form) and torch (libtorch fused) already agreed; this aligns mlx at the kink. See `backend_mlx/nn/loss/bce_with_logits.cpp` and the `backward_at_kink` probe in `test_bce_with_logits.c`.

### Non-contiguous views and `data<T>()`

`mx::transpose` and similar ops return views with swapped strides. The raw `data<double>()` pointer still points to the original contiguous memory layout. Index arithmetic like `data[row * cols + col]` produces wrong results on transposed views. Use `mx::flatten` to force a contiguous copy first, or use MLX's indexing API.

### Lazy eval use-after-free in `tape_reset`

`tape_reset()` must call `mx::eval()` on ALL tensors before deleting any non-persistent ones. MLX array operations are lazy — `mx::add(a, b)` captures references to `a` and `b`, not copies. If `a` is deleted by `tape_reset` while a surviving tensor's lazy graph still references `a->data`, the next `mx::eval` hits a dangling pointer. The fix: batch-eval all tensor data and grads before the delete loop.

### NTM convergence comparison

MLX NTM (post-`tensor_linear` bias-on-tape fix and 2026-05-08 NTM model alignment) converges on `ntm-copy` to acc_short=0.994, acc_full=0.999 at epoch 8200 with the standard ES gate (seed=42, batch=1). Comparable to PyTorch ref's 100%/100% at ~4600 epochs. The aligned model is highly seed-sensitive at moderate budgets — see "NTM-Copy convergence is highly seed-sensitive at 5K epochs" in the NTM-Specific section.

### Replay-based VJP: every dependency must be on the tape

The MLX backend computes gradients by replaying the forward tape inside a closure passed to `mx::vjp`. The replay reconstructs each tensor's value from its tape op's `arg1`/`arg2`/meta — it does NOT use the result tensor's `data` field. Any forward op that mutates `data` after a sub-step (e.g. `result = mx::add(result, bias->data)` after the matmul) but doesn't record the dependency on the tape will produce a replay value that differs from the actual forward, and the missing input gets zero gradient (the VJP can't see a dependency that isn't in the closure).

**The bug this caught**: `tensor_linear(W, x, bias)` was recording only `OP_MV(W, x)` but adding the bias to `result.data` directly. When `tlinear` chained (one `tlinear`'s output passed as the next `tlinear`'s bias arg, e.g. `tlinear rwT h (tlinear iwT input bT)` in the LSTM combined-gates expression), the replay computed `pool[outer] = rw @ h` only — the entire inner branch (`iw`, `input`, `b`) had no path to the loss in the VJP. Gradients for every parameter on the inner branch (LSTM `iw`/`rw`/`b`, every NTM FC weight/bias in chained-FC settings) collapsed to exactly zero, and mlx training stalled at the random-baseline loss for the aligned NTM-Copy model.

**Fix**: decompose `tensor_linear` into `tensor_mv` + `tensor_add` when a bias is provided, so each dependency lands on the tape. Two tape entries instead of one is the small per-call cost; correctness requires every input read by the forward to be reachable from the tape.

**Diagnosing this class of bug**: the `DEBUG_PARAM_GRADS` env-var hook in `optimizer_step` (mirrors the one in `backend_tape.c`) dumps per-param grad L2 norm at the first optimizer step. Any `requires_grad=1` param with `grad_l2=0` is the smoking gun — that param is in the registry but has no path to the loss in the replay graph.

### Softplus must use the numerically stable form in float32

`softplus(x) = log(1 + exp(x))` overflows in float32 for x > ~88 (where `exp(x) > 3.4e38`). Use the stable form `softplus(x) = max(0, x) + log(1 + exp(-|x|))` instead — it gives the same answer everywhere, reduces to `x` for large positive x and to `exp(x)` for large negative x, and never overflows.

The bug this caught: NTM content addressing computes `betaT = softplus(scalar)` for the sharpening factor, then `softmax(betaT * cos_sim)`. With the naive softplus, once the controller drove `scalar` past ~88 (mid-training, model already at 94% accuracy), `betaT` jumped to `+inf`, the multiply produced `±inf` softmax inputs, and the whole content-addressing path NaN'd the loss in a single epoch. Tape uses a branch-on-magnitude form; torch uses `torch::softplus` (stable). Only mlx had the naive form.

**Diagnosing it**: `DEBUG_NAN_TRAP=1` in `tensor_backward` walks the forward tape on first appearance of NaN/Inf in any param grad, prints the first NaN-producing op and its args' value ranges. Found this one in one shot: `first NaN at tape[2165] op=SOFTMAX_2D` with arg1 (a MUL output) range `[-inf, +inf]`.

### nixpkgs `python3Packages.mlx` is CPU-only — use pip mlx for Metal

The nixpkgs derivation hardcodes `MLX_BUILD_METAL=false`. From `pkgs/development/python-modules/mlx/default.nix`:

> NOTE The `metal` command-line utility used to build the Metal kernels is not open-source. To build mlx with Metal support in Nix, you'd need to use one of the sandbox escape hatches which let you interact with a native install of Xcode, such as `composeXcodeWrapper`.

Symptoms when you forget: setting `MLX_DEVICE=gpu` on a nix-mlx build hits `libc++abi: terminating due to uncaught exception of type std::invalid_argument: [set_default_device] Cannot set gpu device without gpu backend` at startup. `otool -L libmlx.dylib` on the nix package shows no Metal framework linkage; `mx::is_available(gpu)` returns 0 even when the host (Apple Silicon) and the guest (Tart VM on Apple Virtualization Framework) both can see Metal.

The pip `mlx` package automatically pulls in `mlx-metal` (a 150 MB `mlx.metallib` of precompiled shaders) and links `Metal.framework` / `QuartzCore` / `Foundation` into `libmlx.dylib`. Setup for this project:

```sh
uv venv .venv-mlx
source .venv-mlx/bin/activate
uv pip install mlx
# Then rebuild backend_mlx.cpp against this site-packages dir:
make BACKEND=mlx MLX_SITE=$VIRTUAL_ENV/lib/python3.13/site-packages/mlx backend
```

The Makefile's auto-detect logic uses `python3 -c "import mlx"` to find a site-packages dir with an `include/`, so activating the venv before `make` makes detection just work.

### `MLX_DEVICE=gpu` is usually a perf loss at idris-ml example scales

Counter-intuitive but well-evidenced (2026-05-11 Job 3 sweep): switching mlx to Metal GPU made **every** example we tested *slower* than mlx CPU stream — by 3-12×:

| Cell | mlx CPU ms/ep | mlx GPU ms/ep | slowdown |
|---|---:|---:|---:|
| supervised | 1 | 11 | 11× |
| rnn | 11 | 114 | 10× |
| lstm | 13 | 156 | 12× |
| gru | 15 | 145 | 10× |
| transformer | 33 | 111 | 3× |
| mnist (ms/ep) | 22 800 | 112 800 | 5× |
| dnc-copy | 30 | 269 | 9× |

Why: per-prim Metal kernel-launch overhead dominates at these tensor sizes. The training loops here are dozens of small ops (matmuls on <100-element tensors, scalar mults, softplus, sigmoid). Each `tensor_*` call dispatches a Metal kernel, and at this granularity the launch cost dwarfs the actual compute. The replay-VJP closure compounds it — every backward call rebuilds and re-dispatches the same kernel chain. Under Tart's paravirt-graphics layer the per-dispatch latency is probably worse than bare metal too. **Convergence remains numerically clean** on GPU; it's a pure throughput issue.

The default in `backend_mlx.cpp::mlx_backend_init` is CPU for this reason — leave it. `MLX_DEVICE=gpu` is reserved for workloads where per-op compute exceeds kernel-launch latency: large batched conv/attention on bigger images, transformer training with larger H/sequence-length, or anything where a single kernel does ≥1ms of work. None of the current examples qualify.

The lever that would unlock GPU here is `mx::compile()` — mlx's JIT API that compiles a multi-op function once and replays it as a single fused kernel. We don't use it (we go through `mx::vjp` which builds a closure but doesn't compile it). Wiring `mx::compile` into the replay path is the open question for Phase B of Job 3.

### `MLX_COMPILE=1` env var — opt-in `mx::compile` path

Set `MLX_COMPILE=1` to route `tensor_backward` through `mx::compile`
(then `mx::vjp` on the compiled function). Default is off.

On CPU: typically 8-30% faster on fixed-architecture training loops
(supervised, lstm, rnn, gru, transformer, mnist). On GPU: roughly
breaks even at our current example scales (the kernel-launch wall
dominates) — wins only materialize on bigger workloads.

Correctness: bit-identical loss on most examples; ULP-level drift
on mnist because compile reorders Conv2D backward fp accumulation
(within float32 noise — convergence accuracy unchanged).

Caveats:
- Forward closure now takes `[params..., constants...]` as explicit
  inputs (rather than capturing constants). Per-batch values like X
  and y are passed through, not baked into the compiled graph.
- mlx's own `MLX_DISABLE_COMPILE` env var globally no-ops compile
  even when `MLX_COMPILE=1`. Use for A/B if needed.
- For workloads with variable shapes per call (NTM-copy `maxLen`),
  mlx recompiles on shape change — expect higher overhead.

Full empirical table: `docs/develop/mlx-survey.md` "Empirical findings".

### Paravirt-GPU hang: every kernel fails until VM reboot

When developing on a virtualised macOS (Tart, UTM, anything backed by
`AppleParavirtGPUMetalIOGPUFamily`), a single mlx-gpu kernel that
overruns the host watchdog wedges the paravirt GPU driver. Once
wedged, every subsequent `MTLComputePipelineState` creation fails —
including for processes that didn't trigger the hang. mlx reports
`[metal::Device] Unable to load kernel <name> / Compilation failed`;
PyTorch MPS reports `Failed to created pipeline state object, Error
Domain=CompilerError Code=2 "Compilation failed"`.

The error message points at "compilation," but the metallib is fine,
the device handle stays valid, and `MTLCompilerService` is healthy
and serving other processes. **The failure is below user space.**

Diagnosis one-liner — confirm it's the paravirt hang rather than a
real code regression before debugging further:

```bash
cd packages/pytorch && uv run python -c \
  "import mlx.core as mx; mx.negative(mx.array([1.0]), stream=mx.gpu)" 2>&1
/usr/bin/log show --process python3.12 --last 5m \
  | grep -iE 'GPU Hang|Paravirt|kIOGPUCommandBuffer'
```

If the log shows
`Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)`
or `AppleParavirtComputePipelineState: Failed to get compute pipeline
state info`, the GPU is wedged.

Recovery: **reboot the VM.** `mx.clear_cache()`, restarting Python,
kicking WindowServer don't reach the driver state — they're all
user-space. From inside the VM: `sudo reboot`. From the Tart host:
`tart stop <vm> && tart run <vm>`.

After reboot, the mlx-gpu baseline returns (3-12× slower than CPU
stream at this codebase's example scales, per
the mlx survey).

Trigger pattern observed 2026-05-18: rnn / lstm / gru / transformer
mlx-gpu sweeps completed cleanly; the hang fired during an
`example-ntm-copy` mlx-gpu run. Likely cause is a long-running kernel
in NTM's cosine-similarity / softmax inner loop overrunning the
paravirt watchdog. Bare-metal Apple Silicon (no paravirt layer)
shouldn't hit this, but in a VM the watchdog is shorter than the
typical mlx kernel needs for these workloads.

The footprint downstream: silent perf-script anomalies. Once mlx-gpu
binaries abort, `scripts/perf-sweep.sh` (post-commit `7faca59`)
correctly marks the cell as `crashed`; earlier versions silently
billed the time-to-abort as the per-epoch measurement. If a perf-log
row's `ratio` looks impossibly good for an mlx-gpu cell, check
`notes` and the surrounding rows for the abort signature.

## Torch Backend (backend_torch.cpp)

### `at::scaled_dot_product_attention(is_causal=True)` math-impl doesn't honour lower-right alignment under asymmetric Q/KV

PyTorch docs promise that under `is_causal=True` with asymmetric
`q_seq != kv_seq`, the mask aligns to the lower-right corner of the
`[q_seq, kv_seq]` grid — query position `i` sees K positions
`[0 .. kv_seq - q_seq + i]`. That's exactly the cache-aware decode
semantics (Q is a single new token, KV is the cached history + the
new token's KV).

The optimized impls (flash, memory-efficient) honour this. The
**math impl does not** — it applies `.tril(diagonal=0)` to a
`[q_seq, kv_seq]` mask with no offset, collapsing the visible
region to just `j=0` for any `q_seq < kv_seq`. Torch-cpu F64 uses
the math impl by default, so cache-aware decode on torch-cpu F64
produces wrong tokens from the first decode step onward.

Symptom observed 2026-06-04 on `test-e2e-llama-generate-roundtrip`:
seed step (symmetric Q.seq == KV.seq) matches HF oracle exactly,
first decode step (Q.seq=1, KV.seq=7) diverges at position 7
producing token 7461 instead of oracle's 13. Subsequent tokens
degenerate (the model losing context because Q[6] was only
attending to K[0]).

**Fix**: in `tensor_sdpa_2d`, when `(isCausal && q_seq != kv_seq)`,
build an explicit `[q_seq, kv_seq]` additive mask (-inf above the
lower-right diagonal, 0 at and below) and pass via `attn_mask`;
disable `is_causal` so the kernel doesn't double-mask. Symmetric
case (prefill / training) keeps `is_causal=True` and the optimized
kernel selection. See `packages/backends/backend_torch/nn/attention/scaled_dot_product_attention.cpp`
and commit `5a55c930`.

Same fix applied defensively to mlx (`mx::fast::scaled_dot_product_attention`
makes the same lower-right promise; newer kernels probably honour
it but older installs may not). Tape's `build_causal_mask` was
already constructed with the right offset from the cache-aware
work's initial Phase C.


### View tensors must be persistent

`tensor_view_2d`/`tensor_view_1d` must use `from_tensor_persistent()`, not `from_tensor()`. Views are created once at `nameLayer` time and referenced by scalar Variables for the lifetime of the model. If tracked as intermediates, `free_intermediates()` frees them after the first epoch, causing crash in `refreshValue` → `prim__item` on stale pointers.

### libtorch MPS rejects F64 at *tensor construction*, not just at op dispatch

The 2026-05-19 device-taxonomy plan originally assumed PyTorch's MPS
backend silently falls back to CPU for ops without MPS kernels — so
admitting `Compatible (TorchExecutor TMps) F64` would let users opt into
"slow but correct" F64 on MPS.

Reality: `tensor.to("mps")` on any F64-dtype tensor errors out:

```
TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS
framework doesn't support float64. Please use float32 instead.
```

The check is inside libtorch's `at::native::to(...)` for MPS targets
— it's not an op-level fallback gate, it's a hard rejection at the
device-bind layer. PyTorch on Apple Silicon is F32-on-MPS, period.

**What this means for the type system**: `Compatible (TorchExecutor TMps)
F64` deliberately does NOT exist (mirrors the `(MlxExecutor MGpu) F64`
rejection). Admitting it would let the type system mint a value the
runtime can't represent.

**What this means for PyTorch refs**: when `--device mps` is selected,
the harness auto-downcasts to F32 via the `get_dtype()` switch in
`torch_ref/training/runner.py`. F64 lanes (CPU / CUDA) keep their
historical precision.

### A parameter must be cast/moved *before* `requires_grad_`, or it's a non-leaf and never trains

`.to(dtype)` (and `.to(device)`) applied to a tensor that already has
`requires_grad=true` is a legitimate *differentiable* op — the result
carries a `grad_fn` (`ToCopyBackward`) and is therefore a **non-leaf**.
A non-leaf's `.grad` is never populated during `backward()`, so the
native optimizer (which reads `param.grad()` out of the registry) sees
a zero gradient and silently no-ops. Training freezes at the init loss
— no error, no warning beyond a one-line "accessing .grad of a non-leaf"
notice that floods stderr.

This bit the F32 param creators: they built an F64 leaf
(`requires_grad_(true)`) and *then* cast to F32 (`torch_cast_to`),
yielding a non-leaf F32 param. The F64 path set `requires_grad` on the
un-cast leaf, so F64 (tape / torch-cpu / CUDA) was unaffected; only the
F32 lanes (torch-mps) froze. Diagnosed 2026-05-20 via the
`example-supervised` torch-mps plateau, and it was *also* the true
cause of the "NTM Abort trap 6" crash the TODO had filed as an "MPS
kernel coverage gap" — with non-leaf params the MPS backward/optimizer
path aborts rather than no-ops.

**Rule (mirrors PyTorch's own `nn.Parameter`)**: a parameter is a leaf,
so finalize its dtype and device on the plain data *first*, then flip on
`requires_grad` last — `Parameter(data.to(dtype).to(device),
requires_grad=True)`. The C helper `make_param_leaf` enforces
cast-before-grad. Don't prohibit casting grad tensors in general (mixed
precision relies on it); the invariant is specific to leaf construction.

### "F64 leaks into the F32 build": prefer the dtype-aware (`dtCreate*`/`dtCastFrom`) creators

On torch-mps the example dtype is F32 (baked into `BuildConfig`), but
several C creators and ops produce or assume **F64** — fine on
torch-cpu/tape (everything is F64) but a hard crash on MPS, which
rejects F64 at construction. Three layers bit us on 2026-05-20:

- **Idris creators**: `primCreateState2d` / `primCreateState1d` etc. are
  F64. Use the dtype-aware `dtCreateState2d {t=ExampleDType} … (deviceStreamTag {ex})`
  / `dtCastFrom {t=ExampleDType} …` instead, which route through
  `RuntimeDType` to pick F32/F64. (matmul-bench, mnist failures.)
- **C ops with hardcoded accumulators**: `tensor_scatter_add` allocated
  its output as `torch::kFloat64`; fixed to inherit `src.options()` so
  the dtype follows the input. (dnc-copy / dnc-recall.) Audit any C op
  that calls `torch::zeros(..., kFloat64)` for the same trap.

Underlying asymmetry worth knowing: the **streamed** torch creators
(`primCreate*Streamed`, used by `dtCreate*`/`tparam`) stay F32-on-CPU —
they do *not* call `prim__toDeviceTorch`. Only the **non-streamed**
creators move to MPS. So the dtype-aware path is safe; crashes happened
only where code escaped to the non-streamed F64 path or mixed an F64
C-op result into the F32 graph. Verified no-op on F64 builds:
tape/torch-cpu results were bit-identical before and after each fix.

### `.contiguous()` on a libtorch op result is never free

`at::Tensor::contiguous()` returns the same tensor when already row-major,
and **a fresh materialised copy** otherwise. A "for safety" `.contiguous()`
on a `narrow` / `expand` / `unbind` / `transpose` result silently forces
a Metal command-buffer submission to copy ~`numel * dtype_size` bytes —
that's tens of MB per call at Llama-3.2-1B scale, ~16K such calls per
8-token forward (attention QKV split × 12K + RoPE table slice × 4K).

Only legitimate use is when downstream code needs row-major byte layout:
`data_ptr<T>()` reads, `safetensors.c` host buffer copies, FFI consumers
that walk doubles by stride-1. Forward-path ops accept strided views just
fine (libtorch's view-on-view chains compose without copies).

Audit pattern: any `.contiguous()` *not* immediately followed by `.cpu()`
+ `.data_ptr<T>()` is suspicious. Three sites bit us — `narrow.cpp:11`,
`expand_mask.cpp:8`, `core/lifecycle/batch.cpp` (`tensor_unbatch`) — all
removed in commit `c6fc7d8`, dropping torch-mps Llama wall 11:45 → 8:43
(~26%). The stale comments at those sites said "make safe for FFI
consumers"; verified no FFI consumer downstream read the masks/views.

### State tensors need atomic cast+migrate on non-F32/F64 dtags (torch-mps)

Sibling to the "parameter must be cast/moved before `requires_grad_`"
gotcha above. Same class of bug, different code path. `make_param_leaf`
in `dtype_dispatch.cpp` does the atomic cast-then-move + `requires_grad_`
for parameters. State tensors (non-grad) went through a *different* code
path — the `default:` arm of `torch_create_state_{1d,2d}_dtag` called
`tensor_cast_dtype_f64` (cast-without-migrate), then inherited CPU
placement on MPS via the F64-fallback policy in `torch_effective_device`.

This was silent on the F32/F64-fast-path arms; bit us only when the new
`TORCH_DTYPE=BF16` opt-in started exercising the `default:` arm for state
tensors on MPS. The Llama forward then crashed with
`Expected all tensors to be on the same device, but found at least two
devices, mps:0 and cpu!` on the first state-vs-param op.

Fix (commit `80a18db`): `make_state_persistent` helper mirroring
`make_param_leaf` (atomic cast + device migrate, sans `requires_grad_`)
+ `cast_and_migrate` for create-1d/2d siblings. Every `default:` arm now
goes through the helper. Audit pattern: any `tensor_cast_dtype_*` or
post-cast `.to(dtype)` in a creator that's not paired with `.to(device)`
in the same step is suspect on MPS for non-F32/F64 dtypes.

### C++ block-comment unclosed by `*/` in prose

The byte sequence `*/` anywhere inside a `/* ... */` block closes the
comment immediately, regardless of context — including inside a list
of dtype names like `(BF16/F16/Int*/Bool)` where the author meant the
`*` as a glob/wildcard marker and `/Bool` to continue the list. The
lexer then walks into what follows as code, producing confusing errors
("`Bool` unknown type name", `unexpected character <U+2014>`) at lines
far from the actual mistake.

Cost: ~20 min lost during the BF16 torch-mps fix. Rule: when listing
dtype names in a C/C++ comment, use commas (`BF16, F16, Int*, Bool`) or
backticks-equivalents, never slashes paired with asterisks. Same trap
applies to any prose containing `*/` (regex examples, glob patterns).

### `torch.multinomial` has no MPS kernel

`torch.multinomial` calls into a CPU-only kernel for MPS tensors.
With `PYTORCH_ENABLE_MPS_FALLBACK=1` (now PyTorch's default) the
runtime silently round-trips through CPU per call — measurable in
tight RL loops.

`torch_ref/training/runner.py` ships a `multinomial_safe(probs, n)`
wrapper that's transparent on CPU/CUDA but explicit-CPU-roundtrip on
MPS. Affected models: REINFORCE, A2C, PPO, SAC, GPT (anywhere
categorical sampling fires). New RL models that sample categorically
must use the wrapper, otherwise MPS perf measurements include a
hidden silent-fallback cost.

### `nn.Module` attribute that isn't `register_buffer`'d gets left behind on `.to(device)`

The transformer model
(`torch_ref/models/multi_head_transformer.py`) had a per-block
`TransformerBlock` with `self.causal_mask = causal_mask` set in
`__init__`. When the outer `MultiHeadTransformer.to("mps")` runs,
PyTorch's `.to()` walks the module tree and moves parameters +
registered buffers; plain `self.<name>` attribute references stay on
CPU. The forward then crashes:

```
RuntimeError: expected self and mask to be on the same device, but
got mask on cpu and self on mps:0
```

Fix: use `self.register_buffer("causal_mask", causal_mask)` so the
mask travels with the module. Same trap applies to anything
non-parameter that needs to follow the module — pre-computed
indices, attention scaling constants stored as tensors, etc.

PR review tell: any `self.<name> = <Tensor>` in `nn.Module.__init__`
that isn't a parameter or wrapped in `register_buffer` is a
`.to(device)` bug waiting to fire.

## Idris 2 / Chez Scheme additions (cross-backend device work)

### `let _ = ffiVoidCall` gets elided by the Chez codegen

When an FFI function returns `()` (Idris unit), assigning its result
to `_` in a `let` is dead-code-eliminated by the Chez codegen. The
side effect (the C function being called) never fires. Caught
during the cross-backend `toExecutor` work:

```idris
-- Looks like it frees the buffer. Doesn't.
let _ = primFreeHost {ex=d1} dataBuf  -- elided
```

Fix: thread the call through `primIO` so the IO monad's sequencing
forces evaluation:

```idris
primIO (\w => MkIORes (primFreeHost {ex=d1} dataBuf) w)
```

Or use `ioRerun` (`Ml/Tensor/Core.idr`) inside a `do`-block once it's
visible. The forward-pass case is the inverse: the forward path's
smart constructors return `IO`-typed values so the FFI body fires only
on `<-` sequencing — the existing pattern. The cleanup-buffer case is
the dual: a unit-typed FFI call needs explicit IO sequencing to fire
at all.

### Returning the buffer pointer through FFI Scheme wrappers (`tensor_to_doubles_return`)

A void C function like `tensor_to_doubles(handle, buf)` writes into
`buf` and returns nothing. Calling it from Idris and then using
`buf` downstream requires Idris to know it must call the FFI before
the use site. Without that data dependency, Chez's lazy evaluation
can reorder or skip the call.

Two ways to make the dependency visible:

1. Add a C-side wrapper that returns the buffer:
   `tensor_to_doubles_return(h, buf) -> double*` — calls
   `tensor_to_doubles` then returns `buf`. Now Idris sees a value
   it must depend on.
2. Craft the Scheme FFI wrapper to call the void procedure then
   return `a1` (the buf arg) explicitly:
   ```scheme
   (lambda (a0 a1)
     ((foreign-procedure "tensor_to_doubles" (void* void*) void)
       (vector-ref a0 1) a1)
     a1)
   ```

**Use (1), not (2).** The `primToHost` instances originally used (2);
the dlsym-cache wrapper regeneration (`2385e3ff`, 2026-05-17) re-emitted
them from the manifest template — which has no concept of "call void,
return arg" — and silently dropped the trailing `a1`. The lambda then
returned `#<void>`; threading that into `tensor_create` on the next
backend produced `Exception: invalid memory reference` on every
cross-backend `toExecutor` hop (Idris2 compiles at `(optimize-level 3)`,
where Chez elides the foreign-procedure argument check that would
otherwise have named the bad value). Fixed `659253e9` by rebinding to
`tensor_to_doubles_return_<b>`. A hand-crafted lambda shape the
generator can't express is a regen hazard; a `*_return` C shim
(backend.h "value threading" section) survives regeneration because
the value-return is in the C signature itself.
`check-ffi-wrap-template.py` now cross-checks the foreign-procedure
return type against the Idris signature, so a void-returning wrapper
bound to a value-expecting Idris decl fails lint.

### `Tensor`'s `dims : Vect rank Nat` parameter — bind it at non-zero quantity to observe it at runtime

The `Tensor` record declares `dims : Vect rank Nat` at unrestricted
quantity:

```idris
record Tensor (dims : Vect rank Nat) (0 ex : Executor) (0 dt : DType) (0 g : GradMode)
```

But when a function signature mentions `Tensor dims ex dt g` without
explicitly binding `dims` and `rank`, Idris auto-binds them at
quantity 0 (the function-binder default). The body then can't
observe `dims` at runtime — e.g. `product dims` fails with "dims is
not accessible in this context."

Fix: explicitly bind both at non-zero quantity:

```idris
toExecutor : {0 d1 : Type} -> (0 d2 : Type) -> ... =>
             {rank : Nat} -> {dims : Vect rank Nat} ->
             Tensor dims d1 dt WithGrad -> IO (Tensor dims d2 dt WithGrad)
```

Caught while building the cross-backend `toExecutor` host-roundtrip
path (`Ml/Tensor/Core.idr` ~line 200) — needed `dims` at runtime to
compute `product dims` (the allocation size) and to marshal the shape
array for `primCreateFromHost`.

The original signature bound `dims`
implicitly because its body only forwarded a single FFI call (no
shape inspection). Once the body grew shape-dependent code, the
quantity mismatch surfaced.

### `ioRerun` is forward-declared in `Ml/Tensor/Core.idr`

`ioRerun : (() -> a) -> IO a` is defined ~line 383 in
`Ml/Tensor/Core.idr`. Earlier-defined functions in the same module
(`toExecutor` at ~line 200) can't reference it — Idris reports
"Undefined name ioRerun."

Workaround: inline its body using `primIO`:

```idris
primIO (\w => MkIORes (someFFICall) w)
```

Real fix would be to move `ioRerun` earlier in the module, but
that touches a lot of forward refs in the existing layout. The
inline pattern is two lines and unambiguous.

### Cross-backend Test.Transfer needs the multi-backend test build

`Test.Transfer.idr` exercises `toExecutor` over the
`UserExecutorTransfer` interface. The intra-backend smoke
(`TapeExecutor → TapeExecutor`) works under any single-BACKEND build.
Cross-backend smokes (`TapeExecutor → TorchExecutor TCpu`,
`TapeExecutor → MlxExecutor MCpu`, etc.) need both backends' C symbols
linked at runtime, which means a multi-link (`BACKEND=torch,tape,mlx`)
test build — not the `make test` default.

Symptom of forgetting: `Exception in foreign-procedure: no entry
for "tensor_to_device_tape"` when running on a torch-only build
that references `TapeExecutor`-typed Idris code.

The Transfer suite is therefore excluded from `Main.idr`'s default
`tests` list and wired into `Test/MainMulti.idr` instead, built via
`idris-ml-tests-multi.ipkg` and run by `make test-unit-multi-backend`
(mk/tests.mk) under `BACKEND=torch,tape,mlx`. A module that names
`MlxExecutor` does not compile without mlx linked, so the cases that
need mlx or Metal live in `Test.TransferMlx` / `Test.MultiCheckpointMlx`,
and `make test-unit-multi-backend-linux` runs the tape and torch cases
under `BACKEND=tape,torch` (`Test/MainMultiLinux.idr`,
`idris-ml-tests-multi-linux.ipkg`).
