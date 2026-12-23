# Architecture and key patterns

The build system, the module layout, the core types, and the patterns that library and example code follow. [AGENTS.md](../../AGENTS.md) holds the short rules; this page holds the detail behind them.

## Build system

The full command reference:

```bash
make backend                              # Default: BACKEND=tape (lean, no C++ deps)
make BACKEND=tape,torch backend           # Both backends, one library each, tape primary
make BACKEND=tape,torch,mlx backend       # macOS full build (all three)
make BACKEND=torch backend                # Torch-only build (CI lane)
make BACKEND=mlx MLX_SITE=... backend     # MLX-only (Apple Metal)
make BACKEND=tape TAPE_BLAS=none backend    # Tape on plain C loops (Linux; default links a CBLAS when one is found)
make BACKEND=mlx MLX_DEVICE=gpu install   # F32 mode: examples target Tensor [..] (MlxExecutor MGpu) F32
make BACKEND=torch TORCH_DEVICE=mps install # F32 on Metal via libtorch: Tensor [..] (TorchExecutor TMps) F32
make BACKEND=torch TORCH_DEVICE=cuda install # CUDA (when on a CUDA box): Tensor [..] (TorchExecutor (TCuda 0)) F64
make rename-headers                       # Regen packages/backends/rename_<b>.h from backend.h
make test-integration-lint-rename-headers # CI gate: errors if regen would change anything
make install                              # Install core lib + gym (required for examples/tests)
make example-<name>                       # Build and run an example (all accept --epochs, --lr, --seed)

# Tests — see docs/develop/testing.md for the full layer breakdown
make test-e2e-examples          # Smoke gate: every example × 5 lanes (tape, mlx, mlx-gpu, torch, torch-mps), ~30-60 min
make test-convergence           # Every example to convergence (hours, tape only)
make test                       # Idris unit tests
make test-unit-c-{tape,mlx,torch}   # C backend unit tests per backend (criterion)

make bench-compare              # Side-by-side Idris vs PyTorch (end-to-end training)
make bench-ops-compare          # Operator-level C backend vs PyTorch (raw speed)

# PyTorch reference
make ref-setup / test-e2e-pytorch-ref / ref-lint / ref-typecheck / ref-convergence

# Python typecheck gates (pyright strict, per package — mirrors lint-py-<pkg>)
make typecheck-py               # umbrella: pytorch + scripts + transformers + examples + jupyter
make typecheck-py-<pkg>         # one surface (typecheck-py-pytorch ≡ ref-typecheck)

python3 scripts/sweep.py --task copy --parallel 4 [--quick]  # hyperparameter sweep
```

`BACKEND` is a comma-separated list of the backends to build. The build makes `libidrisml.{so,dylib}`, the backend-free core (libc and libm alone), and one `libidrisml_<b>` per listed backend, which exports only its `_<b>`-suffixed symbols and records `libidrisml` as a dependency found beside it (`$ORIGIN` / `@loader_path`). An Idris program loads the core at startup, through its `C:` declarations, and a backend's library only when it calls that backend's loader (`Ml.Executor.Core.Load.loadBackend`, behind `loadTape` / `loadTorch` / `loadMlx`), inside a Chez `guard`: a library that cannot be opened, or whose own dependency (libtorch, mlx) is missing, makes the loader return `Nothing` instead of stopping the program before `main`. The code generator copies only the core into a program's `_app` directory, so every `make` rule copies all the built libraries there. The first item is the **primary**: the backend the examples' `BuildConfig` and the tests' `Test.Config` select. See [backend-packages.md](backend-packages.md) § 1.

The root `Makefile` is wiring only; the build logic lives in `mk/*.mk` fragments
included in dependency order (config → backends → genconfig → lint → tests →
install → examples → bench → ref → jupyter → e2e). Find a target by its domain
fragment (e.g. `example-*` in `mk/examples.mk`, lint gates in `mk/lint.mk`);
target names are a public API (CI spec, perf scripts, docs) — keep them stable.
The two big e2e recipes live in `scripts/test-e2e-examples.sh` /
`scripts/test-convergence.sh`, shelled out from `mk/e2e.mk`.

Build artifacts live under `build/<BUILD_KEY>/` where
`BUILD_KEY := <backend-list>-mlx<MLX_DEVICE>-torch<TORCH_DEVICE>` (e.g.
`tape-mlxcpu-torchcpu`). Each `(BACKEND, MLX_DEVICE, TORCH_DEVICE)` tuple keeps
its own warm ttc/install/dylib/exec tree, so switching sets is near-free instead
of triggering 60-min cascading re-elaboration. `clean` removes every set's tree;
`clean-set` just the active set; `clean-all` cascades to models + datasets +
venvs + `vendored/` + run-output dirs.

## Architecture

**Every library module is nested under the `Ml.*` root** (`Ml.Tensor`, `Ml.Nn.Linear`, `Ml.Executor`, …): Idris 2 has one flat module namespace across `-p` packages, so the distinctive root is what makes idris-ml coexist with any downstream package set. `import Ml` is the single-import umbrella surface and names no backend. Each backend is its own package owning one prefix (`idris-ml-tape` owns `Ml.Executor.Tape`, and likewise torch and mlx), and its `Ml.Executor.<Backend>.Simple` re-exports `Ml` with that backend's `(Ex, F)` cell pinned; `make test-integration-lint-module-prefix` checks that each package's modules keep to its prefix. Coarse dependency order (leaves first): **Ml.Executor → Ml.DType → Ml.Tensor → Ml.Optimizer → Ml.Dataset / Ml.DataStream → Ml.Nn.\* → Ml.Train.\* → Ml.Fit → Ml.Checkpoint → Notebook.Prelude**. `import Ml.Nn` brings in all layer modules (Linear, Activation, LayerNorm, BatchNorm, Conv, Dropout, Embedding, Residual, Rnn/Lstm/Gru, Ntm, Dnc, Attention/TransformerBlock). Prose and docs may reference modules by suffix (`Nn.Seq`, `Tensor.idr`) — Idris resolves namespace suffixes — but `import` and REPL `:module` lines need the full `Ml.`-prefixed name.

### Core type signatures

```idris
-- Array.idr (structural data — Vect-of-Vect, rank-N instances)
data Array : Vect rank Nat -> Type -> Type
Scalar       = Array []
Vector elems = Array [elems]
Matrix r c   = Array [r, c]

-- Ml.Executor.Core.Kind (open executor kind — pick a Type with a UserExecutorCore instance)
0 Executor : Type
Executor = Type
-- Built-in backend tags:
--   TapeExecutor               — tape backend (CPU only, no hardware variants)
--   TorchExecutor d            — libtorch; d : TorchHwDev = TCpu | TMps | TCuda Nat
--   MlxExecutor s              — mlx; s : MlxStream = MCpu | MGpu
-- `UserExecutorTransfer` makes the generic `toExecutor` work between any pair
-- (matching backendTag → fast intra-backend HW migration; differing → host
-- round-trip). Declare your own backend via a tag type with these instances
-- + a unique `backendTag`. See design-decisions.md "Open `d` parameter".
--
-- Availability gating (two gates; full doc device-availability-gating.md):
-- the load gate via the empty `Linked ex` marker (a built-in backend's
-- instance exists only inside its `with…`, which needs the token its
-- `load…` returns, so code that never loaded mlx can't spell `MlxExecutor _`),
-- and runtime EAFP hardware-presence (construction shims → NULL handle;
-- `toExecutorChecked`/`attemptOn` lift NULL → `Left ExecutorError`;
-- `availableExecutors (Tape.executors tape ++ Torch.executors torch)` probes
-- the candidates of the backends the program loaded).

-- DType.Core (open dtype kind — pick a Type with an IsDType / Compatible instance)
0 DType : Type
DType = Type
-- Float n / BFloat n / IntN n / UInt n / Bool are types with built-in
-- IsDType instances. Aliases F32 = Float 32, F64 = Float 64, etc.
-- `Compatible ex t` gates admissible (device, dtype) pairs at construction.
-- `Compatible (MlxExecutor MGpu) F64` and `Compatible (TorchExecutor TMps) F64`
-- deliberately don't exist — Metal GPU is F32-only (mlx 0.31; libtorch
-- rejects F64 at MPS *construction*). See design-decisions.md "Open `dt`".

-- Tensor.idr (autograd handle — backend-agnostic)
record Tensor (dims : Vect rank Nat) (0 ex : Executor) (0 dt : DType) (0 g : GradMode) where
  constructor MkTensor
  tensorPtr : AnyPtr      -- wrapped handle: Chez vector #(tensor-handle-v2 tag raw)
  paramId   : Maybe String  -- parameter name (Nothing = intermediate)
-- Aliases TVec n ex dt g / TMat m n ex dt g — readability shorthands (the type-checker hang they dodged no longer reproduces; see gotchas.md 2026-07-28)
```

`Array` is the structural type used for input-data marshalling and Math.idr's pure-Idris ops; it is NOT the autograd type. `Tensor` is the daily user-facing autograd handle.

**Canonical constraint**: exported single-dtype signatures use the `Backend ex dt` bundle (`Backend.idr`: `(UserExecutorTraining ex, RuntimeDType dt, Linked ex, Compatible ex dt) => Backend ex dt` + blanket impl) — write `Backend ex dt => ...`, not the four-leaf stack. Leaf constraints survive only where deliberate: dt-less signatures (`withNoGrad` — its `{ex=...}` pin is unsolvable by design, the bracket result must hold no live tensors), mixed dual-dtype signatures (two `Backend ex _` dicts make leaf searches ambiguous — see design-decisions.md), `targsort`-style weaker tiers, and the cross-executor transfer path. Bridge code holding two dtype dict pairs assembles explicitly via `backendFrom`.

The library is **fully polymorphic in dt** — every interface method, smart constructor, and layer state record binds `dt` as an implicit and uses it. Callers pin the concrete dtype at the leaf use site. Hardcoding F64 in method bodies while leaving the record's slot polymorphic caused a 30+ GB elaborator memory blowup; see `docs/develop/gotchas.md` "Polymorphic type-parameter slot vs concrete value in method body."

Examples don't hardcode device/dtype — they reference `ExampleDevice` / `ExampleDType` from the Makefile-generated `BuildConfig.idr` (template `BuildConfig.idr.in`), whose `(BACKEND, MLX_DEVICE, TORCH_DEVICE)` → cell is:

  - `BACKEND=tape`                       → `TapeExecutor`, `F64`
  - `BACKEND=torch TORCH_DEVICE=cpu`      → `TorchExecutor TCpu`, `F64`
  - `BACKEND=torch TORCH_DEVICE=mps`      → `TorchExecutor TMps`, `F32`
  - `BACKEND=torch TORCH_DEVICE=cuda`     → `TorchExecutor (TCuda 0)`, `F64`
  - `BACKEND=mlx MLX_DEVICE=cpu`          → `MlxExecutor MCpu`, `F64`
  - `BACKEND=mlx MLX_DEVICE=gpu`          → `MlxExecutor MGpu`, `F32`

Types fix at elaboration, so the env is observed at build time and baked into `BuildConfig.idr` — switching modes is just a different `make install`, no source edits.

#### `Nn/` — the models-as-records surface

The sole layer surface (`Layer/` is gone). Models are plain records of layers, and **a model is a single-owner LINEAR resource** threaded through `Control.Linear.LIO.L IO` — every `forward`/`recurStep`/`eval`/`freeze`/`fit` *consumes* the handle `(1 _ : l …)` and threads it back, so reusing a stale handle after freeze/eval (a silent no-op against the shared C params) is a **compile-time linearity error**. Tensors stay **unrestricted** (reverse-mode AD shares them); the linear discipline is only at model granularity. Gate: `make test-integration-typegate-linear-model`. `Nn.Module` is batched-first (`forward` sig under **Forward pass** below; a layer that can't batch isn't a `Module`). `Nn.Params` (base of `Module`/`Recurrent`) carries a flat read-only `params : l … -> List SomeParam` (ω, the `.parameters()` analogue) plus the linear `reflect`/`castGrad`/`discard`; `Nn.Seq` chains `Module`s (`~~>`/list-literal, endpoints-only index). `Module`/`Params` are **higher-kinded** over the `Nat -> Nat -> Executor -> DType -> GradMode -> Type` constructor; layers with extra config Nats lead them and trail the `(i,o)` pin (Conv2D, TransformerBlock). `GradMode` is on the model type; `eval`/`freeze`/`unfreeze`/`trainable` are linear. Recurrent/memory layers (RNN/LSTM/GRU/NTM/DNC) implement `Nn.Recurrent` (linear `recurStep`/`recurReset`, state in the record); mixed precision (`Nn.LinearMixed`'s `ModuleMixed`/`ParamsMixed`) lives on the same linear surface. Param names derive over the C registry via `Nn.Init` (`scoped`/`runInit`, the PyTorch `state_dict` convention); `Nn.Group.groupOf` returns a submodel's exact registry names for optimizer scoping (replaces substring-prefix matching). 19 layers ported; the Transformer is decomposed (`Nn.Attention` + a `TransformerBlock` stacked via `Seq`), not the legacy monolith. `Params` instances are hand-written (~3 lines each). Full design: `docs/develop/linear-types-and-effects.md`.

### Tensor lifecycle (wrapped-handle ABI)

`tensorPtr` is a Chez vector `#(tensor-handle-v2 tag raw)` (slot 1 = backend tag, slot 2 = raw pointer), not a raw pointer. Every Tensor-touching `%foreign` binds to a Scheme wrapper that unwraps via `(vector-ref a<i> 2)` on Tensor args and wraps + retains + registers with `idris-tensor-guardian` on Tensor returns. The wrap IS the value — Idris-Chez codegen can't elide it without eliding the Tensor. C-side refcount drives freeing on mlx; tape and torch carry no-op retain/release stubs. New FFIs go through the `scripts/codegen/ffi_manifest/` package + `ffi-convert-to-scheme.py`; `make test-integration-lint-ffi-wrap-template` (CI gate) enforces the template. Full model in `docs/develop/tensor-lifecycle.md`.

## Key Patterns

### Model composition

A model is a record of `Nn` layers or a `Nn.Seq` chain (`~~>` / list-literal, endpoints-only index, hidden dims existential). Layers are built in the `Init` monad; `runInit` / `runInitL` populates the C param registry, deriving names from the scope path — no hand-typed prefixes:

```idris
model <- runInitL (linear {i=2} {o=3})          -- a one-layer model

Model = Seq InputDim NumClasses Ex F WithGrad    -- a chain (hidden dims existential)
mkModel : Init Model
mkModel = pure (c1 ~~> reluA ~~> l ~~> Nil)
trained <- runInitL mkModel
```

`Nn.Init`'s `scoped` / `scopedChild` / `runInit` own naming (the PyTorch `state_dict` convention). **Parameters reach the optimizer only through the registry `runInit` populates** — there is no separate paramId to pass. `Nn.Group.groupOf submodel` returns a submodel's exact registry names for per-network optimizer scoping (`actor` / `critic`), replacing substring-prefix matching.

### Construction

`tensor {dims=[2,3]} (Const 0.5)` / `param "w" (Normal 0.0 0.02)` — one construction surface over `InitSpec` (`Zeros | Const x | Normal mu sd | Uniform lo hi | FromVect xs`; `fromRows` stacks a `Vect b (Vect i Double)` for the batch case). `FromVect`'s length is tied to `Numel dims` at compile time; `param` requires rank <= 4 (compile error past the C surface's ceiling) and always registers. Raw `prim__*` + `dtCreate*` construction lives in `Tensor.Internal` (backend authors only); the prim ratchet gate keeps examples from growing new raw-prim call sites.

### Forward pass

```idris
forward    : (1 _ : l i o ex dt g) -> Tensor [b,i] ex dt g -> L IO (LPair (!* (Either ReplayError (Tensor [b,o] ex dt g))) (l i o ex dt g))
forwardSeq : (1 _ : Seq i o ex dt g) -> Tensor [b,i] ex dt g -> L IO (LPair (!* (Either ReplayError (Tensor [b,o] ex dt g))) (Seq i o ex dt g))
```

`forward` / `forwardSeq` consume the linear model handle and thread it back (the output rides the `(!*)` bang). The output is `Left` when a layer's recorded draw fails (`Dropout` whose mask source ran out); containers (`Seq`, `Residual`, `TransformerBlock`) pass the first failure up and run nothing after it, and every other layer returns `Right`. Bind with `(MkBang (Right y) # m') <- forward m x | (MkBang (Left err) # m') => …` and hand the error back beside the model. Every Tensor-handle-touching smart constructor (`tadd`, `tmul`, `ttanh`, etc.) is `IO`-typed. This is load-bearing: `withNoGrad (pure (tadd …))` would have fired the FFI *before* `noGradBegin` since `pure`'s argument is evaluated strictly. With IO typing the FFI body fires only on `<-` sequencing — inside the bracket. The helper `ioRerun : (() -> a) -> IO a` defers a pure body to IO without using the prelude's private `MkIO`; `Lazy a` was rejected because it memoizes.

**Expression ops**: row-select-by-index and elementwise arithmetic compose without hand recursions — `tgatherRows` ([b,n] × [b] double-valued-int indices → [b]; PyTorch `gather(1, ·)`), `tmaxRows` ([b,n] → [b]; `max(1).values`), and the infix aliases `(+.)` `(-.)` `(*.)` (elementwise) / `(*:)` (scalar-left) on plain evaluated tensors with bang notation: `tgt <- r +. !(gamma *: !(tmaxRows qNext))`. No `Num` instance, no IO-carrier operators (roadmap.md decision 5). Note `tmseLoss` is a *sum* reduction — scale by `1/n` for PyTorch's mean default. (`tgather` is the separate torch-only integer-dtyped 1-D surface.)

**Long eval loops on mlx need per-sequence `withNoGrad`**: a single outer bracket around `traverse evalOne batch` lets mlx Metal MTLBuffer count blow past the Tart/GHA VM ceiling before exit-drain fires. Push the bracket inside: `evalOne dp = withNoGrad $ do { ... }` (NTM-style) or `withNoGrad (evalEp …)` inside `evalN`'s recursion (RL-style). Tape/torch don't need this; the per-sequence pattern is cheap on both.

### Training — `fit` driver (Fit.idr)

```idris
(MkBang outcome # trained) <- fitSupervised opt lossFn (batched dataStream) (simpleConfig 1000) model
-- outcome : Either e (epochs, loss)
```

One driver for everything. `EpochStep e m batch = (1 _ : m) -> batch -> L IO (LPair (!* (Either e Double)) m)`:
the step owns control-flow + the optimizer step + (optional) model-state threading, and returns
`Left` to stop training (a replay draw it could not make); `fit` owns the epoch loop, schedule
`tick`, early stop, checkpointing, NaN handling, and mlx generation hygiene (all via
`Train.EngineL.runEpochLoopL`), and returns `Either e (epochs, loss)` beside the model. A step that
cannot fail has `e = Void` (`infallible` unwraps the result). `fit` reuses `TrainConfig`.

- **Supervised (90%)**: `fitSupervised opt lossFn stream cfg model` — pass a loss fn (returning
  `Either e loss`, `Left` when its forward pass fails), never call
  `trainStep` yourself. `fitSupervisedMixed opt gradScaler lossFn …` for mixed precision.
- **Recurrent / two-phase**: a `Step` that folds over timesteps into one loss — no driver variant.
- **RL / custom**: pass your own `EpochStep` to `fit` (rollout + your own `trainStep`s + state
  threading), or compose the exported engine pieces (`runEpochLoop`, `withEpoch`, `postEpoch`,
  `earlyStopMachine`) directly for multi-step loops fit can't express (DQN replay, PPO K-epoch).
- **Replayed draws**: `Ml.Rng` draws are `Draw a = EitherT ReplayError IO a`; a draw past the end
  of a replay fixture fails with `RanOut`. Thread the `Left` out of the step beside the model;
  batches drawn in `generate (runEitherT …)` go through `stopOnLeft (supervisedStep opt lossFn)`.
  A forward pass that fails returns its `ReplayError` the same way. Only `main` exits on the
  error, before printing any results line.

See design-decisions.md "`fit` driver". Data: `Dataset { size : Nat; item : Fin size -> IO sample }`
(`fromVect`/`fromIndexed`/`idxDataset`) + `DataStream` (`stream shuffleSpec ds` / `generate ioAction`
/ `batched` collating `(Tensor [i], Tensor [o])` pairs into `([b,i],[b,o])` C-side). See **Data**
below.

### Data (Dataset.idr / DataStream.idr)

PyTorch's three orthogonal joints: `Dataset` (indexed access) / `ShuffleSpec` (order) / `DataStream`
(batching+collation). `Dataset { size : Nat; item : Fin size -> IO sample }` — `Fin` makes
out-of-bounds unrepresentable; `fromVect` (in-memory), `fromIndexed size cb` (file/IO), `idxDataset`
(MNIST-family, lifts the idx C reader). `DataStream { next : IO a; epochLen : Maybe Nat }` —
`stream spec ds` iterates a dataset in (shuffled) index order via the Fisher-Yates C engine
(reshuffle on epoch wrap), `generate ioAction` wraps a raw feed (synthetic/RL), `batched` collates
`(Tensor [i], Tensor [o])` pairs into `([b,i],[b,o])` C-side (catAllTensors + reshape, no readback;
`batched1` for the single-tensor shape). **Named `DataStream` not `Data.Stream`** — the `Data.*`
namespace collides with `data/` (gitignore × case-insensitive APFS), base `Data.Stream`, and
`Prelude.Stream.Stream`.

### Optimizer

`Optimizer.idr`: four IO constructors `sgd` / `rmsprop` / `adam` / `adamW` × `OptimOpts` (beta1/beta2/eps/clip, `defaultOpts` = PyTorch defaults, record-update to override). Algorithm-specific knobs sit on the constructor that owns them — `rmsprop {alpha} {momentum}`, `adamW lr weightDecay opts`. Per-network / per-group scoping happens after construction via `Train.Freeze` (`restrictTo opt (groupOf net)` for exact ownership; `freezeGroup` / `setGroupLR` with `namesMatching (isPrefixOf "bert.")` for name-pattern groups) — there is no constructor-level `groups` field. Schedules: `withSchedule sched opt` + `tick opt epoch`. Single `trainStep opt loss` runs zero_grad → backward → clip → step; use `NormClip` for recurrent models.

### Model serialization

Backend-agnostic SafeTensors (`.safetensors`) via `Checkpoint` module: `saveAll` + `load path opts : IO (Either LoadError ())` with `LoadOpts {allowCast = False, only : Maybe String}` (`only` = prefix-filtered warm-start; registry-miss is a skip, not an error); `saveOptimizer` / `loadOptimizer` for optimizer state. Python interop: PyTorch loads via `safetensors.torch.load_file()`, MLX via `mx.load()`.

Training-loop integration: attach a `CheckpointPolicy` (built by `fileCheckpoint dir everyN keepBest opt`) to a `TrainConfig` via `withCheckpoint`. `fit` then auto-saves every N epochs to `<dir>/last`, keeps the best to `<dir>/best`, resumes from `<dir>/last` if present, and reloads best at the end (return-best). Resume scalars (epoch, best metric) live in a `trainer_state.json` sidecar; safetensors stays the only on-disk format. Examples expose `--checkpoint-dir` / `--resume` / `--checkpoint-every` (gpt, transformer, ntm-copy, dnc-copy). See design-decisions.md "Training-loop checkpointing".

Foreign HuggingFace checkpoints (param names/shapes diverge from idris-ml's) are handled by `packages/idris-transformers/` — one Idris module per HF architecture (`Transformers.Bert`, …) whose params/shapes match HF on-disk, so loading is plain `fromPretrained "<dir>"` (reads `config.json` + `model.safetensors`), no remap machinery in core. The module IS the adapter. Guide: `docs/users/idris-transformers.md`; rules: `packages/idris-transformers/CONVENTIONS.md`. `Example/BertInference.idr` matches HF's Python forward to 4e-4 (`make test-e2e-bert-roundtrip`).

Fine-tuning HF-loaded models has three primitives — prefix-filtered subset-load (`load … {only := Just pfx}` in `Checkpoint.idr`), `freezeByPrefix opt pfx` (`Train/Freeze.idr`, zeroes per-param LR on a single optimizer), and a `BertForSequenceClassification` head — with the worked example `Example/BertClassifyFinetune.idr`. Full detail: `docs/users/idris-transformers.md` "Fine-tuning HF-loaded models".
