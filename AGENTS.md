# idris-ml

Deep learning library in Idris 2 with compile-time tensor shape checking and automatic differentiation. Tensors run on pluggable C/C++ backends (tape, libtorch, MLX), and every example is checked against a PyTorch reference implementation.

## Repository layout

```
packages/
  idris-ml/           # Core ML library (Idris ipkg); names no backend
  idris-ml-tape/      # The tape backend: Ml.Executor.Tape.* (load token, executors, Simple)
  idris-ml-torch/     # The torch backend: Ml.Executor.Torch.*
  idris-ml-mlx/       # The mlx backend: Ml.Executor.Mlx.*
  idris-ml-notebook/  # Notebook Prelude (re-exports all idris-ml modules for Jupyter)
  idris-gym/          # Pure Idris RL environments (Gymnasium-parity API)
  idris-transformers/ # HF-aligned model library on top of idris-ml (Transformers.Bert, Transformers.Gpt2, Transformers.Llama)
  idris-ml-examples/  # Example programs (depends on idris-ml + idris-gym + idris-transformers), plus Generate.idr
  idris-args/         # Typed CLI flag parsing (general-purpose, zero deps beyond base)
  idris-random/       # PRNGs (SplitMix64, xoshiro256++) + replayable `Source`; idris-ml and idris-gym build on it
  idris-fmt/          # The repository's Idris formatter
  backends/           # C/C++ backends (tape, MLX, torch)
  jupyter/            # Jupyter kernel (Python)
  pytorch/            # PyTorch reference implementations (Python)
```

The root `Makefile` is wiring only; targets live in `mk/*.mk` by domain (`example-*` in `mk/examples.mk`, lint gates in `mk/lint.mk`). Target names are a public API used by CI, scripts and docs: keep them stable. Build system detail (multi-backend linking, per-backend `build/<BUILD_KEY>/` trees): [docs/develop/architecture.md](docs/develop/architecture.md#build-system).

## Setup and build

The toolchain is the devShell in `flake.nix` (`direnv allow`, or `nix develop`); toolchain requirements without Nix are in [CONTRIBUTING.md](CONTRIBUTING.md).

```bash
make backend                              # Default: BACKEND=tape (no C++ deps)
make BACKEND=tape,torch backend           # Several backends, one library each; the first is primary
make BACKEND=torch backend                # Torch only (a CI lane)
make BACKEND=mlx MLX_DEVICE=gpu install   # F32 on Metal via MLX
make BACKEND=torch TORCH_DEVICE=mps install # F32 on Metal via libtorch
make install                              # Install core lib + gym (required for examples and tests)
make example-<name>                       # Build and run an example (all accept --epochs, --lr, --seed)
make rename-headers                       # Regenerate packages/backends/rename_<b>.h after editing backend.h
```

Examples never hardcode device or dtype: they use `Ex` / `F` (or `ExampleExecutor` / `ExampleDType`) from the generated `BuildConfig.idr`, the lane's `Ml.Executor.<Backend>.Simple` cell, so switching backend is a different `make install`, not a source edit. `BuildConfig` and the tests' `Test.Config` are the only generated modules; no library module is generated.

Each backend is its own Idris package (`idris-ml-tape`, `idris-ml-torch`, `idris-ml-mlx`, owning `Ml.Executor.<Backend>`) and its own shared library (`libidrisml_tape`, `libidrisml_torch`, `libidrisml_mlx`) beside the core `libidrisml`, opened at runtime by `loadTape` / `loadTorch` / `loadMlx`. A program lists the backend packages it uses in `depends`; `make install` installs all three, and `IDRIS_FLAGS` passes `-p idris-ml-<b>` for each backend in `BACKEND`. `Linked` for a backend exists only inside its `withTape` / `withTorch` / `withMlx`, which needs the token the loader returns, so code that uses a backend's tensors without loading it does not type-check; an example's `main` wraps its run in `withExampleBackend`, a test suite's in `withTestBackend`. A program built outside `make` copies each backend library it uses into its `_app` directory; under pack, each package's `preinstall` hook (`scripts/pack-preinstall.sh`) builds its library, and each backend package's README gives the `postbuild` line that copies it. Under `make`, `IDRIS_ML_PREINSTALL=skip` turns the hooks off.

Wrap any command over about a minute (full rebuild, example elaboration, perf sweeps, multi-example test runs) as `caffeinate -i nice -n 19 env MAKEFLAGS=-j2 make …` on macOS (drop `caffeinate` on Linux), or use `scripts/perf-run-quiet.sh`.

## Tests and checks

```bash
make test                       # Idris unit tests
make test-unit-c-{tape,mlx,torch}   # C backend unit tests per backend (criterion)
make test-e2e-examples          # Every example × 5 backend lanes, 30-60 min
make test-convergence           # Every example to convergence (hours, tape only)
make test-e2e-pytorch-ref       # PyTorch reference suite; ref-lint / ref-typecheck beside it
make check-fmt                  # Every formatter in check mode; `make fmt` rewrites in place
make lint-py typecheck-py       # ruff + vulture, pyright strict (per package: lint-py-<pkg>, typecheck-py-<pkg>)
make lint-c                     # cppcheck + clang-tidy
make check-changelog            # Fails a branch that changes packages/ without a change file
make check-all                  # check + check-examples + lint-idris-total + check-changelog
make release-tag                # Sign and push v<version> at public/main (version from idris-ml.ipkg)
make release-publish            # Create the GitHub release from that version's CHANGELOG.md section
```

Run the checks for what you changed; CI runs the whole suite. The test layers and the target-naming contract are in [docs/develop/testing.md](docs/develop/testing.md) and [docs/develop/testing-taxonomy.md](docs/develop/testing-taxonomy.md).

## Code style

- **Formatting**: `make fmt` before committing (idris-fmt for Idris, ruff format for Python, clang-format for C). Indentation follows `.editorconfig`: `.idr` 2 spaces, `.py` 4 spaces, `.c`/`.h`/`.cpp`/`.hpp` tabs, `.yml`/`.yaml` 2 spaces, everything else (`.sh`, `.json`, `.md`) tabs. No formatter covers shell, markdown or YAML.
- **Naming**: PascalCase for types and constructors, camelCase for functions and variables. `total` is a keyword in Idris 2: use `numEpochs`, `totalEpochs`.
- **Imports**: three blank-line-separated tiers, each alphabetical: (1) external, (2) cross-package (`Ml.*`, `Gym.*`, `Transformers.*`), (3) package-local. `make fmt` sorts them.
- **Modules**: every library module is under `Ml.*`; `import` lines use the full `Ml.`-prefixed name. A backend package's modules all start with `Ml.Executor.<Backend>`, and `idris-ml` has none under `Ml.Executor.` outside `Ml.Executor.Core` (`make test-integration-lint-module-prefix`). Dependency order, leaves first: Ml.Executor → Ml.DType → Ml.Tensor → Ml.Optimizer → Ml.Dataset / Ml.DataStream → Ml.Nn.\* → Ml.Train.\* → Ml.Fit → Ml.Checkpoint → Notebook.Prelude.
- **Section dividers**: `----------------------------------------------------------------------` with a title.
- **clang-tidy**: `misc-include-cleaner` runs as its own gate, `make lint-c-include-cleaner`; suppression conventions are in `.clang-tidy`.

### Type safety

- Zero `believe_me` and zero `unsafePerformIO`. Keep it that way.
- `assert_total` and `idris_crash` in a library module need a comment directly above saying why the case cannot happen (or, for a replay or fixture loader, which malformed input reaches it). Prefer removing one by a proof (a `Vect` or `NonEmpty` argument, a `Fin` from the type).
- Exported single-dtype signatures take the `Backend ex dt` bundle, not the four leaf constraints.
- The library is polymorphic in `dt`: never hardcode `F64` in a method body whose record slot is polymorphic (it caused a 30+ GB elaborator blowup).
- Prefer `Tensor.splitAt` for reshape and flatten; `decEq` + `Refl` to unify a generic `{n : Nat}` with a value; `rewrite sym prf in expr` between provably equal types.
- `toExecutor` / `toExecutorChecked` are the only intended device bridges.
- New FFI calls go through `scripts/codegen/ffi_manifest/` and `ffi-convert-to-scheme.py`; `make test-integration-lint-ffi-wrap-template` enforces the template.

Core types, the models-as-linear-records `Nn` surface, construction, `forward`, the `fit` driver, data, optimizers and checkpoints: [docs/develop/architecture.md](docs/develop/architecture.md).

## What a change includes

- **A test written first** for any behavior-bearing change (kernel, dtype, layer, example, bug fix). Observe it failing for the right reason: a wrong value, dtype tag, gradient, NaN or abort. A compile or link error is not red.
- **The red, recorded** in the implementing commit body: `RED before this commit: <assertion>`.
- **No red test pushed.** Either commit the test skipped and remove the skip in the implementing commit, or commit test and implementation together with the red recorded.
- **C backend changes verified on all three backends**, not only the primary.
- **A change file** for any change under `packages/`: one knope file in `.changeset/` (`knope document-change` writes it), naming the one package `default` with its semver bump, then a `# ` summary line that names the library package it changes. Every library package is released together on one version, so the bump is the release's, not one package's. Never edit `.ipkg` versions or a release's entry in the root `CHANGELOG.md`; `knope release` writes them. After the release commit is on `public/main`, `make release-tag` then `make release-publish` tag and publish it.
- **Docs updated** when a feature, architecture or design decision changes: this file and [docs/develop/design-decisions.md](docs/develop/design-decisions.md). Open work is tracked in GitHub issues.
- **A verification procedure** in the description: the commands that show this change works, cheapest first, with the expected output of each. "The tests passed" is not one. Detail: [docs/develop/workflows.md](docs/develop/workflows.md#verification-procedure).
- **A justified dependency, if any**: a new package in `pack.toml`, an `.ipkg` `depends`, the flake or a Python requirement is a last resort. Say why existing code cannot do the job, and name the maintainer, last release and a measure of use.

Choosing a test layer, adding an example: [docs/develop/workflows.md](docs/develop/workflows.md). Coverage rules for a new op: [docs/develop/coverage-policy.md](docs/develop/coverage-policy.md).

## Human-written files

Never edit a file whose `human-written` git attribute is set; `git check-attr human-written -- <path>` tells you.

## Commits

[Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `refactor:`, `docs:`, `chore:`; a subject of about 50 characters in the imperative; one logical change per commit; no ads or branding.

## Examples and the PyTorch reference

- Idris examples and PyTorch references share every default (lr, batch, epochs, seed, architecture, init). Fix a discrepancy in both, in the same commit.
- Every paired example has a step oracle: `make test-integration-lint-step-oracle`. Run it before arguing from convergence numbers.
- A convergence claim needs ≥ 5 seeds and a pass rate.

Full policy: [docs/develop/reference-alignment.md](docs/develop/reference-alignment.md#policy). New example checklist: [docs/develop/workflows.md](docs/develop/workflows.md#adding-new-examples).

## Performance

- Record measurements with `scripts/perf-run.sh`, `scripts/perf-baseline.sh` or `scripts/perf-sweep.sh`; they append to `docs/develop/perf-log.jsonl`. Never hand-write or edit its entries.
- Any training or inference run over a few seconds lands in the perf log.
- Never gate on `make bench-compare`: it logs nothing.

The four perf files and their roles: [docs/develop/workflows.md](docs/develop/workflows.md#performance-documentation-regime).

## Documentation

- Before writing user-facing prose under `docs/`, read [docs/develop/writing-style.md](docs/develop/writing-style.md).
- A living doc (guide, README, roadmap, this file), a comment or a source file says what is true now and why, never who decided, when, or on which issue or pull request. Records keep their history: `design-decisions.md`, investigations, results and baseline write-ups, surveys, and dated observations in `gotchas.md`. Records name no issue or pull request number and attribute nothing to a person.
- No plan labels ("Phase 2.1b", "Step 3") in committed prose; name the feature.

## Gotchas

The full list is [docs/develop/gotchas.md](docs/develop/gotchas.md). The ones that bite most:

- **Models are linear**: `forward`, `eval`, `freeze` and `fit` consume the model handle and return it. Reusing a stale handle is a compile error by design ([linear-types-and-effects.md](docs/develop/linear-types-and-effects.md)).
- **Smart constructors are `IO`**: `withNoGrad (pure (tadd …))` fires the FFI before the bracket opens. Sequence with `<-` inside the bracket.
- **`paramId` is required for gradient flow**: a tensor without one is invisible to the optimizer. Parameters reach the optimizer only through the registry `runInit` populates.
- **Multi-network examples** (A2C, PPO, SAC) scope each network distinctly (`groupOf`, or distinct prefixes); otherwise gradients leak silently between networks.
- **`tlogSoftmax1d` + `tnllLoss`** on raw logits; never a softmax layer in the chain.
- **`(*.)` / `tmul` are elementwise**; matrix products are `tmv` / `tlinear2d`. `tmseLoss` is a sum: scale by `1/n` for PyTorch's mean.
- **Long eval loops on mlx** need `withNoGrad` per sequence, not one outer bracket.
- **Chez buffers stdout when piped**: prefix long-running commands with `stdbuf -oL`.
- **`Data.Nat` functions recurse at runtime** (`lte`, `divNat`, `modNatNZ`): cast to `Int` in hot paths.
- **Large Nat literals in case arms** still OOM pattern compilation: keep the `==` idiom there.
- **Gaussian policy entropy must be Tensor-typed**: building it from `prim__item1d` scalars zeroes the gradient.
- **Metal is F32 only**: `Compatible (MlxExecutor MGpu) F64` and `Compatible (TorchExecutor TMps) F64` do not exist.
