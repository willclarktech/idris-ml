---
default: major
---

# idris-ml: each backend is its own package, and idris-ml builds from a clean clone

`idris-ml` no longer contains a backend, and no longer lists modules that `make` generates, so it builds with `pack build idris-ml` straight from a checkout. The tape, torch and mlx backends are the new packages `idris-ml-tape`, `idris-ml-torch` and `idris-ml-mlx`, each owning the modules under `Ml.Executor.Tape`, `Ml.Executor.Torch` or `Ml.Executor.Mlx`. A program lists the backends it uses in its `depends`; a program that does not depend on `idris-ml-mlx` cannot name `MlxExecutor` at all.

What breaks:

- Every program adds a backend package to `depends`: `idris-ml-tape` for what was the default build.
- `Ml.Simple`, `Ml.Config` and `Ml.HwExecutors` are gone. `import Ml.Simple` becomes `import Ml.Executor.Tape.Simple`, which re-exports `Ml` with `Ex = TapeExecutor` and `F = F64`; `Ml.Executor.Torch.Simple` and `Ml.Executor.Mlx.Simple` take the hardware as an argument (`Ex TMps`, `F TMps = F32`). `DefaultExecutor` / `DefaultDType` become `Ex` / `F`.
- `builtinExecutors` becomes the concatenation of the loaded backends' lists: `availableExecutors (Tape.executors tape ++ Torch.executors torch)`. `TorchLib` now records the CUDA devices libtorch counted when `loadTorch` opened it, which `Ml.Executor.Torch.executors` lists.
- `Ml.Executor` re-exports only the core interfaces; `TapeExecutor`, `loadTape`, `withTape` and the rest come from `Ml.Executor.Tape`, and likewise for torch and mlx.
- The `TapeBackend`, `TorchBackend` and `MlxBackend` tags move from `Ml.BackendLib` to `Ml.Executor.Tape.Core`, `Ml.Executor.Torch.Core` and `Ml.Executor.Mlx.Core`.
- `idris-ml-notebook` depends on `idris-ml-tape` and re-exports `Ml.Executor.Tape`.
