||| The mlx backend, package `idris-ml-mlx`: `MlxExecutor s` and its
||| per-slice instance modules (Core / Linear / Nn / Training / Transfer),
||| the `MlxLib` load token, and `executors`, mlx's device-discovery
||| candidates.
module Ml.Executor.Mlx

import Ml.Backend
import Ml.DType.Core
import Ml.Executor.Core
import Ml.Executor.Core.Load
import Ml.Tensor.Core

import public Ml.Executor.Mlx.Core
import public Ml.Executor.Mlx.Linear
import public Ml.Executor.Mlx.Nn
import public Ml.Executor.Mlx.Training
import public Ml.Executor.Mlx.Transfer

%default total

public export
{s : MlxStream} -> UserExecutorTraining (MlxExecutor s) where
  -- >>> GENERATED FROM ffi_manifest.py — gen-executor-instances.py >>>
  -- <<< END GENERATED <<<

----------------------------------------------------------------------
-- Load token
----------------------------------------------------------------------

||| Proof that `libidrisml_mlx` is loaded. Only `loadMlx` makes one, so
||| holding a `MlxLib` means the library and its dependencies opened.
export
data MlxLib = MkMlxLib

||| Opens `libidrisml_mlx` through the guarded loader
||| (`Ml.Executor.Core.Load.loadBackend`). `Nothing` when the library or one
||| of its dependencies cannot be opened: the program keeps running and can
||| fall back to another backend.
export
loadMlx : IO (Maybe MlxLib)
loadMlx = do
  loaded <- loadBackend "mlx"
  pure (if loaded then Just MkMlxLib else Nothing)

[mlxLinked] {s : MlxStream} -> Linked (MlxExecutor s) where

||| Runs `k` with `Linked (MlxExecutor s)` in scope, the instance every
||| `Backend (MlxExecutor s) dt` needs. A `MlxLib` is the only way to get
||| it, so code that uses this backend's tensors without loading it does not
||| type-check.
export
withMlx : MlxLib -> (({s : MlxStream} -> Linked (MlxExecutor s)) => a) -> a
withMlx _ k = k @{linked}
  where
    linked : {s : MlxStream} -> Linked (MlxExecutor s)
    linked = mlxLinked

----------------------------------------------------------------------
-- Device discovery
----------------------------------------------------------------------

||| Mlx's device-discovery candidates: the CPU stream at F64 and the Metal
||| stream at F32, the only dtype Metal runs. `availableExecutors` keeps the
||| ones whose probe allocation succeeds, so the Metal stream drops out on a
||| host without it.
export
executors : MlxLib -> List SomeExecutor
executors lib =
  withMlx lib
    [ someExecutor {ex = MlxExecutor MCpu} {dt = F64}
    , someExecutor {ex = MlxExecutor MGpu} {dt = F32}
    ]
