||| The torch backend, package `idris-ml-torch`: `TorchExecutor hw` and its
||| per-slice instance modules (Core / Linear / Nn / Training / Transfer),
||| the `TorchLib` load token, and `executors`, torch's device-discovery
||| candidates.
module Ml.Executor.Torch

import Ml.Backend
import Ml.DType.Core
import Ml.Executor.Core
import Ml.Executor.Core.Load
import Ml.Tensor.Core

import public Ml.Executor.Torch.Core
import public Ml.Executor.Torch.Linear
import public Ml.Executor.Torch.Nn
import public Ml.Executor.Torch.Training
import public Ml.Executor.Torch.Transfer

%default total

public export
{d : TorchHwDev} -> UserExecutorTraining (TorchExecutor d) where
  -- >>> GENERATED FROM ffi_manifest.py — gen-executor-instances.py >>>
  -- <<< END GENERATED <<<

----------------------------------------------------------------------
-- Load token
----------------------------------------------------------------------

||| Proof that `libidrisml_torch` is loaded. Only `loadTorch` makes one, so
||| holding a `TorchLib` means the library and its dependencies opened. It
||| also carries the number of CUDA devices libtorch counted once loaded,
||| which `executors` lists.
export
data TorchLib = MkTorchLib Nat

||| Opens `libidrisml_torch` through the guarded loader
||| (`Ml.Executor.Core.Load.loadBackend`) and counts the CUDA devices
||| libtorch sees. `Nothing` when the library or one of its dependencies
||| cannot be opened: the program keeps running and can fall back to
||| another backend.
export
loadTorch : IO (Maybe TorchLib)
loadTorch = do
  False <- loadBackend "torch"
    | True => do
        count <- primIO prim__cudaDeviceCountTorch
        pure (Just (MkTorchLib (cast count)))
  pure Nothing

[torchLinked] {hw : TorchHwDev} -> Linked (TorchExecutor hw) where

||| Runs `k` with `Linked (TorchExecutor hw)` in scope, the instance every
||| `Backend (TorchExecutor hw) dt` needs. A `TorchLib` is the only way to get
||| it, so code that uses this backend's tensors without loading it does not
||| type-check.
export
withTorch : TorchLib -> (({hw : TorchHwDev} -> Linked (TorchExecutor hw)) => a) -> a
withTorch _ k = k @{linked}
  where
    linked : {hw : TorchHwDev} -> Linked (TorchExecutor hw)
    linked = torchLinked

----------------------------------------------------------------------
-- Device discovery
----------------------------------------------------------------------

||| Torch's device-discovery candidates: the CPU at F64, Metal at F32 (the
||| only dtype MPS runs), and `TCuda 0` to `TCuda (k - 1)` at F64 for the k
||| CUDA devices libtorch counted when `loadTorch` opened it.
||| `availableExecutors` keeps the ones whose probe allocation succeeds, so
||| Metal drops out on Linux.
export
executors : TorchLib -> List SomeExecutor
executors lib@(MkTorchLib cudaCount) =
  withTorch lib
    ( someExecutor {ex = TorchExecutor TCpu} {dt = F64}
    :: someExecutor {ex = TorchExecutor TMps} {dt = F32}
    :: map (\i => someExecutor {ex = TorchExecutor (TCuda i)} {dt = F64}) (take cudaCount [0 ..])
    )
