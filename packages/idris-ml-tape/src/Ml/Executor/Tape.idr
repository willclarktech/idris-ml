||| The tape backend, package `idris-ml-tape`: `TapeExecutor` and its
||| per-slice instance modules (Core / Linear / Nn / Training / Transfer),
||| the `TapeLib` load token, and `executors`, tape's device-discovery
||| candidates.
module Ml.Executor.Tape

import Ml.Backend
import Ml.DType.Core
import Ml.Executor.Core
import Ml.Executor.Core.Load
import Ml.Tensor.Core

import public Ml.Executor.Tape.Core
import public Ml.Executor.Tape.Linear
import public Ml.Executor.Tape.Nn
import public Ml.Executor.Tape.Training
import public Ml.Executor.Tape.Transfer

%default total

public export
UserExecutorTraining TapeExecutor where
  -- >>> GENERATED FROM ffi_manifest.py — gen-executor-instances.py >>>
  -- <<< END GENERATED <<<

----------------------------------------------------------------------
-- Load token
----------------------------------------------------------------------

||| Proof that `libidrisml_tape` is loaded. Only `loadTape` makes one, so
||| holding a `TapeLib` means the library and its dependencies opened.
export
data TapeLib = MkTapeLib

||| Opens `libidrisml_tape` through the guarded loader
||| (`Ml.Executor.Core.Load.loadBackend`). `Nothing` when the library or one
||| of its dependencies cannot be opened: the program keeps running and can
||| fall back to another backend.
export
loadTape : IO (Maybe TapeLib)
loadTape = do
  loaded <- loadBackend "tape"
  pure (if loaded then Just MkTapeLib else Nothing)

[tapeLinked] Linked TapeExecutor where

||| Runs `k` with `Linked TapeExecutor` in scope, the instance every
||| `Backend (TapeExecutor) dt` needs. A `TapeLib` is the only way to get
||| it, so code that uses this backend's tensors without loading it does not
||| type-check.
export
withTape : TapeLib -> (Linked TapeExecutor => a) -> a
withTape _ k = k @{tapeLinked}

----------------------------------------------------------------------
-- Device discovery
----------------------------------------------------------------------

||| Tape's device-discovery candidates: the one (executor, dtype) cell it
||| runs, `TapeExecutor` at F64. A program concatenates the lists of the
||| backends it loaded and probes them:
||| `availableExecutors (Tape.executors tape ++ Torch.executors torch)`.
export
executors : TapeLib -> List SomeExecutor
executors lib = withTape lib [someExecutor {ex = TapeExecutor} {dt = F64}]
