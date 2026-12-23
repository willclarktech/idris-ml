||| Checkpoint round-trip on every backend of a multi-backend build.
|||
||| `safetensors.c` is compiled once per linked backend, each copy under
||| that backend's rename header, so `saveAll {ex}` / `load {ex}` reach
||| `param_save_<b>` / `param_load_<b>` and that backend's own registry.
||| A build that compiled it for the primary only had no
||| `param_save_<b>` for the other backends, and the first save on one
||| of them aborted at FFI resolution.
|||
||| Requires the tape and torch libraries:
|||
|||     make test-unit-multi-backend-linux     # BACKEND=tape,torch
|||
||| The mlx case lives in `Test.MultiCheckpointMlx`.
module Test.MultiCheckpoint

import Data.Vect

import Ml.Checkpoint
import Ml.Executor
import Ml.Executor.Tape
import Ml.Executor.Torch
import Ml.Tensor
import Test.Harness

||| Register a one-element param holding 1.5 on `ex`, save, re-register
||| it at 99.0, load, and assert the value is back to 1.5.
export
roundTrip : {0 ex : Executor} -> Backend ex F64 => (label : String) -> IO Bool
roundTrip label = do
  path <- tempPath ("idris-ml-multi-checkpoint-" ++ label ++ ".safetensors")
  let name = "multi_checkpoint." ++ label
  _      <- tparam1dConst {ex} {dt=F64} {n=1} name 1.5
  saved  <- saveAll {ex} path
  p      <- tparam1dConst {ex} {dt=F64} {n=1} name 99.0
  loaded <- load {ex} path defaultLoadOpts
  let v = primItem1d {ex} p.tensorPtr 0
  ok1 <- check (label ++ ": saveAll returned ok") (saved == Right ())
  ok2 <- check (label ++ ": load returned ok") (loaded == Right ())
  ok3 <- check (label ++ ": value restored to 1.5 (got " ++ show v ++ ")") (v == 1.5)
  pure (ok1 && ok2 && ok3)

export
tests : Linked TapeExecutor => Linked (TorchExecutor TCpu) => List (IO Bool)
tests =
  [ roundTrip {ex=TorchExecutor TCpu} "torch"
  , roundTrip {ex=TapeExecutor} "tape"
  ]
