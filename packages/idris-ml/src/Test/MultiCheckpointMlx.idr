||| The mlx case of the checkpoint round-trip, after the tape and torch
||| cases of `Test.MultiCheckpoint`.
|||
||| Requires a build that links tape, torch and mlx:
|||
|||     make test-unit-multi-backend     # BACKEND=torch,tape,mlx
module Test.MultiCheckpointMlx

import Ml.Executor
import Ml.Tensor

import Test.MultiCheckpoint

export
tests : List (IO Bool)
tests = Test.MultiCheckpoint.tests ++ [roundTrip {ex=MlxExecutor MCpu} "mlx"]
