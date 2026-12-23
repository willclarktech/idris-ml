||| The mlx case of the checkpoint round-trip, after the tape and torch
||| cases of `Test.MultiCheckpoint`.
|||
||| Requires the tape, torch and mlx libraries:
|||
|||     make test-unit-multi-backend     # BACKEND=torch,tape,mlx
module Test.MultiCheckpointMlx

import Ml.Executor
import Ml.Executor.Mlx
import Ml.Executor.Tape
import Ml.Executor.Torch
import Ml.Tensor

import Test.MultiCheckpoint

export
tests : Linked TapeExecutor => Linked (TorchExecutor TCpu) => Linked (MlxExecutor MCpu) =>
        List (IO Bool)
tests = Test.MultiCheckpoint.tests ++ [roundTrip {ex=MlxExecutor MCpu} "mlx"]
