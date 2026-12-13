||| Tests for `toExecutor` that need mlx or torch on Metal: the
||| intra-torch CPU→MPS fast path, the hops through mlx, and the F32
||| round-trip across both GPUs.
|||
||| Requires a build that links tape, torch and mlx on macOS:
|||
|||     make test-unit-multi-backend     # BACKEND=torch,tape,mlx
|||
||| The intra-mlx fast path is exercised by `roundtripF32Smoke`, whose
||| MGpu→MCpu leg goes through the intra-mlx primIntraMigrate.
module Test.TransferMlx

import Data.Vect

import Ml.Executor
import Ml.Tensor
import Test.Harness

import Test.Transfer

----------------------------------------------------------------------
-- Intra-backend smoke (matching backendTag → primIntraMigrate)
----------------------------------------------------------------------

||| Intra-Torch fast path: TorchExecutor TCpu → TorchExecutor TMps. Exercises
||| libtorch's `.to("mps")` in-place migration via primIntraMigrate.
||| Requires the F32 source — libtorch's MPS rejects F64
||| construction (the `Compatible (TorchExecutor TMps) F64` non-instance
||| pre-empts the type, but we still need to land on F32 at runtime).
intraTorchHwSmoke : IO Bool
intraTorchHwSmoke = do
  -- Build F64 then narrow to F32 via tcastUnsafe — keeps the cast
  -- path exercised alongside the direct F32 create the
  -- f32StorageProbe / roundtripF32Smoke tests below use.
  src64 <- makeVec4 {ex=TorchExecutor TCpu} {dt = F64} expected
  src   <- tcastUnsafe F32 src64
  dst   <- toExecutor (TorchExecutor TMps) src
  check "intra-torch TorchExecutor TCpu→TMps preserves value"
        (matchesExpected (read4 dst))

-- (intra-mlx fast path is exercised by `roundtripF32Smoke` below,
-- whose MGpu→MCpu leg goes through the intra-mlx primIntraMigrate;
-- a separate direct smoke would duplicate that coverage.)

----------------------------------------------------------------------
-- Cross-backend smoke (differing backendTag → host round-trip)
----------------------------------------------------------------------

||| TorchExecutor TCpu → MlxExecutor MCpu. F64 round-trip through host buffer.
crossTorchToMlxSmoke : IO Bool
crossTorchToMlxSmoke = do
  src <- makeVec4 {ex=TorchExecutor TCpu} {dt = F64} expected
  dst <- toExecutor (MlxExecutor MCpu) src
  check "cross-backend TorchExecutor TCpu→MlxExecutor MCpu preserves value"
        (matchesExpected (read4 dst))

||| MlxExecutor MCpu → TapeExecutor. Closes the F64 round-trip from
||| crossTorchToMlxSmoke's perspective.
crossMlxToTapeSmoke : IO Bool
crossMlxToTapeSmoke = do
  src <- makeVec4 {ex=MlxExecutor MCpu} {dt = F64} expected
  dst <- toExecutor TapeExecutor src
  check "cross-backend MlxExecutor MCpu→TapeExecutor preserves value"
        (matchesExpected (read4 dst))

||| 3-step F64 hop: TapeExecutor → TorchExecutor TCpu → MlxExecutor MCpu → TapeExecutor.
||| End-to-end value preservation across two cross-backend host
||| round-trips.
roundtripF64Smoke : IO Bool
roundtripF64Smoke = do
  v0 <- makeVec4 {ex=TapeExecutor} {dt = F64} expected
  v1 <- toExecutor (TorchExecutor TCpu) v0
  v2 <- toExecutor (MlxExecutor MCpu) v1
  v3 <- toExecutor TapeExecutor v2
  check "F64 roundtrip TapeExecutor→Torch→Mlx→TapeExecutor preserves value"
        (matchesExpected (read4 v3))

----------------------------------------------------------------------
-- F32 round-trip
----------------------------------------------------------------------

||| 4-step F32 hop: TorchExecutor TCpu → TMps → MlxExecutor MGpu →
||| MlxExecutor MCpu → TorchExecutor TCpu. Mirrors Example.Transfer's
||| Part 3. Inputs are exactly representable in F32, so the hop must
||| exact-match end-to-end. Before the dtag threading this crashed the
||| unit-test harness at process-exit GC: the mlx leg's "F32" tensor
||| was really F64 storage and the tensor-guardian's free tripped an
||| MPS dtype-validation assertion.
roundtripF32Smoke : IO Bool
roundtripF32Smoke = do
  v0 <- makeVec4 {ex=TorchExecutor TCpu} {dt = F32} expected
  v1 <- toExecutor (TorchExecutor TMps) v0
  v2 <- toExecutor (MlxExecutor MGpu) v1
  v3 <- toExecutor (MlxExecutor MCpu) v2
  v4 <- toExecutor (TorchExecutor TCpu) v3
  check "F32 roundtrip Torch TCpu→TMps→MlxGpu→MlxCpu→TCpu preserves value"
        (matchesExpected (read4 v4))

----------------------------------------------------------------------
-- Public test list
----------------------------------------------------------------------

||| Every transfer case, in the order the macOS suite has always run
||| them; the tape and torch-on-CPU ones come from `Test.Transfer`.
export
tests : List (IO Bool)
tests =
  [ intraTapeSmoke
  , intraTorchHwSmoke
  , crossTapeToTorchSmoke
  , crossTorchToMlxSmoke
  , crossMlxToTapeSmoke
  , roundtripF64Smoke
  , f32StorageProbe {ex=TapeExecutor} "TapeExecutor"
  , f32StorageProbe {ex=TorchExecutor TCpu} "TorchExecutor TCpu"
  , f32StorageProbe {ex=MlxExecutor MCpu} "MlxExecutor MCpu"
  , roundtripF32Smoke
  ]
