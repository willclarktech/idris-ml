||| Tests for `toExecutor` between tape and torch-on-CPU: the
||| intra-backend fast path (matching `backendTag` → in-place
||| primIntraMigrate) and the cross-backend host round-trip both ways
||| (differing tags).
|||
||| Requires the tape and torch libraries:
|||
|||     make test-unit-multi-backend-linux     # BACKEND=tape,torch
|||
||| `make test` (single-backend) does NOT include this module: the
||| per-backend `UserExecutorTransfer` instances reach tape and torch
||| C symbols by name, and a single-backend build builds only one
||| backend library.
||| The cases that also need mlx live in `Test.TransferMlx`.
module Test.Transfer

import Data.List
import Data.Vect

import Ml.Executor
import Ml.Executor.Tape
import Ml.Executor.Torch
import Ml.Tensor
import Test.Harness

----------------------------------------------------------------------
-- Helpers
----------------------------------------------------------------------

||| Create a 4-element Tensor on the destination backend using its
||| `UserExecutorTransfer.primCreateFromHost`. Mirrors the helper in
||| `Example.Transfer` so the test exercises the same code path.
|||
||| Every side-effecting step (alloc, write, create, free) goes
||| through `primIO` so Idris-2's Chez codegen sequences them with
||| `%World` instead of let-laziness. The naive let-chain version
||| got hoisted to a module-level CSE'd constant whose lambda body
||| references buffers allocated at module load — every subsequent
||| call to the constant re-ran the frees on the same pointers and
||| tripped libsystem_malloc's "pointer being freed was not
||| allocated" abort.
export
makeVec4 : {0 ex : Type} -> {0 dt : DType} ->
           UserExecutorTransfer ex => RuntimeDType dt => Compatible ex dt =>
           (Double, Double, Double, Double) ->
           IO (Tensor [4] ex dt WithGrad)
makeVec4 (a, b, c, dd) = do
  buf  <- primIO (\w => MkIORes (primAllocHost   {ex} 4)        w)
  buf1 <- primIO (\w => MkIORes (prim__setDouble buf  0 a)     w)
  buf2 <- primIO (\w => MkIORes (prim__setDouble buf1 1 b)     w)
  buf3 <- primIO (\w => MkIORes (prim__setDouble buf2 2 c)     w)
  buf4 <- primIO (\w => MkIORes (prim__setDouble buf3 3 dd)    w)
  sh   <- primIO (\w => MkIORes (primAllocIntHost {ex} 1)       w)
  sh1  <- primIO (\w => MkIORes (primSetIntHost   {ex} sh 0 4)  w)
  ptr  <- primIO (\w =>
            MkIORes (primCreateFromHost {ex} buf4 sh1 1 1 (dtypeTag {t=dt})) w)
  _ <- primIO (\w => MkIORes (primFreeIntHost {ex} sh1)  w)
  _ <- primIO (\w => MkIORes (primFreeHost    {ex} buf4) w)
  pure (MkTensor ptr Nothing)

export
read4 : {0 ex : Type} -> {0 dt : DType} -> UserExecutorCore ex =>
        Tensor [4] ex dt WithGrad ->
        (Double, Double, Double, Double)
read4 t =
  ( primItem1d {ex} t.tensorPtr 0
  , primItem1d {ex} t.tensorPtr 1
  , primItem1d {ex} t.tensorPtr 2
  , primItem1d {ex} t.tensorPtr 3 )

export
expected : (Double, Double, Double, Double)
expected = (1.0, 2.0, 3.0, 4.0)

||| Value-preservation gate. Inputs (1.0, 2.0, 3.0, 4.0) are exactly
||| representable in F32 so the F32 hop should also exact-match.
export
matchesExpected : (Double, Double, Double, Double) -> Bool
matchesExpected (a, b, c, d) =
  let (ea, eb, ec, ed) = Transfer.expected
      delta = abs (a - ea) + abs (b - eb) + abs (c - ec) + abs (d - ed)
  in delta < 0.000001

||| A case whose move onto MPS was refused by the host (no Metal
||| device, or a libtorch built without MPS) is skipped, not run on the
||| null handle the refusal returns.
export
skipWithoutMps : String -> ExecutorError -> IO Bool
skipWithoutMps name err = do
  putStrLn ("  SKIP: " ++ name ++ ": MPS is unavailable (" ++ show err ++ ")")
  pure True

----------------------------------------------------------------------
-- Intra-backend smoke (matching backendTag → primIntraMigrate)
----------------------------------------------------------------------

||| Trivially exercises the same-backendTag fast path on Tape.
||| Always works regardless of which other backends are linked
||| (uses only `tensor_to_device_tape`, which is always present in
||| any build that includes tape).
export
intraTapeSmoke : IO Bool
intraTapeSmoke = do
  src <- makeVec4 {ex=TapeExecutor} {dt = F64} expected
  dst <- toExecutor TapeExecutor src
  check "intra-backend TapeExecutor→TapeExecutor preserves value"
        (matchesExpected (read4 dst))

||| Intra-Torch fast path: TorchExecutor TCpu → TorchExecutor TMps. Exercises
||| libtorch's `.to("mps")` in-place migration via primIntraMigrate,
||| and skips on a host without MPS.
||| Requires the F32 source — libtorch's MPS rejects F64
||| construction (the `Compatible (TorchExecutor TMps) F64` non-instance
||| pre-empts the type, but we still need to land on F32 at runtime).
export
intraTorchHwSmoke : Linked (TorchExecutor TCpu) => IO Bool
intraTorchHwSmoke = do
  -- Build F64 then narrow to F32 via tcastUnsafe — keeps the cast
  -- path exercised alongside the direct F32 create the
  -- f32StorageProbe / roundtripF32Smoke tests below use.
  src64 <- makeVec4 {ex=TorchExecutor TCpu} {dt = F64} expected
  src   <- tcastUnsafe F32 src64
  Right dst <- toExecutorChecked (TorchExecutor TMps) src
    | Left err => skipWithoutMps "intra-torch TorchExecutor TCpu→TMps" err
  check "intra-torch TorchExecutor TCpu→TMps preserves value"
        (matchesExpected (read4 dst))

----------------------------------------------------------------------
-- Cross-backend smoke (differing backendTag → host round-trip)
----------------------------------------------------------------------

||| TapeExecutor → TorchExecutor TCpu. The simplest cross-backend hop. F64
||| throughout; both ends admit F64.
export
crossTapeToTorchSmoke : IO Bool
crossTapeToTorchSmoke = do
  src <- makeVec4 {ex=TapeExecutor} {dt = F64} expected
  dst <- toExecutor (TorchExecutor TCpu) src
  check "cross-backend TapeExecutor→TorchExecutor TCpu preserves value"
        (matchesExpected (read4 dst))

||| TorchExecutor TCpu → TapeExecutor. The reverse hop of
||| crossTapeToTorchSmoke.
crossTorchToTapeSmoke : IO Bool
crossTorchToTapeSmoke = do
  src <- makeVec4 {ex=TorchExecutor TCpu} {dt = F64} expected
  dst <- toExecutor TapeExecutor src
  check "cross-backend TorchExecutor TCpu→TapeExecutor preserves value"
        (matchesExpected (read4 dst))

----------------------------------------------------------------------
-- F32 storage probes (dtag-threaded primCreateFromHost)
----------------------------------------------------------------------

||| 0.1 is not representable in F32; the nearest F32 value read back
||| as a double is 0.100000001490116…. A create-from-host that honours
||| `dt = F32` must round; one that silently builds F64 storage (the
||| pre-dtag bug this guards against) preserves 0.1 exactly.
f32Rounded : Double
f32Rounded = 0.10000000149011612

||| True iff `a` is 0.1-rounded-to-F32 (storage really is F32).
roundsToF32 : Double -> Bool
roundsToF32 a = abs (a - f32Rounded) < 0.000000000001

export
f32StorageProbe : {0 ex : Type} ->
                  UserExecutorTransfer ex => Compatible ex F32 =>
                  String -> IO Bool
f32StorageProbe label = do
  t <- makeVec4 {ex} {dt = F32} (0.1, 2.0, 3.0, 4.0)
  let (a, _, _, _) = read4 t
  check ("F32 create-from-host on " ++ label ++ " stores real F32 storage")
        (roundsToF32 a)

----------------------------------------------------------------------
-- Public test list
----------------------------------------------------------------------

||| The tape and torch-on-CPU cases. `Test.TransferMlx.tests` runs
||| these too, interleaved with the mlx and Metal cases.
export
tests : Linked (TorchExecutor TCpu) => List (IO Bool)
tests =
  [ intraTapeSmoke
  , intraTorchHwSmoke
  , crossTapeToTorchSmoke
  , crossTorchToTapeSmoke
  , f32StorageProbe {ex=TapeExecutor} "TapeExecutor"
  , f32StorageProbe {ex=TorchExecutor TCpu} "TorchExecutor TCpu"
  ]
