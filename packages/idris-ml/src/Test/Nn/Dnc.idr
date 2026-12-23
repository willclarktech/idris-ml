module Test.Nn.Dnc

import Control.Linear.LIO
import Data.Linear.Notation
import Data.List
import Data.Vect

import Ml.Executor
import Ml.Nn.Dnc
import Ml.Nn.Init
import Ml.Nn.Module
import Ml.Nn.Recurrent
import Ml.Tensor
import Test.Harness

import Test.Config

-- Small DNC: 2 read heads, 4 memory slots × width 3, hidden 8, in/out 2.
mkDnc : Linked TestExecutor => IO (Dnc 2 4 3 8 2 2 TestExecutor TestDType WithGrad)
mkDnc = runInit (dnc {r=2} {n=4} {m=3} {h=8} {i=2} {o=2})

-- A DNC reads its memory through at least one read head, so `dnc` refuses
-- r = 0 when it type-checks, before any parameter exists. `mkDnc` above
-- differs only in r and compiles. The message is matched without the proof's
-- type name, which toolchains spell `NonZero 0` or `IsSucc 0`.
failing "Can't find an implementation for"
  noReadHeads : IO (Dnc 0 4 3 8 2 2 TestExecutor TestDType WithGrad)
  noReadHeads = runInit (dnc {r=0} {n=4} {m=3} {h=8} {i=2} {o=2})

inp2 : Linked TestExecutor => IO (Tensor [2] TestExecutor TestDType WithGrad)
inp2 = retypeGrad <$> tensor {ex=TestExecutor} {dt=TestDType} {dims=[2]} (Const 0.5)

stepCarriesState : Linked TestExecutor => IO Bool
stepCarriesState = do
  d0 <- mkDnc
  x  <- inp2
  (o1, o2) <- Control.Linear.LIO.run (do
     (MkBang a # d1) <- recurStep d0 x
     (MkBang b # d2) <- recurStep d1 x
     discard d2
     pure (a, b))
  let v1 = primItem1d {ex=TestExecutor} o1.tensorPtr 0
  let v2 = primItem1d {ex=TestExecutor} o2.tensorPtr 0
  check ("DNC forward finite + memory state carried (got " ++ show v1 ++ ", " ++ show v2 ++ ")")
        (v1 == v1 && v2 == v2 && abs (v1 - v2) > 1.0e-9)

resetRestores : Linked TestExecutor => IO Bool
resetRestores = do
  d0 <- mkDnc
  x  <- inp2
  -- One cell threaded: first step (from cleared init) → out a; reset clears
  -- the carried state (params unchanged) → stepping again reproduces a.
  (oA, oR) <- Control.Linear.LIO.run (do
     (MkBang a # d1) <- recurStep d0 x
     (MkBang r # d2) <- recurStep (recurReset d1) x
     discard d2
     pure (a, r))
  let vA = primItem1d {ex=TestExecutor} oA.tensorPtr 0
  let vR = primItem1d {ex=TestExecutor} oR.tensorPtr 0
  check ("DNC recurReset restores first-step output (got " ++ show vA ++ " vs " ++ show vR ++ ")")
        (abs (vA - vR) < 1.0e-9)

paramsCompose : Linked TestExecutor => IO Bool
paramsCompose = do
  d0 <- mkDnc
  -- controller LSTM (6) + 11 head FCs (2 each = 22) + memory_init (1)
  -- + read_init (1) = 30.
  check ("Params (Dnc) composes 11 heads + controller + memInit + readInit (got " ++ show (length (params d0)) ++ ")")
        (length (params d0) == 30)

smartCtorNames : Linked TestExecutor => IO Bool
smartCtorNames = do
  _ <- mkDnc
  cnt <- getParamCount {ex=TestExecutor}
  names <- traverse (\i => getParamName {ex=TestExecutor} i) [0 .. cnt - 1]
  check "dnc nests controller/heads under dnc_0.*"
        (("dnc_0.controller.weight_ih" `elem` names) && ("dnc_0.read_keys.weight" `elem` names)
         && ("dnc_0.output.bias" `elem` names))

-- NoGrad-from-birth: `dnc {g=NoGrad}` builds every learnable param tape-free
-- (controller + 11 head FCs weakened via their grad-poly sub-ctors; memInit
-- weakened directly; the Kaiming read-out buffers + mask are NoGrad raw state).
noGradConstructs : Linked TestExecutor => IO Bool
noGradConstructs = do
  dn <- runInit (dnc {ex=TestExecutor} {dt=TestDType} {r=2} {n=4} {m=3} {h=8} {i=2} {o=2} {g=NoGrad})
  let flags = the (List Int) (map (\p => primRequiresGrad {ex=TestExecutor} p.paramPtr) (params dn))
  check ("dnc {g=NoGrad} all params tape-free (requires_grad " ++ show flags ++ ")")
        (all (== 0) flags)

export
tests : Linked TestExecutor => List (IO Bool)
tests = [stepCarriesState, resetRestores, paramsCompose, smartCtorNames, noGradConstructs]
