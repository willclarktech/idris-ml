module Test.Nn.Dropout

import Control.Linear.LIO
import Data.Linear.Notation
import Data.Vect

import Ml.Executor
import Ml.Nn.Dropout
import Ml.Nn.Linear
import Ml.Nn.Module
import Ml.Nn.Seq
import Ml.Rng
import Ml.Tensor
import Test.Harness

import Test.Config

read4 : Tensor [2, 2] TestExecutor TestDType g -> List Double
read4 t = [ primItem2d {ex=TestExecutor} t.tensorPtr i j
          | (i, j) <- the (List (Int, Int)) [(0,0),(0,1),(1,0),(1,1)] ]

-- Eval mode is identity (no masking).
evalIsIdentity : Linked TestExecutor => IO Bool
evalIsIdentity = do
  x   <- tensor {ex=TestExecutor} {dt=TestDType} {dims=[2, 2]} (FromVect [1.0, 2.0, 3.0, 4.0])
  Right out <- Control.Linear.LIO.run (do
           (MkBang o # m') <- forward {b=2} (the (Dropout 2 2 TestExecutor TestDType NoGrad) (setTraining False (dropout 0.5))) x
           discard m'
           pure o)
    | Left err => check ("evalIsIdentity: forward failed: " ++ show err) False
  check ("eval-mode dropout is identity (got " ++ show (read4 out) ++ ")")
        (read4 out == [1.0, 2.0, 3.0, 4.0])

-- p=0 training mode keeps everything (scale 1/(1-0) = 1).
zeroProbKeepsAll : Linked TestExecutor => IO Bool
zeroProbKeepsAll = do
  x   <- tensor {ex=TestExecutor} {dt=TestDType} {dims=[2, 2]} (FromVect [1.0, 2.0, 3.0, 4.0])
  Right out <- Control.Linear.LIO.run (do
           (MkBang o # m') <- forward {b=2} (the (Dropout 2 2 TestExecutor TestDType NoGrad) (dropout 0.0)) x
           discard m'
           pure o)
    | Left err => check ("zeroProbKeepsAll: forward failed: " ++ show err) False
  check ("p=0 training dropout keeps all (got " ++ show (read4 out) ++ ")")
        (read4 out == [1.0, 2.0, 3.0, 4.0])

-- `eval` must put Dropout into inference mode, the way PyTorch's `.eval()`
-- recurses into submodules. Without it inference keeps the training-time mask
-- and the 1/(1-p) survivor scaling, so a trained model scores well below what
-- it learned.
evalDisablesDropout : Linked TestExecutor => IO Bool
evalDisablesDropout = do
  x   <- tensor {ex=TestExecutor} {dt=TestDType} {dims=[2, 2]} (FromVect [1.0, 2.0, 3.0, 4.0])
  Right out <- Control.Linear.LIO.run (do
           infer <- eval (the (Dropout 2 2 TestExecutor TestDType WithGrad) (dropout 0.5))
           (MkBang o # m') <- forward {b=2} infer x
           discard m'
           pure o)
    | Left err => check ("evalDisablesDropout: forward failed: " ++ show err) False
  check ("eval puts dropout in inference mode (got " ++ show (read4 out) ++ ")")
        (read4 out == [1.0, 2.0, 3.0, 4.0])

-- The same through a chain: `eval` on a `Seq` has to reach the Dropout inside
-- it, which is how every example holds one.
evalDisablesDropoutInSeq : Linked TestExecutor => IO Bool
evalDisablesDropoutInSeq = do
  x   <- tensor {ex=TestExecutor} {dt=TestDType} {dims=[2, 2]} (FromVect [1.0, 2.0, 3.0, 4.0])
  Right out <- Control.Linear.LIO.run (do
           infer <- eval (the (Seq 2 2 TestExecutor TestDType WithGrad) (dropout 0.5 ~~> Nil))
           (MkBang o # m') <- forwardSeq {b=2} infer x
           discard m'
           pure o)
    | Left err => check ("evalDisablesDropoutInSeq: forward failed: " ++ show err) False
  check ("eval reaches dropout inside a Seq (got " ++ show (read4 out) ++ ")")
        (read4 out == [1.0, 2.0, 3.0, 4.0])

-- A recorded mask applies exactly: kept elements carry 1/(1-p), dropped
-- elements are zero. p=0.5 on [1,2,3,4] with keep-bits [1,0,0,1] is
-- [2,0,0,8] — any masking or scaling error shows in the values.
givenBitsForward : Linked TestExecutor => IO Bool
givenBitsForward = do
  x    <- tensor {ex=TestExecutor} {dt=TestDType} {dims=[2, 2]} (FromVect [1.0, 2.0, 3.0, 4.0])
  msrc <- recordedMasks "in-memory masks" [[True, False, False, True]]
  Right out  <- Control.Linear.LIO.run (do
            (MkBang o # m') <- forward {b=2} (the (Dropout 2 2 TestExecutor TestDType NoGrad) (dropoutWith msrc 0.5)) x
            discard m'
            pure o)
    | Left err => check ("givenBitsForward: forward failed: " ++ show err) False
  check ("recorded mask applies as 0 / 1/(1-p) (got " ++ show (read4 out) ++ ")")
        (read4 out == [2.0, 0.0, 0.0, 8.0])

-- Gradient flows through the recorded mask like through dropout: with
-- loss = sum(rowsums(out)^2), dL/dparam = 2 * rowsum * maskScale on kept
-- elements and exactly 0 on dropped ones.
givenBitsBackward : Linked TestExecutor => IO Bool
givenBitsBackward = do
  countBefore <- getParamCount {ex=TestExecutor}
  p    <- param {ex=TestExecutor} {dt=TestDType} {dims=[2, 2]} "test_dropout_mask_grad" (FromVect [1.0, 2.0, 3.0, 4.0])
  ones <- tensor {ex=TestExecutor} {dt=TestDType} {dims=[2]} (Const 1.0)
  zs   <- tensor {ex=TestExecutor} {dt=TestDType} {dims=[2]} Zeros
  msrc <- recordedMasks "in-memory masks" [[True, False, False, True]]
  Right out  <- Control.Linear.LIO.run (do
            (MkBang o # m') <- forward {b=2} (the (Dropout 2 2 TestExecutor TestDType WithGrad) (dropoutWith msrc 0.5)) p
            discard m'
            pure o)
    | Left err => check ("givenBitsBackward: forward failed: " ++ show err) False
  rows <- tmv out (retypeGrad ones)
  loss <- tmseLoss rows (retypeGrad zs)
  runBackward loss
  gs <- traverse (getParamGradAt {ex=TestExecutor} countBefore) (the (List Int) [0, 1, 2, 3])
  check ("gradient through the recorded mask (got " ++ show gs ++ ")")
        (gs == the (List Double) [8.0, 0.0, 0.0, 32.0])

-- A recorded source with no mask left fails the forward pass with its
-- `ReplayError`, and a chain holding the layer passes that failure up: the
-- Linear after the dropout does not run, so its output never exists.
exhaustedSourceFailsInSeq : Linked TestExecutor => IO Bool
exhaustedSourceFailsInSeq = do
  x    <- tensor {ex=TestExecutor} {dt=TestDType} {dims=[2, 2]} (FromVect [1.0, 2.0, 3.0, 4.0])
  w    <- tensor {ex=TestExecutor} {dt=TestDType} {dims=[2, 2]} (Const 1.0)
  bias <- tensor {ex=TestExecutor} {dt=TestDType} {dims=[2]} Zeros
  msrc <- recordedMasks "no masks" []
  let net = the (Seq 2 2 TestExecutor TestDType NoGrad)
              (dropoutWith msrc 0.5 ~~> MkLinear w bias ~~> Nil)
  out <- Control.Linear.LIO.run (do
           (MkBang o # m') <- forwardSeq {b=2} net x
           discard m'
           pure o)
  case out of
    Left (MkReplayError "no masks" (RanOut MaskDraws)) =>
      check "a chain passes up its dropout's exhausted mask source" True
    Left err => check ("a chain passes up its dropout's exhausted mask source (got " ++ show err ++ ")") False
    Right o  => check ("a chain passes up its dropout's exhausted mask source (got output "
                       ++ show (read4 o) ++ ")") False

export
tests : Linked TestExecutor => List (IO Bool)
tests = [ evalIsIdentity, zeroProbKeepsAll, evalDisablesDropout
        , evalDisablesDropoutInSeq, givenBitsForward, givenBitsBackward
        , exhaustedSourceFailsInSeq ]
