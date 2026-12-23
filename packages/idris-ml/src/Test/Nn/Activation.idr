module Test.Nn.Activation

import Control.Linear.LIO
import Data.Linear.Notation
import Data.Vect

import Ml.Executor
import Ml.Nn.Activation
import Ml.Nn.Module
import Ml.Rng
import Ml.Tensor
import Test.Harness

import Test.Config

read4 : Tensor [2, 2] TestExecutor TestDType g -> List Double
read4 t = [ primItem2d {ex=TestExecutor} t.tensorPtr i j
          | (i, j) <- the (List (Int, Int)) [(0,0),(0,1),(1,0),(1,1)] ]

-- relu zeroes negatives, passes positives — elementwise over the batch.
reluForward : Linked TestExecutor => IO Bool
reluForward = do
  x   <- tensor {ex=TestExecutor} {dt=TestDType} {dims=[2, 2]}
                (FromVect [-1.0, 2.0, -3.0, 4.0])
  Right out <- Control.Linear.LIO.run (do
           (MkBang o # m') <- forward {b=2} (the (Activation 2 2 TestExecutor TestDType NoGrad) reluA) x
           discard m'
           pure o)
    | Left err => check ("reluForward: forward failed: " ++ show err) False
  check ("Activation relu forward (got " ++ show (read4 out) ++ ")")
        (read4 out == [0.0, 2.0, 0.0, 4.0])

-- Activation is stateless.
noParams : IO Bool
noParams =
  check "Params (Activation) is empty"
        (length (params (the (Activation 2 2 TestExecutor TestDType NoGrad) reluA)) == 0)

export
tests : Linked TestExecutor => List (IO Bool)
tests = [reluForward, noParams]
