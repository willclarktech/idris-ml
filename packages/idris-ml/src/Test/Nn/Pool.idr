module Test.Nn.Pool

import Control.Linear.LIO
import Data.Linear.Notation
import Data.List
import Data.Vect

import Ml.Executor
import Ml.Nn.Module
import Ml.Nn.Pool
import Ml.Rng
import Ml.Tensor
import Test.Harness

import Test.Config

-- MaxPool2D, c=1 inH=2 inW=2, 2x2 window stride 2 over [[1,2],[3,4]] ->
-- max = 4. PoolOutDim 2 2 2 = 1, so output is 1 value. Batched b=1:
-- [1,4] -> [1,1].
maxPool2dComputes : Linked TestExecutor => IO Bool
maxPool2dComputes = do
  x   <- tensor {ex=TestExecutor} {dt=TestDType} {dims=[1, 4]} (FromVect [1.0, 2.0, 3.0, 4.0])
  let mp = the (MaxPool2D 1 2 2 2 2 2 2 4 1 TestExecutor TestDType WithGrad) MkMaxPool2D
  Right out <- Control.Linear.LIO.run (do
           (MkBang o # m') <- forward {b=1} mp (retypeGrad x)
           discard m'
           pure o)
    | Left err => check ("maxPool2dComputes: forward failed: " ++ show err) False
  let v = primItem2d {ex=TestExecutor} out.tensorPtr 0 0
  check ("MaxPool2D 2x2 over [[1,2],[3,4]] (got " ++ show v ++ ")") (v == 4.0)

-- MaxPool1D, c=1 len=4, window 2 stride 2 over [1,3,2,5] -> [3,5].
-- PoolOutDim 4 2 2 = 2. Batched b=1: [1,4] -> [1,2].
maxPool1dComputes : Linked TestExecutor => IO Bool
maxPool1dComputes = do
  x   <- tensor {ex=TestExecutor} {dt=TestDType} {dims=[1, 4]} (FromVect [1.0, 3.0, 2.0, 5.0])
  let mp = the (MaxPool1D 1 4 2 2 4 2 TestExecutor TestDType WithGrad) MkMaxPool1D
  Right out <- Control.Linear.LIO.run (do
           (MkBang o # m') <- forward {b=1} mp (retypeGrad x)
           discard m'
           pure o)
    | Left err => check ("maxPool1dComputes: forward failed: " ++ show err) False
  let vs = [ primItem2d {ex=TestExecutor} out.tensorPtr 0 j | j <- the (List Int) [0,1] ]
  check ("MaxPool1D window 2 over [1,3,2,5] (got " ++ show vs ++ ")") (vs == [3.0, 5.0])

paramsEmpty : IO Bool
paramsEmpty = do
  let mp = the (MaxPool1D 1 4 2 2 4 2 TestExecutor TestDType WithGrad) MkMaxPool1D
  check ("Params (MaxPool1D) = [] (got " ++ show (length (params mp)) ++ ")")
        (length (params mp) == 0)

export
tests : Linked TestExecutor => List (IO Bool)
tests = [maxPool2dComputes, maxPool1dComputes, paramsEmpty]
