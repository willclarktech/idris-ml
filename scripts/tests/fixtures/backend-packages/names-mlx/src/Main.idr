||| Names `MlxExecutor` in a program that does not depend on `idris-ml-mlx`.
module Main

import Data.Vect

import Ml.Executor.Tape.Simple

%default total

mlxScalar : Backend (MlxExecutor MCpu) F64 => IO (Tensor [] (MlxExecutor MCpu) F64 NoGrad)
mlxScalar = tensor (Const 1.5)

main : IO ()
main = putStrLn "names-mlx built"
