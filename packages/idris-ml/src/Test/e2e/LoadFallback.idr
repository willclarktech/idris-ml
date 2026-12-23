||| A program that uses tape and torch, each loaded through its token.
|||
||| Run by `scripts/test-backend-load-fallback.sh` from a copy of its
||| `_app` directory with `libidrisml_torch` deleted: the tape part must
||| still run and `loadTorch` must return `Nothing`, rather than the
||| program stopping before `main` as it does when a backend library is
||| named by a `C:` declaration.
module LoadFallback

import Data.Vect

import Ml.Executor.Tape
import Ml.Executor.Torch

import Ml.Executor
import Ml.Tensor

scalar : {0 ex : Executor} -> Backend ex F64 => Double -> IO (Tensor [] ex F64 NoGrad)
scalar v = ioRerun (\_ =>
  MkTensor (dtCreateScalar {ex} {t = F64} v 0 (deviceStreamTag {ex})) Nothing)

scalarItem : {0 ex : Executor} -> Backend ex F64 => Double -> IO Double
scalarItem v = map tensorItem (scalar {ex} v)

main : IO ()
main = do
  putStrLn "main started"
  Just tape <- loadTape
    | Nothing => putStrLn "tape unavailable"
  tapeValue <- withTape tape (scalarItem {ex = TapeExecutor} 1.5)
  putStrLn ("tape " ++ show tapeValue)
  Just torch <- loadTorch
    | Nothing => putStrLn "torch unavailable"
  torchValue <- withTorch torch (scalarItem {ex = TorchExecutor TCpu} 2.0)
  putStrLn ("torch " ++ show torchValue)
