||| Prints what `loadTorch` gives a program run without `libidrisml_torch`.
module Main

import Ml.Executor.Torch

%default total

main : IO ()
main = do
  Nothing <- loadTorch
    | Just _ => putStrLn "loaded"
  putStrLn "not loaded"
