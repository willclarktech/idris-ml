||| Builds a tensor on tape, reads it back, and lists the devices tape's
||| discovery candidates probe as present.
module Main

import Data.Vect

import Ml.Executor.Tape.Simple

%default total

main : IO ()
main = do
  Just tape <- loadTape
    | Nothing => putStrLn "tape unavailable"
  value <- withTape tape (map tensorItem (the (IO (Tensor [] Ex F NoGrad)) (tensor (Const 1.5))))
  putStrLn ("tape " ++ show value)
  found <- availableExecutors (Tape.executors tape)
  putStrLn ("devices " ++ show (map deviceLabel found))
