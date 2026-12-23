||| Trains a 2-to-3 linear classifier on tape with SGD, and prints the loss
||| after one epoch and after the rest.
module Main

import Control.Linear.LIO
import Data.Linear.Notation
import Data.Vect

import Ml.Executor.Tape.Simple
import Ml.Train

%default total

inputs : Vect 5 (Vect 2 Double)
inputs = [[1.5, -2.7], [-3.2, 4.1], [5.7, 0.0], [-1.3, 8.8], [2.9, -1.4]]

targets : Vect 5 (Vect 3 Double)
targets = [[0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]]

sampleAt : Linked Ex => Fin 5 -> IO (Tensor [2] Ex F NoGrad, Tensor [3] Ex F NoGrad)
sampleAt i = do
  x <- tensor {dims=[2]} (FromVect (index i inputs))
  y <- tensor {dims=[3]} (FromVect (index i targets))
  pure (x, y)

batches : Linked Ex => IO (DataStream (Tensor [5, 2] Ex F NoGrad, Tensor [5, 3] Ex F NoGrad))
batches = do
  s <- stream NoShuffle (fromIndexed 5 (\n => maybe (sampleAt FZ) sampleAt (natToFin n 5)))
  pure (batched {b=5} {i=2} {o=3} s)

nllLoss : Linked Ex => (1 _ : Linear 2 3 Ex F WithGrad) ->
          (Tensor [5, 2] Ex F NoGrad, Tensor [5, 3] Ex F NoGrad) ->
          L IO {use = 1} (LPair (!* (Either ReplayError (Tensor [] Ex F WithGrad)))
                                (Linear 2 3 Ex F WithGrad))
nllLoss model (x, target) = do
  (MkBang (Right out) # model') <- forward {b=5} model (retypeGrad x)
    | (MkBang (Left err) # model') => pure1 (MkBang (Left err) # model')
  loss <- tnllLossMeanL {b=5} {n=3} out (retypeGrad target)
  pure1 (MkBang (Right loss) # model')

train : Linked Ex => IO (Either ReplayError (Double, Double))
train = Control.Linear.LIO.run $ do
  liftIO1 (tsetInitSeed {ex = Ex} 42)
  opt <- liftIO1 (sgd 0.03 defaultOpts)
  model <- runInitL (linear {i=2} {o=3})
  first <- liftIO1 batches
  (MkBang (Right (_, firstLoss)) # model') <- fitSupervised opt nllLoss first (simpleConfig 1) model
    | (MkBang (Left err) # model') => do discard model'; pure (Left err)
  rest <- liftIO1 batches
  (MkBang (Right (_, lastLoss)) # trained) <- fitSupervised opt nllLoss rest (simpleConfig 200) model'
    | (MkBang (Left err) # trained) => do discard trained; pure (Left err)
  discard trained
  pure (Right (firstLoss, lastLoss))

main : IO ()
main = do
  Just tape <- loadTape
    | Nothing => putStrLn "tape unavailable"
  Right (firstLoss, lastLoss) <- withTape tape train
    | Left err => putStrLn ("training failed: " ++ show err)
  putStrLn ("first epoch loss " ++ show firstLoss)
  putStrLn ("last epoch loss " ++ show lastLoss)
  putStrLn (if lastLoss < firstLoss then "trained" else "did not train")
