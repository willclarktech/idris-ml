||| The linear-resource (`L IO`) epoch loop — the migration counterpart of
||| `Train.Engine`'s IO loop. Lives in its own module beside `Train.Engine`
||| (which stays linear-import-free until Phase 9). Imports
||| `Data.Linear.Notation` (for `MkBang`/`!*`), **not** full `Data.Linear` —
||| the latter re-exports `Copies`, whose `Nil`/`(::)` shadow `[]`/`::` and
||| perturb `Nat`-literal defaulting (`Train.Engine`'s arithmetic is dense
||| with bare literals). `LPair`/`#` are `Builtin`. It reuses every
||| model-agnostic piece from `Train.Engine`
||| (early-stop machines, checkpoint resume/keep-best, NaN test, `shouldLog`)
||| and only re-expresses the two pieces that thread the model: the
||| generation bracket and the recursive epoch driver.
|||
||| The model `m` is a single-owner **linear** resource threaded through
||| `perEpoch` and each recursive call; it is never handed to metrics
||| (`MetricsFnL` is model-free — every real metrics callback ignores the
||| model anyway, reading C-registry / IORef state). This is what makes
||| "freeze/eval a model then reuse the stale handle" a compile-time error.
||| Coexists with `Train.Engine`; the IO loop is deleted when every caller
||| is on `L IO`.
module Ml.Train.EngineL

import Control.Linear.LIO
import Data.IORef
import Data.Linear.Notation
import System.Clock

import Ml.Checkpoint
import Ml.Executor
import Ml.Tensor
import Ml.Train.Engine
import Ml.Util
import Ml.Util.Log

%default total

||| Per-epoch generation bracket for the linear loop: the `L IO` analogue of
||| `Train.Engine.withEpoch`. Brackets `primEpochBegin`/`primEpochEnd` (+ the
||| mlx GC+drain) around a linear `act` that threads the model — `result` is
||| bound linearly (`act` is `use=1`) and returned once via `pure1`; the
||| begin/end/drain are ordinary `liftIO1` effects that don't touch it.
export
withEpochL : {0 ex : Executor} -> UserExecutorTraining ex => UserExecutorTransfer ex =>
             {0 a : Type} -> (1 act : L IO {use = 1} a) -> L IO {use = 1} a
withEpochL act = do
  liftIO1 (primIO (primEpochBegin {ex}))
  result <- act
  liftIO1 (when (backendTag {ex} == "mlx") $ do
             forceMajorGc
             _ <- drainManagedHandles
             pure ())
  liftIO1 (primIO (primEpochEnd {ex}))
  pure1 result

||| `logEpoch` for the linear loop: model-free (`MetricsFnL`), so it never
||| consumes the threaded model. Body mirrors `Train.Engine.logEpoch` minus
||| the `m` argument; the metrics pass still runs with autograd off. Plain
||| `IO` (no linear resources), lifted by the caller via `liftIO1`.
export
logEpochL : {0 ex : Executor} -> UserExecutorTraining ex =>
            MetricsFnL -> Clock Monotonic -> (epoch : Nat) -> (loss : Double) -> IO ()
logEpochL metrics t0 ep loss = do
  now <- clockTime Monotonic
  extra <- withNoGrad {ex} $ do
             e <- metrics
             if forceMetrics e then pure e else pure e
  liveH <- primIO (primLiveCount {ex})
  peakH <- primIO (primPeakLiveCount {ex})
  let memSuffix = "\tpeak=" ++ show (getRssMB 0) ++ "MB"
               ++ "\tcur=" ++ show (getCurrentRssMB 0) ++ "MB"
               ++ "\thandles=" ++ show liveH
               ++ "\tpeakhandles=" ++ show peakH
  logInfo $ "  " ++ formatElapsed t0 now ++ " " ++ show ep
           ++ "\tloss=" ++ showFix 6 loss ++ memSuffix ++ fmtMetrics extra

||| Halt-on-divergence for the linear loop: log the warning, thread the
||| (linear) model out beside the banged `(epoch, loss)`. The `L IO`
||| analogue of `Train.Engine.diverged`.
export
divergedL : {0 m : Type} -> Clock Monotonic -> Nat -> (1 _ : m) -> Double ->
            L IO {use = 1} (LPair (!* (Nat, Double)) m)
divergedL t0 ep m loss = do
  liftIO1 $ do
    now <- clockTime Monotonic
    logWarn $ "  " ++ formatElapsed t0 now ++ " Diverged (NaN) at epoch " ++ show ep
  pure1 (MkBang (ep, loss) # m)

-- The linear recursive driver: the `L IO` analogue of `epochLoopGo`. The
-- model `m` is threaded through `perEpoch` and each recursive call; it is
-- never handed to metrics. The result bangs `(epochsDone, loss)`, or the
-- error of the epoch that stopped the run, and carries the model out
-- linearly. `remaining` is the number of epochs left before `totalEpochs`.
epochLoopGoL :
  {0 ex : Executor} -> UserExecutorTraining ex => UserExecutorTransfer ex =>
  {0 e : Type} -> {0 m : Type} -> {0 s : Type} ->
  (remaining : Nat) -> (logEvery : Nat) -> MetricsFnL ->
  Maybe CheckpointPolicy -> IORef Double -> (nanIsDivergence : Bool) ->
  EarlyStopStep s -> (esTerminal : s -> Double -> Double) ->
  (perEpoch : (1 _ : m) -> Nat -> L IO {use = 1} (LPair (!* (Either e Double)) m)) ->
  Clock Monotonic -> s -> (lastLoss : Double) -> Nat -> (1 _ : m) ->
  L IO {use = 1} (LPair (!* (Either e (Nat, Double))) m)
epochLoopGoL Z logEvery metrics checkpoint bestRef nanIsDivergence
             esStep esTerminal perEpoch t0 st lastLoss ep m =
  pure1 (MkBang (Right (ep, esTerminal st lastLoss)) # m)
epochLoopGoL (S remaining) logEvery metrics checkpoint bestRef nanIsDivergence
             esStep esTerminal perEpoch t0 st lastLoss ep m = do
  (MkBang outcome # m') <- withEpochL {ex} $ do
    (MkBang outcome # m') <- perEpoch m ep
    liftIO1 (for_ outcome $ \loss =>
               when (shouldLog logEvery ep) $ logEpochL {ex} metrics t0 ep loss)
    pure1 (MkBang outcome # m')
  case outcome of
    Left err   => pure1 (MkBang (Left err) # m')
    Right loss =>
      if nanIsDivergence && isDiverged loss
        then do
          (MkBang done # m'') <- divergedL t0 ep m' loss
          pure1 (MkBang (Right done) # m'')
        else do
          liftIO1 (postEpoch {ex} checkpoint bestRef ep loss)
          dec <- liftIO1 (esStep t0 ep loss st)
          case dec of
            EsHalt     => pure1 (MkBang (Right (S ep, loss)) # m')
            EsKeep st' => epochLoopGoL {ex} remaining logEvery metrics checkpoint bestRef
                                       nanIsDivergence esStep esTerminal perEpoch t0
                                       st' loss (S ep) m'

||| The unified linear epoch loop — the `L IO` analogue of
||| `Train.Engine.runEpochLoop`, driving the linear `fit`. Same
||| responsibilities (terminator, generation bracket, NaN branch,
||| checkpointing, early stop) with the model threaded as a single-owner
||| linear resource end to end. An epoch that returns `Left` ends the loop
||| there: no logging, checkpoint or early-stop step runs for it, and the
||| error comes back beside the model.
export
runEpochLoopL :
  {0 ex : Executor} -> UserExecutorTraining ex => UserExecutorTransfer ex =>
  {0 e : Type} -> {0 m : Type} -> {0 s : Type} ->
  (totalEpochs : Nat) -> (logEvery : Nat) -> MetricsFnL ->
  Maybe CheckpointPolicy -> (bestRef : IORef Double) -> (nanIsDivergence : Bool) ->
  EarlyStopStep s -> (esInit : s) -> (esTerminal : s -> Double -> Double) ->
  (perEpoch : (1 _ : m) -> Nat -> L IO {use = 1} (LPair (!* (Either e Double)) m)) ->
  Clock Monotonic -> (startEp : Nat) -> (1 m0 : m) ->
  L IO {use = 1} (LPair (!* (Either e (Nat, Double))) m)
runEpochLoopL totalEpochs logEvery metrics checkpoint bestRef nanIsDivergence
              esStep esInit esTerminal perEpoch t0 startEp m0 =
  epochLoopGoL {ex} (minus totalEpochs startEp) logEvery metrics checkpoint bestRef
               nanIsDivergence esStep esTerminal perEpoch t0 esInit 0.0 startEp m0
