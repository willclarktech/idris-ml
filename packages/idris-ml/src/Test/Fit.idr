module Test.Fit

import Control.Linear.LIO
import Control.Monad.Either
import Data.IORef
import Data.Linear.Notation
import Data.Vect

import Ml.DataStream
import Ml.Dataset
import Ml.Executor
import Ml.Fit
import Ml.GradScaler
import Ml.Nn.Dropout
import Ml.Nn.Module
import Ml.Optimizer
import Ml.Rng
import Ml.Tensor
import Ml.Train
import Test.Harness

import Test.Config

-- Registered scalar param (mirrors Test.Optimizer / Test.TrainEngine).
mkW : String -> Double -> IO (Tensor [] TestExecutor TestDType WithGrad)
mkW name v = do
  wptr <- ioRerun (\_ => primCreateScalar {ex=TestExecutor} v 1)
  _ <- ioRerun (\_ => primParamRegister {ex=TestExecutor} name wptr)
  pure (MkTensor wptr (Just name))

units : DataStream ()
units = generate (pure ())

-- A linear box around a `Double` "model": pattern-matching it consumes the
-- linear value and rebinds the payload unrestricted (a bare `Double` model
-- has no constructor to match, so it can't be read out of the linear slot).
record LBox where
  constructor MkLBox
  unLBox : Double

-- fitSupervised: loss = w*w from w=2.0 at lr=0.1 → w *= 0.8 each epoch;
-- after 5 epochs w = 2*0.8^5 = 0.655 < 1.0.
fitSupervisedConverges : Linked TestExecutor => IO Bool
fitSupervisedConverges = do
  w <- mkW "fit_sup_w" 2.0
  opt <- sgd {ex=TestExecutor} 0.1 defaultOpts
  Control.Linear.LIO.run (do
    (MkBang _ # ()) <- fitSupervised {ex=TestExecutor} {e=Void} opt
      (\(), () => do loss <- liftIO1 (tmul w w); pure1 (MkBang (Right loss) # ()))
      units (simpleConfig 5) ()
    let v = tensorItem w
    liftIO1 (check ("fitSupervised converges (w 2.0 -> " ++ show v ++ ")") (v < 1.0)))

-- Recurrent/two-phase are Step folds, not driver variants: a Step that
-- folds two "timesteps" into one loss. loss = 2w², grad = 4w, lr 0.05 →
-- w *= 0.8 each epoch; after 5, w = 0.8^5 = 0.328 < 1.0.
recStep : Tensor [] TestExecutor TestDType WithGrad -> Optimizer TestExecutor -> EpochStep Void () ()
recStep w opt () () = do
  l1 <- liftIO1 (tmul w w)
  l2 <- liftIO1 (tmul w w)
  summed <- liftIO1 (tadd l1 l2)
  d <- liftIO1 (trainStep opt summed)
  pure1 (MkBang (Right d) # ())

recurrentFoldConverges : IO Bool
recurrentFoldConverges = do
  w <- mkW "fit_rec_w" 1.0
  opt <- sgd {ex=TestExecutor} 0.05 defaultOpts
  Control.Linear.LIO.run (do
    (MkBang _ # ()) <- fit {ex=TestExecutor} (recStep w opt) opt units (simpleConfig 5) ()
    let v = tensorItem w
    liftIO1 (check ("recurrent Step-fold converges (w=" ++ show v ++ ")") (v < 1.0)))

-- Mixed precision via fitSupervisedMixed. On tape F64 the scaler never
-- overflows (scale 1.0), so it trains identically to single precision —
-- this exercises the scaled path + nanHalts=False wiring end to end.
fitMixedTrains : Linked TestExecutor => IO Bool
fitMixedTrains = do
  w <- mkW "fit_mix_w" 2.0
  opt <- sgd {ex=TestExecutor} 0.1 defaultOpts
  gs <- gradScaler {ex=TestExecutor} {dt=TestDType} 1.0 2.0 0.5 1000
  Control.Linear.LIO.run (do
    (MkBang _ # ()) <- fitSupervisedMixed {ex=TestExecutor} {e=Void} opt gs
      (\(), () => do loss <- liftIO1 (tmul w w); pure1 (MkBang (Right loss) # ()))
      units (simpleConfig 5) ()
    let v = tensorItem w
    liftIO1 (check ("fitSupervisedMixed trains (w 2.0 -> " ++ show v ++ ")") (v < 1.0)))

-- Full-pass epochs: a stream advertising `epochLen = Just k` makes ONE
-- fit epoch do k steps (a full dataset pass), not 1. loss=w², lr 0.1 →
-- w *= 0.8 per step; one epoch over epochLen=3 → w = 2*0.8³ = 1.024,
-- whereas the old one-step-per-epoch behaviour would give 2*0.8 = 1.6.
fitFullPassMultiStep : Linked TestExecutor => IO Bool
fitFullPassMultiStep = do
  w <- mkW "fit_fp_w" 2.0
  opt <- sgd {ex=TestExecutor} 0.1 defaultOpts
  let s3 = the (DataStream ()) (MkDataStream (pure ()) (Just 3))
  Control.Linear.LIO.run (do
    (MkBang _ # ()) <- fitSupervised {ex=TestExecutor} {e=Void} opt
      (\(), () => do loss <- liftIO1 (tmul w w); pure1 (MkBang (Right loss) # ()))
      s3 (simpleConfig 1) ()
    let v = tensorItem w
    -- Tolerance 1e-6, not 1e-9: mlx's F64 accumulation lands at 1.02399993
    -- (~7e-8 off) where tape/torch hit 1.024 exactly. The assertion only
    -- needs to separate correct multi-step (1.024) from one-step (1.6).
    liftIO1 (check ("fit full-pass runs epochLen steps/epoch (w 2.0 -> " ++ show v ++ " ~ 1.024)")
          (abs (v - 1.024) < 1.0e-6)))

-- fitCustom: the optimizer-free driver for non-gradient training
-- (tabular RL). A pure Double "model" halved each epoch by the
-- EpochStep — no registered params, no optimizer, no trainStep.
-- Proves the model threads through epochs and the loop runs the
-- requested count: 2.0 * 0.5^5 = 0.0625 over 5 epochs.
fitCustomThreadsModel : IO Bool
fitCustomThreadsModel =
  Control.Linear.LIO.run (do
    (MkBang (Right (epochs, _)) # MkLBox vFin) <- fitCustom {ex=TestExecutor} {e=Void} {m=LBox} {batch=()}
      (\(MkLBox v), () => pure1 (MkBang (Right (v * 0.5)) # MkLBox (v * 0.5))) units (simpleConfig 5) (MkLBox 2.0)
      | (MkBang (Left v) # MkLBox _) => liftIO1 (absurd v)
    liftIO1 (check ("fitCustom threads pure model (2.0 -> " ++ show vFin ++ " ~ 0.0625, "
           ++ show epochs ++ " epochs)")
          (abs (vFin - 0.0625) < 1.0e-12 && epochs == 5)))

-- A replay fixture one draw short: each step draws one uniform and halves
-- the model by it, and the fixture holds two. The third step's draw fails,
-- so `fit` stops there with the fixture's `RanOut UniformDraws`: no later
-- step runs, the model is the one the two served steps left, and no epoch
-- after the failure is counted.
fitStopsAtShortReplay : IO Bool
fitStopsAtShortReplay = do
  rng   <- replayRng "two uniforms" [0.5, 0.25] [] []
  steps <- newIORef (the Nat 0)
  let step : EpochStep ReplayError LBox ()
      step (MkLBox v) () = do
        Right u <- liftIO1 (runEitherT rng.uniform)
          | Left err => pure1 (MkBang (Left err) # MkLBox v)
        liftIO1 (modifyIORef steps S)
        pure1 (MkBang (Right (v * u)) # MkLBox (v * u))
  Control.Linear.LIO.run (do
    (MkBang outcome # MkLBox vFin) <- fitCustom {ex=TestExecutor} step units (simpleConfig 5) (MkLBox 8.0)
    ran <- liftIO1 (readIORef steps)
    let name = "fit stops at the draw past a short fixture (ran " ++ show ran
               ++ " steps, model " ++ show vFin ++ ")"
    case outcome of
      Left (MkReplayError "two uniforms" (RanOut UniformDraws)) =>
        liftIO1 (check name (ran == 2 && vFin == 1.0))
      Left err          => liftIO1 (check (name ++ ": " ++ show err) False)
      Right (epochs, _) => liftIO1 (check (name ++ ": finished " ++ show epochs ++ " epochs") False))

-- A dropout model whose recorded mask source holds two masks, trained for
-- five epochs of one step each. The third step's forward pass cannot draw
-- its mask, so `fitSupervised` stops there with the source's `RanOut
-- MaskDraws`: the loss function ran three times, the optimizer stepped
-- twice, and the error comes back beside the model rather than ending the
-- process.
fitStopsAtShortMaskSource : Linked TestExecutor => IO Bool
fitStopsAtShortMaskSource = do
  p     <- param {ex=TestExecutor} {dt=TestDType} {dims=[1, 2]} "fit_dropout_p" (FromVect [1.0, 2.0])
  msrc  <- recordedMasks "two masks" [[True, True], [True, False]]
  calls <- newIORef (the Nat 0)
  opt   <- sgd {ex=TestExecutor} 0.1 defaultOpts
  let lossFn : (1 _ : Dropout 2 2 TestExecutor TestDType WithGrad) -> () ->
               L IO {use = 1} (LPair (!* (Either ReplayError (Tensor [] TestExecutor TestDType WithGrad)))
                                     (Dropout 2 2 TestExecutor TestDType WithGrad))
      lossFn m () = do
        liftIO1 (modifyIORef calls S)
        (MkBang (Right y) # m') <- forward {b=1} m p
          | (MkBang (Left err) # m') => pure1 (MkBang (Left err) # m')
        -- Fresh per step: the backend frees non-grad inputs after each
        -- optimizer step.
        loss <- liftIO1 (do ones <- tensor {dims=[2]} (Const 1.0)
                            zs   <- tensor {dims=[1]} Zeros
                            rows <- tmv y (retypeGrad ones)
                            tmseLoss rows (retypeGrad zs))
        pure1 (MkBang (Right loss) # m')
  Control.Linear.LIO.run (do
    (MkBang outcome # m') <- fitSupervised {ex=TestExecutor} opt lossFn units (simpleConfig 5)
                                           (dropoutWith msrc 0.5)
    discard m'
    ran <- liftIO1 (readIORef calls)
    let name = "fitSupervised stops at the forward pass past a short mask source (ran "
               ++ show ran ++ " forward passes)"
    case outcome of
      Left (MkReplayError "two masks" (RanOut MaskDraws)) => liftIO1 (check name (ran == 3))
      Left err                                            => liftIO1 (check (name ++ ": " ++ show err) False)
      Right (epochs, _)                                   => liftIO1 (check (name ++ ": finished " ++ show epochs ++ " epochs") False))

-- P1 regression: in-memory training data across epochs. `fromVect` of
-- device tensors caches one fixed handle per index; the backend frees
-- non-grad input tensors after each optimizer step (they're assumed
-- per-epoch-fresh, freed by the tape arena reset), so epoch 2's pull of a
-- `fromVect`-cached handle reads freed memory ("invalid memory reference",
-- reproduced). `fromVectIO` honours `item`'s fresh-per-access contract:
-- it holds host values and materialises a NEW tensor per access, so each
-- epoch gets live handles. The loss is data-only (no params), so the same
-- host data must give the SAME loss in epoch 2 as epoch 1.
fromVectIOMultiEpochSafe : Linked TestExecutor => IO Bool
fromVectIOMultiEpochSafe = do
  let rows : Vect 2 (Vect 2 Double, Vect 2 Double)
          := [([1.0, 2.0], [1.0, 0.0]), ([3.0, 4.0], [0.0, 1.0])]
  let ds : Dataset (Tensor [2] TestExecutor TestDType NoGrad, Tensor [2] TestExecutor TestDType NoGrad)
         := fromVectIO rows (\(xs, ys) => do
              x <- tensor {dims=[2]} (FromVect xs)
              y <- tensor {dims=[2]} (FromVect ys)
              pure (x, y))
  s <- stream NoShuffle ds
  let bs = batched {b=2} {i=2} {o=2} s
  opt <- sgd {ex=TestExecutor} 0.1 defaultOpts
  -- epoch 1: pull batch, record the data-only loss, then a train step whose
  -- backward + arena reset frees this epoch's input tensors.
  (xb1, yb1) <- bs.next
  l1 <- the (IO (Tensor [] TestExecutor TestDType WithGrad))
            (tnllLossMean {b=2} {n=2} (retypeGrad xb1) (retypeGrad yb1))
  let v1 = tensorItem l1
  _ <- trainStep opt l1
  -- epoch 2: the stream wraps and re-materialises FRESH tensors from the
  -- retained host rows (a `fromVect` cache would be freed memory here).
  (xb2, yb2) <- bs.next
  l2 <- the (IO (Tensor [] TestExecutor TestDType WithGrad))
            (tnllLossMean {b=2} {n=2} (retypeGrad xb2) (retypeGrad yb2))
  let v2 = tensorItem l2
  check ("fromVectIO survives 2 epochs (l1=" ++ show v1 ++ " l2=" ++ show v2 ++ ")")
        (v1 == v2)

export
tests : Linked TestExecutor => List (IO Bool)
tests = [ fitSupervisedConverges
        , recurrentFoldConverges, fitMixedTrains, fitFullPassMultiStep
        , fitCustomThreadsModel, fitStopsAtShortReplay, fitStopsAtShortMaskSource
        , fromVectIOMultiEpochSafe ]
