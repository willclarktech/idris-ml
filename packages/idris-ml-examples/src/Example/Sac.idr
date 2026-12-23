module Example.Sac

import Control.Linear.LIO
import Control.Monad.Either
import Data.IORef
import Data.Linear.Notation
import Data.List
import Data.String
import Data.Vect
import System

import Gym.ClassicControl.Pendulum
import Gym.Env
import Gym.Vector
import Ml
import Ml.Array
import Ml.Checkpoint
import Ml.Compat.Random
import Ml.Fit
import Ml.Floating
import Ml.Math
import Ml.RL.ReplayBuffer
import Ml.Rng
import Ml.Sampler
import Ml.Train
import Ml.Train.Freeze
import Random.Source

import BuildConfig

-- Actor + Q-nets are linear `Seq`s; hide the IO `Nn.Seq` constructors.

----------------------------------------------------------------------
-- SAC on Pendulum-v1 (aligned with `torch_ref/models/sac.py`):
--   Actor : Linear(3,64) → ReLU → Linear(64,64) → ReLU → Linear(64,1) = mean
--   Q1/Q2 : Linear(4,64) → ReLU → Linear(64,64) → ReLU → Linear(64,1) = value
--           (input is obs ++ action)
--   log_std : standalone learnable Tensor [] under "actor_log_std".
--   Target Q nets: scoped "q1tgt_" / "q2tgt_", moved via polyak soft
--                  update — no optimizer owns them. Trailing "_" keeps
--                  "q1_" out of "q1tgt_" so the q1 Adam can't step the
--                  q1-target net.
----------------------------------------------------------------------

ObsDim     : Nat; ObsDim = 3
ActDim     : Nat; ActDim = 1
QInputDim  : Nat; QInputDim = 4          -- ObsDim + ActDim
Hidden     : Nat; Hidden = 64
EpisodeLen : Nat; EpisodeLen = 200
MaxAction  : Double; MaxAction = 2.0

||| Parallel envs collecting transitions in lockstep.
NumEnvs : Nat; NumEnvs = 4

-- --- Architectures --------------------------------------------------

ActorNet : Type
ActorNet = Seq ObsDim 1 Ex F WithGrad

QNet : Type
QNet = Seq QInputDim 1 Ex F WithGrad

mkActor : Linked Ex => Init ActorNet
mkActor = scoped "actor_" $ do
  l1 <- linear {i=ObsDim} {o=Hidden}
  l2 <- linear {i=Hidden} {o=Hidden}
  l3 <- linear {i=Hidden} {o=1}
  pure (l1 ~~> reluA ~~> l2 ~~> reluA ~~> l3 ~~> Nil)

mkQ : Linked Ex => (scope : String) -> Init QNet
mkQ scope = scoped scope $ do
  l1 <- linear {i=QInputDim} {o=Hidden}
  l2 <- linear {i=Hidden} {o=Hidden}
  l3 <- linear {i=Hidden} {o=1}
  pure (l1 ~~> reluA ~~> l2 ~~> reluA ~~> l3 ~~> Nil)

-- The five SAC nets bundled as one linear value (named-field access avoids a
-- 5-deep nested LPair). Threaded single-owner through every forward.
record Nets where
  constructor MkNets
  1 actor : ActorNet
  1 q1    : QNet
  1 q2    : QNet
  1 q1Tgt : QNet
  1 q2Tgt : QNet

-- --- Observation helpers --------------------------------------------

observeVec : PState -> Vect ObsDim Double
observeVec s = pObserve s

obsTensor : Vect ObsDim Double -> Vector ObsDim Double
obsTensor v = VArray (map SArray v)

qInput : Vect ObsDim Double -> Double -> Vect QInputDim Double
qInput obs a = obs ++ [a]

qInputTensor : Vect QInputDim Double -> Vector QInputDim Double
qInputTensor v = VArray (map SArray v)

-- --- Gaussian / squash helpers --------------------------------------

logTwoPiHalf : Double
logTwoPiHalf = 0.5 * Prelude.log (2.0 * 3.141592653589793)

-- The reference's Actor.forward clamps log_std to [-5, 2] everywhere it is
-- consumed (std for sampling, the Gaussian log-prob terms); mirror that at
-- every read. Interior gradient is identity, so the clamp only bites once
-- log_std drifts past a bound during training.
LogStdLo : Double; LogStdLo = -5.0
LogStdHi : Double; LogStdHi = 2.0

clampD : Double -> Double -> Double -> Double
clampD lo hi x = if x < lo then lo else if x > hi then hi else x

squashCorrection : Double -> Double
squashCorrection u =
  let tu = Math.tanh u
  in Prelude.log (1.0 - tu * tu + 1.0e-6) + Prelude.log MaxAction

-- --- Forward helpers (single-sample, via [1, n] batched forward) -----

actorMeanL : Linked Ex => (1 _ : ActorNet) -> Vect ObsDim Double -> L IO {use = 1} (LPair (!* (Either ReplayError Double)) ActorNet)
actorMeanL actor obs = do
  stateV <- liftIO1 (ioRerun (\_ =>
    the (Tensor [1, ObsDim] Ex F WithGrad)
        (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} [obsTensor obs]) Nothing)))
  (MkBang (Right outV) # actor') <- forwardSeq {b=1} actor stateV
    | (MkBang (Left err) # actor') => pure1 (MkBang (Left err) # actor')
  pure1 (MkBang (Right (primItem2d {ex=Ex} outV.tensorPtr 0 0)) # actor')

qValueL : Linked Ex => (1 _ : QNet) -> Vect ObsDim Double -> Double -> L IO {use = 1} (LPair (!* (Either ReplayError Double)) QNet)
qValueL q obs action = do
  inV <- liftIO1 (ioRerun (\_ =>
    the (Tensor [1, QInputDim] Ex F WithGrad)
        (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} [qInputTensor (qInput obs action)]) Nothing)))
  (MkBang (Right outV) # q') <- forwardSeq {b=1} q inV
    | (MkBang (Left err) # q') => pure1 (MkBang (Left err) # q')
  pure1 (MkBang (Right (primItem2d {ex=Ex} outV.tensorPtr 0 0)) # q')

sampleActionIOL : Linked Ex => Rng -> (1 _ : ActorNet) -> Tensor [] Ex F WithGrad -> Vect ObsDim Double ->
                  L IO {use = 1} (LPair (!* (Either ReplayError (Double, Double))) ActorNet)
sampleActionIOL rng actor logStdV obs = do
  (MkBang (Right mean) # actor') <- actorMeanL actor obs
    | (MkBang (Left err) # actor') => pure1 (MkBang (Left err) # actor')
  let logStd = clampD LogStdLo LogStdHi (primItem {ex=Ex} logStdV.tensorPtr)
      std = Prelude.exp logStd
  Right eps <- liftIO1 (runEitherT rng.normal)
    | Left err => pure1 (MkBang (Left err) # actor')
  let u = mean + std * eps
      action = Math.tanh u * MaxAction
      lp_u   = -0.5 * ((u - mean) / std) * ((u - mean) / std) - logStd - logTwoPiHalf
      lp     = lp_u - squashCorrection u
  pure1 (MkBang (Right (action, lp)) # actor')

sampleActionsBatchedL : Linked Ex => {n : Nat} -> Rng -> (1 _ : ActorNet) -> Tensor [] Ex F WithGrad ->
                        Vect n PState -> L IO {use = 1} (LPair (!* (Either ReplayError (Vect n Double))) ActorNet)
sampleActionsBatchedL rng actor logStdV envs = do
  stateV <- liftIO1 (ioRerun (\_ =>
    the (Tensor [n, ObsDim] Ex F WithGrad)
        (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} (map (\s => obsTensor (observeVec s)) envs)) Nothing)))
  (MkBang (Right meanB) # actor') <- forwardSeq {b=n} actor stateV
    | (MkBang (Left err) # actor') => pure1 (MkBang (Left err) # actor')
  let logStd = clampD LogStdLo LogStdHi (primItem {ex=Ex} logStdV.tensorPtr)
      std = Prelude.exp logStd
  acts <- liftIO1 (runEitherT (go meanB std 0 envs))
  pure1 (MkBang acts # actor')
  where
    go : {n : Nat} -> Tensor [n, 1] Ex F WithGrad ->
         Double -> Int -> Vect k PState -> Draw (Vect k Double)
    go _ _ _ []                = pure []
    go meanB std i (_ :: rest) = do
      let mean = primItem2d {ex=Ex} meanB.tensorPtr i 0
      eps <- rng.normal
      let u = mean + std * eps
          action = Math.tanh u * MaxAction
      as <- go meanB std (i + 1) rest
      pure (action :: as)

-- --- SAC state -------------------------------------------------------

-- The five nets are a single **linear** bundle; logStdV is a Tensor (ω); the
-- buffer + IORefs are ω.
record SACState where
  constructor MkSAC
  1 nets    : Nets
  logStdV   : Tensor [] Ex F WithGrad
  buffer    : ReplayBuffer ObsDim ActDim
  stepRef   : IORef Nat
  envRef    : IORef (VecEnv NumEnvs PState)
  epLenRef  : IORef (Vect NumEnvs Nat)
  retRef    : IORef (Vect NumEnvs Double)
  lastEpRef : IORef Double
  -- exact registry names of the twin Q-nets + their targets (from reflectNames),
  -- paired positionally by polyakUpdatePaired — no string-prefix scoping.
  q1Names    : List String
  q1TgtNames : List String
  q2Names    : List String
  q2TgtNames : List String
  -- Stochastic inputs: the program's own draws (action/target/reparam noise,
  -- warmup actions, minibatch indices) and the env `Source` provider pair
  -- (live: a fresh `Seeded` per request; replayed: the recording's env
  -- channel threaded across steps via an IORef).
  rng     : Rng
  nextSrc : IO Source
  putSrc  : Source -> IO ()

-- Batched action sampling within the Nets bundle (uses actor; rest pass through).
sampleActionsNetsL : Linked Ex => {n : Nat} -> Rng -> (1 _ : Nets) -> Tensor [] Ex F WithGrad ->
                     Vect n PState -> L IO {use = 1} (LPair (!* (Either ReplayError (Vect n Double))) Nets)
sampleActionsNetsL rng (MkNets actor q1 q2 q1Tgt q2Tgt) logStdV envs = do
  (MkBang acts # actor') <- sampleActionsBatchedL rng actor logStdV envs
  pure1 (MkBang acts # MkNets actor' q1 q2 q1Tgt q2Tgt)

record Config where
  constructor MkConfig
  lr          : Double
  epochs      : Nat
  gamma       : Double
  alpha       : Double
  bufferCap   : Nat
  batchSize   : Nat
  warmupSteps : Nat
  tau         : Double
  seed        : Bits64
  esThreshold : Double
  esWindow    : Nat
  esPatience  : Nat
  lrFind      : Bool
  replay      : String

defaultConfig : Config
defaultConfig = MkConfig 3.0e-4 30000 0.99 0.2 100000 64 1000 0.005 42
                         500.0 1000 100 False ""

specs : List (ArgSpec Config)
specs = [ Arg "--lr" (\v, c => { lr := cast v } c)
        , Arg "--epochs" (\v, c => { epochs := castNat v } c)
        , Arg "--gamma" (\v, c => { gamma := cast v } c)
        , Arg "--alpha" (\v, c => { alpha := cast v } c)
        , Arg "--buffer-cap" (\v, c => { bufferCap := castNat v } c)
        , Arg "--batch" (\v, c => { batchSize := castNat v } c)
        , Arg "--warmup" (\v, c => { warmupSteps := castNat v } c)
        , Arg "--tau" (\v, c => { tau := cast v } c)
        , Arg "--seed" (\v, c => { seed := castBits64 v } c)
        , Arg "--es-threshold" (\v, c => { esThreshold := cast v } c)
        , Arg "--es-window" (\v, c => { esWindow := castNat v } c)
        , Arg "--es-patience" (\v, c => { esPatience := castNat v } c)
        , Arg "--lr-find" (\v, c => { lrFind := (v == "1" || v == "true") } c)
        -- Replay recorded draws (`Ml.Rng.loadReplay` format) instead of
        -- sampling: action/target/reparam noise comes from the file's normal
        -- channel, warmup gates from its uniform channel, minibatch indices
        -- from its decision channel, and env resets from its env channel.
        , Arg "--replay" (\v, c => { replay := v } c)
        ]

-- --- Q-network loss (batched) ---------------------------------------

-- Bootstrap target for one transition, threading the Nets (uses actor +
-- q1Tgt + q2Tgt; q1/q2 pass through). logStdV is a Tensor (ω).
computeTargetValL : Linked Ex => Rng -> (1 _ : Nets) -> Tensor [] Ex F WithGrad ->
                    Double -> Double -> Transition ObsDim ActDim ->
                    L IO {use = 1} (LPair (!* (Either ReplayError Double)) Nets)
computeTargetValL rng (MkNets actor q1 q2 q1Tgt q2Tgt) logStdV gamma alpha t = do
  (MkBang (Right nextPair) # actor') <- sampleActionIOL rng actor logStdV t.nextObs
    | (MkBang (Left err) # actor') => pure1 (MkBang (Left err) # MkNets actor' q1 q2 q1Tgt q2Tgt)
  let (nextAction, nextLogP) = nextPair
  (MkBang (Right q1NextD) # q1Tgt') <- qValueL q1Tgt t.nextObs nextAction
    | (MkBang (Left err) # q1Tgt') => pure1 (MkBang (Left err) # MkNets actor' q1 q2 q1Tgt' q2Tgt)
  (MkBang (Right q2NextD) # q2Tgt') <- qValueL q2Tgt t.nextObs nextAction
    | (MkBang (Left err) # q2Tgt') => pure1 (MkBang (Left err) # MkNets actor' q1 q2 q1Tgt' q2Tgt')
  let minQNextD = if q1NextD <= q2NextD then q1NextD else q2NextD
      doneMask = if t.done then 0.0 else 1.0
  pure1 (MkBang (Right (t.reward + gamma * doneMask * (minQNextD - alpha * nextLogP)))
         # MkNets actor' q1 q2 q1Tgt' q2Tgt')

foldTargetValsL : Linked Ex => Rng -> (1 _ : Nets) -> Tensor [] Ex F WithGrad -> Double -> Double ->
                  List (Transition ObsDim ActDim) -> List Double ->
                  L IO {use = 1} (LPair (!* (Either ReplayError (List Double))) Nets)
foldTargetValsL _ nets _ _ _ [] acc                          = pure1 (MkBang (Right (reverse acc)) # nets)
foldTargetValsL rng nets logStdV gamma alpha (t :: rest) acc = do
  (MkBang (Right tv) # nets') <- computeTargetValL rng nets logStdV gamma alpha t
    | (MkBang (Left err) # nets') => pure1 (MkBang (Left err) # nets')
  foldTargetValsL rng nets' logStdV gamma alpha rest (tv :: acc)

perSampleQLoss : Linked Ex => {n : Nat} -> (qOutB : Tensor [n, 1] Ex F WithGrad) -> Double ->
                 Int -> IO (Tensor [] Ex F WithGrad)
perSampleQLoss qOutB tv k = do
  qRow    <- trowSelect qOutB k
  qScalar <- telemSelect qRow 0
  targetT <- tconstScalar tv
  diff    <- tsub qScalar targetT
  tmul diff diff

meanScalarLoss : Linked Ex => (n : Nat) -> List (Tensor [] Ex F WithGrad) -> IO (Tensor [] Ex F WithGrad)
meanScalarLoss n losses = do
  zero <- tconstScalar 0.0
  let summed = foldl (\a, b => MkTensor (primAdd {ex=Ex} a.tensorPtr b.tensorPtr) Nothing) zero losses
  tmulScalar summed (1.0 / cast n)

-- Forward the given (linear) online Q net on the batch's q-inputs, then the
-- per-sample TD loss vs the pre-computed target values. Threads the one net.
qOnlineForwardLossL : Linked Ex => (n : Nat) -> (1 _ : QNet) -> Vect n (Transition ObsDim ActDim) ->
                      List Double -> L IO {use = 1} (LPair (!* (Either ReplayError (Tensor [] Ex F WithGrad))) QNet)
qOnlineForwardLossL n qOnline batch targetVals = do
  qInputV <- liftIO1 (ioRerun (\_ =>
    the (Tensor [n, QInputDim] Ex F WithGrad)
        (MkTensor (bulkToTensor2d {ex=Ex} {dt=F}
                    (map (\t => qInputTensor (qInput t.obs (oneAct t.action))) batch)) Nothing)))
  (MkBang (Right qOutB) # qOnline') <- forwardSeq {b=n} qOnline qInputV
    | (MkBang (Left err) # qOnline') => pure1 (MkBang (Left err) # qOnline')
  loss <- liftIO1 (do losses <- go qOutB targetVals 0; meanScalarLoss n losses)
  pure1 (MkBang (Right loss) # qOnline')
  where
    oneAct : Vect ActDim Double -> Double
    oneAct [a] = a
    go : {n : Nat} -> Tensor [n, 1] Ex F WithGrad -> List Double -> Int -> IO (List (Tensor [] Ex F WithGrad))
    go _ [] _               = pure []
    go qOutB (tv :: rest) k = do
      l <- perSampleQLoss qOutB tv k
      ls <- go qOutB rest (k + 1)
      pure (l :: ls)

-- q1 / q2 online-loss within the Nets bundle (forward the named online net,
-- the other four pass through).
q1LossL : Linked Ex => (n : Nat) -> (1 _ : Nets) -> Vect n (Transition ObsDim ActDim) -> List Double ->
          L IO {use = 1} (LPair (!* (Either ReplayError (Tensor [] Ex F WithGrad))) Nets)
q1LossL n (MkNets actor q1 q2 q1Tgt q2Tgt) batch tvs = do
  (MkBang loss # q1') <- qOnlineForwardLossL n q1 batch tvs
  pure1 (MkBang loss # MkNets actor q1' q2 q1Tgt q2Tgt)

q2LossL : Linked Ex => (n : Nat) -> (1 _ : Nets) -> Vect n (Transition ObsDim ActDim) -> List Double ->
          L IO {use = 1} (LPair (!* (Either ReplayError (Tensor [] Ex F WithGrad))) Nets)
q2LossL n (MkNets actor q1 q2 q1Tgt q2Tgt) batch tvs = do
  (MkBang loss # q2') <- qOnlineForwardLossL n q2 batch tvs
  pure1 (MkBang loss # MkNets actor q1 q2' q1Tgt q2Tgt)

-- --- Actor loss with reparameterization -----------------------------

buildScalarColumn : Linked Ex => {n : Nat} -> Vect n Double -> Tensor [n, 1] Ex F WithGrad
buildScalarColumn {n} xs =
  let rows = the (Vect n (Vector 1 Double)) (map (\x => VArray [SArray x]) xs)
      ptr = bulkToTensor2d {ex=Ex} {dt=F} rows
  in MkTensor ptr Nothing

actorPerStepLoss : Linked Ex => {n : Nat} ->
                   Tensor [n, 1] Ex F WithGrad -> Tensor [n, 1] Ex F WithGrad ->
                   Tensor [n, 1] Ex F WithGrad -> Tensor [n, 1] Ex F WithGrad ->
                   Tensor [] Ex F WithGrad -> Double ->
                   Int -> IO (Tensor [] Ex F WithGrad)
actorPerStepLoss meanB uBT q1B q2B logStdC alpha rowIdx = do
  q1Row <- trowSelect q1B rowIdx
  q1S   <- telemSelect q1Row 0
  let q1Val = primItem1d {ex=Ex} q1Row.tensorPtr 0
  q2Row <- trowSelect q2B rowIdx
  q2S   <- telemSelect q2Row 0
  let q2Val = primItem1d {ex=Ex} q2Row.tensorPtr 0
      minQS = if q1Val <= q2Val then q1S else q2S
  meanRow <- trowSelect meanB rowIdx
  meanS   <- telemSelect meanRow 0
  uRow    <- trowSelect uBT rowIdx
  uS      <- telemSelect uRow 0
  diffM    <- tsub uS meanS
  negTwoLs <- tmulScalar logStdC (-2.0)
  varInv   <- texp negTwoLs
  diffSq   <- tmul diffM diffM
  diffSqV  <- tmul diffSq varInv
  quad     <- tmulScalar diffSqV 0.5
  cC       <- tconstScalar logTwoPiHalf
  negQ     <- tneg quad
  negQLs   <- tsub negQ logStdC
  lpU      <- tsub negQLs cC
  -- The tanh squash correction as a GRAPH, not a constant: the reference's
  -- log_prob flows gradient through log(1 - tanh(u)^2 + 1e-6) into the
  -- actor (and log_std via u); a constant here silently dropped that whole
  -- gradient term. Grouped exactly as torch evaluates
  -- `1.0 - a**2 + 1e-6` (left to right).
  tuS   <- ttanh uS
  tuSq  <- tmul tuS tuS
  oneC  <- tconstScalar 1.0
  oneMinus <- tsub oneC tuSq
  epsC  <- tconstScalar 1.0e-6
  inner <- tadd oneMinus epsC
  logIn <- tlog inner
  maC   <- tconstScalar (Prelude.log MaxAction)
  corrT <- tadd logIn maC
  lpV      <- tsub lpU corrT
  alphaLogP <- tmulScalar lpV alpha
  tsub alphaLogP minQS

actorLossBatchL : Linked Ex => (n : Nat) -> Rng -> (1 _ : Nets) -> Tensor [] Ex F WithGrad ->
                  Double -> Vect n (Vect ObsDim Double) ->
                  L IO {use = 1} (LPair (!* (Either ReplayError (Tensor [] Ex F WithGrad))) Nets)
actorLossBatchL n rng (MkNets actor q1 q2 q1Tgt q2Tgt) logStdV alpha obsBatch = do
  let logStdRaw = primItem {ex=Ex} logStdV.tensorPtr
      logStd = clampD LogStdLo LogStdHi logStdRaw
      stdVal = Prelude.exp logStd
  -- Differentiable clamp via a host-side branch: inside the bounds the
  -- gradient is identity (the param tensor itself), outside it is zero (a
  -- constant carrying the clamped value) — exactly torch.clamp's routing.
  -- (`tclamp` is the inference-only kernel, NoGrad out.)
  logStdC <- liftIO1 (if logStdRaw < LogStdLo || logStdRaw > LogStdHi
                        then tconstScalar logStd
                        else pure logStdV)
  Right epses <- liftIO1 (runEitherT (traverse (\_ => rng.normal) obsBatch))
    | Left err => pure1 (MkBang (Left err) # MkNets actor q1 q2 q1Tgt q2Tgt)
  obsBV <- liftIO1 (ioRerun (\_ =>
    the (Tensor [n, ObsDim] Ex F WithGrad)
        (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} (map obsTensor obsBatch)) Nothing)))
  (MkBang (Right meanB) # actor') <- forwardSeq {b=n} actor obsBV
    | (MkBang (Left err) # actor') => pure1 (MkBang (Left err) # MkNets actor' q1 q2 q1Tgt q2Tgt)
  (uBT, qInputBT) <- liftIO1 $ do
    let epsScales = map (\e => stdVal * e) epses
        epsBV = buildScalarColumn epsScales
    uBT         <- tadd meanB epsBV
    aSquashedBT <- ttanh uBT
    aReparamBT  <- tmulScalar aSquashedBT MaxAction
    qInputBT    <- tconcat2dAxis1 obsBV aReparamBT
    pure (uBT, qInputBT)
  (MkBang (Right q1B) # q1') <- forwardSeq {b=n} q1 qInputBT
    | (MkBang (Left err) # q1') => pure1 (MkBang (Left err) # MkNets actor' q1' q2 q1Tgt q2Tgt)
  (MkBang (Right q2B) # q2') <- forwardSeq {b=n} q2 qInputBT
    | (MkBang (Left err) # q2') => pure1 (MkBang (Left err) # MkNets actor' q1' q2' q1Tgt q2Tgt)
  loss <- liftIO1 (do losses <- go logStdC meanB uBT q1B q2B (toList epses) 0; meanScalarLoss n losses)
  pure1 (MkBang (Right loss) # MkNets actor' q1' q2' q1Tgt q2Tgt)
  where
    go : {n : Nat} -> Tensor [] Ex F WithGrad ->
         Tensor [n, 1] Ex F WithGrad -> Tensor [n, 1] Ex F WithGrad ->
         Tensor [n, 1] Ex F WithGrad -> Tensor [n, 1] Ex F WithGrad ->
         List Double -> Int -> IO (List (Tensor [] Ex F WithGrad))
    go _ _ _ _ _ [] _                          = pure []
    go logStdC meanB uBT q1B q2B (_ :: rest) k = do
      l <- actorPerStepLoss meanB uBT q1B q2B logStdC alpha k
      ls <- go logStdC meanB uBT q1B q2B rest (k + 1)
      pure (l :: ls)

-- --- One batch update: three group-scoped optimizer steps ------------

-- One batch update threading the Nets bundle: q1 loss + step, q2 loss + step,
-- actor loss + step. logStdV (ω) feeds the target + actor losses.
runBatchUpdateL : Linked Ex => Rng -> Optimizer Ex -> Optimizer Ex -> Optimizer Ex ->
                  (1 _ : Nets) -> Tensor [] Ex F WithGrad -> Config -> {n : Nat} ->
                  Vect n (Transition ObsDim ActDim) -> L IO {use = 1} (LPair (!* (Either ReplayError ())) Nets)
runBatchUpdateL rng q1Opt q2Opt actorOpt nets logStdV cfg {n} batch = do
  -- ONE shared TD target for both Q losses: the reference computes `target`
  -- once (one batch of actor noise) and reuses it for q1 and q2. A second
  -- fold here both doubled the noise draws and handed q2 different targets
  -- than q1.
  (MkBang (Right tvs) # nets1) <- foldTargetValsL rng nets logStdV cfg.gamma cfg.alpha (toList batch) []
    | (MkBang (Left err) # nets1) => pure1 (MkBang (Left err) # nets1)
  (MkBang (Right q1LossV) # nets2) <- q1LossL n nets1 batch tvs
    | (MkBang (Left err) # nets2) => pure1 (MkBang (Left err) # nets2)
  _ <- liftIO1 (trainStep q1Opt q1LossV)
  (MkBang (Right q2LossV) # nets3) <- q2LossL n nets2 batch tvs
    | (MkBang (Left err) # nets3) => pure1 (MkBang (Left err) # nets3)
  _ <- liftIO1 (trainStep q2Opt q2LossV)
  let obsVec = the (Vect n (Vect ObsDim Double)) (map (\t => t.obs) batch)
  (MkBang (Right aLossV) # nets4) <- actorLossBatchL n rng nets3 logStdV cfg.alpha obsVec
    | (MkBang (Left err) # nets4) => pure1 (MkBang (Left err) # nets4)
  _ <- liftIO1 (trainStep actorOpt aLossV)
  pure1 (MkBang (Right ()) # nets4)

-- --- Main loop -------------------------------------------------------

-- Step every env with its action; auto-reset on per-env EpisodeLen.
-- Pendulum has no termination (continuous task), so isDone is purely the
-- per-env step counter hitting EpisodeLen.
--
-- Not `Gym.Vector.stepAutoReset`: the reset here is driven by a per-env step
-- count the env does not know about, not by its Outcome. The reset itself
-- still goes through `Env.reset`, so a restarted env draws from Pendulum's
-- theta ~ U(-pi, pi), thetadot ~ U(-1, 1) start distribution rather than
-- always beginning at the downward equilibrium.
stepAllAutoResetP : Source -> Vect n PState -> Vect n Double -> Vect n Nat ->
                    (Vect n PState, Vect n Double, Vect n Bool, Vect n Nat, Source)
stepAllAutoResetP seed [] [] []                      = ([], [], [], [], seed)
stepAllAutoResetP seed (s :: ss) (a :: as) (l :: ls) =
  case pStep s a of
    (r, s', _, _) =>
      let isDone = (l + 1) >= EpisodeLen
          -- `the` pins the pair type: an `if` in a let-pattern binding leaves
          -- the scrutinee's type unsolved otherwise (docs/develop/gotchas.md).
          (nextS, seedNext) = the (PState, Source)
            (if isDone
               then reset {state=PState} {action=Double} {obs=Vect ObsDim Double} seed
               else (s', seed))
          nextL = the Nat (if isDone then 0 else l + 1)
      in case stepAllAutoResetP seedNext ss as ls of
           (rest, rs, ds, restL, seedEnd) =>
             (nextS :: rest, r :: rs, isDone :: ds, nextL :: restL, seedEnd)

-- Action selection (warmup random vs policy sample), threading Nets. Extracted
-- so the call site binds a function result, not an inline `case` (a `<- case`
-- of a linear result trips the L IO bind elaborator's Lazy handling).
selectActionsL : Linked Ex => Rng -> Config -> Tensor [] Ex F WithGrad -> Nat -> Vect NumEnvs PState ->
                 (1 _ : Nets) -> L IO {use = 1} (LPair (!* (Either ReplayError (Vect NumEnvs Double))) Nets)
selectActionsL rng cfg logStdV stepCount envs nets =
  case stepCount < cfg.warmupSteps of
    True => do
      -- One uniform per env, scaled like the reference's
      -- rng.uniform(-MAX_ACTION, MAX_ACTION): a = lo + u * (hi - lo).
      acts <- liftIO1 (runEitherT (traverse (\_ => do u <- rng.uniform
                                                      pure (negate MaxAction + u * (2.0 * MaxAction))) envs))
      pure1 (MkBang acts # nets)
    False => withNoGradL {ex=Ex} (sampleActionsNetsL rng nets logStdV envs)

-- Maybe run a batch update + target polyak (once warm + buffer full), threading
-- Nets. Extracted for the same reason as selectActionsL.
maybeUpdateL : Linked Ex => Rng -> Optimizer Ex -> Optimizer Ex -> Optimizer Ex -> Config ->
               ReplayBuffer ObsDim ActDim -> Tensor [] Ex F WithGrad ->
               (q1Names : List String) -> (q1TgtNames : List String) ->
               (q2Names : List String) -> (q2TgtNames : List String) ->
               (bufSz : Nat) -> (stepCount : Nat) -> (1 _ : Nets) ->
               L IO {use = 1} (LPair (!* (Either ReplayError ())) Nets)
maybeUpdateL rng q1Opt q2Opt actorOpt cfg buffer logStdV
             q1Names q1TgtNames q2Names q2TgtNames bufSz stepCount nets =
  case bufSz >= cfg.batchSize of
    False => pure1 (MkBang (Right ()) # nets)
    True  => case stepCount >= cfg.warmupSteps of
      False => pure1 (MkBang (Right ()) # nets)
      True  => do
        Right mBatch <- liftIO1 (runEitherT (sampleN rng cfg.batchSize buffer))
          | Left err => pure1 (MkBang (Left err) # nets)
        case mBatch of
          Nothing    => pure1 (MkBang (Right ()) # nets)
          Just batch => do
            (MkBang (Right ()) # nets') <- runBatchUpdateL rng q1Opt q2Opt actorOpt nets logStdV cfg batch
              | (MkBang (Left err) # nets') => pure1 (MkBang (Left err) # nets')
            liftIO1 $ do
              _ <- polyakUpdatePaired {ex=Ex} q1Names q1TgtNames cfg.tau
              _ <- polyakUpdatePaired {ex=Ex} q2Names q2TgtNames cfg.tau
              pure ()
            pure1 (MkBang (Right ()) # nets')

sacStepBatchedL : Linked Ex => Optimizer Ex -> Optimizer Ex -> Optimizer Ex ->
                  Config -> (1 _ : SACState) -> L IO {use = 1} (LPair (!* (Either ReplayError Double)) SACState)
sacStepBatchedL q1Opt q2Opt actorOpt cfg
                (MkSAC nets logStdV buffer stepRef envRef epLenRef retRef lastEpRef
                       q1Names q1TgtNames q2Names q2TgtNames rng nextSrc putSrc) = do
  stepCount <- liftIO1 (readIORef stepRef)
  envs0 <- liftIO1 (readIORef envRef)
  epLens <- liftIO1 (readIORef epLenRef)
  oldRets <- liftIO1 (readIORef retRef)

  (MkBang (Right actions) # nets1) <- selectActionsL rng cfg logStdV stepCount envs0.envs nets
    | (MkBang (Left err) # nets1) =>
        pure1 (MkBang (Left err)
               # MkSAC nets1 logStdV buffer stepRef envRef epLenRef retRef lastEpRef
                       q1Names q1TgtNames q2Names q2TgtNames rng nextSrc putSrc)

  -- One Source per step: live, a fresh Seeded per request (matching the old
  -- per-step randomInt32); replayed, the recording's env channel threaded
  -- across steps via putSrc.
  stepSrc <- liftIO1 nextSrc
  case stepAllAutoResetP stepSrc envs0.envs actions epLens of
    (envs', rewards, isDones, newEpLens, stepSrc') => do
      liftIO1 (putSrc stepSrc')
      liftIO1 $ Prelude.do
        pushAll buffer envs0.envs actions rewards envs' isDones
        writeIORef envRef (MkVecEnv envs')
        writeIORef stepRef (stepCount + 1)
        writeIORef epLenRef newEpLens
        let newRets : Vect NumEnvs Double
            newRets = zipWith3 (\old, r, d => if d then 0.0 else old + r) oldRets rewards isDones
            completed : List Double
            completed = getCompleted (toList oldRets) (toList rewards) (toList isDones)
        writeIORef retRef newRets
        case completed of
          []        => pure ()
          (e :: es) => writeIORef lastEpRef (last (e :: es))

      bufSz <- liftIO1 (bufferSize buffer)
      (MkBang (Right ()) # nets2) <- maybeUpdateL rng q1Opt q2Opt actorOpt cfg buffer logStdV
                            q1Names q1TgtNames q2Names q2TgtNames bufSz stepCount nets1
        | (MkBang (Left err) # nets2) =>
            pure1 (MkBang (Left err)
                   # MkSAC nets2 logStdV buffer stepRef envRef epLenRef retRef lastEpRef
                           q1Names q1TgtNames q2Names q2TgtNames rng nextSrc putSrc)
      lastEp <- liftIO1 (readIORef lastEpRef)
      pure1 (MkBang (Right (negate lastEp))
             # MkSAC nets2 logStdV buffer stepRef envRef epLenRef retRef lastEpRef
                     q1Names q1TgtNames q2Names q2TgtNames rng nextSrc putSrc)
  where
    zipWith3 : (a -> b -> c -> d) -> Vect n a -> Vect n b -> Vect n c -> Vect n d
    zipWith3 _ [] [] []                      = []
    zipWith3 f (x :: xs) (y :: ys) (z :: zs) = f x y z :: zipWith3 f xs ys zs

    getCompleted : List Double -> List Double -> List Bool -> List Double
    getCompleted [] _ _                            = []
    getCompleted _ [] _                            = []
    getCompleted _ _ []                            = []
    getCompleted (run :: rs) (rw :: rws) (d :: ds) =
      let recur = getCompleted rs rws ds
      in if d then (run + rw) :: recur else recur

    pushAll : ReplayBuffer ObsDim ActDim -> Vect n PState -> Vect n Double -> Vect n Double ->
              Vect n PState -> Vect n Bool -> IO ()
    pushAll _   []         []         []         []           []    = pure ()
    pushAll buf (s :: ss) (a :: as) (r :: rs) (s' :: ss') (d :: ds) = do
      push buf (MkTransition (observeVec s) [a] r (observeVec s') d)
      pushAll buf ss as rs ss' ds

-- --- Greedy evaluation ----------------------------------------------

greedyActL : Linked Ex => (1 _ : ActorNet) -> Vect ObsDim Double -> L IO {use = 1} (LPair (!* (Either ReplayError Double)) ActorNet)
greedyActL actor obs = do
  (MkBang (Right mean) # actor') <- actorMeanL actor obs
    | (MkBang (Left err) # actor') => pure1 (MkBang (Left err) # actor')
  pure1 (MkBang (Right (Math.tanh mean * MaxAction)) # actor')

evalEpL : Linked Ex => (1 _ : ActorNet) -> PState -> Nat -> Double -> L IO {use = 1} (LPair (!* (Either ReplayError Double)) ActorNet)
evalEpL actor _ Z acc      = pure1 (MkBang (Right acc) # actor)
evalEpL actor st (S k) acc = do
  (MkBang (Right a) # actor') <- greedyActL actor (observeVec st)
    | (MkBang (Left err) # actor') => pure1 (MkBang (Left err) # actor')
  case pStep st a of
    (r, st', _, _) => evalEpL actor' st' k (acc + r)

-- Each episode starts from a fresh `reset` draw, as the reference's
-- `env.reset()` does. A fixed start would make every greedy episode the same
-- trajectory, so the mean over N of them would carry one sample's worth of
-- information — and for Pendulum specifically, starting always at the
-- downward equilibrium is a strictly easier task than the reference's
-- uniformly random angle.
evalNL : Linked Ex => (1 _ : ActorNet) -> Nat -> Double -> L IO {use = 1} (LPair (!* (Either ReplayError Double)) ActorNet)
evalNL actor Z acc     = pure1 (MkBang (Right acc) # actor)
evalNL actor (S k) acc = do
  resetSeedI <- liftIO1 randomInt32
  let (st0, _) = reset {state=PState} {action=Double} {obs=Vect ObsDim Double}
                       (Seeded (cast resetSeedI))
  (MkBang (Right v) # actor') <- withNoGradL {ex=Ex} (evalEpL actor st0 EpisodeLen 0.0)
    | (MkBang (Left err) # actor') => pure1 (MkBang (Left err) # actor')
  evalNL actor' k (acc + v)

----------------------------------------------------------------------
-- State construction / eval / discard (linear)
----------------------------------------------------------------------

buildStateL : Linked Ex => Config -> Maybe Replay -> L IO {use = 1} SACState
buildStateL cfg recorded = do
  actor <- runInitL mkActor
  q1    <- runInitL (mkQ "q1_")
  q2    <- runInitL (mkQ "q2_")
  q1Tgt <- runInitL (mkQ "q1tgt_")
  q2Tgt <- runInitL (mkQ "q2tgt_")
  -- Capture each net's exact param names once (static for the run); pair them
  -- positionally for every target sync, so no naming convention is load-bearing.
  let (MkBang q1Names # q1)       = reflectNames q1
  let (MkBang q2Names # q2)       = reflectNames q2
  let (MkBang q1TgtNames # q1Tgt) = reflectNames q1Tgt
  let (MkBang q2TgtNames # q2Tgt) = reflectNames q2Tgt
  logStdV <- liftIO1 (the (IO (Tensor [] Ex F WithGrad)) (tparamScalar "actor_log_std" 0.0))
  -- After actor_log_std: it is a registered param too, so the dump has to
  -- see it alongside the five networks.
  liftIO1 $ do
    _ <- polyakUpdatePaired {ex=Ex} q1Names q1TgtNames 1.0
    _ <- polyakUpdatePaired {ex=Ex} q2Names q2TgtNames 1.0
    pure ()
  buffer  <- liftIO1 (mkBuffer {obsDim=ObsDim, actDim=ActDim} cfg.bufferCap)
  stepRef <- liftIO1 (newIORef (the Nat 0))
  -- Stochastic inputs: live draws normally (a fresh Seeded source per
  -- request, matching the old per-call randomInt32), the recorded channels
  -- of `--replay <file>` otherwise (the env channel threaded across
  -- consumers via an IORef).
  let mkLive : IO (Rng, IO Source, Source -> IO ())
      mkLive = do rng <- liveRng
                  pure (rng, (\i => Seeded (cast i)) <$> randomInt32, \_ => pure ())
      fromReplay : Replay -> IO (Rng, IO Source, Source -> IO ())
      fromReplay replay = do srcRef <- newIORef replay.envSource
                             pure (replay.rng, readIORef srcRef, writeIORef srcRef)
  (rng, nextSrc, putSrc) <- liftIO1 (maybe mkLive fromReplay recorded)
  src <- liftIO1 nextSrc
  let (initEnvs, src') = the (VecEnv NumEnvs PState, Source)
                             (resetAll {state=PState} {action=Double} {obs=Vect 3 Double} src)
  liftIO1 (putSrc src')
  envRef    <- liftIO1 (newIORef initEnvs)
  epLenRef  <- liftIO1 (newIORef (the (Vect NumEnvs Nat) (replicate NumEnvs 0)))
  retRef    <- liftIO1 (newIORef (the (Vect NumEnvs Double) (replicate NumEnvs 0.0)))
  lastEpRef <- liftIO1 (newIORef (the Double 0.0))
  pure1 (MkSAC (MkNets actor q1 q2 q1Tgt q2Tgt) logStdV buffer stepRef envRef epLenRef retRef lastEpRef
               q1Names q1TgtNames q2Names q2TgtNames rng nextSrc putSrc)

-- Discard the (linear) state: the five nets are linear → discard.
discardStateL : (1 _ : SACState) -> L IO ()
discardStateL (MkSAC (MkNets actor q1 q2 q1Tgt q2Tgt) _ _ _ _ _ _ _ _ _ _ _ _ _ _) = do
  discard actor
  discard q1
  discard q2
  discard q1Tgt
  discard q2Tgt

finalReportL : Linked Ex => Config -> Nat -> (1 _ : SACState) -> L IO (Either ReplayError ())
finalReportL cfg epochsDone (MkSAC (MkNets actor q1 q2 q1Tgt q2Tgt) _ _ _ _ _ _ _ _ _ _ _ _ _ _) = do
  let nEval = the Nat 20
  (MkBang (Right evalSum) # actor') <- evalNL actor nEval 0.0
    | (MkBang (Left err) # actor') => do
        discard actor'
        discard q1
        discard q2
        discard q1Tgt
        discard q2Tgt
        pure (Left err)
  discard actor'
  discard q1
  discard q2
  discard q1Tgt
  discard q2Tgt
  liftIO1 $ Prelude.do
    let avgReturn = evalSum / cast (natToInteger nEval)
    putStrLn ""
    putStrLn $ "Eval (" ++ show nEval ++ " episodes, greedy): avg_return=" ++ show avgReturn
    putStrLn ""
    putStrLn $ formatResult [("avg_return", show avgReturn),
                              ("epochs", show epochsDone),
                              ("seed", show cfg.seed)]
  pure (Right ())

-- --- Main -----------------------------------------------------------

%default partial

runExample : Linked Ex => IO ()
runExample = do
  requireMachine {m = ChosenMachine}
  args <- getArgs
  let cfg = parseArgs defaultConfig specs (drop 1 args)
  srand cfg.seed
  tsetInitSeed {ex = Ex} cfg.seed

  putStrLn "=== SAC on Pendulum ==="
  putStrLn $ "Config: lr=" ++ show cfg.lr
           ++ " steps=" ++ show cfg.epochs
           ++ " gamma=" ++ show cfg.gamma
           ++ " alpha=" ++ show cfg.alpha
           ++ " batch=" ++ show cfg.batchSize
           ++ " warmup=" ++ show cfg.warmupSteps
           ++ " tau=" ++ show cfg.tau
           ++ " seed=" ++ show cfg.seed

  putStrLn ""

  recorded <- case cfg.replay of
                ""  => pure Nothing
                pth => do Right replay <- loadReplay pth
                            | Left err => die (show err)
                          pure (Just replay)
  outcome <- if cfg.lrFind
    then do
      putStrLn "lr_find skipped for SAC: per-step epochs + warmup don't fit"
      putStrLn "the LR-range-test pattern. See docs/develop/hyperparameter-tuning-2026.md."
      pure (Right ())
    else Control.Linear.LIO.run $ do
      st0 <- buildStateL cfg recorded
      -- Three Adams, each owning one network's params (typed ownership:
      -- restrictTo zeroes LR on everything outside the net's registry names,
      -- so one net's loss can't leak updates into another's weights). The
      -- "actor_" set also covers "actor_log_std"; the explicit isPrefixOf is
      -- leak-safe here ("q1_" is not a prefix of "q1tgt_").
      -- No gradient clipping: the reference (like canonical SAC — cleanrl,
      -- spinning-up) takes raw Adam steps; the step oracle measured the old
      -- NormClip 1.0 against it at ~2e-5 on the Q nets.
      actorOpt <- liftIO1 (adam cfg.lr defaultOpts)
      q1Opt    <- liftIO1 (adam cfg.lr defaultOpts)
      q2Opt    <- liftIO1 (adam cfg.lr defaultOpts)
      liftIO1 $ do
        restrictTo actorOpt !(namesMatching {ex=Ex} (isPrefixOf "actor_"))
        restrictTo q1Opt    !(namesMatching {ex=Ex} (isPrefixOf "q1_"))
        restrictTo q2Opt    !(namesMatching {ex=Ex} (isPrefixOf "q2_"))
      metrics  <- liftIO1 (newRLMetricsState 20)
      let trainCfg : TrainConfig SACState
          trainCfg = { metricsL := readRLMetrics "recent_20" metrics }
                       (mkTrainConfig cfg.epochs 2000
                          (WindowedAvg cfg.esThreshold cfg.esWindow cfg.esPatience)
                          (const (pure (the (List (String, String)) []))) (\_ => pure ()))
      (MkBang (Right (epochsDone, _)) # trained) <- fit {batch = ()}
        (\s, _ => do
           (MkBang (Right loss) # s') <- sacStepBatchedL q1Opt q2Opt actorOpt cfg s
             | (MkBang (Left err) # s') => pure1 (MkBang (Left err) # s')
           dd <- liftIO1 (do recordReturn metrics (negate loss); pure loss)
           pure1 (MkBang (Right dd) # s'))
        actorOpt (generate (pure ())) trainCfg st0
        | (MkBang (Left err) # trained) => do discardStateL trained; pure (Left err)
      finalReportL cfg epochsDone trained
  either (die . show) pure outcome

main : IO ()
main = withExampleBackend runExample
