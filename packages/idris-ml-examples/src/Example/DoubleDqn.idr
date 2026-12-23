module Example.DoubleDqn

import Control.Linear.LIO
import Control.Monad.Either
import Data.Fin
import Data.IORef
import Data.Linear.Notation
import Data.List
import Data.String
import Data.Vect
import System

import Gym.ClassicControl.CartPole
import Gym.Env
import Gym.Vector
import Ml
import Ml.Array
import Ml.Checkpoint
import Ml.Compat.Random
import Ml.Fit
import Ml.Hpo.LrFinder
import Ml.RL.ReplayBuffer
import Ml.Rng
import Ml.Train
import Ml.Train.Freeze
import Random.Source

import BuildConfig

-- The Q-nets are linear `Seq`s; hide the IO `Nn.Seq` constructors.

----------------------------------------------------------------------
-- Architecture: MLP 4 -> 64 -> relu -> 64 -> relu -> 2
----------------------------------------------------------------------

ObsDim     : Nat; ObsDim = 4
Hidden     : Nat; Hidden = 64
NumActions : Nat; NumActions = 2
MaxSteps   : Nat; MaxSteps = cartPoleMaxSteps

||| Parallel envs collecting transitions in lockstep. Mirrors PyTorch's
||| `gym.vector.SyncVectorEnv`. Env-0 is the lead env (its episode
||| boundary marks the end of an Idris epoch).
NumEnvs : Nat; NumEnvs = 4

QNet : Type
QNet = Seq ObsDim NumActions Ex F WithGrad

||| Build a Q-network with all params registered under `<scope>.*`. Reuse
||| the same architecture for online and target nets; their exact param names
||| (from `reflectNames`) are paired positionally by `polyakUpdatePaired` for
||| the target sync — the scope string is just a registry namespace, not a
||| matching key. An `Init` (run with `runInitL` to be born linear).
mkQNet : Linked Ex => (scope : String) -> Init QNet
mkQNet scope = scoped scope $ do
  l1 <- linear {i=ObsDim} {o=Hidden}
  l2 <- linear {i=Hidden} {o=Hidden}
  l3 <- linear {i=Hidden} {o=NumActions}
  pure (l1 ~~> reluA ~~> l2 ~~> reluA ~~> l3 ~~> Nil)

----------------------------------------------------------------------
-- Observation helper
----------------------------------------------------------------------

observeVec : CPState -> Vect ObsDim Double
observeVec s = cpObserve s

obsTensor : Vect ObsDim Double -> Vector ObsDim Double
obsTensor v = VArray (map SArray v)

----------------------------------------------------------------------
-- Epsilon-greedy action selection (uses online net's current weights)
----------------------------------------------------------------------

epsilonAt : Nat -> Double -> Double -> Nat -> Double
epsilonAt step start end decaySteps =
  let frac = min (cast (natToInteger step) / cast (natToInteger decaySteps)) 1.0
  in start + frac * (end - start)

-- Argmax over Q(s, *) from the online net (single [1, ObsDim] forward).
-- Argmax over Q(s, *) from the online net (threads the linear net).
greedyActionL : Linked Ex => (1 _ : QNet) -> Vect ObsDim Double -> L IO {use = 1} (LPair (!* (Either ReplayError Nat)) QNet)
greedyActionL online obs = do
  stateV <- liftIO1 (ioRerun (\_ =>
    the (Tensor [1, ObsDim] Ex F WithGrad) (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} [obsTensor obs]) Nothing)))
  (MkBang (Right qV) # online') <- forwardSeq {b=1} online stateV
    | (MkBang (Left err) # online') => pure1 (MkBang (Left err) # online')
  let q0 = primItem2d {ex=Ex} qV.tensorPtr 0 0
      q1 = primItem2d {ex=Ex} qV.tensorPtr 0 1
  pure1 (MkBang (Right (if q0 >= q1 then the Nat 0 else 1)) # online')

-- Batched epsilon-greedy: given a [N, NumActions] Q-tensor and the
-- current N envs, sample one action per env. The explore gate is one
-- `rng.uniform` per env and the explored action one `rng.choice`, so a
-- recorded run replays both.
epsGreedyBatched : {n : Nat} -> Rng -> Tensor [n, NumActions] Ex F g ->
                   Vect n CPState -> Double -> Draw (Vect n Nat)
epsGreedyBatched rng qB envs eps = go 0 envs
  where
    go : Int -> Vect k CPState -> Draw (Vect k Nat)
    go _ []          = pure []
    go i (_ :: rest) = do
      u <- rng.uniform
      a <- if u < eps
             then rng.choice [0.5, 0.5]
             else do
               let q0 = primItem2d {ex=Ex} qB.tensorPtr i 0
                   q1 = primItem2d {ex=Ex} qB.tensorPtr i 1
               pure (if q0 >= q1 then 0 else 1)
      as <- go (i + 1) rest
      pure (a :: as)

----------------------------------------------------------------------
-- Double DQN loss (batched online Q; bootstrap targets computed in two
-- batched forwards and read back as Doubles — no autograd chain into
-- either net, the optimizer is scoped to "online" only).
----------------------------------------------------------------------

-- Argmax over row `k` of a [n, NumActions] tensor pointer (the online net's
-- action selection in the Double DQN target).
rowArgmax2dAt : AnyPtr -> Int -> Nat
rowArgmax2dAt t k =
  let v0 = primItem2d {ex=Ex} t k 0
      v1 = primItem2d {ex=Ex} t k 1
  in if v0 >= v1 then 0 else 1

-- Double DQN bootstrap target: the ONLINE net selects a* = argmax_a
-- Q_online(s', a) (under no-grad), the TARGET net evaluates Q_target(s', a*).
-- Decoupling selection from evaluation cuts vanilla DQN's maximization bias.
-- Both linear nets are threaded; the result is a plain Double (the readbacks
-- produce values, not tensor ops, so no graph connects to the loss).
--
-- Computed for the whole batch in TWO forwards — one
-- through the online net (selection, under no-grad) and one through the
-- target net (evaluation) — mirroring the reference's batched
-- `q(next_obs).argmax(dim=1)` / `target(next_obs).gather(...)` pair
-- (torch_ref/models/double_dqn.py). This replaces a per-transition fold
-- that ran TWO `forwardSeq {b=1}` calls per sample, i.e. 2*batchSize
-- (default 128) single-row forwards per training step.
--
-- Selection reads back the online row pair and picks the argmax on the
-- host; NumActions is 2, so that is two reads per row against a whole
-- extra forward. Readbacks are sequenced through `ioRerun` because
-- `primItem2d` is pure-typed — an unforced binding may be evaluated after
-- the tensor it reads from is gone.
computeTargetsBatchedL : Linked Ex => (n : Nat) -> (1 _ : QNet) -> (1 _ : QNet) -> Double ->
                         Vect n (Transition ObsDim 1) ->
                         L IO {use = 1} (LPair (!* (Either ReplayError (List Double))) (LPair QNet QNet))
computeTargetsBatchedL n online target gamma batch = do
  nextBV <- liftIO1 (ioRerun (\_ =>
    the (Tensor [n, ObsDim] Ex F WithGrad)
        (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} (map (\t => obsTensor t.nextObs) batch)) Nothing)))
  (MkBang (Right aStars) # online') <- withNoGradL {ex=Ex} {a = LPair (!* (Either ReplayError (List Nat))) QNet} $ do
    (MkBang (Right qOnB) # online') <- forwardSeq {b=n} online nextBV
      | (MkBang (Left err) # online') => pure1 (MkBang (Left err) # online')
    sel <- liftIO1 (readArgmaxes qOnB.tensorPtr (toList batch) 0)
    pure1 (MkBang (Right sel) # online')
    | (MkBang (Left err) # online') => pure1 (MkBang (Left err) # (online' # target))
  evalBV <- liftIO1 (ioRerun (\_ =>
    the (Tensor [n, ObsDim] Ex F WithGrad)
        (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} (map (\t => obsTensor t.nextObs) batch)) Nothing)))
  (MkBang (Right qTgB) # target') <- forwardSeq {b=n} target evalBV
    | (MkBang (Left err) # target') => pure1 (MkBang (Left err) # (online' # target'))
  vals <- liftIO1 (readBootstraps qTgB.tensorPtr (toList batch) aStars 0)
  pure1 (MkBang (Right vals) # (online' # target'))
  where
    readArgmaxes : AnyPtr -> List (Transition ObsDim 1) -> Int -> IO (List Nat)
    readArgmaxes _  []         _  = pure []
    readArgmaxes qp (_ :: rest) k = do
      a <- ioRerun (\_ => rowArgmax2dAt qp k)
      as <- readArgmaxes qp rest (k + 1)
      pure (a :: as)

    readBootstraps : AnyPtr -> List (Transition ObsDim 1) -> List Nat -> Int ->
                     IO (List Double)
    readBootstraps _  []          _             _ = pure []
    readBootstraps _  _           []            _ = pure []
    readBootstraps qp (t :: rest) (a :: aRest) k  = do
      nextQ <- ioRerun (\_ => primItem2d {ex=Ex} qp k (cast a))
      let bootstrap = if t.done then 0.0 else gamma * nextQ
      rs <- readBootstraps qp rest aRest (k + 1)
      pure ((t.reward + bootstrap) :: rs)

actionIdx : Vect 1 Double -> Int
actionIdx [a] = cast {to=Int} (cast {to=Integer} a)

perSampleLoss : Linked Ex => {n : Nat} -> (qOutB : Tensor [n, NumActions] Ex F WithGrad) ->
                Transition ObsDim 1 -> Double -> Int -> IO (Tensor [] Ex F WithGrad)
perSampleLoss qOutB t tv k = do
  let aIdx = actionIdx t.action
  qRow    <- trowSelect qOutB k
  qScalar <- telemSelect qRow aIdx
  targetT <- tconstScalar tv
  diff    <- tsub qScalar targetT
  tmul diff diff

meanScalarLoss : Linked Ex => (n : Nat) -> List (Tensor [] Ex F WithGrad) -> IO (Tensor [] Ex F WithGrad)
meanScalarLoss n losses = do
  zero <- tconstScalar 0.0
  let summed = foldl (\a, b => MkTensor (primAdd {ex=Ex} a.tensorPtr b.tensorPtr) Nothing) zero losses
  tmulScalar summed (1.0 / cast n)

-- Double DQN loss: thread both nets through the per-sample bootstrap fold
-- (online selects, target evaluates), then the batched Q_online(s, a) forward,
-- then the per-sample squared TD error (pure on the ω forward output) → mean.
-- Returns the loss beside BOTH nets (nested LPair).
batchLossBatchedL : Linked Ex => (n : Nat) -> (1 _ : QNet) -> (1 _ : QNet) -> Double ->
                    Vect n (Transition ObsDim 1) ->
                    L IO {use = 1} (LPair (!* (Either ReplayError (Tensor [] Ex F WithGrad))) (LPair QNet QNet))
batchLossBatchedL n online target gamma batch = do
  (MkBang (Right targetVals) # (online' # target')) <- computeTargetsBatchedL n online target gamma batch
    | (MkBang (Left err) # nets) => pure1 (MkBang (Left err) # nets)
  obsBV <- liftIO1 (ioRerun (\_ =>
    the (Tensor [n, ObsDim] Ex F WithGrad)
        (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} (map (\t => obsTensor t.obs) batch)) Nothing)))
  (MkBang (Right qOutB) # online'') <- forwardSeq {b=n} online' obsBV
    | (MkBang (Left err) # online'') => pure1 (MkBang (Left err) # (online'' # target'))
  loss <- liftIO1 $ do
            losses <- go qOutB (toList batch) targetVals 0
            meanScalarLoss n losses
  pure1 (MkBang (Right loss) # (online'' # target'))
  where
    go : {n : Nat} -> Tensor [n, NumActions] Ex F WithGrad ->
         List (Transition ObsDim 1) ->
         List Double -> Int -> IO (List (Tensor [] Ex F WithGrad))
    go _ [] _ _                            = pure []
    go _ _ [] _                            = pure []
    go qOutB (t :: tRest) (tv :: tvRest) k = do
      l <- perSampleLoss qOutB t tv k
      ls <- go qOutB tRest tvRest (k + 1)
      pure (l :: ls)

----------------------------------------------------------------------
-- Double DQN state threaded through training
----------------------------------------------------------------------

-- The two Q-nets are **linear** fields (threaded single-owner through the
-- rollout); the buffer / IORefs / config scalars are ω.
record DqnState where
  constructor MkDqnState
  1 qNet       : QNet
  1 target     : QNet
  buffer  : ReplayBuffer ObsDim 1
  envsRef : IORef (VecEnv NumEnvs CPState)
  stepRef : IORef Nat
  -- per-env episode clocks (Gymnasium TimeLimit twin): reset to MaxSteps on
  -- each env reset, truncate-done at exhaustion.
  slRef        : IORef (Vect NumEnvs Nat)
  cfgEpsStart  : Double
  cfgEpsEnd    : Double
  cfgEpsDecay  : Nat
  cfgSyncEvery : Nat
  cfgBatch     : Nat
  cfgGamma     : Double
  -- exact registry names of the online / target nets (from reflectNames),
  -- paired positionally by polyakUpdatePaired — no string-prefix scoping.
  onNames  : List String
  tgtNames : List String
  -- Stochastic inputs: the program's own draws (explore gates, explored
  -- actions, minibatch indices) and the env `Source` provider pair (live: a
  -- fresh `Seeded` per request; replayed: the recording's env channel
  -- threaded across epochs via an IORef).
  rng     : Rng
  nextSrc : IO Source
  putSrc  : Source -> IO ()

----------------------------------------------------------------------
-- Episode rollout with Double DQN updates
----------------------------------------------------------------------

actionToVec : Nat -> Vect 1 Double
actionToVec a = [cast (natToInteger a)]

-- Train-if-ready, threading BOTH nets (online + target) through the batch loss
-- + optimizer step (trainStep updates online's params by registry scope;
-- the net values pass through). Returns both nets in a nested LPair.
trainIfReadyL : Linked Ex => Rng -> Optimizer Ex -> ReplayBuffer ObsDim 1 -> Nat -> Double ->
                (1 _ : QNet) -> (1 _ : QNet) ->
                L IO {use = 1} (LPair (!* (Either ReplayError ())) (LPair QNet QNet))
trainIfReadyL rng opt buffer cfgBatch gamma online target = do
  bufSz <- liftIO1 (bufferSize buffer)
  if bufSz < cfgBatch
    then pure1 (MkBang (Right ()) # (online # target))
    else do
      Right mBatch <- liftIO1 (runEitherT (sampleN rng cfgBatch buffer))
        | Left err => pure1 (MkBang (Left err) # (online # target))
      case mBatch of
        Just batchVec => do
          (MkBang (Right loss) # (online' # target')) <- batchLossBatchedL cfgBatch online target gamma batchVec
            | (MkBang (Left err) # nets) => pure1 (MkBang (Left err) # nets)
          _ <- liftIO1 (trainStep opt loss)
          pure1 (MkBang (Right ()) # (online' # target'))
        Nothing => pure1 (MkBang (Right ()) # (online # target))

----------------------------------------------------------------------
-- Batched episode rollout: NumEnvs parallel envs collect transitions
-- in lockstep; one batched action-selection forward per outer step.
-- env-0 is the lead env — its episode boundary marks the end of
-- a training epoch.
----------------------------------------------------------------------

-- Step every env with its action; auto-reset any that terminates OR exhausts
-- its per-env episode clock, drawing the new state from CartPole's own
-- U(-0.05, 0.05)^4 start distribution. The clock mirrors Gymnasium's
-- TimeLimit — it counts from each env's own reset, and hitting it flags the
-- transition done (truncation) exactly as the reference's `term | trunc`
-- does. Until 2026-08-03 the loop had no per-env clock: episodes cut off at
-- the shared epoch window with done=False finals, so the two sides pushed
-- different transitions at every cap boundary.
stepAllAutoResetTrunc : Source -> Vect n CPState -> Vect n Nat -> Vect n Nat ->
                        (Vect n CPState, Vect n Double, Vect n Bool, Vect n Nat, Source)
stepAllAutoResetTrunc seed [] [] []                        = ([], [], [], [], seed)
stepAllAutoResetTrunc seed (s :: ss) (a :: as) (sl :: sls) =
  case cpStep s a of
    (r, s', outcome, _) =>
      let term     = done outcome
          truncate = sl == 1
          isDone   = term || truncate
          -- `the` pins the pair type: an `if` in a let-pattern binding leaves
          -- the scrutinee's type unsolved otherwise (docs/develop/gotchas.md).
          (nextS, seedNext) = the (CPState, Source)
            (if isDone
               then reset {state=CPState} {action=Nat} {obs=Vect ObsDim Double} seed
               else (s', seed))
          nextSl   = if isDone then MaxSteps else sl `minus` 1
      in case stepAllAutoResetTrunc seedNext ss as sls of
           (rest, rs, ds, sls', seedEnd) =>
             (nextS :: rest, r :: rs, isDone :: ds, nextSl :: sls', seedEnd)

pushAllTransitions : ReplayBuffer ObsDim 1 ->
                     Vect n CPState -> Vect n Nat -> Vect n Double ->
                     Vect n CPState -> Vect n Bool -> IO ()
pushAllTransitions _ [] [] [] [] []                                        = pure ()
pushAllTransitions buf (s :: ss) (a :: as) (r :: rs) (s' :: ss') (d :: ds) = do
  push buf (MkTransition (observeVec s) (actionToVec a) r (observeVec s') d)
  pushAllTransitions buf ss as rs ss' ds

runEpisodeBatchedL : Linked Ex => Optimizer Ex -> (1 _ : DqnState) -> L IO {use = 1} (LPair (!* (Either ReplayError Double)) DqnState)
runEpisodeBatchedL opt (MkDqnState qNet target buffer envsRef stepRef slRef epsStart epsEnd epsDecay syncEvery batch gamma onNames tgtNames rng nextSrc putSrc) = do
  startEnvs <- liftIO1 (readIORef envsRef)
  startSls  <- liftIO1 (readIORef slRef)
  -- One Source per epoch, threaded through the rollout's auto-resets and the
  -- end-of-epoch full reset, then handed back through putSrc so a recording
  -- continues across epochs. Live, nextSrc mints a fresh Seeded per epoch
  -- (from the srand cfg.seed stream), so the run stays reproducible.
  src0 <- liftIO1 nextSrc
  (MkBang ret # (qNet' # target')) <- go qNet target startEnvs.envs startSls src0 MaxSteps 0.0
  pure1 (MkBang ret # MkDqnState qNet' target' buffer envsRef stepRef slRef epsStart epsEnd epsDecay syncEvery batch gamma onNames tgtNames rng nextSrc putSrc)
  where
    -- Thread BOTH nets (nested LPair) through the lockstep rollout; the ω
    -- buffer / IORefs / config are captured from the outer match.
    go : (1 _ : QNet) -> (1 _ : QNet) -> Vect NumEnvs CPState -> Vect NumEnvs Nat -> Source -> Nat -> Double ->
         L IO {use = 1} (LPair (!* (Either ReplayError Double)) (LPair QNet QNet))
    go qNet target _ _ seed Z ret = do
      let (venv, seedEnd) = the (VecEnv NumEnvs CPState, Source)
                                (resetAll {state=CPState} {action=Nat} {obs=Vect ObsDim Double} seed)
      liftIO1 (writeIORef envsRef venv)
      liftIO1 (writeIORef slRef (replicate NumEnvs MaxSteps))
      liftIO1 (putSrc seedEnd)
      pure1 (MkBang (Right ret) # (qNet # target))
    go qNet target envs sls seed (S steps) ret = do
      stepCount <- liftIO1 (readIORef stepRef)
      let eps = epsilonAt stepCount epsStart epsEnd epsDecay
      stateV <- liftIO1 (ioRerun (\_ =>
        the (Tensor [NumEnvs, ObsDim] Ex F WithGrad)
            (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} (map (\s => obsTensor (observeVec s)) envs)) Nothing)))
      -- Batched action-selection forward under no-grad: read qB INSIDE the
      -- bracket (before the exit drain frees it), thread qNet out.
      (MkBang (Right actions) # qNet') <- withNoGradL {ex=Ex} $ do
        (MkBang (Right qB) # qNet') <- forwardSeq {b=NumEnvs} qNet stateV
          | (MkBang (Left err) # qNet') => pure1 (MkBang (Left err) # qNet')
        acts <- liftIO1 (runEitherT (epsGreedyBatched rng qB envs eps))
        pure1 (MkBang acts # qNet')
        | (MkBang (Left err) # qNet') => pure1 (MkBang (Left err) # (qNet' # target))
      case stepAllAutoResetTrunc seed envs actions sls of
        (envs', rewards, dones, sls', seed') => do
          liftIO1 (pushAllTransitions buffer envs actions rewards envs' dones)
          liftIO1 (writeIORef stepRef (stepCount + 1))
          let ret0  = head rewards
              done0 = head dones
              ret'  = ret + ret0
          (MkBang (Right ()) # (qNet'' # target')) <- trainIfReadyL rng opt buffer batch gamma qNet' target
            | (MkBang (Left err) # nets) => pure1 (MkBang (Left err) # nets)
          liftIO1 (when ((stepCount + 1) `mod` syncEvery == 0) $ do
                     _ <- polyakUpdatePaired {ex=Ex} onNames tgtNames 1.0
                     pure ())
          if done0
            then do
              liftIO1 (writeIORef envsRef (MkVecEnv envs'))
              liftIO1 (writeIORef slRef sls')
              liftIO1 (putSrc seed')
              pure1 (MkBang (Right ret') # (qNet'' # target'))
            else go qNet'' target' envs' sls' seed' steps ret'

----------------------------------------------------------------------
-- Config & epoch
----------------------------------------------------------------------

record Config where
  constructor MkConfig
  lr         : Double
  epochs     : Nat
  gamma      : Double
  batchSize  : Nat
  bufferCap  : Nat
  targetSync : Nat
  epsStart   : Double
  epsEnd     : Double
  epsDecay   : Nat
  seed       : Bits64
  lrFind     : Bool
  replay     : String

defaultConfig : Config
defaultConfig = MkConfig 5.0e-4 300 0.99 64 10000 100 1.0 0.05 10000 42 False ""

specs : List (ArgSpec Config)
specs = [ Arg "--lr" (\v, c => { lr := cast v } c)
        , Arg "--epochs" (\v, c => { epochs := castNat v } c)
        , Arg "--gamma" (\v, c => { gamma := cast v } c)
        , Arg "--batch" (\v, c => { batchSize := castNat v } c)
        , Arg "--buffer-cap" (\v, c => { bufferCap := castNat v } c)
        , Arg "--target-sync" (\v, c => { targetSync := castNat v } c)
        , Arg "--eps-start" (\v, c => { epsStart := cast v } c)
        , Arg "--eps-end" (\v, c => { epsEnd := cast v } c)
        , Arg "--eps-decay" (\v, c => { epsDecay := castNat v } c)
        , Arg "--seed" (\v, c => { seed := castBits64 v } c)
        , Arg "--lr-find" (\v, c => { lrFind := (v == "1" || v == "true") } c)
        -- Replay recorded draws (`Ml.Rng.loadReplay` format) instead of
        -- sampling: explore gates come from the file's uniform channel,
        -- explored actions and minibatch indices from its decision channel,
        -- and env resets from its env channel.
        , Arg "--replay" (\v, c => { replay := v } c)
        ]

----------------------------------------------------------------------
-- Greedy evaluation
----------------------------------------------------------------------

evalEpL : Linked Ex => (1 _ : QNet) -> CPState -> Nat -> Double -> L IO {use = 1} (LPair (!* (Either ReplayError Double)) QNet)
evalEpL q _ Z acc      = pure1 (MkBang (Right acc) # q)
evalEpL q st (S k) acc = do
  (MkBang (Right action) # q') <- greedyActionL q (observeVec st)
    | (MkBang (Left err) # q') => pure1 (MkBang (Left err) # q')
  case cpStep st action of
    (reward, st', outcome, _) =>
      if done outcome then pure1 (MkBang (Right (acc + reward)) # q')
      else evalEpL q' st' k (acc + reward)

-- Each episode starts from a fresh `reset` draw, as the reference's
-- `env.reset()` does. A fixed start would make every greedy episode the same
-- trajectory, so the mean over N of them would carry one sample's worth of
-- information.
evalNL : Linked Ex => (1 _ : QNet) -> Nat -> Double -> L IO {use = 1} (LPair (!* (Either ReplayError Double)) QNet)
evalNL q Z acc     = pure1 (MkBang (Right acc) # q)
evalNL q (S k) acc = do
  resetSeedI <- liftIO1 randomInt32
  let (st0, _) = reset {state=CPState} {action=Nat} {obs=Vect ObsDim Double}
                       (Seeded (cast resetSeedI))
  (MkBang (Right ep) # q') <- evalEpL q st0 MaxSteps 0.0
    | (MkBang (Left err) # q') => pure1 (MkBang (Left err) # q')
  evalNL q' k (acc + ep)

----------------------------------------------------------------------
-- Main
----------------------------------------------------------------------

-- Build the born-linear DQN state inside the linear block: nets via runInitL
-- (so they're linear), then the initial hard target sync + buffer + env/step
-- refs (ω). Optimizer is constructed by the caller *after* this (params must be
-- registered first).
buildStateL : Linked Ex => Config -> Maybe Replay -> L IO {use = 1} DqnState
buildStateL cfg recorded = do
  qNet0   <- runInitL (mkQNet "online")
  target0 <- runInitL (mkQNet "target")
  -- Capture the nets' exact param names once (static for the run); pair them
  -- positionally for every target sync, so no naming convention is load-bearing.
  let (MkBang onNames # qNet0)    = reflectNames qNet0
  let (MkBang tgtNames # target0) = reflectNames target0
  liftIO1 (do _ <- polyakUpdatePaired {ex=Ex} onNames tgtNames 1.0; pure ())
  -- After the initial hard sync: the reference builds its target as a
  -- deepcopy of the online net, so the dump has to see the synced state.
  buffer  <- liftIO1 (mkBuffer {obsDim = ObsDim, actDim = 1} cfg.bufferCap)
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
  let (initEnvs, src') = the (VecEnv NumEnvs CPState, Source)
                             (resetAll {state=CPState} {action=Nat} {obs=Vect 4 Double} src)
  liftIO1 (putSrc src')
  envsRef <- liftIO1 (newIORef initEnvs)
  stepRef <- liftIO1 (newIORef (the Nat 0))
  slRef   <- liftIO1 (newIORef (the (Vect NumEnvs Nat) (replicate NumEnvs MaxSteps)))
  pure1 (MkDqnState qNet0 target0 buffer envsRef stepRef slRef
                    cfg.epsStart cfg.epsEnd cfg.epsDecay
                    cfg.targetSync cfg.batchSize cfg.gamma onNames tgtNames
                    rng nextSrc putSrc)

-- Discard the (linear) state: both nets are linear → discard; ω fields drop.
discardStateL : (1 _ : DqnState) -> L IO ()
discardStateL (MkDqnState qNet target _ _ _ _ _ _ _ _ _ _ _ _ _ _ _) = do
  discard qNet
  discard target

-- Final greedy eval (consumes the trained linear state): eval the online net
-- under withNoGradL, discard both nets, report.
finalReportL : Linked Ex => Config -> Nat -> (1 _ : DqnState) -> L IO (Either ReplayError ())
finalReportL cfg epochsDone (MkDqnState qNet target _ _ _ _ _ _ _ _ _ _ _ _ _ _ _) = do
  let nEval = the Nat 50
  (MkBang (Right totalReturn) # qNet') <- withNoGradL {ex=Ex} (evalNL qNet nEval 0.0)
    | (MkBang (Left err) # qNet') => do discard qNet'; discard target; pure (Left err)
  discard qNet'
  discard target
  liftIO1 $ do
    let avgReturn = totalReturn / cast (natToInteger nEval)
    putStrLn ""
    putStrLn $ "Eval (" ++ show nEval ++ " episodes, greedy): avg_return=" ++ show avgReturn
    putStrLn ""
    putStrLn $ formatResult [("avg_return", show avgReturn),
                              ("epochs", show epochsDone),
                              ("seed", show cfg.seed)]
  pure (Right ())

%default partial

lrFindCfg : LrFindConfig
lrFindCfg = { numIters := 30 } defaultLrFindConfig

-- Terminal linear consumer of the lrFind result. A named function with an
-- explicit `(1 _ : LPair ...)` signature so the bind continuation is linear
-- (the inline do-notation `<-` doesn't get recognised as linear for `lrFind`).
finishLrFind : (1 _ : LPair (!* (Either ReplayError LrFindResult)) DqnState) -> L IO (Either ReplayError ())
finishLrFind (MkBang (Left err) # st') = do
  discardStateL st'
  pure (Left err)
finishLrFind (MkBang (Right _) # st') = do
  discardStateL st'
  liftIO1 $ do
    putStrLn ""
    putStrLn "Done — re-run without --lr-find at the recommended LR."
  pure (Right ())

runLrFind : Linked Ex => Config -> Maybe Replay -> IO (Either ReplayError ())
runLrFind cfg recorded = Control.Linear.LIO.run $ do
  st0 <- buildStateL cfg recorded
  opt <- liftIO1 (adam cfg.lr ({ clip := NormClip 10.0 } defaultOpts))
  online <- liftIO1 (namesMatching {ex=Ex} (isPrefixOf "online"))
  liftIO1 (restrictTo opt online)
  (LIO.(>>=))
    (lrFind {ex = Ex} {model = DqnState} {dp = ()} lrFindCfg
       (\st, _ => do
          (MkBang (Right ret) # st') <- runEpisodeBatchedL opt st
            | (MkBang (Left err) # st') => pure1 (MkBang (Left err) # st')
          pure1 (MkBang (Right (negate ret)) # st'))
       (pure ()) opt st0)
    finishLrFind

runTrain : Linked Ex => Config -> Maybe Replay -> IO (Either ReplayError ())
runTrain cfg recorded = Control.Linear.LIO.run $ do
  st0 <- buildStateL cfg recorded
  -- Adam owns the "online" params only — the target net syncs via polyakUpdatePaired.
  -- Typed ownership: zero LR on everything outside the online net's registry
  -- names (restrictTo), so the optimizer can't leak updates into the target.
  opt <- liftIO1 (adam cfg.lr ({ clip := NormClip 10.0 } defaultOpts))
  online <- liftIO1 (namesMatching {ex=Ex} (isPrefixOf "online"))
  liftIO1 (restrictTo opt online)
  metrics <- liftIO1 (newRLMetricsState 50)
  let trainCfg : TrainConfig DqnState
      trainCfg = { metricsL := readRLMetrics "recent_50" metrics }
                   (mkTrainConfig cfg.epochs 25 NoEarlyStop
                      (const (pure (the (List (String, String)) []))) (\_ => pure ()))
  (MkBang (Right (epochsDone, _)) # trained) <- fit {batch = ()}
    (\st, _ => do
       (MkBang (Right ret) # st') <- runEpisodeBatchedL opt st
         | (MkBang (Left err) # st') => pure1 (MkBang (Left err) # st')
       dd <- liftIO1 (do recordReturn metrics ret; pure (negate ret))
       pure1 (MkBang (Right dd) # st'))
    opt (generate (pure ())) trainCfg st0
    | (MkBang (Left err) # trained) => do discardStateL trained; pure (Left err)
  finalReportL cfg epochsDone trained

runExample : Linked Ex => IO ()
runExample = do
  requireMachine {m = ChosenMachine}
  args <- getArgs
  let cfg = parseArgs defaultConfig specs (drop 1 args)
  srand cfg.seed
  tsetInitSeed {ex = Ex} cfg.seed

  putStrLn "=== Double DQN on CartPole ==="
  putStrLn $ "Config: lr=" ++ show cfg.lr
           ++ " epochs=" ++ show cfg.epochs
           ++ " gamma=" ++ show cfg.gamma
           ++ " batch=" ++ show cfg.batchSize
           ++ " buffer=" ++ show cfg.bufferCap
           ++ " target_sync=" ++ show cfg.targetSync
           ++ " eps=" ++ show cfg.epsStart ++ "→" ++ show cfg.epsEnd
           ++ " seed=" ++ show cfg.seed
  putStrLn ""

  recorded <- case cfg.replay of
                ""  => pure Nothing
                pth => do Right replay <- loadReplay pth
                            | Left err => die (show err)
                          pure (Just replay)
  outcome <- if cfg.lrFind then runLrFind cfg recorded else runTrain cfg recorded
  either (die . show) pure outcome

main : IO ()
main = withExampleBackend runExample
