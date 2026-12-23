module Example.MountainCar

import Control.Linear.LIO
import Control.Monad.Either
import Data.Fin
import Data.IORef
import Data.Linear.Notation
import Data.List
import Data.String
import Data.Vect
import System

import Gym.ClassicControl.MountainCar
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
-- DQN on MountainCar-v0 with reward shaping.
--
-- MountainCar has a sparse reward (-1 per step until goal at pos >= 0.5).
-- Random exploration almost never reaches the goal in 200 steps, so DQN
-- can't learn from raw reward alone. We add velocity-magnitude shaping
-- (|v| * shapingScale) as a dense intermediate signal.
--
-- Architecture: MLP 2 -> 64 -> relu -> 64 -> relu -> 3.
----------------------------------------------------------------------

ObsDim     : Nat; ObsDim = 2
Hidden     : Nat; Hidden = 64
NumActions : Nat; NumActions = 3
MaxSteps   : Nat; MaxSteps = 200

||| Parallel envs collecting transitions in lockstep. Mirrors
||| `Example.Dqn.NumEnvs`. env-0 is the primary.
NumEnvs : Nat; NumEnvs = 4

QNet : Type
QNet = Seq ObsDim NumActions Ex F WithGrad

mkQNet : Linked Ex => (scope : String) -> Init QNet
mkQNet scope = scoped scope $ do
  l1 <- linear {i=ObsDim} {o=Hidden}
  l2 <- linear {i=Hidden} {o=Hidden}
  l3 <- linear {i=Hidden} {o=NumActions}
  pure (l1 ~~> reluA ~~> l2 ~~> reluA ~~> l3 ~~> Nil)

----------------------------------------------------------------------
-- Observation helper
----------------------------------------------------------------------

obsTensor : Vect ObsDim Double -> Vector ObsDim Double
obsTensor v = VArray (map SArray v)

----------------------------------------------------------------------
-- Epsilon-greedy
----------------------------------------------------------------------

epsilonAt : Nat -> Double -> Double -> Nat -> Double
epsilonAt step start end decaySteps =
  let frac = min (cast (natToInteger step) / cast (natToInteger decaySteps)) 1.0
  in start + frac * (end - start)

-- Argmax over Q(s, *) from the online net (threads the linear net).
greedyActionL : Linked Ex => (1 _ : QNet) -> Vect ObsDim Double -> L IO {use = 1} (LPair (!* (Either ReplayError Nat)) QNet)
greedyActionL online obs = do
  stateV <- liftIO1 (ioRerun (\_ =>
    the (Tensor [1, ObsDim] Ex F WithGrad) (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} [obsTensor obs]) Nothing)))
  (MkBang (Right qV) # online') <- forwardSeq {b=1} online stateV
    | (MkBang (Left err) # online') => pure1 (MkBang (Left err) # online')
  let q0 = primItem2d {ex=Ex} qV.tensorPtr 0 0
      q1 = primItem2d {ex=Ex} qV.tensorPtr 0 1
      q2 = primItem2d {ex=Ex} qV.tensorPtr 0 2
  pure1 (MkBang (Right (if q0 >= q1 && q0 >= q2 then the Nat 0
                        else if q1 >= q2 then 1
                        else 2)) # online')

-- Batched epsilon-greedy across NumEnvs envs: one batched forward, then
-- per-env eps-vs-greedy. The explore gate is one `rng.uniform` per env and
-- the explored action one `rng.choice`, so a recorded run replays both.
epsGreedyBatched : {n : Nat} -> Rng -> Tensor [n, NumActions] Ex F g ->
                   Vect n MCState -> Double -> Draw (Vect n Nat)
epsGreedyBatched rng qB envs eps = go 0 envs
  where
    go : Int -> Vect k MCState -> Draw (Vect k Nat)
    go _ []          = pure []
    go i (_ :: rest) = do
      u <- rng.uniform
      a <- if u < eps
             then rng.choice [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
             else do
               let q0 = primItem2d {ex=Ex} qB.tensorPtr i 0
                   q1 = primItem2d {ex=Ex} qB.tensorPtr i 1
                   q2 = primItem2d {ex=Ex} qB.tensorPtr i 2
               pure (if q0 >= q1 && q0 >= q2 then 0
                     else if q1 >= q2 then 1
                     else 2)
      as <- go (i + 1) rest
      pure (a :: as)

----------------------------------------------------------------------
-- Batched DQN loss (mirrors Example.Dqn).
----------------------------------------------------------------------

rowMax2d : AnyPtr -> Double
rowMax2d t =
  let v0 = primItem2d {ex=Ex} t 0 0
      v1 = primItem2d {ex=Ex} t 0 1
      v2 = primItem2d {ex=Ex} t 0 2
  in if v0 >= v1 && v0 >= v2 then v0
     else if v1 >= v2 then v1
     else v2

computeTargetValL : Linked Ex => (1 _ : QNet) -> Double -> Transition ObsDim 1 ->
                    L IO {use = 1} (LPair (!* (Either ReplayError Double)) QNet)
computeTargetValL target gamma t = do
  stateV <- liftIO1 (ioRerun (\_ =>
    the (Tensor [1, ObsDim] Ex F WithGrad) (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} [obsTensor t.nextObs]) Nothing)))
  (MkBang (Right qV) # target') <- forwardSeq {b=1} target stateV
    | (MkBang (Left err) # target') => pure1 (MkBang (Left err) # target')
  let nextMax = rowMax2d qV.tensorPtr
      bootstrap = if t.done then 0.0 else gamma * nextMax
  pure1 (MkBang (Right (t.reward + bootstrap)) # target')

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

-- Thread the (linear) target net across the batch, collecting bootstrap values.
foldTargetsL : Linked Ex => (1 _ : QNet) -> Double -> List (Transition ObsDim 1) -> List Double ->
               L IO {use = 1} (LPair (!* (Either ReplayError (List Double))) QNet)
foldTargetsL target _     []          acc = pure1 (MkBang (Right (reverse acc)) # target)
foldTargetsL target gamma (t :: rest) acc = do
  (MkBang (Right tv) # target') <- computeTargetValL target gamma t
    | (MkBang (Left err) # target') => pure1 (MkBang (Left err) # target')
  foldTargetsL target' gamma rest (tv :: acc)

batchLossBatchedL : Linked Ex => (n : Nat) -> (1 _ : QNet) -> (1 _ : QNet) -> Double ->
                    Vect n (Transition ObsDim 1) ->
                    L IO {use = 1} (LPair (!* (Either ReplayError (Tensor [] Ex F WithGrad))) (LPair QNet QNet))
batchLossBatchedL n online target gamma batch = do
  (MkBang (Right targetVals) # target') <- foldTargetsL target gamma (toList batch) []
    | (MkBang (Left err) # target') => pure1 (MkBang (Left err) # (online # target'))
  obsBV <- liftIO1 (ioRerun (\_ =>
    the (Tensor [n, ObsDim] Ex F WithGrad)
        (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} (map (\t => obsTensor t.obs) batch)) Nothing)))
  (MkBang (Right qOutB) # online') <- forwardSeq {b=n} online obsBV
    | (MkBang (Left err) # online') => pure1 (MkBang (Left err) # (online' # target'))
  loss <- liftIO1 $ do
            losses <- go qOutB (toList batch) targetVals 0
            meanScalarLoss n losses
  pure1 (MkBang (Right loss) # (online' # target'))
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
-- DQN state
----------------------------------------------------------------------

-- The two Q-nets are **linear** fields; the buffer / IORefs / config are ω.
record DqnState where
  constructor MkDqnState
  1 qNet       : QNet
  1 target     : QNet
  buffer  : ReplayBuffer ObsDim 1
  envsRef : IORef (VecEnv NumEnvs MCState)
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
  cfgShaping   : Double  -- multiplier on |vel| reward bonus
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
-- Episode rollout
----------------------------------------------------------------------

actionToVec : Nat -> Vect 1 Double
actionToVec a = [cast (natToInteger a)]

-- Train-if-ready, threading both nets through the batch loss + step inside a
-- linear generation bracket (withGenFreeL: frees the replay step's grad
-- intermediates so the within-epoch live handle count stays small — one epoch
-- is ~106k ops; registry params rc>1 are spared).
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
        Just batchVec => withGenFreeL {ex=Ex} $ do
          (MkBang (Right loss) # (online' # target')) <- batchLossBatchedL cfgBatch online target gamma batchVec
            | (MkBang (Left err) # nets) => pure1 (MkBang (Left err) # nets)
          _ <- liftIO1 (trainStep opt loss)
          pure1 (MkBang (Right ()) # (online' # target'))
        Nothing => pure1 (MkBang (Right ()) # (online # target))

----------------------------------------------------------------------
-- Batched episode rollout: NumEnvs parallel envs collect transitions
-- in lockstep; one batched action-selection forward per outer step.
-- Reward shaping is applied per-env using each env's old / new state.
----------------------------------------------------------------------

-- Step every env with its action; auto-reset any that terminates OR exhausts
-- its per-env episode clock, drawing the new state from MountainCar's own
-- U(-0.6, -0.4) start distribution. The clock mirrors Gymnasium's TimeLimit
-- — it counts from each env's own reset, and hitting it flags the
-- transition done (truncation) exactly as the reference's `term | trunc`
-- does. On MountainCar the cap is effectively the ONLY episode boundary
-- (random exploration never reaches the goal in 200 steps), so until
-- 2026-08-03 — no per-env clock, done=False finals — every single episode
-- boundary disagreed with the reference's.
stepAllAutoResetTrunc : Source -> Vect n MCState -> Vect n Nat -> Vect n Nat ->
                        (Vect n MCState, Vect n Double, Vect n Bool, Vect n Nat, Source)
stepAllAutoResetTrunc seed [] [] []                        = ([], [], [], [], seed)
stepAllAutoResetTrunc seed (s :: ss) (a :: as) (sl :: sls) =
  case mcStep s a of
    (r, s', outcome, _) =>
      let term     = done outcome
          truncate = sl == 1
          isDone   = term || truncate
          -- `the` pins the pair type: an `if` in a let-pattern binding leaves
          -- the scrutinee's type unsolved otherwise (docs/develop/gotchas.md).
          (nextS, seedNext) = the (MCState, Source)
            (if isDone
               then reset {state=MCState} {action=Nat} {obs=Vect ObsDim Double} seed
               else (s', seed))
          nextSl   = if isDone then MaxSteps else sl `minus` 1
      in case stepAllAutoResetTrunc seedNext ss as sls of
           (rest, rs, ds, sls', seedEnd) =>
             (nextS :: rest, r :: rs, isDone :: ds, nextSl :: sls', seedEnd)

pushAllTransitionsMC : ReplayBuffer ObsDim 1 -> Double ->
                       Vect n MCState -> Vect n Nat -> Vect n Double ->
                       Vect n MCState -> Vect n Bool -> IO ()
pushAllTransitionsMC _ _ [] [] [] [] []                                              = pure ()
pushAllTransitionsMC buf shaping (s :: ss) (a :: as) (r :: rs) (s' :: ss') (d :: ds) = do
  let shapedR = r + shaping * abs s'.mcVel
  push buf (MkTransition (mcObserve s) (actionToVec a) shapedR (mcObserve s') d)
  pushAllTransitionsMC buf shaping ss as rs ss' ds

runEpisodeBatchedL : Linked Ex => Optimizer Ex -> (1 _ : DqnState) -> L IO {use = 1} (LPair (!* (Either ReplayError Double)) DqnState)
runEpisodeBatchedL opt (MkDqnState qNet target buffer envsRef stepRef slRef epsStart epsEnd epsDecay syncEvery batch gamma shaping onNames tgtNames rng nextSrc putSrc) = do
  startEnvs <- liftIO1 (readIORef envsRef)
  startSls  <- liftIO1 (readIORef slRef)
  -- One Source per epoch, threaded through the rollout's auto-resets and the
  -- end-of-epoch full reset, then handed back through putSrc so a recording
  -- continues across epochs. Live, nextSrc mints a fresh Seeded per epoch
  -- (from the srand cfg.seed stream), so the run stays reproducible.
  src0 <- liftIO1 nextSrc
  (MkBang ret # (qNet' # target')) <- go qNet target startEnvs.envs startSls src0 MaxSteps 0.0
  pure1 (MkBang ret # MkDqnState qNet' target' buffer envsRef stepRef slRef epsStart epsEnd epsDecay syncEvery batch gamma shaping onNames tgtNames rng nextSrc putSrc)
  where
    go : (1 _ : QNet) -> (1 _ : QNet) -> Vect NumEnvs MCState -> Vect NumEnvs Nat -> Source -> Nat -> Double ->
         L IO {use = 1} (LPair (!* (Either ReplayError Double)) (LPair QNet QNet))
    go qNet target _ _ seed Z ret = do
      let (venv, seedEnd) = the (VecEnv NumEnvs MCState, Source)
                                (resetAll {state=MCState} {action=Nat} {obs=Vect ObsDim Double} seed)
      liftIO1 (writeIORef envsRef venv)
      liftIO1 (writeIORef slRef (replicate NumEnvs MaxSteps))
      liftIO1 (putSrc seedEnd)
      pure1 (MkBang (Right ret) # (qNet # target))
    go qNet target envs sls seed (S steps) ret = do
      stepCount <- liftIO1 (readIORef stepRef)
      let eps = epsilonAt stepCount epsStart epsEnd epsDecay
      stateV <- liftIO1 (ioRerun (\_ =>
        the (Tensor [NumEnvs, ObsDim] Ex F WithGrad)
            (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} (map (\s => obsTensor (mcObserve s)) envs)) Nothing)))
      (MkBang (Right actions) # qNet') <- withNoGradL {ex=Ex} $ do
        (MkBang (Right qB) # qNet') <- forwardSeq {b=NumEnvs} qNet stateV
          | (MkBang (Left err) # qNet') => pure1 (MkBang (Left err) # qNet')
        acts <- liftIO1 (runEitherT (epsGreedyBatched rng qB envs eps))
        pure1 (MkBang acts # qNet')
        | (MkBang (Left err) # qNet') => pure1 (MkBang (Left err) # (qNet' # target))
      case stepAllAutoResetTrunc seed envs actions sls of
        (envs', rewards, dones, sls', seed') => do
          liftIO1 (pushAllTransitionsMC buffer shaping envs actions rewards envs' dones)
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
-- Config & main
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
  shaping    : Double
  seed       : Bits64
  lrFind     : Bool
  replay     : String

defaultConfig : Config
defaultConfig =
  MkConfig 1.0e-3 1000 0.99 64 50000 200 1.0 0.05 50000 10.0 42 False ""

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
        , Arg "--shaping" (\v, c => { shaping := cast v } c)
        , Arg "--seed" (\v, c => { seed := castBits64 v } c)
        , Arg "--lr-find" (\v, c => { lrFind := (v == "1" || v == "true") } c)
        -- Replay recorded draws (`Ml.Rng.loadReplay` format) instead of
        -- sampling: explore gates come from the file's uniform channel,
        -- explored actions and minibatch indices from its decision channel,
        -- and env resets from its env channel.
        , Arg "--replay" (\v, c => { replay := v } c)
        ]

----------------------------------------------------------------------
-- Greedy evaluation (raw reward, no shaping).
----------------------------------------------------------------------

evalEpL : Linked Ex => (1 _ : QNet) -> MCState -> Nat -> Double -> L IO {use = 1} (LPair (!* (Either ReplayError Double)) QNet)
evalEpL q _ Z acc      = pure1 (MkBang (Right acc) # q)
evalEpL q st (S k) acc = do
  (MkBang (Right action) # q') <- greedyActionL q (mcObserve st)
    | (MkBang (Left err) # q') => pure1 (MkBang (Left err) # q')
  case mcStep st action of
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
  let (st0, _) = reset {state=MCState} {action=Nat} {obs=Vect ObsDim Double}
                       (Seeded (cast resetSeedI))
  (MkBang (Right ep) # q') <- evalEpL q st0 MaxSteps 0.0
    | (MkBang (Left err) # q') => pure1 (MkBang (Left err) # q')
  evalNL q' k (acc + ep)

----------------------------------------------------------------------
-- State construction / eval / discard (linear)
----------------------------------------------------------------------

buildStateL : Linked Ex => Config -> Maybe Replay -> L IO {use = 1} DqnState
buildStateL cfg recorded = do
  qNet0   <- runInitL (mkQNet "online")
  target0 <- runInitL (mkQNet "target")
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
  let (initEnvs, src') = the (VecEnv NumEnvs MCState, Source)
                             (resetAll {state=MCState} {action=Nat} {obs=Vect 2 Double} src)
  liftIO1 (putSrc src')
  envsRef <- liftIO1 (newIORef initEnvs)
  stepRef <- liftIO1 (newIORef (the Nat 0))
  slRef   <- liftIO1 (newIORef (the (Vect NumEnvs Nat) (replicate NumEnvs MaxSteps)))
  pure1 (MkDqnState qNet0 target0 buffer envsRef stepRef slRef
                    cfg.epsStart cfg.epsEnd cfg.epsDecay
                    cfg.targetSync cfg.batchSize cfg.gamma cfg.shaping onNames tgtNames
                    rng nextSrc putSrc)

discardStateL : (1 _ : DqnState) -> L IO ()
discardStateL (MkDqnState qNet target _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _) = do
  discard qNet
  discard target

finalReportL : Linked Ex => Config -> Nat -> (1 _ : DqnState) -> L IO (Either ReplayError ())
finalReportL cfg epochsDone (MkDqnState qNet target _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _) = do
  let nEval = the Nat 30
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

----------------------------------------------------------------------
-- Main
----------------------------------------------------------------------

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
  opt <- liftIO1 (adam cfg.lr ({ clip := NormClip 10.0 } defaultOpts))
  online <- liftIO1 (namesMatching {ex=Ex} (isPrefixOf "online"))
  liftIO1 (restrictTo opt online)
  metrics <- liftIO1 (newRLMetricsState 50)
  let trainCfg : TrainConfig DqnState
      trainCfg = { metricsL := readRLMetrics "recent_50" metrics }
                   (mkTrainConfig cfg.epochs 50 NoEarlyStop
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

  putStrLn "=== DQN on MountainCar ==="
  putStrLn $ "Config: lr=" ++ show cfg.lr
           ++ " epochs=" ++ show cfg.epochs
           ++ " gamma=" ++ show cfg.gamma
           ++ " batch=" ++ show cfg.batchSize
           ++ " buffer=" ++ show cfg.bufferCap
           ++ " target_sync=" ++ show cfg.targetSync
           ++ " eps=" ++ show cfg.epsStart ++ "→" ++ show cfg.epsEnd
           ++ " shaping=" ++ show cfg.shaping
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
