module Example.Ppo

import Control.Linear.LIO
import Control.Monad.Either
import Data.IORef
import Data.Linear.Notation
import Data.List
import Data.Vect
import System

import Gym.ClassicControl.Acrobot
import Gym.Env
import Gym.Vector
import Ml
import Ml.Array
import Ml.Checkpoint
import Ml.Compat.Random
import Ml.Fit
import Ml.Floating
import Ml.Hpo.LrFinder
import Ml.Math
import Ml.RL.Gae
import Ml.Rng
import Ml.Sampler
import Ml.Train
import Random.Source

import BuildConfig

-- Actor + critic are linear `Seq`s; hide the IO `Nn.Seq` constructors.

----------------------------------------------------------------------
-- Architecture: separate actor and critic MLPs with discrete-action
-- (categorical) policy on Acrobot. Both register into the C registry
-- under distinct scoped prefixes (actor./critic.), so a single Adam
-- steps both off the combined clipped-surrogate + value + entropy loss.
--
-- Actor:  Linear(6→64) → tanh → Linear(64→64) → tanh → Linear(64→3)
-- Critic: Linear(6→64) → tanh → Linear(64→64) → tanh → Linear(64→1)
----------------------------------------------------------------------

ObsDim     : Nat; ObsDim = 6
Hidden     : Nat; Hidden = 64
NumActions : Nat; NumActions = 3
EpisodeLen : Nat; EpisodeLen = 500   -- Acrobot defaultTimeLimit

||| Number of parallel envs run per ppoEpoch.
NumEnvs : Nat; NumEnvs = 4

||| Per-env rollout length. Total samples per ppoEpoch is
||| `NumEnvs * RolloutLen` (256 × 4 = 1024).
RolloutLen : Nat; RolloutLen = 256
BatchSize  : Nat; BatchSize = 64

Actor : Type
Actor = Seq ObsDim NumActions Ex F WithGrad

Critic : Type
Critic = Seq ObsDim 1 Ex F WithGrad

mkActor : Linked Ex => Init Actor
mkActor = scoped "actor" $ do
  l1 <- linear {i=ObsDim} {o=Hidden}
  l2 <- linear {i=Hidden} {o=Hidden}
  l3 <- linear {i=Hidden} {o=NumActions}
  pure (l1 ~~> tanhA ~~> l2 ~~> tanhA ~~> l3 ~~> Nil)

mkCritic : Linked Ex => Init Critic
mkCritic = scoped "critic" $ do
  l1 <- linear {i=ObsDim} {o=Hidden}
  l2 <- linear {i=Hidden} {o=Hidden}
  l3 <- linear {i=Hidden} {o=1}
  pure (l1 ~~> tanhA ~~> l2 ~~> tanhA ~~> l3 ~~> Nil)

----------------------------------------------------------------------
-- Observation helpers
----------------------------------------------------------------------

observeVec : AState -> Vect ObsDim Double
observeVec s = aObserve s

obsTensor : Vect ObsDim Double -> Vector ObsDim Double
obsTensor v = VArray (map SArray v)

----------------------------------------------------------------------
-- Rollout record
----------------------------------------------------------------------

record RollStep where
  constructor MkRS
  obs        : Vect ObsDim Double
  action     : Nat
  oldLogProb : Double
  value      : Double
  reward     : Double
  isDone     : Bool

----------------------------------------------------------------------
-- Single-sample critic value (via [1, ObsDim] batched forward)
----------------------------------------------------------------------

criticValueL : Linked Ex => (1 _ : Critic) -> Vect ObsDim Double -> L IO {use = 1} (LPair (!* (Either ReplayError Double)) Critic)
criticValueL critic obs = do
  stateV <- liftIO1 (ioRerun (\_ =>
    the (Tensor [1, ObsDim] Ex F WithGrad)
        (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} [obsTensor obs]) Nothing)))
  (MkBang (Right outV) # critic') <- forwardSeq {b=1} critic stateV
    | (MkBang (Left err) # critic') => pure1 (MkBang (Left err) # critic')
  pure1 (MkBang (Right (primItem2d {ex=Ex} outV.tensorPtr 0 0)) # critic')

----------------------------------------------------------------------
-- Batched rollout (NumEnvs parallel envs, one batched forward per step)
----------------------------------------------------------------------

-- Sample one action per env from a [n, NumActions] batched log-prob
-- tensor. Records the chosen action's log-prob per env (PPO needs it for
-- the importance ratio later).
sampleActionFromBatch : {n : Nat} -> Rng -> Tensor [n, NumActions] Ex F g ->
                        Vect n AState -> Draw (Vect n Nat, Vect n Double)
sampleActionFromBatch rng logProbsB envs = go 0 envs
  where
    go : Int -> Vect k AState -> Draw (Vect k Nat, Vect k Double)
    go _ []          = pure ([], [])
    go i (_ :: rest) = do
      let lp0 = primItem2d {ex=Ex} logProbsB.tensorPtr i 0
          lp1 = primItem2d {ex=Ex} logProbsB.tensorPtr i 1
          lp2 = primItem2d {ex=Ex} logProbsB.tensorPtr i 2
      a <- rng.choice [Prelude.exp lp0, Prelude.exp lp1, Prelude.exp lp2]
      let lp = case a of
                 0 => lp0
                 1 => lp1
                 _ => lp2
      (acts, lpVals) <- go (i + 1) rest
      pure (a :: acts, lp :: lpVals)

-- Step every env with its action; auto-reset envs that terminate OR hit
-- the EpisodeLen truncation cap.
--
-- Not `Gym.Vector.stepAutoReset`: that resets on the env's own Outcome, and
-- this loop also truncates on a per-env step count the env does not know
-- about. The reset itself still goes through `Env.reset`, so a restarted env
-- draws from Acrobot's U(-0.1, 0.1)^4 start distribution.
stepAllAutoResetTrunc : Source -> Vect n AState -> Vect n Nat -> Vect n Nat ->
                        (Vect n AState, Vect n Double, Vect n Bool, Vect n Nat, Source)
stepAllAutoResetTrunc seed [] [] []                        = ([], [], [], [], seed)
stepAllAutoResetTrunc seed (s :: ss) (a :: as) (sl :: sls) =
  case aStep s a of
    (r, s', outcome, _) =>
      let natTerm = case outcome of
                      Terminated => True
                      _          => False
          truncate = sl == 1
          isDone   = natTerm || truncate
          -- `the` pins the pair type: an `if` in a let-pattern binding leaves
          -- the scrutinee's type unsolved otherwise (docs/develop/gotchas.md).
          (nextS, seedNext) = the (AState, Source)
            (if isDone
               then reset {state=AState} {action=Nat} {obs=Vect ObsDim Double} seed
               else (s', seed))
          nextSl   = if isDone then EpisodeLen else sl `minus` 1
      in case stepAllAutoResetTrunc seedNext ss as sls of
           (rest, rs, ds, sls', seedEnd) =>
             (nextS :: rest, r :: rs, isDone :: ds, nextSl :: sls', seedEnd)

mkRollSteps : Vect n (Vect ObsDim Double) -> Vect n Nat -> Vect n Double ->
              Vect n Double -> Vect n Double -> Vect n Bool ->
              Vect n RollStep
mkRollSteps [] [] [] [] [] []                                             = []
mkRollSteps (o :: os) (a :: as) (lp :: lps) (v :: vs) (r :: rs) (d :: ds) =
  MkRS o a lp v r d :: mkRollSteps os as lps vs rs ds

||| Batched per-env rollout. Each env steps RolloutLen times in lockstep;
||| one batched (actor, critic) forward per timestep. Threads per-env
||| stepsLeft for truncation. Done envs auto-reset. A draw the replay could
||| not serve stops the rollout there.
rolloutBatchedL : Linked Ex => {n : Nat} -> Rng -> (nextSource : IO Source) -> (putSource : Source -> IO ()) ->
                  (1 _ : Actor) -> (1 _ : Critic) ->
                  VecEnv n AState -> Vect n Nat -> Nat ->
                  L IO {use = 1} (LPair (!* (Either ReplayError (Vect n (List RollStep), VecEnv n AState, Vect n Nat)))
                                       (LPair Actor Critic))
rolloutBatchedL rng nextSource putSource actor critic v0 sl0 rolloutLen = do
  (MkBang (Right (envs', sls', stepLists)) # (actor' # critic')) <- go rolloutLen actor critic v0.envs sl0 (replicate n [])
    | (MkBang (Left err) # nets) => pure1 (MkBang (Left err) # nets)
  pure1 (MkBang (Right (map reverse stepLists, MkVecEnv envs', sls')) # (actor' # critic'))
  where
    mapIdx : (Nat -> a -> b) -> Vect k a -> Vect k b
    mapIdx _ []        = []
    mapIdx f (x :: xs) = f 0 x :: mapIdx (\i, v => f (S i) v) xs

    go : Nat -> (1 _ : Actor) -> (1 _ : Critic) -> Vect n AState -> Vect n Nat -> Vect n (List RollStep) ->
         L IO {use = 1} (LPair (!* (Either ReplayError (Vect n AState, Vect n Nat, Vect n (List RollStep)))) (LPair Actor Critic))
    go Z actor critic envs sls accs     = pure1 (MkBang (Right (envs, sls, accs)) # (actor # critic))
    go (S k) actor critic envs sls accs = withNoGradL {ex=Ex} $ do
      -- Per-step no-grad bracket: free this step's forward intermediates.
      stateV <- liftIO1 (ioRerun (\_ =>
        the (Tensor [n, ObsDim] Ex F WithGrad)
            (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} (map (\s => obsTensor (observeVec s)) envs)) Nothing)))
      (MkBang (Right logitsV) # actor') <- forwardSeq {b=n} actor stateV
        | (MkBang (Left err) # actor') => pure1 (MkBang (Left err) # (actor' # critic))
      let logProbsV = the (Tensor [n, NumActions] Ex F WithGrad)
                        (MkTensor (primLogSoftmax2d {ex=Ex} logitsV.tensorPtr) Nothing)
      (MkBang (Right valuesV) # critic') <- forwardSeq {b=n} critic stateV
        | (MkBang (Left err) # critic') => pure1 (MkBang (Left err) # (actor' # critic'))
      Right (acts, lps) <- liftIO1 (runEitherT (sampleActionFromBatch rng logProbsV envs))
        | Left err => pure1 (MkBang (Left err) # (actor' # critic'))
      let valueRows : Vect n Double
          valueRows = mapIdx (\i, _ => primItem2d {ex=Ex} valuesV.tensorPtr (cast i) 0) envs
          obsVects : Vect n (Vect ObsDim Double)
          obsVects = map observeVec envs
      src <- liftIO1 nextSource
      case stepAllAutoResetTrunc src envs acts sls of
        (envs', rewards, dones, sls', src') => do
          liftIO1 (putSource src')
          let newSteps = mkRollSteps obsVects acts lps valueRows rewards dones
              accs' = zipWith (\acc, s => s :: acc) accs newSteps
          go k actor' critic' envs' sls' accs'

----------------------------------------------------------------------
-- GAE + advantage normalization
----------------------------------------------------------------------

computeBootstrapL : Linked Ex => (1 _ : Critic) -> List RollStep -> AState ->
                    L IO {use = 1} (LPair (!* (Either ReplayError Double)) Critic)
computeBootstrapL critic [] _          = pure1 (MkBang (Right 0.0) # critic)
computeBootstrapL critic steps finalSt =
  case last' steps of
    Nothing => pure1 (MkBang (Right 0.0) # critic)
    Just ls => if ls.isDone then pure1 (MkBang (Right 0.0) # critic)
                            else criticValueL critic (observeVec finalSt)

stepTriple : RollStep -> (Double, Double, Bool)
stepTriple s = (s.reward, s.value, s.isDone)

flattenTriple : (RollStep, (Double, Double)) -> (RollStep, Double, Double)
flattenTriple (sRec, (a, r)) = (sRec, a, r)

tripleAdv : (RollStep, Double, Double) -> Double
tripleAdv (_, a, _) = a

-- Denominator n-1, matching `Tensor.std()`'s PyTorch default on the reference
-- side, and the epsilon outside the root for the same reason.
normAdvs : List (RollStep, Double, Double) -> List (RollStep, Double, Double)
normAdvs triples =
  let advs   = map tripleAdv triples
      nN     = the Double (cast (natToInteger (length advs)))
      mu     = if nN > 0.0 then sum advs / nN else 0.0
      sqDevs = map (\a => (a - mu) * (a - mu)) advs
      vr     = if nN > 1.0 then sum sqDevs / (nN - 1.0) else 1.0
      sd     = sqrt vr + 1.0e-8
      renorm : (RollStep, Double, Double) -> (RollStep, Double, Double)
      renorm (s, a, r) = (s, (a - mu) / sd, r)
  in map renorm triples

----------------------------------------------------------------------
-- Per-step PPO loss (categorical policy)
----------------------------------------------------------------------

clipScalar : Double -> Double -> Double -> Double
clipScalar lo hi x = if x < lo then lo else if x > hi then hi else x

perStepLoss : Linked Ex => {n : Nat} -> (logitsB : Tensor [n, NumActions] Ex F WithGrad) ->
              (valueB : Tensor [n, 1] Ex F WithGrad) -> (rowIdx : Int) ->
              Double -> Double -> Double ->
              (RollStep, Double, Double) -> IO (Tensor [] Ex F WithGrad)
perStepLoss logitsB valueB rowIdx clipEps entropyCoef valueCoef (step, adv, retT) = do
  logitsRow <- trowSelect logitsB rowIdx
  let logPT = the (Tensor [NumActions] Ex F WithGrad)
                  (MkTensor (primLogSoftmax {ex=Ex} logitsRow.tensorPtr 0) Nothing)
      aIdx : Int
      aIdx = cast {to=Int} (cast {to=Integer} step.action)
  lpNew <- telemSelect logPT aIdx
  let lpVal = primItem1d {ex=Ex} logPT.tensorPtr aIdx
  valueRow <- trowSelect valueB rowIdx
  valueV   <- telemSelect valueRow 0
  oldLPT   <- tconstScalar step.oldLogProb
  diffLP   <- tsub lpNew oldLPT
  let ratioVal = Prelude.exp (lpVal - step.oldLogProb)
  ratioV   <- texp diffLP
  surr1    <- tmulScalar ratioV adv
  let surr1Val = ratioVal * adv
      clipped  = clipScalar (1.0 - clipEps) (1.0 + clipEps) ratioVal
      surr2Val = clipped * adv
  policyT <- if surr1Val <= surr2Val
               then tneg surr1
               else tconstScalar (negate surr2Val)
  retC      <- tconstScalar retT
  diffV     <- tsub valueV retC
  diffVsq   <- tmul diffV diffV
  valueTerm <- tmulScalar diffVsq (0.5 * valueCoef)
  lp0V <- telemSelect logPT 0
  lp1V <- telemSelect logPT 1
  lp2V <- telemSelect logPT 2
  p0V  <- texp lp0V
  p1V  <- texp lp1V
  p2V  <- texp lp2V
  let negEntV = the (Tensor [] Ex F WithGrad)
                    (MkTensor (primAdd {ex=Ex}
                              (primAdd {ex=Ex} (primMul {ex=Ex} p0V.tensorPtr lp0V.tensorPtr)
                                         (primMul {ex=Ex} p1V.tensorPtr lp1V.tensorPtr))
                              (primMul {ex=Ex} p2V.tensorPtr lp2V.tensorPtr))
                            Nothing)
  entTerm <- tmulScalar negEntV entropyCoef
  pure (MkTensor (primAdd {ex=Ex} (primAdd {ex=Ex} policyT.tensorPtr valueTerm.tensorPtr)
                       entTerm.tensorPtr) Nothing)

meanScalarLoss : Linked Ex => (n : Nat) -> List (Tensor [] Ex F WithGrad) -> IO (Tensor [] Ex F WithGrad)
meanScalarLoss n losses = do
  zero <- tconstScalar 0.0
  let summed = foldl (\a, b => MkTensor (primAdd {ex=Ex} a.tensorPtr b.tensorPtr) Nothing) zero losses
  tmulScalar summed (1.0 / cast n)

----------------------------------------------------------------------
-- Mini-batch shuffling
----------------------------------------------------------------------

shuffle : Rng -> List a -> Draw (List a)
shuffle rng xs = do
  tags <- traverse (\_ => rng.uniform) xs
  pure (map snd (sortBy (\a, b => compare (fst a) (fst b)) (zip tags xs)))

chunksOf : Nat -> List a -> List (List a)
chunksOf _ [] = []
chunksOf Z xs = [xs]
chunksOf n xs = take n xs :: chunksOf n (drop n xs)

----------------------------------------------------------------------
-- Config + update loop
----------------------------------------------------------------------

record Config where
  constructor MkConfig
  lr          : Double
  epochs      : Nat
  gamma       : Double
  lam         : Double
  clipEps     : Double
  kEpochs     : Nat
  entropyCoef : Double
  valueCoef   : Double
  seed        : Bits64
  lrFind      : Bool
  replay      : String

defaultConfig : Config
defaultConfig = MkConfig 3.0e-4 100 0.99 0.95 0.2 10 0.01 0.5 42 False ""

specs : List (ArgSpec Config)
specs = [ Arg "--lr" (\v, c => { lr := cast v } c)
        , Arg "--epochs" (\v, c => { epochs := castNat v } c)
        , Arg "--gamma" (\v, c => { gamma := cast v } c)
        , Arg "--lambda" (\v, c => { lam := cast v } c)
        , Arg "--clip-eps" (\v, c => { clipEps := cast v } c)
        , Arg "--k-epochs" (\v, c => { kEpochs := castNat v } c)
        , Arg "--entropy" (\v, c => { entropyCoef := cast v } c)
        , Arg "--value-coef" (\v, c => { valueCoef := cast v } c)
        , Arg "--seed" (\v, c => { seed := castBits64 v } c)
        , Arg "--lr-find" (\v, c => { lrFind := (v == "1" || v == "true") } c)
        -- Replay recorded draws (`Ml.Rng.loadReplay` format) instead of
        -- sampling: actions and minibatch shuffle tags come from the file's
        -- decision/uniform channels and env resets from its env channel.
        , Arg "--replay" (\v, c => { replay := v } c)
        ]

-- Actor + critic are **linear** fields; the env / steps-left IORefs are ω.
record PPOState where
  constructor MkPPO
  1 actor  : Actor
  1 critic : Critic
  envRef   : IORef (VecEnv NumEnvs AState)
  stepsRef : IORef (Vect NumEnvs Nat)
  rng      : Rng
  nextSrc  : IO Source
  putSrc   : Source -> IO ()

-- Per-env bootstrap: critic value at each env's final state, threading the
-- (linear) critic across envs.
computeBootstrapsBatchedL : Linked Ex => (1 _ : Critic) -> Vect n (List RollStep) -> VecEnv n AState ->
                            L IO {use = 1} (LPair (!* (Either ReplayError (Vect n Double))) Critic)
computeBootstrapsBatchedL critic stepLists v = batchOver critic stepLists v.envs
  where
    batchOver : (1 _ : Critic) -> Vect k (List RollStep) -> Vect k AState ->
                L IO {use = 1} (LPair (!* (Either ReplayError (Vect k Double))) Critic)
    batchOver critic [] []                     = pure1 (MkBang (Right []) # critic)
    batchOver critic (steps :: rest) (s :: ss) = do
      (MkBang (Right b) # critic') <- computeBootstrapL critic steps s
        | (MkBang (Left err) # critic') => pure1 (MkBang (Left err) # critic')
      (MkBang bs # critic'') <- batchOver critic' rest ss
      pure1 (MkBang (map (b ::) bs) # critic'')

-- Batched prepareRollout: per-env GAE → concat → normalize advantages
-- across the whole flat batch. Threads the critic (bootstrap forwards).
prepareRolloutBatchedL : Linked Ex => (1 _ : Critic) -> Config -> Vect n (List RollStep) ->
                         VecEnv n AState ->
                         L IO {use = 1} (LPair (!* (Either ReplayError (List (RollStep, Double, Double)))) Critic)
prepareRolloutBatchedL critic cfg stepLists finalEnvs = do
  (MkBang (Right bootstraps) # critic') <- computeBootstrapsBatchedL critic stepLists finalEnvs
    | (MkBang (Left err) # critic') => pure1 (MkBang (Left err) # critic')
  let mergedPerEnv : Vect n (List (RollStep, Double, Double))
      mergedPerEnv = zipWith
        (\steps, boot =>
          let triples = map stepTriple steps
              gaeOut = gae cfg.gamma cfg.lam boot triples
          in map flattenTriple (zip steps gaeOut))
        stepLists bootstraps
      flatMerged = concat (toList mergedPerEnv)
  pure1 (MkBang (Right (normAdvs flatMerged)) # critic')

-- Stack mini-batch obs into [B, ObsDim], one batched actor + critic
-- forward each, then per-sample loss expressions indexed into the
-- [B, NumActions] / [B, 1] tensors. One Adam steps both nets.
runBatchL : Linked Ex => Optimizer Ex -> (1 _ : Actor) -> (1 _ : Critic) -> Config ->
            List (RollStep, Double, Double) ->
            L IO {use = 1} (LPair (!* (Either ReplayError ())) (LPair Actor Critic))
runBatchL opt actor critic cfg batch = withGenFreeL {ex=Ex} $ do
  -- Per-minibatch generation bracket: free this update's grad intermediates.
  let batchVec = Data.Vect.fromList batch
      n        = length batch
      obsBatch = the (Vect (length batch) (Vector ObsDim Double))
                     (map (\(s, _, _) => obsTensor s.obs) batchVec)
  stackedV <- liftIO1 (ioRerun (\_ =>
    the (Tensor [n, ObsDim] Ex F WithGrad) (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} obsBatch) Nothing)))
  (MkBang (Right logitsB) # actor') <- forwardSeq {b=n} actor stackedV
    | (MkBang (Left err) # actor') => pure1 (MkBang (Left err) # (actor' # critic))
  (MkBang (Right valueB) # critic') <- forwardSeq {b=n} critic stackedV
    | (MkBang (Left err) # critic') => pure1 (MkBang (Left err) # (actor' # critic'))
  loss <- liftIO1 $ do
            losses <- enumeratedLosses logitsB valueB batchVec 0
            meanScalarLoss n losses
  _ <- liftIO1 (trainStep opt loss)
  pure1 (MkBang (Right ()) # (actor' # critic'))
  where
    enumeratedLosses : {n : Nat} -> Tensor [n, NumActions] Ex F WithGrad ->
                       Tensor [n, 1] Ex F WithGrad ->
                       Vect k (RollStep, Double, Double) -> Int ->
                       IO (List (Tensor [] Ex F WithGrad))
    enumeratedLosses _ _ [] _            = pure []
    enumeratedLosses lB vB (t :: rest) k = do
      l  <- perStepLoss lB vB k cfg.clipEps cfg.entropyCoef cfg.valueCoef t
      ls <- enumeratedLosses lB vB rest (k + 1)
      pure (l :: ls)

-- Iterate runBatchL over mini-batches, threading both nets.
runBatchesL : Linked Ex => Optimizer Ex -> (1 _ : Actor) -> (1 _ : Critic) -> Config ->
              List (List (RollStep, Double, Double)) ->
              L IO {use = 1} (LPair (!* (Either ReplayError ())) (LPair Actor Critic))
runBatchesL _ actor critic _ []              = pure1 (MkBang (Right ()) # (actor # critic))
runBatchesL opt actor critic cfg (b :: rest) = do
  (MkBang (Right ()) # (actor' # critic')) <- runBatchL opt actor critic cfg b
    | (MkBang (Left err) # nets) => pure1 (MkBang (Left err) # nets)
  runBatchesL opt actor' critic' cfg rest

kEpochUpdateL : Linked Ex => Rng -> Optimizer Ex -> (1 _ : Actor) -> (1 _ : Critic) -> Config ->
                List (RollStep, Double, Double) -> Nat ->
                L IO {use = 1} (LPair (!* (Either ReplayError ())) (LPair Actor Critic))
kEpochUpdateL _ _ actor critic _ _ Z                 = pure1 (MkBang (Right ()) # (actor # critic))
kEpochUpdateL rng opt actor critic cfg prepped (S k) = do
  Right shuffled <- liftIO1 (runEitherT (shuffle rng prepped))
    | Left err => pure1 (MkBang (Left err) # (actor # critic))
  let batches = chunksOf BatchSize shuffled
  (MkBang (Right ()) # (actor' # critic')) <- runBatchesL opt actor critic cfg batches
    | (MkBang (Left err) # nets) => pure1 (MkBang (Left err) # nets)
  kEpochUpdateL rng opt actor' critic' cfg prepped k

ppoEpochL : Linked Ex => Optimizer Ex -> Config -> (1 _ : PPOState) -> L IO {use = 1} (LPair (!* (Either ReplayError Double)) PPOState)
ppoEpochL opt cfg (MkPPO actor critic envRef stepsRef rng nextSrc putSrc) = do
  startEnvs <- liftIO1 (readIORef envRef)
  startSls  <- liftIO1 (readIORef stepsRef)
  (MkBang (Right (stepLists, finalEnvs, finalSls)) # (actor' # critic')) <-
    rolloutBatchedL rng nextSrc putSrc actor critic startEnvs startSls RolloutLen
    | (MkBang (Left err) # (actor' # critic')) =>
        pure1 (MkBang (Left err) # MkPPO actor' critic' envRef stepsRef rng nextSrc putSrc)
  liftIO1 (writeIORef envRef finalEnvs)
  liftIO1 (writeIORef stepsRef finalSls)
  (MkBang (Right prepped) # critic'') <-
    withNoGradL {ex=Ex} (prepareRolloutBatchedL critic' cfg stepLists finalEnvs)
    | (MkBang (Left err) # critic'') =>
        pure1 (MkBang (Left err) # MkPPO actor' critic'' envRef stepsRef rng nextSrc putSrc)
  (MkBang (Right ()) # (actor'' # critic''')) <- kEpochUpdateL rng opt actor' critic'' cfg prepped cfg.kEpochs
    | (MkBang (Left err) # (actor'' # critic''')) =>
        pure1 (MkBang (Left err) # MkPPO actor'' critic''' envRef stepsRef rng nextSrc putSrc)
  let allReturns = concat (toList (map computeEpisodeReturns stepLists))
      nEp    = length allReturns
      sumEp  = sum allReturns
      sumRew = sum (map (\steps => sum (map (\s => s.reward) steps)) (toList stepLists))
      avgEp  = if nEp > 0
              then sumEp / cast (natToInteger nEp)
              else sumRew / cast (natToInteger NumEnvs)
  pure1 (MkBang (Right (negate avgEp)) # MkPPO actor'' critic''' envRef stepsRef rng nextSrc putSrc)
  where
    computeEpisodeReturns : List RollStep -> List Double
    computeEpisodeReturns = go 0.0 []
      where
        go : Double -> List Double -> List RollStep -> List Double
        go _ acc []            = reverse acc
        go run acc (s :: rest) =
          if s.isDone
            then go 0.0 ((run + s.reward) :: acc) rest
            else go (run + s.reward) acc rest

----------------------------------------------------------------------
-- Greedy evaluation
----------------------------------------------------------------------

greedyActL : Linked Ex => (1 _ : Actor) -> Vect ObsDim Double -> L IO {use = 1} (LPair (!* (Either ReplayError Nat)) Actor)
greedyActL actor obs = do
  stateV <- liftIO1 (ioRerun (\_ =>
    the (Tensor [1, ObsDim] Ex F WithGrad)
        (MkTensor (bulkToTensor2d {ex=Ex} {dt=F} [obsTensor obs]) Nothing)))
  (MkBang (Right logits) # actor') <- forwardSeq {b=1} actor stateV
    | (MkBang (Left err) # actor') => pure1 (MkBang (Left err) # actor')
  let l0 = primItem2d {ex=Ex} logits.tensorPtr 0 0
      l1 = primItem2d {ex=Ex} logits.tensorPtr 0 1
      l2 = primItem2d {ex=Ex} logits.tensorPtr 0 2
  pure1 (MkBang (Right (if l0 >= l1 && l0 >= l2 then the Nat 0
                        else if l1 >= l2 then 1
                        else 2)) # actor')

evalEpL : Linked Ex => (1 _ : Actor) -> AState -> Nat -> Double -> L IO {use = 1} (LPair (!* (Either ReplayError Double)) Actor)
evalEpL actor _ Z acc      = pure1 (MkBang (Right acc) # actor)
evalEpL actor st (S k) acc = do
  (MkBang (Right a) # actor') <- greedyActL actor (observeVec st)
    | (MkBang (Left err) # actor') => pure1 (MkBang (Left err) # actor')
  case aStep st a of
    (r, st', outcome, _) =>
      case outcome of
        Terminated => pure1 (MkBang (Right (acc + r)) # actor')
        _          => evalEpL actor' st' k (acc + r)

-- Each episode starts from a fresh `reset` draw, as the reference's
-- `env.reset()` does. A fixed start would make every greedy episode the same
-- trajectory, so the mean over N of them would carry one sample's worth of
-- information.
evalNL : Linked Ex => (1 _ : Actor) -> Nat -> Double -> L IO {use = 1} (LPair (!* (Either ReplayError Double)) Actor)
evalNL actor Z acc     = pure1 (MkBang (Right acc) # actor)
evalNL actor (S k) acc = do
  resetSeedI <- liftIO1 randomInt32
  let (st0, _) = reset {state=AState} {action=Nat} {obs=Vect ObsDim Double}
                       (Seeded (cast resetSeedI))
  (MkBang (Right v) # actor') <- evalEpL actor st0 EpisodeLen 0.0
    | (MkBang (Left err) # actor') => pure1 (MkBang (Left err) # actor')
  evalNL actor' k (acc + v)

----------------------------------------------------------------------
-- State construction / eval / discard (linear)
----------------------------------------------------------------------

buildStateL : Linked Ex => Maybe Replay -> L IO {use = 1} PPOState
buildStateL recorded = do
  actor  <- runInitL mkActor
  critic <- runInitL mkCritic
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
  let (initEnvs, src') = the (VecEnv NumEnvs AState, Source)
                             (resetAll {state=AState} {action=Nat} {obs=Vect 6 Double} src)
  liftIO1 (putSrc src')
  envRef   <- liftIO1 (newIORef initEnvs)
  stepsRef <- liftIO1 (newIORef (the (Vect NumEnvs Nat) (replicate NumEnvs EpisodeLen)))
  pure1 (MkPPO actor critic envRef stepsRef rng nextSrc putSrc)

discardStateL : (1 _ : PPOState) -> L IO ()
discardStateL (MkPPO actor critic _ _ _ _ _) = do
  discard actor
  discard critic

finalReportL : Linked Ex => Config -> Nat -> (1 _ : PPOState) -> L IO (Either ReplayError ())
finalReportL cfg epochsDone (MkPPO actor critic _ _ _ _ _) = do
  let nEval = the Nat 20
  (MkBang (Right evalSum) # actor') <- withNoGradL {ex=Ex} (evalNL actor nEval 0.0)
    | (MkBang (Left err) # actor') => do discard actor'; discard critic; pure (Left err)
  discard actor'
  discard critic
  liftIO1 $ do
    let avgReturn = evalSum / cast (natToInteger nEval)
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
finishLrFind : (1 _ : LPair (!* (Either ReplayError LrFindResult)) PPOState) -> L IO (Either ReplayError ())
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
  st0 <- buildStateL recorded
  opt <- liftIO1 (adam cfg.lr ({ clip := NormClip 0.5 } defaultOpts))
  (LIO.(>>=))
    (lrFind {ex = Ex} {model = PPOState} {dp = ()} lrFindCfg
       (\s, _ => ppoEpochL opt cfg s) (pure ()) opt st0)
    finishLrFind

runTrain : Linked Ex => Config -> Maybe Replay -> IO (Either ReplayError ())
runTrain cfg recorded = Control.Linear.LIO.run $ do
  st0 <- buildStateL recorded
  -- Single Adam over both actor + critic (all params registered).
  opt <- liftIO1 (adam cfg.lr ({ clip := NormClip 0.5 } defaultOpts))
  metrics <- liftIO1 (newRLMetricsState 50)
  let trainCfg : TrainConfig PPOState
      trainCfg = { metricsL := readRLMetrics "recent_50" metrics }
                   (mkTrainConfig cfg.epochs 10 NoEarlyStop
                      (const (pure (the (List (String, String)) []))) (\_ => pure ()))
  (MkBang (Right (epochsDone, _)) # trained) <- fit {batch = ()}
    (\s, _ => do
       (MkBang (Right loss) # s') <- ppoEpochL opt cfg s
         | (MkBang (Left err) # s') => pure1 (MkBang (Left err) # s')
       dd <- liftIO1 (do recordReturn metrics (negate loss); pure loss)
       pure1 (MkBang (Right dd) # s'))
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

  putStrLn "=== PPO on Acrobot (separate actor + critic, categorical policy) ==="
  putStrLn $ "Config: lr=" ++ show cfg.lr
           ++ " epochs=" ++ show cfg.epochs
           ++ " rollout=" ++ show RolloutLen
           ++ " batch=" ++ show BatchSize
           ++ " gamma=" ++ show cfg.gamma
           ++ " lambda=" ++ show cfg.lam
           ++ " clip=" ++ show cfg.clipEps
           ++ " K=" ++ show cfg.kEpochs
           ++ " entropy=" ++ show cfg.entropyCoef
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
