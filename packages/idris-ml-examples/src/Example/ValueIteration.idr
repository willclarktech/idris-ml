-- | Value iteration on FrozenLake (slippery 4x4): model-based planning
-- | from the environment's own transition probabilities, with no
-- | sampling and no learning rate.
-- |
-- | Bellman optimality backup (Sutton & Barto, 2nd ed., section 4.4):
-- |   V(s) <- max_a sum_{s'} p(s' | s, a) * (r + gamma * V(s'))
-- | repeated until no state's value moves by more than `theta`. The
-- | greedy policy of the converged values is then played on the
-- | environment itself through `reset` / `step`.
-- |
-- | The run checks its own result: it exits non-zero if the values do
-- | not converge within `--max-sweeps`, or if one more backup would
-- | still change the greedy policy.

module Example.ValueIteration

import Data.List
import Data.Maybe
import Data.String
import System

import Gym.Env
import Gym.ToyText.FrozenLake
import Ml.Train
import Random.Source
import Random.SplitMix

----------------------------------------------------------------------
-- Env dimensions (slippery 4x4 FrozenLake)
----------------------------------------------------------------------

NumStates  : Nat; NumStates = 16
NumActions : Nat; NumActions = 4
MaxSteps   : Nat; MaxSteps = 100

states : List Nat
states = [0 .. minus NumStates 1]

actions : List Nat
actions = [0 .. minus NumActions 1]

model : Nat -> Nat -> List (Transition Nat)
model = transitions {state=FLState}

----------------------------------------------------------------------
-- Bellman optimality
----------------------------------------------------------------------

Values : Type
Values = List Double

valueAt : Values -> Nat -> Double
valueAt v s = fromMaybe 0.0 (getAt s v)

-- A terminal transition does not bootstrap: the episode ends there.
actionValue : Double -> Values -> Nat -> Nat -> Double
actionValue gamma v s a =
  sum (map (\t => t.probability * (t.reward + (if done t.outcome then 0.0 else gamma * valueAt v t.next)))
           (model s a))

-- The first action with the highest value, and that value.
best : Double -> Values -> Nat -> (Nat, Double)
best gamma v s =
  foldl (\(a, q), a' => let q' = actionValue gamma v s a' in if q' > q then (a', q') else (a, q))
        (0, actionValue gamma v s 0)
        (drop 1 actions)

backup : Double -> Values -> Values
backup gamma v = map (snd . best gamma v) states

greedy : Double -> Values -> List Nat
greedy gamma v = map (fst . best gamma v) states

maxChange : Values -> Values -> Double
maxChange v v' = foldl max 0.0 (zipWith (\x, y => abs (x - y)) v v')

||| Sweep until the largest change is below `theta`, at most `sweeps`
||| times. `Right (values, sweepsUsed)` on convergence, `Left lastChange`
||| when the bound is reached first.
valueIteration : Double -> Double -> Nat -> Values -> Either Double (Values, Nat)
valueIteration gamma theta sweeps v0 = go sweeps 1 v0
  where
    go : Nat -> Nat -> Values -> Either Double (Values, Nat)
    go Z _ v     = Left (maxChange v (backup gamma v))
    go (S k) n v =
      let v' = backup gamma v
      in if maxChange v v' < theta then Right (v', n) else go k (S n) v'

----------------------------------------------------------------------
-- Playing the policy on the environment
----------------------------------------------------------------------

actionFor : List Nat -> Nat -> Nat
actionFor policy s = fromMaybe 0 (getAt s policy)

episode : List Nat -> FLState -> Nat -> Double -> Double
episode _ _ Z acc           = acc
episode policy st (S k) acc =
  let (r, st', out, _) = step {obs=Nat} st (actionFor policy (observe {action=Nat} {obs=Nat} st))
  in if done out then acc + r else episode policy st' k (acc + r)

-- Total return over `n` episodes. Each is reset from its own seed drawn
-- from `seed`: FrozenLake's `reset` hands back its source advanced by one
-- draw only, so threading it would replay one slip stream shifted by a
-- draw per episode.
returns : List Nat -> Nat -> Seed -> Double -> Double
returns _ Z _ acc             = acc
returns policy (S k) seed acc =
  let (episodeSeed, seed') = Random.SplitMix.next seed
      (st, _)              = reset {action=Nat} {obs=Nat} (Seeded episodeSeed)
  in returns policy k seed' (acc + episode policy st MaxSteps 0.0)

----------------------------------------------------------------------
-- Config
----------------------------------------------------------------------

record Config where
  constructor MkConfig
  gamma     : Double
  theta     : Double
  maxSweeps : Nat
  episodes  : Nat
  seed      : Bits64

defaultConfig : Config
defaultConfig = MkConfig 0.99 1.0e-10 10000 1000 42

specs : List (ArgSpec Config)
specs = [ Arg "--gamma" (\v, c => { gamma := cast v } c)
        , Arg "--theta" (\v, c => { theta := cast v } c)
        , Arg "--max-sweeps" (\v, c => { maxSweeps := castNat v } c)
        , Arg "--episodes" (\v, c => { episodes := castNat v } c)
        , Arg "--seed" (\v, c => { seed := castBits64 v } c)
        ]

----------------------------------------------------------------------
-- Main
----------------------------------------------------------------------

arrow : Nat -> String
arrow 0 = "<"
arrow 1 = "v"
arrow 2 = ">"
arrow _ = "^"

showGrid : List Nat -> List String
showGrid policy =
  map (\r => unwords (map (arrow . actionFor policy) [r * 4 .. r * 4 + 3])) [0 .. 3]

main : IO ()
main = do
  args <- getArgs
  let cfg = parseArgs defaultConfig specs (drop 1 args)
  putStrLn "=== Value iteration on FrozenLake (slippery 4x4) ==="
  putStrLn $ "Config: gamma=" ++ show cfg.gamma
           ++ " theta=" ++ show cfg.theta
           ++ " max_sweeps=" ++ show cfg.maxSweeps
           ++ " episodes=" ++ show cfg.episodes
           ++ " seed=" ++ show cfg.seed
  putStrLn ""
  case valueIteration cfg.gamma cfg.theta cfg.maxSweeps (replicate NumStates 0.0) of
    Left change => do
      putStrLn $ "FAIL: values still moved by " ++ show change ++ " after "
               ++ show cfg.maxSweeps ++ " sweeps; raise --max-sweeps or --theta"
      exitFailure
    Right (v, sweeps) => do
      let policy = greedy cfg.gamma v
      putStrLn $ "Converged after " ++ show sweeps ++ " sweeps (largest change < " ++ show cfg.theta ++ ")"
      putStrLn "Greedy policy (holes and the goal are terminal; their arrow is unused):"
      traverse_ (\line => putStrLn ("  " ++ line)) (showGrid policy)
      when (greedy cfg.gamma (backup cfg.gamma v) /= policy) $ do
        putStrLn "FAIL: one more backup changes the greedy policy, so it has not converged"
        exitFailure
      let avgReturn = returns policy cfg.episodes cfg.seed 0.0 / cast cfg.episodes
      putStrLn ""
      putStrLn $ "V(start)=" ++ show (valueAt v 0)
      putStrLn $ "Eval (" ++ show cfg.episodes ++ " episodes, greedy): avg_return=" ++ show avgReturn
      putStrLn ""
      putStrLn $ formatResult [ ("avg_return", show avgReturn)
                              , ("v_start", show (valueAt v 0))
                              , ("sweeps", show sweeps)
                              , ("seed", show cfg.seed)
                              ]
