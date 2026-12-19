module Test.ToyText.FrozenLake

import Data.List

import Gym.Env
import Gym.Rng
import Gym.ToyText.FrozenLake
import Random.Source
import Test.Harness

rewardOf : (Double, FLState, Outcome, Info) -> Double
rewardOf (r, _, _, _) = r

stateOf : (Double, FLState, Outcome, Info) -> FLState
stateOf (_, s, _, _) = s

outcomeOf : (Double, FLState, Outcome, Info) -> Outcome
outcomeOf (_, _, o, _) = o

summary : Transition Nat -> (Double, Double, Nat, Outcome)
summary t = (t.probability, t.reward, t.next, t.outcome)

sameSummary : (Double, Double, Nat, Outcome) -> (Double, Double, Nat, Outcome) -> Bool
sameSummary (p, r, n, o) (p', r', n', o') =
  abs (p - p') < 1.0e-12 && r == r' && n == n' && o == o'

sameSummaries : List (Double, Double, Nat, Outcome) -> List (Double, Double, Nat, Outcome) -> Bool
sameSummaries xs ys = length xs == length ys && all (uncurry sameSummary) (zip xs ys)

-- The `ModelBasedEnv` instance (slippery), with its action type pinned.
model : Nat -> Nat -> List (Transition Nat)
model = transitions {state=FLState}

nonTerminal : List Nat
nonTerminal = [0, 1, 2, 3, 4, 6, 8, 9, 10, 13, 14]

-- A non-slippery transition is the one result `flStep` gives.
matchesStep : Nat -> Nat -> Bool
matchesStep pos a =
  let st = { flPos := pos } (fst (initFL False (Seeded 42)))
      (r, st', o, _) = flStep st a
  in sameSummaries (map summary (flTransitions False pos a)) [(1.0, r, st'.flPos, o)]

sumsToOne : Nat -> Nat -> Bool
sumsToOne pos a =
  abs (sum (map (.probability) (model pos a)) - 1.0) < 1.0e-12

-- Count samples where the stepped outcome goes "right" (pos = start + 1) vs other.
-- Start at position 0. Action = right (2). With slip, 1/3 chance each of
-- intended/left-perpendicular/right-perpendicular.
countRights : Source -> Nat -> Nat -> Nat
countRights _ Z acc        = acc
countRights seed (S k) acc =
  let (st, _) = initFL True seed
      r    = flStep st 2
      s'   = stateOf r
      acc' = if s'.flPos == 1 then S acc else acc
      -- Advance seed to get independent trials
      (_, seed') = Random.Source.next seed
  in countRights seed' k acc'

-- The first `n` slip draws an episode's state would make.
slipStream : FLState -> Nat -> List Double
slipStream s n = fst (Random.Source.take s.flSeed n)

-- Two episodes threaded from one source: the second's slip stream must not be
-- the first's shifted by a draw.
threadedResetsDiffer : Bool
threadedResetsDiffer =
  let (e1, src1) = initFL True (Seeded 7)
      (e2, _) = initFL True src1
      first   = slipStream e1 8
      second  = slipStream e2 7
  in drop 1 first /= second && first /= slipStream e2 8

export
tests : List (IO Bool)
tests =
  [ check "non-slippery step right" $
      let (st, _) = initFL False (Seeded 42)
          r  = flStep st 2
      in (stateOf r).flPos == 1

  , check "non-slippery left wall stays put" $
      let (st, _) = initFL False (Seeded 42)
          r  = flStep st 0
      in (stateOf r).flPos == 0

  , check "step into hole terminates, 0 reward" $
      -- Hole at (1,1) = position 5. From (1,0) = position 4, move right.
      let st = { flPos := 4 } (fst (initFL False (Seeded 42)))
          r  = flStep st 2
      in outcomeOf r == Terminated && rewardOf r == 0.0

  , check "step into goal terminates, reward 1" $
      -- Goal at (3,3) = position 15. From (2,3) = 11, down.
      let st = { flPos := 11 } (fst (initFL False (Seeded 42)))
          r  = flStep st 1
      in outcomeOf r == Terminated && rewardOf r == 1.0

  , check "slippery has ~1/3 rightward from start" $
      -- Run 300 trials, count how many go right from start(0) when action=right.
      let rights = countRights (Seeded 7) 300 0
          frac = cast {to=Double} (cast {to=Integer} rights) / 300.0
      in abs (frac - 0.333333) < 0.15

  , check "slippery transitions right from start: right, down, up at 1/3" $
      sameSummaries (map summary (model 0 2))
        [ (1.0 / 3.0, 0.0, 1, Continue)
        , (1.0 / 3.0, 0.0, 4, Continue)
        , (1.0 / 3.0, 0.0, 0, Continue)
        ]

  , check "slippery transition into the goal pays 1 and terminates" $
      sameSummaries (map summary (model 14 2))
        [ (1.0 / 3.0, 1.0, 15, Terminated)
        , (1.0 / 3.0, 0.0, 14, Continue)
        , (1.0 / 3.0, 0.0, 10, Continue)
        ]

  , check "slippery transition probabilities sum to 1 everywhere" $
      all (\pos => all (sumsToOne pos) [0, 1, 2, 3]) [0 .. 15]

  , check "non-slippery transitions agree with flStep" $
      all (\pos => all (matchesStep pos) [0, 1, 2, 3]) nonTerminal

  , check "a hole is absorbing" $
      sameSummaries (map summary (model 5 1))
        [(1.0, 0.0, 5, Terminated)]

  , check "threaded resets share no slip draws beyond a shift" threadedResetsDiffer

  , check "obsSpace Discrete 16" $
      case obsSpace {state=FLState} {action=Nat} {obs=Nat} of
        Discrete 16 => True
        _           => False
  ]
