module Gym.ToyText.FrozenLake

import Data.Fin
import Data.Vect

import Random.Source
import Random.SplitMix as SplitMix

import Gym.Env
import Gym.Rng

%default total

----------------------------------------------------------------------
-- FrozenLake-v1 (Gymnasium-compatible, 4x4 default map)
--
-- Map layout (Gymnasium 4x4):
--   S F F F
--   F H F H
--   F F F H
--   H F F G
-- Where S=start, F=frozen, H=hole (terminal), G=goal (terminal, +1).
--
-- Actions: 0=left, 1=down, 2=right, 3=up.
-- With isSlippery=True, the chosen direction has probability 1/3 and
-- each perpendicular direction has probability 1/3 (no-op replaced by
-- slip). Gymnasium's exact slip distribution.
--
-- Reward: +1 at goal, 0 elsewhere. No reward shaping.
----------------------------------------------------------------------

public export
data Tile = Start | Frozen | Hole | Goal

NumRows : Nat; NumRows = 4
NumCols : Nat; NumCols = 4

defaultMap : Vect 16 Tile
defaultMap =
  [ Start,  Frozen, Frozen, Frozen
  , Frozen, Hole,   Frozen, Hole
  , Frozen, Frozen, Frozen, Hole
  , Hole,   Frozen, Frozen, Goal
  ]

||| FrozenLake state. The seed is advanced on each stochastic step.
public export
record FLState where
  constructor MkFL
  flPos      : Nat
  flMap      : Vect 16 Tile
  flSeed     : Source
  flSlippery : Bool

||| Reset from a caller-provided source and slipperiness flag.
|||
||| The source is split: the episode's slip stream is a fresh generator seeded
||| from one draw, and the returned caller-side source continues independently
||| of it, so threading `reset` from one episode to the next never replays the
||| same stream. A `Recorded` source cannot be split, so the episode takes all
||| its draws and the caller gets an exhausted one.
export
initFL : Bool -> Source -> (FLState, Source)
initFL slip (Seeded seed) =
  let (episodeSeed, seed') = SplitMix.next seed
  in (MkFL 0 defaultMap (Seeded episodeSeed) slip, Seeded seed')
initFL slip src@(Recorded _) = (MkFL 0 defaultMap src slip, Recorded [])

encodeRC : Nat -> Nat -> Nat
encodeRC r c = r * NumCols + c

decodeR : Nat -> Nat
decodeR p = p `div` NumCols

decodeC : Nat -> Nat
decodeC p = p `mod` NumCols

clampRow : Integer -> Nat
clampRow r =
  if r < 0 then Z
  else if r >= cast NumRows then cast NumRows `minus` 1
  else cast r

clampCol : Integer -> Nat
clampCol c =
  if c < 0 then Z
  else if c >= cast NumCols then cast NumCols `minus` 1
  else cast c

-- Apply an action deterministically to a position.
moveDet : Nat -> Nat -> (Nat, Nat)
moveDet pos action =
  let r = cast {to=Integer} (decodeR pos)
      c        = cast {to=Integer} (decodeC pos)
      (r', c') = case action of
                   0 => (r,     c - 1)  -- left
                   1 => (r + 1, c    )  -- down
                   2 => (r,     c + 1)  -- right
                   _ => (r - 1, c    )  -- up
  in (clampRow r', clampCol c')

-- A slippery step goes the intended way or turns to either side of it,
-- each with probability 1/3.
slipDirections : Nat -> Vect 3 Nat
slipDirections 0 = [0, 3, 1]   -- left: left, up, down
slipDirections 1 = [1, 0, 2]   -- down: down, left, right
slipDirections 2 = [2, 1, 3]   -- right: right, down, up
slipDirections a = [a, 2, 0]   -- up: up, right, left

-- For a slippery step, resolve the actual direction taken.
slipAction : Source -> Nat -> (Nat, Source)
slipAction seed intended =
  let (choice, seed') = nextNat seed 3
  in (index (restrict 2 (cast choice)) (slipDirections intended), seed')

tileAt : Vect 16 Tile -> Nat -> Tile
tileAt m p =
  case natToFin p 16 of
    Just ix => index ix m
    Nothing => Frozen   -- unreachable when positions stay in bounds

-- Reward and outcome of arriving on position `pos`.
arrive : Vect 16 Tile -> Nat -> (Double, Outcome)
arrive m pos =
  case tileAt m pos of
    Goal => (1.0, Terminated)
    Hole => (0.0, Terminated)
    _    => (0.0, Continue)

moveTo : Nat -> Nat -> Nat
moveTo pos action = let (r, c) = moveDet pos action in encodeRC r c

||| One step.
export
flStep : FLState -> Nat -> (Double, FLState, Outcome, Info)
flStep s action =
  let (act, seed') = if s.flSlippery
                        then slipAction s.flSeed action
                        else (action, s.flSeed)
      pos'          = moveTo s.flPos act
      s'            = { flPos := pos', flSeed := seed' } s
      (reward, out) = arrive s.flMap pos'
  in (reward, s', out, [])

||| Observation: current position (0..15).
export
flObserve : FLState -> Nat
flObserve s = s.flPos

||| Every possible result of `action` from position `pos`: the model behind
||| `flStep`, in the shape of Gymnasium's `env.P[pos][action]`. A hole or
||| the goal is absorbing: it stays put, pays nothing, and is terminal.
export
flTransitions : Bool -> Nat -> Nat -> List (Transition Nat)
flTransitions slip pos action =
  case tileAt defaultMap pos of
    Goal => [MkTransition 1.0 0.0 pos Terminated]
    Hole => [MkTransition 1.0 0.0 pos Terminated]
    _    =>
      let directions = if slip then toList (slipDirections action) else [action]
          p          = 1.0 / cast (length directions)
      in map (\d => let pos'          = moveTo pos d
                        (reward, out) = arrive defaultMap pos'
                    in MkTransition p reward pos' out)
             directions

public export
Env FLState Nat Nat where
  reset            = initFL True
  step             = flStep
  observe          = flObserve
  actionSpace      = Discrete 4
  obsSpace         = Discrete 16
  defaultTimeLimit = Nothing

public export
ModelBasedEnv FLState Nat Nat where
  transitions = flTransitions True
