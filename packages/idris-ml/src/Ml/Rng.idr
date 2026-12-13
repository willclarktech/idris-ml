||| `Rng` — a program's source of stochastic choices, passed explicitly.
|||
||| Randomness elsewhere in this library is ambient: `Ml.Compat.Random` draws
||| from a process-global generator that `srand` seeds once. That suits
||| parameter init, which is reproduced by loading a checkpoint rather than by
||| re-drawing, but it leaves no way to *supply* the draws a run should make.
||| An `Rng` threaded as an ordinary argument gives that, in the shape
||| `Gym.Rng` already uses for environment resets.
|||
||| Two things it buys a user: a run can be replayed exactly from recorded
||| draws (bug reproduction, and comparing two implementations step for step),
||| and a caller can substitute a distribution without the callee knowing.
|||
||| `choice` sits beside the raw draws deliberately. A recorded categorical
||| decision cannot be replayed through `uniform`, because which outcome a
||| given draw selects is sampler-specific — this library's inverse CDF and
||| PyTorch's `multinomial` disagree. Overriding the decision itself needs no
||| agreement between the two.
module Ml.Rng

import Control.Monad.Either
import Data.IORef
import Data.List
import Data.String
import System.File

import Random.Source

import Ml.Compat.Random
import Ml.Sampler

%default total

||| A recorded channel a replay draws from.
public export
data ReplayChannel = UniformDraws | NormalDraws | ChoiceDraws | MaskDraws

export
Show ReplayChannel where
  show UniformDraws = "uniform"
  show NormalDraws  = "normal"
  show ChoiceDraws  = "choice"
  show MaskDraws    = "mask"

||| What is wrong with a replay fixture.
public export
data ReplayCondition : Type where
  ||| The file cannot be read.
  Unreadable       : FileError -> ReplayCondition
  ||| A `uniform`, `normal` or `env` value that is not a double.
  NotADouble       : (text : String) -> ReplayCondition
  ||| A `choice` value that is not a natural number.
  NotANat          : (text : String) -> ReplayCondition
  ||| A `mask` value holding a character other than `0` or `1`.
  NotAMaskBit      : Char -> ReplayCondition
  ||| A line that is no channel, comment or blank.
  UnrecognizedLine : (line : String) -> ReplayCondition
  ||| The run drew more from a channel than the fixture recorded.
  RanOut           : ReplayChannel -> ReplayCondition
  ||| A recorded mask whose length is not the layer's element count.
  MaskLength       : (recorded, needed : Nat) -> ReplayCondition

||| A replay fixture the run cannot use, and the fixture it came from.
public export
record ReplayError where
  constructor MkReplayError
  fixture   : String
  condition : ReplayCondition

export
Show ReplayError where
  show e = "replay fixture " ++ e.fixture ++ ": " ++ describe e.condition
    where
      describe : ReplayCondition -> String
      describe (Unreadable err)       = "cannot be read: " ++ show err
      describe (NotADouble text)      = "not a double: " ++ text
      describe (NotANat text)         = "not a natural number: " ++ text
      describe (NotAMaskBit c)        = "mask bit is not 0/1: " ++ pack [c]
      describe (UnrecognizedLine l)   = "unrecognized line: " ++ l
      describe (RanOut channel)       = "ran out of recorded " ++ show channel ++ " draws"
      describe (MaskLength have need) = "recorded mask has " ++ show have
                                          ++ " bits, the layer needs " ++ show need

||| One draw: a value, or the reason a replay cannot serve it. A live draw
||| never fails; a recorded one fails at the first draw past the end of its
||| channel, and everything sequenced after it in `Draw` does not run.
public export
0 Draw : Type -> Type
Draw = EitherT ReplayError IO

||| Where a run's stochastic choices come from. Each field is an action, so
||| reading it twice draws twice.
public export
record Rng where
  constructor MkRng
  ||| Uniform on [0, 1).
  uniform : Draw Double
  ||| Standard normal, N(0, 1).
  normal : Draw Double
  ||| An index sampled from a categorical, given its probabilities.
  choice : List Double -> Draw Nat
  ||| Uniform integer on [lo, hi], both ends inclusive. A recorded run
  ||| replays these as decisions, on the same channel as `choice` — both are
  ||| discrete outcomes, and sharing the channel keeps a recording's
  ||| consumption order whole.
  natRange : (lo, hi : Nat) -> Draw Nat

||| The ordinary run: draws from the process-global generator, so a program
||| that threads `liveRng` behaves exactly as one calling `Ml.Compat.Random`
||| and `Ml.Sampler` directly. `natRange` draws exactly as the examples'
||| shared `Generate.randomInt` always has (one `Int32` bounded draw).
export
liveRng : IO Rng
liveRng = pure $ MkRng
  (liftIO (randomRIO (0.0, 1.0)))
  (liftIO normalSample)
  (\ps => liftIO ((\u => categoricalSample ps u) <$> randomRIO (0.0, 1.0)))
  (\lo, hi => liftIO $ do
     n <- randomRIO (cast {to = Int32} (natToInteger lo), cast {to = Int32} (natToInteger hi))
     pure (fromInteger (cast {to = Integer} n)))

||| Replay recorded draws in order. `fixture` names where the draws came from,
||| for the error. Exhausting a channel is a bug in whatever produced the
||| recording, so the draw past the end fails with `RanOut` and the channel
||| stays empty: every later draw from it fails the same way.
export
replayRng : (fixture : String) -> (uniforms : List Double) ->
            (normals : List Double) -> (choices : List Nat) -> IO Rng
replayRng fixture uniforms normals choices = do
  uRef <- newIORef uniforms
  nRef <- newIORef normals
  cRef <- newIORef choices
  let pop : {0 a : Type} -> IORef (List a) -> ReplayChannel -> Draw a
      pop ref channel = MkEitherT $ do
        xs <- readIORef ref
        case xs of
          []        => pure (Left (MkReplayError fixture (RanOut channel)))
          (v :: vs) => do writeIORef ref vs; pure (Right v)
  pure $ MkRng (pop uRef UniformDraws) (pop nRef NormalDraws)
               (\_ => pop cRef ChoiceDraws) (\_, _ => pop cRef ChoiceDraws)

||| One dropout call's mask, as the layer will consume it. `FreshSeed` is the
||| live path: the fused C kernel (`tensor_dropout`) derives the per-element
||| Bernoulli draws from the seed, as every training run always has.
||| `GivenBits` is the replay path: the keep-decisions a recorded run made,
||| one `Bool` per element in element order (`True` = kept). Bits rather than
||| the uniforms behind them, for the same reason `choice` records decisions:
||| which elements a given uniform stream keeps is sampler-specific, so only
||| the decisions replay across implementations.
public export
data MaskSpec : Type where
  FreshSeed : Int -> MaskSpec
  GivenBits : List Bool -> MaskSpec

||| Where dropout masks come from. One flat channel shared by every dropout
||| layer in the model, consumed in forward order — the same
||| order-within-channel contract as the `Rng` channels, so no per-layer
||| keying is needed. `numel` is the mask the caller is about to apply
||| (`batch * width`); a recorded source checks it against the recording.
public export
record MaskSource where
  constructor MkMaskSource
  nextMask : (numel : Nat) -> Draw MaskSpec

||| The ordinary run: a fresh seed per call from the process-global generator
||| (the stream one `srand` pins — the identical draw `dropout_random_seed`
||| made when the layer called C directly), handed to the fused kernel.
export
liveMasks : MaskSource
liveMasks = MkMaskSource (\_ => FreshSeed <$> liftIO randomInt32)

||| Replay recorded masks in order. `fixture` names where the masks came from,
||| for the error. Exhaustion or a length mismatch is a bug in whatever
||| produced the recording (or a model change since it was made), so that
||| draw fails with `RanOut` or `MaskLength` rather than hand out a mask.
export
recordedMasks : (fixture : String) -> List (List Bool) -> IO MaskSource
recordedMasks fixture ms = do
  ref <- newIORef ms
  let refuse : ReplayCondition -> IO (Either ReplayError MaskSpec)
      refuse condition = pure (Left (MkReplayError fixture condition))
  pure $ MkMaskSource
    (\numel => MkEitherT $ do
       xs <- readIORef ref
       case xs of
         []             => refuse (RanOut MaskDraws)
         (bits :: rest) => do
           writeIORef ref rest
           if length bits == numel
             then pure (Right (GivenBits bits))
             else refuse (MaskLength (length bits) numel))

||| A run's complete stochastic input: the `Rng` for the program's own draws,
||| a `Source` for the environment's (env resets draw from the `Source`
||| threaded through `Gym.Env.reset`, which is pure and cannot share the
||| `Rng`'s IO channels), and a `MaskSource` for dropout's per-element
||| keep-decisions (drawn inside the C kernel on the live path, so they sit
||| below the `Rng` channels).
public export
record Replay where
  constructor MkReplay
  rng       : Rng
  envSource : Source
  masks     : MaskSource

||| The live counterpart of `loadReplay`: a fresh `Rng` on the process-global
||| generator and a `Seeded` env source drawn from it.
export
liveReplay : IO Replay
liveReplay = do
  envSeed <- randomInt32
  rng     <- liveRng
  pure (MkReplay rng (Seeded (cast envSeed)) liveMasks)

||| Load recorded draws from a replay file — one draw per line, in
||| consumption order per channel:
|||
|||     choice 1        -- a categorical decision (`Rng.choice`)
|||     uniform 0.5     -- a U[0,1) draw (`Rng.uniform`)
|||     normal -1.5     -- an N(0,1) draw (`Rng.normal`)
|||     env 0.25        -- a uniform for the environment `Source`
|||     mask 0110       -- one dropout call's keep-bits (`MaskSource`, 1 = kept)
|||
||| Blank lines and `#` comment lines are ignored. Channels interleave
||| freely; only the order within a channel matters. A draw past the end of
||| an `Rng` or mask channel fails with `RanOut` (`replayRng`,
||| `recordedMasks`); the env `Source` is `Recorded`, so it draws 0.0 past
||| the end of the recording — a replayed run is only meaningful over the
||| span the recording covers.
|||
||| A `mask` line is one dropout call's whole mask — one `0`/`1` per element
||| in element order — so its length is the call's `batch * width`, checked
||| at consumption. Bits replay exactly (no parsing rounding applies).
|||
||| Values come back exact to parser rounding: the stdlib parseDouble's
||| exponent path can land one ulp off the correctly-rounded double, so a
||| replayed draw agrees with the recorded one to ~1e-16 relative rather
||| than bit-for-bit. Every step-oracle tolerance sits orders of magnitude
||| above that.
|||
||| An unreadable file or an unparseable line is an error naming the fixture:
||| a replay that silently dropped draws would compare two different runs and
||| report them as one.
covering
export
loadReplay : (path : String) -> IO (Either ReplayError Replay)
loadReplay path = do
  Right text <- readFile path
    | Left err => pure (Left (MkReplayError path (Unreadable err)))
  case walk (lines text) of
    Left condition             => pure (Left (MkReplayError path condition))
    Right (us, ns, cs, es, ms) => do
      rng  <- replayRng path us ns cs
      msrc <- recordedMasks path ms
      pure (Right (MkReplay rng (Recorded es) msrc))
  where
    parseDMag : String -> Either ReplayCondition Double
    parseDMag s = maybe (Left (NotADouble s)) Right (parseDouble s)

    -- The stdlib's parseDouble drops the sign when the integer part is zero
    -- ("-0.25" parses as +0.25 on the pinned toolchain; "-1.5" is fine), so
    -- the sign is split off here and only the magnitude goes through it.
    -- Normal draws are the one channel where negatives are routine.
    parseD : String -> Either ReplayCondition Double
    parseD s = case unpack s of
                 ('-' :: rest) => negate <$> parseDMag (pack rest)
                 _             => parseDMag s

    parseN : String -> Either ReplayCondition Nat
    parseN s = maybe (Left (NotANat s)) Right (parsePositive s)

    parseBits : String -> Either ReplayCondition (List Bool)
    parseBits s = traverse toBit (unpack s)
      where
        toBit : Char -> Either ReplayCondition Bool
        toBit '0' = Right False
        toBit '1' = Right True
        toBit c   = Left (NotAMaskBit c)

    walk : List String ->
           Either ReplayCondition (List Double, List Double, List Nat, List Double, List (List Bool))
    walk []          = Right ([], [], [], [], [])
    walk (l :: rest) = do
      (us, ns, cs, es, ms) <- walk rest
      case words l of
        []             => Right (us, ns, cs, es, ms)
        ("#" :: _)     => Right (us, ns, cs, es, ms)
        ["uniform", v] => Right (!(parseD v) :: us, ns, cs, es, ms)
        ["normal",  v] => Right (us, !(parseD v) :: ns, cs, es, ms)
        ["choice",  v] => Right (us, ns, !(parseN v) :: cs, es, ms)
        ["env",     v] => Right (us, ns, cs, !(parseD v) :: es, ms)
        ["mask",    v] => Right (us, ns, cs, es, !(parseBits v) :: ms)
        (w :: _)       =>
          if isPrefixOf "#" w
            then Right (us, ns, cs, es, ms)
            else Left (UnrecognizedLine l)
