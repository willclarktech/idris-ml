module Test.Rng

import Control.Monad.Either
import Data.IORef
import Data.List
import Data.String
import System.File

import Ml.Rng
import Random.Source
import Test.Harness

tol : Double
tol = 0.0

fixturePath : IO String
fixturePath = tempPath "idris-ml-test-rng.replay"

malformedFixturePath : IO String
malformedFixturePath = tempPath "idris-ml-test-rng-malformed.replay"

missingFixturePath : IO String
missingFixturePath = tempPath "idris-ml-test-rng-missing/none.replay"

-- A replay file interleaves channels freely; each channel's draws come
-- back in file order. `#` lines and blank lines are ignored.
fixtureText : String
fixtureText = unlines
  [ "# recorded by a test"
  , "choice 1"
  , "mask 0110"
  , "env 0.25"
  , "uniform 0.5"
  , ""
  , "env 0.75"
  , "choice 0"
  , "normal -1.5"
  , "uniform 0.125"
  , "mask 11"
  , "normal -0.25"
  , "uniform 3.2e-05"
  ]

drawEnv : Source -> (Double, Source)
drawEnv = Random.Source.next

-- Load `fixture` and run `k`'s draws on it, failing the check by `name` if
-- the fixture does not load or a draw it covers fails.
withFixture : String -> (Replay -> Draw Bool) -> IO Bool
withFixture name k = do
  fixture <- fixturePath
  Right replay <- loadReplay fixture
    | Left err => check (name ++ ": " ++ show err) False
  Right ok <- runEitherT (k replay)
    | Left err => check (name ++ ": " ++ show err) False
  pure ok

-- Write `text` to `path` and load it, expecting the load to fail.
loadError : (path : String) -> (text : String) -> IO (Either String ReplayError)
loadError path text = do
  Right () <- writeFile path text
    | Left err => pure (Left ("write " ++ path ++ ": " ++ show err))
  Left err <- loadReplay path
    | Right _ => pure (Left "loaded")
  pure (Right err)

export
tests : List (IO Bool)
tests =
  [ do fixture <- fixturePath
       Right () <- writeFile fixture fixtureText
         | Left err => liftIO $ check ("write " ++ fixture ++ ": " ++ show err) False
       withFixture "choice channel replays decisions in order" $ \replay => do
         -- choice replays recorded decisions, ignoring the probabilities
         c1 <- replay.rng.choice [0.9, 0.1]
         c2 <- replay.rng.choice [0.9, 0.1]
         liftIO $ check "choice channel replays decisions in order" (c1 == 1 && c2 == 0)

  , withFixture "replay fixture" $ \replay => do
       u1 <- replay.rng.uniform
       u2 <- replay.rng.uniform
       liftIO $ checkClose "uniform channel replays draws in order" (u1 * 1000 + u2) 500.125 tol

  , withFixture "replay fixture" $ \replay => do
       n1 <- replay.rng.normal
       liftIO $ checkClose "normal channel replays its draw" n1 (-1.5) tol

  , withFixture "replay fixture" $ \replay => do
       let (e1, s1) = drawEnv replay.envSource
           (e2, s2) = drawEnv s1
           (e3, _)  = drawEnv s2
       liftIO $ checkClose "env channel is a Recorded Source (0.0 past the end)"
                  (e1 * 100 + e2 * 10 + e3) 32.5 tol

  -- natRange shares the recorded decision channel with choice, so a
  -- recording's discrete outcomes replay in one consumption order.
  , withFixture "replay fixture" $ \replay => do
       n1 <- replay.rng.natRange 0 5
       c1 <- replay.rng.choice [0.9, 0.1]
       liftIO $ check "natRange replays from the choice channel" (n1 == 1 && c1 == 0)

  -- The stdlib parseDouble drops the sign when the integer part is zero
  -- ("-0.25" parses as +0.25 on the pinned toolchain, "-1.5" is fine), so
  -- loadReplay handles the sign itself. A normal draw is the one channel
  -- where negatives are routine.
  , withFixture "replay fixture" $ \replay => do
       _  <- replay.rng.normal
       n2 <- replay.rng.normal
       liftIO $ checkClose "negative zero-integer-part draw keeps its sign" n2 (-0.25) tol

  -- parseDouble's exponent path can land one ulp off the correctly
  -- rounded double, so exponent-form draws replay to parser rounding, not
  -- bit-for-bit (see loadReplay's doc).
  , withFixture "replay fixture" $ \replay => do
       _  <- replay.rng.uniform
       _  <- replay.rng.uniform
       u3 <- replay.rng.uniform
       liftIO $ checkClose "exponent-form draw parses" u3 3.2e-5 1.0e-18

  -- Each mask line is one dropout call's whole keep-mask (1 = kept), and
  -- calls consume lines in file order.
  , withFixture "replay fixture" $ \replay => do
       GivenBits b1 <- replay.masks.nextMask 4
         | _ => liftIO $ check "mask channel replays keep-bits in order" False
       GivenBits b2 <- replay.masks.nextMask 2
         | _ => liftIO $ check "mask channel replays keep-bits in order" False
       liftIO $ check "mask channel replays keep-bits in order"
             (b1 == [False, True, True, False] && b2 == [True, True])

  , do Right (FreshSeed a, FreshSeed b) <- runEitherT [| (liveMasks.nextMask 10, liveMasks.nextMask 10) |]
         | _ => check "live masks draw fresh seeds" False
       check "live masks draw fresh seeds" (a /= b)

  , do rng <- liveRng
       Right ns <- runEitherT (sequence (List.replicate 20 (rng.natRange 3 7)))
         | Left err => check ("live natRange stays in [lo, hi]: " ++ show err) False
       check "live natRange stays in [lo, hi]" (all (\n => n >= 3 && n <= 7) ns)

  -- A fixture too short for the run: the draw past the end fails with the
  -- channel it ran out of and the fixture, and a draw sequenced after it in
  -- `Draw` does not run.
  , do fixture <- fixturePath
       Right replay <- loadReplay fixture
         | Left err => check ("a short fixture stops at the draw past its end: " ++ show err) False
       ran <- newIORef (the Nat 0)
       outcome <- runEitherT $ do
         _ <- replay.rng.choice [0.5, 0.5]
         _ <- replay.rng.choice [0.5, 0.5]
         liftIO (modifyIORef ran S)
         _ <- replay.rng.choice [0.5, 0.5]
         liftIO (modifyIORef ran S)
       after <- readIORef ran
       let name = "a short fixture stops at the draw past its end (ran " ++ show after ++ ")"
       case outcome of
         Left (MkReplayError path (RanOut ChoiceDraws)) => check name (path == fixture && after == 1)
         Left err                                       => check (name ++ ": " ++ show err) False
         Right ()                                       => check name False

  , do fixture <- fixturePath
       Right replay <- loadReplay fixture
         | Left err => check ("a wrong-length mask reports both lengths: " ++ show err) False
       Left (MkReplayError _ (MaskLength 4 3)) <- runEitherT (replay.masks.nextMask 3)
         | _ => check "a wrong-length mask reports both lengths" False
       check "a wrong-length mask reports both lengths" True

  , do malformedPath <- malformedFixturePath
       Right (MkReplayError path (NotADouble "half")) <- loadError malformedPath "uniform half\n"
         | _ => check "a malformed fixture is refused with its line" False
       check "a malformed fixture is refused with its line" (path == malformedPath)

  , do malformedPath <- malformedFixturePath
       Right (MkReplayError _ (UnrecognizedLine "draw 1")) <- loadError malformedPath "choice 0\ndraw 1\n"
         | _ => check "an unknown channel is refused" False
       check "an unknown channel is refused" True

  , do missingPath <- missingFixturePath
       Left (MkReplayError path (Unreadable _)) <- loadReplay missingPath
         | _ => check "an unreadable fixture is refused" False
       check "an unreadable fixture is refused" (path == missingPath)
  ]
