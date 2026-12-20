-- Test.TrainerState — reading the `trainer_state.json` resume sidecar.
--
-- The sidecar is parsed as JSON: an absent file is a fresh start, and a
-- file that exists but is malformed or carries a non-number scalar is an
-- error naming what is wrong, never a resume at epoch 0.
module Test.TrainerState

import System.File

import Ml.Checkpoint
import Test.Harness

writeSidecar : String -> String -> IO Bool
writeSidecar path contents = do
  Right () <- writeFile path contents
    | Left e => do putStrLn ("  FAIL: writeFile: " ++ show e); pure False
  pure True

readsWrittenScalars : IO Bool
readsWrittenScalars = do
  path <- tempPath "idris_trainer_state_ok.json"
  True <- writeSidecar path "{\n  \"epoch\": 7,\n  \"best\": 0.25,\n  \"timestamp\": 1700000000\n}\n"
    | False => pure False
  res <- readTrainerState path
  check "a well-formed sidecar reads back as (epoch, best)" (res == Right (Just (7, 0.25)))

readsNullBestAsInfinity : IO Bool
readsNullBestAsInfinity = do
  path <- tempPath "idris_trainer_state_null_best.json"
  True <- writeSidecar path "{\n  \"epoch\": 2,\n  \"best\": null,\n  \"timestamp\": 1700000000\n}\n"
    | False => pure False
  res <- readTrainerState path
  check "a null best (no improvement yet) reads back as +infinity"
        (res == Right (Just (2, 1.0 / 0.0)))

absentIsFreshStart : IO Bool
absentIsFreshStart = do
  absent <- tempPath "idris_trainer_state_absent_does_not_exist.json"
  res <- readTrainerState absent
  check "an absent sidecar is a fresh start" (res == Right Nothing)

stringEpochIsRefused : IO Bool
stringEpochIsRefused = do
  path <- tempPath "idris_trainer_state_string_epoch.json"
  True <- writeSidecar path "{\n  \"epoch\": \"five\",\n  \"best\": 0.5,\n  \"timestamp\": 1700000000\n}\n"
    | False => pure False
  res <- readTrainerState path
  case res of
    Left (JsonFieldNotNumber key) =>
      check "a string epoch is refused with an error naming epoch" (key == "epoch")
    Left e  => do putStrLn ("  FAIL: wrong error variant: " ++ show e); pure False
    Right r => do putStrLn ("  FAIL: expected an error, got " ++ show r); pure False

malformedIsRefused : IO Bool
malformedIsRefused = do
  path <- tempPath "idris_trainer_state_malformed.json"
  True <- writeSidecar path "{\n  \"epoch\": 3,\n  \"best\" 0.5\n}\n"
    | False => pure False
  res <- readTrainerState path
  case res of
    Left (JsonUnparseable _) => check "a malformed sidecar is an error, not a fresh start" True
    Left e                   => do putStrLn ("  FAIL: wrong error variant: " ++ show e); pure False
    Right r                  => do putStrLn ("  FAIL: expected an error, got " ++ show r); pure False

export
tests : List (IO Bool)
tests = [ readsWrittenScalars, readsNullBestAsInfinity, absentIsFreshStart
        , stringEpochIsRefused, malformedIsRefused ]
