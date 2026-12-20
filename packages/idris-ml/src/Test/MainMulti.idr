||| Multi-backend test entry point.
|||
||| This binary's `Main.main` is everything in `Main.idr`'s default
||| `tests` list PLUS the cross-backend suites, which exercise
||| `toExecutor` hops and per-backend registries and so need tape,
||| torch, *and* mlx C symbols linked at runtime.
|||
||| Build via:
|||
|||     make test-unit-multi-backend     # BACKEND=torch,tape,mlx
|||
||| The `make test` target builds against `Main.idr` (single-backend
||| safe) and excludes these suites — running this multi-backend Main
||| on a single-backend dylib crashes at FFI resolution on the first
||| cross-backend hop. `Test.MainMultiLinux` runs their tape and torch
||| cases without mlx.
module Test.MainMulti

import Test.Array
import Test.GradMode
import Test.Harness
import Test.Hpo.LrFinder
import Test.Init
import Test.ManagedHandle
import Test.Math
import Test.RL.Gae
import Test.RL.ReplayBuffer
import Test.Sampler
import Test.Schedule

import Test.Discovery
import Test.MultiCheckpointMlx
import Test.MultiExecutorRegistry
import Test.TransferMlx

main : IO ()
main = runAll
  [ ("Array",           Test.Array.tests)
  , ("GradMode",        Test.GradMode.tests)
  , ("Math",            Test.Math.tests)
  , ("Schedule",        Test.Schedule.tests)
  , ("Init",            Test.Init.tests)
  , ("Sampler",         Test.Sampler.tests)
  , ("RL.Gae",          Test.RL.Gae.tests)
  , ("RL.ReplayBuffer", Test.RL.ReplayBuffer.tests)
  , ("Hpo.LrFinder",    Test.Hpo.LrFinder.tests)
  , ("ManagedHandle",   Test.ManagedHandle.tests)
  , ("Discovery",       Test.Discovery.tests)
  , ("Transfer",        Test.TransferMlx.tests)
  , ("MultiExecutorRegistry", Test.MultiExecutorRegistry.tests)
  , ("MultiCheckpoint",       Test.MultiCheckpointMlx.tests)
  ]
