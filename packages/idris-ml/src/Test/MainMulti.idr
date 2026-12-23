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

import Ml.Executor
import Ml.Executor.Mlx
import Ml.Executor.Tape
import Ml.Executor.Torch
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

import Test.Config
import Test.Discovery
import Test.MultiCheckpointMlx
import Test.MultiExecutorRegistry
import Test.TransferMlx

||| The suites shared with `Test.Main`, on the lane's own backend.
sharedSuites : Linked TestExecutor => List (String, List (IO Bool))
sharedSuites =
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
  ]

||| The cross-backend suites, each naming the backends it hops between.
crossSuites : Linked TapeExecutor => Linked (TorchExecutor TCpu) =>
              Linked (MlxExecutor MCpu) => TorchLib -> List (String, List (IO Bool))
crossSuites torch =
  [ ("Discovery",             Test.Discovery.tests torch)
  , ("Transfer",              Test.TransferMlx.tests)
  , ("MultiExecutorRegistry", Test.MultiExecutorRegistry.tests)
  , ("MultiCheckpoint",       Test.MultiCheckpointMlx.tests)
  ]

main : IO ()
main = do
  shared <- withTestBackend (pure sharedSuites)
  tape <- requireLoaded "tape" loadTape
  torch <- requireLoaded "torch" loadTorch
  mlx <- requireLoaded "mlx" loadMlx
  runAll (shared ++ withTape tape (withTorch torch (withMlx mlx (crossSuites torch))))
