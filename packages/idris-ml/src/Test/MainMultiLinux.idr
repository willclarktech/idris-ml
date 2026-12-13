||| Cross-backend test entry point for a build without mlx.
|||
||| Runs the tape and torch-on-CPU cases of the cross-backend suites:
||| the transfer between tape and torch both ways, the per-backend
||| registry isolation, and the checkpoint round-trip on each backend.
|||
||| Build via:
|||
|||     make test-unit-multi-backend-linux     # BACKEND=tape,torch
module Test.MainMultiLinux

import Test.Harness

import Test.MultiCheckpoint
import Test.MultiExecutorRegistry
import Test.Transfer

main : IO ()
main = runAll
  [ ("Transfer",              Test.Transfer.tests)
  , ("MultiExecutorRegistry", Test.MultiExecutorRegistry.tests)
  , ("MultiCheckpoint",       Test.MultiCheckpoint.tests)
  ]
