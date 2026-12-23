module Test.Main

import BuildConfig
import Ml
import Test.Harness

import Test.Reinforce

main : IO ()
main = withExampleBackend $ runAll
  [ ("Reinforce", Test.Reinforce.tests)
  ]
