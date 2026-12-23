module Test.MlSimple

import Control.Linear.LIO
import Data.Linear.Notation
import Data.Vect

import Ml
import Ml.Rng
import Test.Harness

import Test.Config

-- `Ex` / `F` are the lane's `Ml.Executor.<Backend>.Simple` cell (through
-- `Test.Config`), so with `import Ml` they bring Tensor + Nn + Init and the
-- lane's (Ex, F) pin. A Linear is constructed and run with ZERO `{ex=}` spellings — the
-- types are pinned only by annotating results to `Ex`/`F`. (The raw value
-- read uses `{ex=Ex}` — that's a test-internal probe, not user API.)
mlSimpleNoExSpelling : Linked Ex => IO Bool
mlSimpleNoExSpelling = do
  lin <- runInit (the (Init (Linear 3 2 Ex F WithGrad)) linear)
  x   <- the (IO (Tensor [2, 3] Ex F NoGrad)) (tensor (Const 1.0))
  Right out <- Control.Linear.LIO.run (do
           (MkBang o # m') <- forward {b=2} lin (retypeGrad x)
           discard m'
           pure o)
    | Left err => check ("mlSimpleNoExSpelling: forward failed: " ++ show err) False
  let v = primItem2d {ex=Ex} out.tensorPtr 0 0
  check "Ml.Executor.<Backend>.Simple: Ex/F build & run a Linear with no {ex=}" (v == v)

export
tests : Linked Ex => List (IO Bool)
tests = [mlSimpleNoExSpelling]
