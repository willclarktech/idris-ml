||| Executor — barrel re-export module.
|||
||| `import Ml.Executor` brings the device taxonomy's interfaces into
||| scope: `UserExecutorCore` / `UserExecutorLinear` / `UserExecutorNN` /
||| `UserExecutorConv` / `UserExecutorTraining` / `UserExecutorTransfer`
||| from `Ml.Executor.Core`, the `Backend` bundle, and the DType taxonomy
||| from `Ml.DType.Core`. It names no backend.
|||
||| Every Tensor carries an executor type as its `(0 d : Type)` phantom.
||| Each backend is its own package and declares its executor type there:
|||
|||   * `TapeExecutor`              — `idris-ml-tape`, `Ml.Executor.Tape`
|||   * `TorchExecutor hw`          — `idris-ml-torch`, `Ml.Executor.Torch`
|||   * `MlxExecutor s`             — `idris-ml-mlx`, `Ml.Executor.Mlx`
|||
||| Each executor carries an associated `backendTag` (via
||| `UserExecutorTransfer`) used by `toExecutor` for cross-backend transfer
||| dispatch. A backend of your own declares a new type with
||| `UserExecutorCore` (+ optional `UserExecutorTransfer`) instances, the
||| same way the packaged backends do — see
||| `packages/idris-ml-examples/src/Example/BringYourOwn.idr` for the recipe.
module Ml.Executor

import public Ml.Backend
import public Ml.DType.Core
import public Ml.Executor.Core

%default total
