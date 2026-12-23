---
default: patch
---

# idris-ml-examples: `Example.MlxStreamDemo` type-checks again

`Example.MlxStreamDemo` loads `libidrisml_mlx` and runs under `withMlx`, reads its layer output under `UserExecutorTensorCreate`, builds its input tensors as `NoGrad`, and runs `forward` under `Control.Linear.LIO.run`; `check-examples` builds it whenever `BACKEND` includes mlx. The demo prints the same lines as before.
