---
default: patch
---

# idris-ml binds its backends' remaining kernels through scheme wrappers

The six `C:` foreign declarations in each of `Ml.Executor.Tape.Nn`, `Ml.Executor.Torch.Nn` and `Ml.Executor.Mlx.Nn` (zero all gradients, AdamW creation, profile reset and report, release all persistent, reset for eval) are `scheme:` wrappers like the rest of `Ml.Executor.*`. The Chez code generator no longer loads `libidrisml` at startup for a backend named only that way, so only the core library is bound through `C:`. No program computes differently.
