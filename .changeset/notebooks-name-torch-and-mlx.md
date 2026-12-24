---
default: patch
---

# idris-ml notebooks can name the torch and mlx executors

The Jupyter kernel loads the `idris-ml-torch` and `idris-ml-mlx` packages, so a notebook that compares backends imports `Ml.Executor.Torch` or `Ml.Executor.Mlx` and names `TorchExecutor` or `MlxExecutor` on any host, Linux included. `make check-notebook` installs every package `idris-ml-notebook` depends on, the backend packages among them.
