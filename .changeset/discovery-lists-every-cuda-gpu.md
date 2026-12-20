---
default: minor
---

# idris-ml's device discovery lists every CUDA GPU torch can use

`builtinExecutors` is now `IO (List SomeExecutor)`: on a build that links torch it lists one `TorchExecutor (TCuda n)` candidate per CUDA device libtorch counts, `TCuda 0` to `TCuda (k - 1)`, instead of a single `TCuda 0`. A host without CUDA lists none. Discovery reads `builtinExecutors >>= availableExecutors`. Each backend gains `cuda_device_count`, which is 0 on tape and mlx.
