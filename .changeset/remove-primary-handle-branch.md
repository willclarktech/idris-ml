---
default: patch
---

# idris-ml no longer names a primary backend in its handle release path

Every wrapped tensor handle carries the `"tape"`, `"torch"` or `"mlx"` tag of its backend, so the `"primary"` tag branch in the release and retain code was unreachable. It is removed from the wrap generator, its lint and `Ml.Tensor.Handle`, along with the hard-coded `libidrisml.dylib` load in the guardian initialiser. Nothing changes for callers.
