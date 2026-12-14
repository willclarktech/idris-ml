---
default: patch
---

# idris-ml's dtype upcast search works with `array` loaded, and mlx is pinned

`UpcastableTo` and `LosslessTo` instances asked for `LTE` proofs, so auto-search also tried the `array` package's erased `lsl` hint and failed in the notebook REPL. They now use `NoWiderThan`, a relation of the same shape with only its own constructors. The MLX backend is pinned to `mlx==0.32.5` and calls its `scaled_dot_product_attention` signature.
