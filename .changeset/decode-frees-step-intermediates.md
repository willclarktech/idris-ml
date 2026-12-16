---
default: patch
---

# idris-ml's HfLlama decode frees each step's intermediate tensors

`genLoopCached` kept every intermediate tensor of every decode step alive on torch, so live memory grew with each token. idris-ml's `UserExecutorMemoryHygiene` gains `primKeepIntermediate` and `primSweepIntermediates` (`keepIntermediate`, `sweepIntermediates`), and idris-transformers gains `keepKVCache`: the decode keeps the KV cache and frees the rest after each step, so the live count stays flat. The generated tokens are unchanged; tape and mlx keep their tensors as before.
