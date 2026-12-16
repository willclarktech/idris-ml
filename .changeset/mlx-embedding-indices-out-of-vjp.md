---
default: patch
---

# idris-ml's mlx backend trains embeddings under mlx 0.32.5

The mlx backend's backward pass passed an embedding's index tensor to `mx::vjp` as an input, and mlx 0.32.5's gather refuses a VJP with respect to its indices, so `example-transformer` and `example-gpt` aborted on their first training step. The indices are now held out of the vjp inputs and read from the tape, as the gathers already were.
