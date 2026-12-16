---
default: patch
---

# idris-ml's torch backend profiles a decode, and `make profile-hfllama-decode` runs it on HfLlama

Setting `IDRISML_DECODE_PROFILE` (`ops`, `live`, `rss`, `sync` or `all`) makes the torch backend record, per decode step, wall time by op class (matmul, attention, norm, embedding, sampling, other libtorch ops, host), host reads and copies, live intermediate tensors and their bytes, and the process's resident memory sampled through the run. At exit it writes JSON to `IDRISML_DECODE_PROFILE_OUT` and prints a table. Unset, nothing is recorded. The `LlamaInference` example takes `--prompt-ids` to decode from token ids without the tokenizer and `--model-dir` to load another checkpoint, and idris-transformers adds `make_tiny_llama.py`, which writes a tiny random Llama checkpoint.
