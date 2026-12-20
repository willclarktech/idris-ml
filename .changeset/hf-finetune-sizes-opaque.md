---
default: patch
---

# idris-ml-examples' HF finetune examples type-check in seconds

`BertClassifySst2Finetune`, `BertClassifySst2Lora`, `BertMlmFinetune` and `Gpt2LmFinetune` take their checkpoint's vocabulary size (and, for distilgpt2, its intermediate width and maximum position) from the new `Example.Common.CheckpointSizes`, where they are opaque `export` definitions. The type checker no longer unfolds a five-digit `Nat` in each model's type, so the examples check in seconds rather than minutes or running out of memory. What each example prints is unchanged.
