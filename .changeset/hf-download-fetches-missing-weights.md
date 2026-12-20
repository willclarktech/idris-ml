---
default: patch
---

# idris-transformers' model download refetches a directory without its weights

`hf-download.sh` downloads over plain HTTP (`HF_HUB_DISABLE_XET=1`): the Xet transport's token route answers 404 for `distilgpt2`, which stopped the download after its first file. The make rule that fetches a Hugging Face checkpoint now targets `models/<repo>/model.safetensors` instead of `config.json`, so a directory holding a config but no weights is fetched again rather than taken as complete, and a failed download removes the weights file.
