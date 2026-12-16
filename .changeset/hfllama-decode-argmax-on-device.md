---
default: patch
---

# idris-ml-examples' greedy decode reads one value back from the device a step, not one per vocabulary entry

`argmaxRow`, the greedy pick in the Llama, GPT-2 and BitNet inference examples, sorts the logits row on the device and reads back only the winning index. It no longer reads every logit to the host, which on Llama-3.2-1B was 128,256 device-to-host reads a step. The tokens a decode produces are unchanged: of tied maxima the lowest index still wins. `argmaxRow` no longer takes the vocabulary size. `make test-e2e-hfllama-decode-host-reads` runs the decode profile on the tiny checkpoint and fails unless every step makes exactly one host read.
