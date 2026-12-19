---
default: patch
---

# idris-ml's tape backend keeps HfBitNet's packed ternary weights out of the arena

`tensor_create_ternary_from_hf_packed_2d` put the loaded weights in tape's bump arena, so `resetForEval` between decode steps let the next forward's scratch overwrite them. The weights are now heap-allocated and persistent, and survive every reset unchanged. The packed 2-bit storage and the in-kernel decode are unchanged.
