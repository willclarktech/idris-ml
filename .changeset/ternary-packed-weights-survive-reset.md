---
default: patch
---

# idris-ml's tape backend keeps packed ternary weights across `resetForEval`

`tensor_create_ternary_packed_2d` allocated its weights in the arena, so a caller that kept them across `resetForEval` got bytes the next scratch allocation overwrote. The weights now live on the heap and are persistent, as the HF loader's already do; the packed 2-bit layout and the in-kernel decode are unchanged.
