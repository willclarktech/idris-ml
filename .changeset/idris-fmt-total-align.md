---
default: patch
---

# idris-fmt builds where its totality checks are stricter

`Format.Align`'s line-grouping loop now recurses on a fuel counter, so it is total. The modules that call the compiler's parser or syntax-tree printer, `Format.Roundtrip`, `Format.Reindent` and `Format.Render`, mark those functions `covering`, because the compiler API is not total. Formatting output is unchanged.
