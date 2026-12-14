---
default: patch
---

# idris-fmt builds where `readFile` is not total

In newer base libraries `System.File.ReadWrite.readFile` is not total, so idris-fmt, which builds with `%default total`, failed to build. The functions that read files, in `Format.Ipkg` and the executable's `Main`, are now marked `covering`; the rest of each module stays total.
