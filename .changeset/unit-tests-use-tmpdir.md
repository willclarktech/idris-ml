---
default: patch
---

# idris-ml's unit tests write their scratch files under `$TMPDIR`

The Idris and C unit tests and the example make targets took their fixture directory from a hard-coded `/tmp`, so they failed wherever `/tmp` is read-only. They now use `$TMPDIR`, falling back to `/tmp` when it is unset. No library code changes.
