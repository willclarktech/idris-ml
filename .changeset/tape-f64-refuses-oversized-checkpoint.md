---
default: patch
---

# idris-ml's tape loader refuses an F64 checkpoint larger than the memory available

On the tape backend, a checkpoint load into F64 parameters now adds up the parameter bytes from the checkpoint's shapes first. When they exceed the memory the machine has available, it loads nothing, prints the estimate with the suggestion to build with `TAPE_DTYPE=F32`, and returns the new `LoadError` `InsufficientMemory`, instead of running out of memory later and crashing with Chez's `invalid memory reference`. `IDRISML_MEMORY_LIMIT_BYTES` replaces the machine's figure.
