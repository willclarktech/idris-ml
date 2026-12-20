---
default: patch
---

# idris-ml's multi-backend test suite skips its torch moves onto MPS on a host without MPS

`Test.Transfer` and `Test.TransferMlx` move a torch tensor to `mps` with `toExecutorChecked` and report the case as skipped when the host refuses, instead of reading the null handle the refusal returns. The torch CPU-to-MPS case also runs on the tape and torch suite, where it always skips. No published package changes.
