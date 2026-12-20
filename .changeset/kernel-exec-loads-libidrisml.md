---
default: patch
---

# The Jupyter kernel loads libidrisml for every `:exec`

The kernel's REPL runs `Ml.Util.Log.getLogLevel`, a `C:`-bound call, ahead of each `:exec`, so a cell that calls only a backend's `scheme:`-wrapped prims finds their symbols. No Idris package changes.
