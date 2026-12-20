---
default: patch
---

# idris-ml's torch backend passes the full clang-tidy check

The torch C++ backend asks its sets for membership with `contains` rather than `count`. Which parameters the optimizer steps and which intermediates the sweep keeps are unchanged.
