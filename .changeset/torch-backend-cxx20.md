---
default: patch
---

# idris-ml's torch backend builds against torch 2.15.0

The torch C++ files compile with `-std=c++20`, which torch 2.15.0's headers require.
