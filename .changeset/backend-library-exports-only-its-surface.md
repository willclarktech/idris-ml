---
default: patch
---

# idris-ml's shared library exports only its backends' and core files' symbols

`libidrisml` is linked with an export list: each linked backend's `*_<backend>` symbols and the backend-free core files' symbols, and nothing else. Tape's 91 unsuffixed internals (`make_tensor`, `arena_alloc`, `tape_append`, `prof_*`, …) are now local to the library, so a second library loaded beside it cannot shadow them or be shadowed by them. `make test-integration-lint-backend-symbols` checks the exports; no Idris binding changes.
