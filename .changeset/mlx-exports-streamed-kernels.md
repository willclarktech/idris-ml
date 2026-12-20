---
default: patch
---

# idris-ml's mlx build exports its streamed kernels again

The shared library's export list kept only `*_<backend>` names, so an mlx build hid all 98 of mlx's `*_mlx_streamed` kernels and every mlx program aborted at its first streamed call with `no entry for "…_mlx_streamed"`. The list now also exports `*_<backend>_streamed`, and it is rebuilt when its patterns change. `make test-integration-lint-backend-symbols` now also fails when a library leaves out a name its backend's Idris bindings call.
