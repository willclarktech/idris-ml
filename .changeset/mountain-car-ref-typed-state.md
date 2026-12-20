---
default: patch
---

# torch_ref's mountain-car reference models type the env state they read

No published package changes: the reference models bind the gymnasium env's dynamic `state` attribute to a typed value before `np.asarray`, so pyright's strict check passes.
