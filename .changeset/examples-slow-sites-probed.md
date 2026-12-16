---
idris-ml-examples: patch
---

# Four more example modules type-check in a third of the time

`Example.MonteCarlo`, `Example.Sac` and `Example.MountainCarCont` qualify their plain-`IO` blocks under `liftIO1` as `Prelude.do`, and `Example.LayersBench` builds its conv2d report line in a typed top-level function. No example computes anything different.
