---
default: patch
---

# idris-ml-notebook runs every notebook cell with tape loaded

`Notebook.Prelude` gains `withNotebookTape`, which loads tape with `loadTape` and runs a cell inside `withTape`, as an example's `main` runs under `withExampleBackend`. The Jupyter kernel runs every `:exec` under it and copies each backend library beside the core one, so the tutorial notebooks type-check again: an `:exec` has `Linked TapeExecutor`, and a definition that builds tape tensors takes `Linked TapeExecutor =>`.
