---
default: patch
---

# idris-ml-examples: `Example.IndexOps` runs on torch again, and C coverage builds the backend objects it links

`Example.IndexOps`'s tensor helpers take `Linked ExampleExecutor =>`, so `make example-index-ops` type-checks and runs under `withExampleBackend`. `make test-coverage-backend` builds the backend objects its Criterion binary links rather than only the core library, and the Criterion suite calls `idrisml_init`.
