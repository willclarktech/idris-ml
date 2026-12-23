---
default: major
---

# idris-ml loads each backend from its own library, behind a load token

The build makes four shared libraries instead of one: `libidrisml` holds the backend-free core (needing libc and libm alone), and `libidrisml_tape`, `libidrisml_torch` and `libidrisml_mlx` each hold one backend and record `libidrisml` as a dependency found beside them. A program opens a backend's library when it calls that backend's loader, inside a guard, so a missing library or a missing libtorch makes the loader return `Nothing` and the program carries on, instead of stopping before `main`.

What breaks:

- The top-level `Linked` instances and the generated `Ml.HwConfig` module are gone. `Linked` for a backend now comes only from its token: `loadTape : IO (Maybe TapeLib)`, `loadTorch : IO (Maybe TorchLib)` and `loadMlx : IO (Maybe MlxLib)` open the library, and `withTape`, `withTorch` and `withMlx` run code with the backend's `Linked` instance in scope. Code that builds a backend's tensors outside its `with…` no longer type-checks.
- `builtinExecutors` lists a backend's candidates only when its library loads.
- A program built outside `make` copies `libidrisml_<backend>` for each backend it uses into its `_app` directory beside `libidrisml`: the Idris code generator copies only the core library, which a `C:` declaration names.
