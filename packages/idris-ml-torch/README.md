# idris-ml-torch

The libtorch backend for idris-ml, on the CPU or, on macOS, on Metal (MPS). The package holds `Ml.Executor.Torch` and every module under it, and the C library `libidrisml_torch`.

## Installing with pack

`idris-ml-torch` is in the pack collection, so `pack install idris-ml-torch` installs it; from a clone, this repository's `pack.toml` lists it as a local package.

Install libtorch first:

- **Linux**: `pip install torch` (the CPU wheel is enough), or unpack libtorch from [pytorch.org](https://pytorch.org/get-started/locally/) and set `LIBTORCH_PATH` to its directory.
- **macOS**: `pip install torch`, or set `LIBTORCH_PATH` to an unpacked libtorch.

Its `preinstall` hook (`scripts/pack-preinstall.sh torch`) builds `libidrisml_torch` with the repository's `make` into the package's `lib/` directory, and pack installs that directory beside the package. The hook finds libtorch through `LIBTORCH_PATH`, `pkg-config --variable=prefix torch`, or a Python `torch` install. Where it finds none, it says what it looked for and how to install it, and the package installs with no library: it type-checks, and `loadTorch` gives `Nothing`. Where it finds libtorch and the build fails, the install fails.

After installing libtorch, install the package again, so its hook builds the library:

```
pack remove idris-ml-torch && pack install idris-ml-torch
```

## A program built by pack

A program opens `libidrisml_torch` when it calls `loadTorch`, from its `_app` directory. The code generator copies only the libraries a program loads at startup, so the program's `.ipkg` copies this one after each build:

```
depends = idris-ml
        , idris-ml-torch

executable = my-program

postbuild = "IFS=:; for d in $IDRIS2_LIBS; do cp $d/libidrisml_torch.* build/exec/my-program_app/ 2>/dev/null; done; ls build/exec/my-program_app/libidrisml_torch.* >/dev/null 2>&1 || { echo 'my-program: no libidrisml_torch: idris-ml-torch was installed without libtorch. Install libtorch, then: pack remove idris-ml-torch && pack install idris-ml-torch' >&2; exit 1; }"
```

Replace every `my-program` with the program's `executable` name. pack sets `IDRIS2_LIBS` to the installed packages' `lib/` directories while it builds; when none of them holds the library, the line prints the package's name and the command that installs it again, and fails the build. A program run without the library gets `Nothing` from `loadTorch`.

`scripts/test-pack-install.sh` (`make test-integration-build-pack-install`) builds a fixture program this way with tape and trains it, and, with libtorch hidden, builds one that depends on `idris-ml-torch` and checks that `loadTorch` gives it `Nothing`.
