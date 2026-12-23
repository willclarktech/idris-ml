# idris-ml-torch

The libtorch backend for idris-ml, on the CPU or, on macOS, on Metal (MPS). The package holds `Ml.Executor.Torch` and every module under it, and the C library `libidrisml_torch`.

## Installing with pack

`idris-ml-torch` is a local package in this repository's `pack.toml`, so `pack install idris-ml-torch` works from a clone. It cannot enter the pack collection, whose CI image has no libtorch; a program outside this repository lists it in its own `pack.toml` as a `git` package, with `ipkg = "packages/idris-ml-torch/idris-ml-torch.ipkg"` and `packagePath = true`.

Its `preinstall` hook (`scripts/pack-preinstall.sh torch`) builds `libidrisml_torch` with the repository's `make` into the package's `lib/` directory, and pack installs that directory beside the package. The build needs libtorch. The hook finds it through `LIBTORCH_PATH`, `pkg-config --variable=prefix torch`, or a Python `torch` install, and fails with that list when it finds none.

## A program built by pack

A program opens `libidrisml_torch` when it calls `loadTorch`, from its `_app` directory. The code generator copies only the libraries a program loads at startup, so the program's `.ipkg` copies this one after each build:

```
depends = idris-ml
        , idris-ml-torch

executable = my-program

postbuild = "IFS=:; for d in $IDRIS2_LIBS; do cp $d/libidrisml_torch.* build/exec/my-program_app/ 2>/dev/null; done; ls build/exec/my-program_app/libidrisml_torch.* >/dev/null"
```

Replace both `my-program_app` with the program's `executable` name followed by `_app`. pack sets `IDRIS2_LIBS` to the installed packages' `lib/` directories while it builds; the final `ls` fails the build when none of them holds the library. A program run without the library gets `Nothing` from `loadTorch`.

`scripts/test-pack-install.sh` (`make test-integration-build-pack-install`) builds a fixture program this way with tape and trains it.
