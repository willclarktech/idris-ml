# idris-ml-mlx

The backend for idris-ml that runs on Apple's MLX, on the CPU or on Metal. The package holds `Ml.Executor.Mlx` and every module under it, and the C library `libidrisml_mlx`.

## Installing with pack

`idris-ml-mlx` is a local package in this repository's `pack.toml`, so `pack install idris-ml-mlx` works from a clone. It cannot enter the pack collection, whose CI image has no MLX; a program outside this repository lists it in its own `pack.toml` as a `git` package, with `ipkg = "packages/idris-ml-mlx/idris-ml-mlx.ipkg"` and `packagePath = true`.

Its `preinstall` hook (`scripts/pack-preinstall.sh mlx`) builds `libidrisml_mlx` with the repository's `make` into the package's `lib/` directory, and pack installs that directory beside the package. The build needs macOS and an MLX install with its Metal kernels (`include/mlx/mlx.h` and `lib/mlx.metallib`). The hook finds it through `MLX_SITE` or a Python `mlx` install, and fails on any other platform.

## A program built by pack

A program opens `libidrisml_mlx` when it calls `loadMlx`, from its `_app` directory. The code generator copies only the libraries a program loads at startup, so the program's `.ipkg` copies this one after each build:

```
depends = idris-ml
        , idris-ml-mlx

executable = my-program

postbuild = "IFS=:; for d in $IDRIS2_LIBS; do cp $d/libidrisml_mlx.* build/exec/my-program_app/ 2>/dev/null; done; ls build/exec/my-program_app/libidrisml_mlx.* >/dev/null"
```

Replace both `my-program_app` with the program's `executable` name followed by `_app`. pack sets `IDRIS2_LIBS` to the installed packages' `lib/` directories while it builds; the final `ls` fails the build when none of them holds the library. A program run without the library gets `Nothing` from `loadMlx`.

`scripts/test-pack-install.sh` (`make test-integration-build-pack-install`) builds a fixture program this way with tape and trains it.
