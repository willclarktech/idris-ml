# idris-ml-mlx

The backend for idris-ml that runs on Apple's MLX, on the CPU or on Metal. The package holds `Ml.Executor.Mlx` and every module under it, and the C library `libidrisml_mlx`.

## Installing with pack

`idris-ml-mlx` is in the pack collection, so `pack install idris-ml-mlx` installs it; from a clone, this repository's `pack.toml` lists it as a local package.

MLX runs only on macOS:

- **macOS**: `pip install mlx`, an install with its Metal kernels (`include/mlx/mlx.h` and `lib/mlx.metallib`), or set `MLX_SITE` to such an `mlx` directory.
- **Linux**: there is nothing to install. The package installs with no library, so a program that names `MlxExecutor` type-checks, and `loadMlx` gives `Nothing`.

Its `preinstall` hook (`scripts/pack-preinstall.sh mlx`) builds `libidrisml_mlx` with the repository's `make` into the package's `lib/` directory, and pack installs that directory beside the package. The hook finds MLX through `MLX_SITE` or a Python `mlx` install. Where it finds none, or the system is not macOS, it says what it looked for and how to install it, and the package installs with no library. Where it finds MLX and the build fails, the install fails.

After installing MLX, install the package again, so its hook builds the library:

```
pack remove idris-ml-mlx && pack install idris-ml-mlx
```

## A program built by pack

A program opens `libidrisml_mlx` when it calls `loadMlx`, from its `_app` directory. The code generator copies only the libraries a program loads at startup, so the program's `.ipkg` copies this one after each build:

```
depends = idris-ml
        , idris-ml-mlx

executable = my-program

postbuild = "IFS=:; for d in $IDRIS2_LIBS; do cp $d/libidrisml_mlx.* build/exec/my-program_app/ 2>/dev/null; done; ls build/exec/my-program_app/libidrisml_mlx.* >/dev/null 2>&1 || { echo 'my-program: no libidrisml_mlx: idris-ml-mlx was installed without MLX. Install MLX, then: pack remove idris-ml-mlx && pack install idris-ml-mlx' >&2; exit 1; }"
```

Replace every `my-program` with the program's `executable` name. pack sets `IDRIS2_LIBS` to the installed packages' `lib/` directories while it builds; when none of them holds the library, the line prints the package's name and the command that installs it again, and fails the build. A program run without the library gets `Nothing` from `loadMlx`.

`scripts/test-pack-install.sh` (`make test-integration-build-pack-install`) builds a fixture program this way with tape and trains it.
