# idris-ml-tape

The tape backend for idris-ml: a CPU backend with its own autograd tape, written in C. The package holds `Ml.Executor.Tape` and every module under it, and the C library `libidrisml_tape`.

## Installing with pack

`idris-ml-tape` is a local package in this repository's `pack.toml`, so `pack install idris-ml-tape` works from a clone.

Its `preinstall` hook (`scripts/pack-preinstall.sh tape`) builds `libidrisml_tape` with the repository's `make` into the package's `lib/` directory, and pack installs that directory beside the package. The build needs a C compiler. A CBLAS (openblas on Linux) is optional and speeds up the Adam(W) update; macOS uses Accelerate. Without one, the hook prints a notice and builds the plain C loops.

## A program built by pack

A program opens `libidrisml_tape` when it calls `loadTape`, from its `_app` directory. The code generator copies only the libraries a program loads at startup, so the program's `.ipkg` copies this one after each build:

```
depends = idris-ml
        , idris-ml-tape

executable = my-program

postbuild = "IFS=:; for d in $IDRIS2_LIBS; do cp $d/libidrisml_tape.* build/exec/my-program_app/ 2>/dev/null; done; ls build/exec/my-program_app/libidrisml_tape.* >/dev/null"
```

Replace both `my-program_app` with the program's `executable` name followed by `_app`. pack sets `IDRIS2_LIBS` to the installed packages' `lib/` directories while it builds; the final `ls` fails the build when none of them holds the library. A program run without the library gets `Nothing` from `loadTape`.

`scripts/test-pack-install.sh` (`make test-integration-build-pack-install`) builds a fixture program this way with tape and trains it.
