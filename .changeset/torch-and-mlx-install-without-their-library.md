---
default: patch
---

# idris-ml-torch and idris-ml-mlx install where libtorch or MLX is missing

The `preinstall` hooks of `idris-ml-torch` and `idris-ml-mlx` no longer stop where libtorch or MLX is missing, or, for `idris-ml-mlx`, on any system but macOS: they print what they looked for, how to install it and how to install the package again, and the package installs with no library, so a program that depends on it type-checks and `loadTorch` or `loadMlx` gives it `Nothing`. Where the library is found and its build fails, the hook still fails. This lets both packages enter the pack collection. The `postbuild` line in each README now names the package and the command that installs it again when it finds no library, and still fails the build.
