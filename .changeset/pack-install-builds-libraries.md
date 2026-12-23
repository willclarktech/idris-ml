---
default: minor
---

# idris-ml, idris-ml-tape, idris-ml-torch and idris-ml-mlx build their C libraries under pack

Each library package has a `preinstall` hook that builds its library (`libidrisml`, `libidrisml_<backend>`) into the package's `lib/`, so `pack install idris-ml idris-ml-tape` installs a working package. Each backend package's README gives the `postbuild` line a program built by pack carries to copy that backend's library into its `_app` directory.
