||| Loading a backend's shared library at runtime.
|||
||| Each backend (`libidrisml_tape`, `libidrisml_torch`, `libidrisml_mlx`)
||| is its own library, opened when the program calls that backend's
||| `load…` (`loadTape`, `loadTorch`, `loadMlx`), never at startup: the
||| code generator loads every library a reachable `C:` declaration names
||| before `main`, unguarded, so a backend whose own dependency is missing
||| (libtorch, mlx) would stop the program there. Here the load runs inside
||| a Chez `guard`, so a library that cannot be opened, or whose
||| dependencies cannot be, is a `False` the program can act on.
|||
||| The first action is a call through a core `C:` declaration. That keeps
||| `libidrisml` reachable, so the code generator copies and loads it at
||| startup: every backend library needs it already loaded, since Chez
||| opens libraries without `RTLD_GLOBAL` and a backend reaches the core's
||| symbols through its own dependency entry on `libidrisml`.
module Ml.Executor.Core.Load

%default total

%foreign "C:idrisml_probe_os,libidrisml"
prim__probeOS : PrimIO Int

%foreign "scheme:(lambda (file init) (guard (e (#t 0)) (load-shared-object file) ((foreign-procedure init () int))))"
prim__loadShared : String -> String -> PrimIO Int

||| Opens `libidrisml_<name>` from the library path (the launcher puts the
||| program's `_app` directory first on it) and calls its
||| `idrisml_init_<name>`. `True` when both succeed; `False` when the file is
||| missing, one of its dependencies is, or the initialiser reports failure.
export
loadBackend : (name : String) -> IO Bool
loadBackend name = do
  os <- primIO prim__probeOS
  let extension = if os == 0 then "dylib" else "so"
  status <- primIO $ prim__loadShared ("libidrisml_" ++ name ++ "." ++ extension) ("idrisml_init_" ++ name)
  pure (status == 1)
