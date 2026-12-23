# Backend packages: the backend list as a set of dependencies

**Status: design proposal, carried out by the steps in [Migration](#6-migration).** Steps 1 to 8 are in the tree: each backend is its own library and its own Idris package, `idris-ml` builds from a clean clone, and each package's `preinstall` hook builds its library for `pack install`. No CI step runs the symbol gate or the module-prefix gate yet. This note settles what the split would look like and what it would cost, so the layout can be judged before anything is restructured.

**Guiding principle: additive.** Adding a backend adds API and never changes or removes any. Every choice below is tested against that rule, and the table in [Additivity check](#additivity-check) lists the result for each one. No backend is privileged: tape is a backend package like torch and mlx, so the rule holds for every backend, including the first one a program adds.

## Why

| Today | Consequence |
| --- | --- |
| `idris-ml.ipkg` lists `Ml.HwConfig`, `Ml.HwExecutors` and `Ml.Config`, which `mk/genconfig.mk` generates from `.idr.in` templates per `BACKEND` and `.gitignore` excludes | the package does not build from a clean clone, so the Idris package collection (pack) cannot list it |
| the generated modules change with `BACKEND` (`Linked` instances, `builtinExecutors`, `DefaultExecutor`) | one package name stands for a family of packages with different APIs; `BACKEND` selects features outside the package manager, and Idris packages have no feature flags |
| `mk/backends.mk` links every backend in `BACKEND` into one `libidrisml.{so,dylib}` ("one file, all listed backends in it, primary aliases") | the shared library also changes with `BACKEND`, and the first backend in the list (the "primary") still picks the generated (executor, dtype) cell and the rename header the C tools and tests link by (see [question 2](#2-the-unsuffixed-primary-symbols)) |

## Proposed shape

| package | Idris modules | C library (built by a `preinstall` hook into `./lib`) | system dependency |
| --- | --- | --- | --- |
| `idris-ml` | every `Ml.*` module outside a backend's prefix: interfaces (`Executor`, `Linked`, `Backend`, `Compatible`, `UserExecutor*`, transfer, the `BackendLib` kind and `RunsVia`), the shared `Hardware` tags, `Tensor`, layers, training; no backend | `libidrisml`: `shared_utils`, `log`, `probes`, `idx`, cJSON, `safetensors_raw.c` | a C compiler and libc; nothing else (see [question 3](#3-shared-c-code)) |
| `idris-ml-tape` | `Ml.Executor.Tape` and everything under it: the executor modules, `Ml.Executor.Tape.Simple`, the `TapeBackend` tag, `Ml.Executor.Tape.executors`, the `TapeLib` token, `loadTape` and `withTape` | `libidrisml_tape`: tape kernels, tape's copy of `shared/training` and `safetensors.c`, `idrisml_init_tape` | a C compiler; BLAS optional (Accelerate on macOS, a CBLAS such as openblas on Linux), see [question 4](#4-the-collections-ci) |
| `idris-ml-torch` | `Ml.Executor.Torch` and everything under it: the executor modules, `Ml.Executor.Torch.Simple`, the `TorchBackend` tag, `Ml.Executor.Torch.executors`, the `TorchLib` token, `loadTorch` and `withTorch` | `libidrisml_torch`: torch kernels, torch's copy of `shared/training` and `safetensors.c`, `idrisml_init_torch` | libtorch |
| `idris-ml-mlx` | `Ml.Executor.Mlx` and everything under it: the executor modules, `Ml.Executor.Mlx.Simple`, the `MlxBackend` tag, `Ml.Executor.Mlx.executors`, the `MlxLib` token, `loadMlx` and `withMlx` | `libidrisml_mlx`: mlx kernels, mlx's copy of `shared/training` and `safetensors.c`, `idrisml_init_mlx` | mlx, macOS only |

- **Each package owns one module prefix, and nothing of a package sits outside it.** A backend package owns `Ml.Executor.<Backend>` and every module under it; `idris-ml` owns the rest of `Ml`, and defines no module under `Ml.Executor.<Name>` for any name but `Core`. Idris 2 has one flat module namespace across packages, so the module name is the only thing that says which package provides a module, and two packages defining one name cannot be imported together. Today one module breaks the rule: `Ml.BackendLib` declares the `TapeBackend`, `TorchBackend` and `MlxBackend` tags beside the open `BackendLib` kind, so each tag moves to its backend's `Ml.Executor.<Backend>.Core`, where that backend's `RunsVia` and `Preset` instances already are (`Ml/Executor/Torch/Core.idr`: `{hw : TorchHwDev} -> RunsVia (TorchExecutor hw) TorchBackend`). The `Hardware` tags (`Cpu`, `AppleGpu`, `Cuda n`) stay in core: torch and mlx both use `AppleGpu`, so they belong to no single backend. The rest was checked by search: outside `Ml/Executor/{Tape,Torch,Mlx}`, the generated templates and the tests, no core module names a backend's executor, hardware or tag except in comments (`grep -rlE 'TapeExecutor|TorchExecutor|MlxExecutor|TapeBackend|TorchBackend|MlxBackend|TorchHwDev|MlxStream' packages/idris-ml/src`, then the non-comment lines of each file found).
- `depends = idris-ml, idris-ml-tape, idris-ml-torch` replaces `BACKEND=tape,torch`. One build serves one backend or several, and a program with no backend package type-checks against the interfaces alone.
- `HwConfig` goes. A program that does not depend on `idris-ml-mlx` cannot name `MlxExecutor` at all: the type is not in scope, which is a stronger form of today's gate.
- **One loading rule for every backend, tape included.** `Linked` for a backend comes only from its load token. `Ml.Executor.Tape.loadTape : IO (Maybe TapeLib)` loads `libidrisml_tape` inside a Chez `guard` and then calls `idrisml_init_tape`; `TapeLib` exports no constructor, and `withTape : TapeLib -> (Linked TapeExecutor => a) -> a` is the only source of the instance. Torch and mlx are the same with `{hw}` bound (`withTorch : TorchLib -> (({hw : TorchHwDev} -> Linked (TorchExecutor hw)) => a) -> a`). A program that uses a backend's tensors without loading it has no `Linked`, so `Backend` cannot be found and it does not type-check; a library that cannot be opened (missing, or its own dependency missing) makes `loadTorch` return `Nothing` instead of stopping the program. See [the loader](#the-loader-a-guarded-load-not-a-c-declaration).
- **No backend library is named by a `C:` declaration.** The code generator loads every library named by a reachable `C:` declaration at startup, unguarded, so that route would abort the program before `main` when libtorch is absent (run in question 1). Only the core library, which needs libc alone, is loaded that way.
- **A backend library is not copied by the code generator.** It copies only the libraries it loads at startup, so the program's build copies each backend library it uses into the `_app` directory, where the launcher's `LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH` finds it. `make` does this for every example and test; a program built by `pack` needs the same copy (see [the decision](#decided-copying-a-backend-library-for-programs-built-by-pack)).
- `HwExecutors` goes. Each backend package exports its candidate list, which takes the token, and a program writes `availableExecutors (Tape.executors tape ++ Torch.executors torch)`.
- `Config` goes. `Ml.Executor.<Backend>.Simple` fixes `Ex` and `F` for one backend, chosen by import, with the hardware as a parameter the program supplies: `Ml.Executor.Torch.Simple` declares `Ex` and `F` in a `parameters (hw : TorchHwDev)` block, so outside it `Ex : TorchHwDev -> Type` and `F : TorchHwDev -> Type`, with `F TMps = F32` and `F64` otherwise. `Ml.Executor.Tape.Simple` and `Ml.Executor.Mlx.Simple` follow the same shape (tape has no hardware argument). See [the prototype](#simple-per-backend-with-the-hardware-as-a-parameter).
- Transfer is unchanged. `toExecutor` and `backendTag` (`Ml.Executor.Core.Transfer`) already serve bring-your-own backends; after the split every built-in backend uses the same route, with nothing in core that names one.
- No umbrella package. An umbrella that depends on `idris-ml-mlx` cannot build on Linux, so a program lists the backends it wants.

Where this note departs from or adds to the first sketch of the split (one registry in core, one library per package, tape in core), each argued in the section named:

| change | reason | section |
| --- | --- | --- |
| tape is its own package, `idris-ml-tape`, not part of `idris-ml` | no backend is privileged, and with tape outside the core the additivity rule holds for every backend; the core library then needs libc alone, and BLAS moves with tape | [3](#3-shared-c-code), [4](#4-the-collections-ci) |
| a backend library is loaded by `load-shared-object` inside a `guard`, not through a `C:` declaration | a library named by a reachable `C:` declaration is loaded before `main`, and a missing dependency aborts the program there, so `loadTorch` could never return `Nothing` | [1](#1-loading-several-shared-libraries-under-the-chez-code-generator) |
| the parameter registry stays per-backend, not one copy in core | `shared/training/*.c` is compiled once per backend against that backend's `BackendPort`; one copy in core would need a port table keyed by backend, which is new code | [3](#3-shared-c-code) |
| `safetensors.c` goes into each backend library, not core; only `safetensors_raw.c` (the registry-free `safetensors_read_raw_bytes`) goes to core | `safetensors.c` calls each backend's renamed `param_*` and `tensor_*`, which is why `mk/backends.mk` already compiles one copy per linked backend | [3](#3-shared-c-code) |
| each backend library is linked against `libidrisml` (a `DT_NEEDED` entry, rpath `$ORIGIN` / `@loader_path`) | Chez opens each library without `RTLD_GLOBAL`, so a backend library without the entry fails to load even after `libidrisml` | [1](#1-loading-several-shared-libraries-under-the-chez-code-generator) |
| the per-backend symbol rename stays, each library exports only its own surface (a linker version script), and a `make` gate checks both | when two loaded libraries export one name, the one loaded last wins, and the load order is the program's | [1](#1-loading-several-shared-libraries-under-the-chez-code-generator), [3](#3-shared-c-code) |

### Decided: copying a backend library for programs built by `pack`

The guarded loader keeps `Nothing` reachable, but the code generator then does not copy the backend library into `_app`. Within this repository `make` copies it. **A program built by `pack` carries a `postbuild` hook in its `.ipkg` that copies `lib/libidrisml_<b>.*` from each backend package it depends on into its `_app` directory; each backend package's README gives the line.**

| option | why not chosen |
| --- | --- |
| `loadTorch` also tries a path given in an environment variable | a second way to find the library, which every program's environment has to set |
| drop the guard and name the library in a `C:` declaration, so the code generator copies it | a missing libtorch stops the program before `main`, as today's single library does; not additive (see [Additivity check](#additivity-check)) |

## 1. Loading several shared libraries under the Chez code generator

**Answer: the core library is loaded at startup through its `C:` declarations; each backend library is loaded when the program calls that backend's `load…` function, by `load-shared-object` inside a Chez `guard`, from the `_app` directory the launcher puts first on the library path.** A program built with two backend packages ran with both loaded, and the same program printed `byo unavailable` and carried on when the second backend's dependency was deleted. The same backend loaded through a `C:` declaration stopped the program before `main` in that case.

How the Idris 2 Chez code generator loads libraries, from the source:

| step | source |
| --- | --- |
| each library named in a reachable `C:` spec is passed to `locateLib`, which copies it into the `_app` directory and emits `(load-shared-object "<file>")` in the program's header, with no guard | [`src/Compiler/Scheme/Chez.idr`](https://github.com/idris-lang/Idris2/blob/main/src/Compiler/Scheme/Chez.idr): `loadlibs <- traverse (locateLib appdir) (mapMaybe fst fgndefs)`; `schHeader` emits `(map (\x => "(load-shared-object \"" ++ escapeStringChez x ++ "\")") libs)` |
| the launcher script puts the `_app` directory first on the dynamic loader's path | same file, `startChez`: `export LD_LIBRARY_PATH="$DIR/\{ appdir }:$LD_LIBRARY_PATH"`, and the same for `DYLD_LIBRARY_PATH` |
| the file is searched in `lib_dirs`, then `<dependency>/lib` for every dependency, then the extra directories | [`src/Core/Directory.idr`](https://github.com/idris-lang/Idris2/blob/main/src/Core/Directory.idr) `findLibraryFile`: `(lib_dirs d ++ packageLibs ++ extraLibs)` with `libDirs = map (\x => x </> "lib")` |
| `idris2 --install` does not copy `lib/`; pack does, and exports `IDRIS2_LIBS` for it | [pack README](https://github.com/stefan-hoeck/idris2-pack), "Packaging Shared Libraries": "add a `preinstall` script that builds/installs" the library "into a `lib/` directory located alongside the project's .ipkg file. Pack knows to look in this location for such files." `src/Pack/Runner/Install.idr`: `copyDir libDir (pkgLibDir rl.name rl.hash rl.pkg)` |
| every loaded object's symbols become foreign entries for `foreign-procedure` | [Chez Scheme User's Guide §4.6](https://cisco.github.io/ChezScheme/csug9.5/foreign.html): "All external symbols in the shared object, along with external symbols available in other shared objects linked with the shared object, are made available as foreign entries." |

### Run: three libraries, two loaders, a missing dependency

Setup: the repository's devShell on Linux x86-64 (gcc 15.2.0, idris2 0.8.0, Chez Scheme 10.4.1, openblas through `pkg-config`). Two limits shape the run:

- The image has no libtorch, so the second backend is the repository's bring-your-own backend, `packages/backends/backend_byo.c`, plus an initialiser that calls core's `_wall_ms` and `fakedep_answer` from `libfakedep.so`, a one-function library standing in for libtorch.
- The sandbox refused the cJSON download that `make` runs (`curl: (22) The requested URL returned error: 403`), so this `libidrisml.so` leaves out `cJSON.c` and `safetensors_raw.c`, and the tape library leaves out `safetensors.c`. Nothing below calls them.

The libraries, with tape split from the core:

```bash
make BACKEND=tape backend          # compiles the tape objects and shared_training_tape/*.o, then stops at cJSON
make BACKEND=tape $B/shared_utils.o $B/idx.o $B/log.o $B/probes.o
cc -O2 -shared -Wl,--no-undefined -o lib/libidrisml.so $B/shared_utils.o $B/log.o $B/probes.o $B/idx.o -lm
cc -O2 -fPIC -shared -Wl,--no-undefined -o lib/libidrisml_tape.so $(find $B/backend_tape -name '*.o') \
  $B/shared_training_tape/*.o tape_init.c -Llib -lidrisml -lm $(pkg-config --libs openblas) -Wl,-rpath,'$ORIGIN'
cc -O2 -fPIC -shared -o mlbyo/libfakedep.so fakedep.c
cc -O2 -fPIC -shared -o mlbyo/lib/libidrisml_byo.so packages/backends/backend_byo.c byo_init.c \
  -Lmlcore/lib -lidrisml -Lmlbyo -lfakedep -Wl,-rpath,'$ORIGIN'
readelf -d mlbyo/lib/libidrisml_byo.so | grep NEEDED
```

```text
 0x0000000000000001 (NEEDED)             Shared library: [libidrisml.so]
 0x0000000000000001 (NEEDED)             Shared library: [libfakedep.so]
 0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]
```

`$B` is `build/tape-mlxcpu-torchcpu-machlinux-cpu-hwcpu`; `tape_init.c` is `int idrisml_init_tape(void) { return 1; }`. Both links passed `--no-undefined` (what [question 3](#3-shared-c-code) reads from them).

Three Idris packages stand in for `idris-ml`, `idris-ml-tape` and a backend package. `mlcore` copies the shapes of `Linked`, `Compatible`, `UserExecutor` and the blanket `Backend` instance, and binds `_wall_ms` through `C:_wall_ms,libidrisml`. `mltape` and `mlbyo` each have two loaders: the guarded one (`Proto.Tape`, `Proto.Byo`) and, for comparison, one through a `C:` declaration (`Proto.TapeC`, `Proto.ByoC`). The backend modules bind their kernels with `scheme:` wrappers, as `Ml.Executor.*` does today:

```idris
-- mlbyo/src/Proto/Byo.idr (excerpt)
%foreign "scheme:(lambda (v rg) ((foreign-procedure \"byo_tensor_create_scalar\" (double int) void*) v rg))"
prim__scalar : Double -> Int -> PrimIO AnyPtr

%foreign "scheme:(lambda () (guard (e (#t 0)) (load-shared-object \"libidrisml_byo.so\") ((foreign-procedure \"idrisml_init_byo\" () int))))"
prim__load : PrimIO Int

export
data ByoLib = MkByoLib

export
loadByo : IO (Maybe ByoLib)
loadByo = do
  ok <- primIO prim__load
  pure (if ok == 1 then Just MkByoLib else Nothing)

[byoLinked] {hw : ByoHw} -> Linked (ByoExecutor hw) where

export
withByo : ByoLib -> (({hw : ByoHw} -> Linked (ByoExecutor hw)) => a) -> a
withByo _ k = k @{linked}
  where
    linked : {hw : ByoHw} -> Linked (ByoExecutor hw)
    linked = byoLinked

-- mlbyo/src/Proto/ByoC.idr (excerpt): the loader through a C: declaration
%foreign "C:idrisml_init_byo,libidrisml_byo"
prim__init : PrimIO Int

-- appg/Main.idr (appc/Main.idr is the same with loadTapeC / withTapeC / loadByoC / withByoC)
main : IO ()
main = do
  putStrLn "main started"
  printLn (!wallMs >= 0)
  Just tape <- loadTape
    | Nothing => putStrLn "tape unavailable"
  withTape tape $ do
    t <- scalar {ex = TapeExecutor} {dt = F64} 1.5
    printLn !(item t)
  Just byo <- loadByo
    | Nothing => putStrLn "byo unavailable"
  withByo byo $ do
    t <- scalar {ex = ByoExecutor BCpu} {dt = F64} 2.0
    printLn !(item t)
```

**Through `C:` declarations**, the libraries are copied and loaded before `main`:

```bash
export IDRIS2_PREFIX=$PWD/prefix
for p in mlcore mltape mlbyo; do (cd $p && idris2 --install $p.ipkg) && cp -r $p/lib prefix/idris2-0.8.0/$p-0/lib; done
(cd appc && idris2 -p mlcore -p mltape -p mlbyo Main.idr -o progc)
ls appc/build/exec/progc_app; grep -n 'load-shared-object "libid' appc/build/exec/progc_app/progc.ss
cp mlbyo/libfakedep.so appc/build/exec/progc_app/ && appc/build/exec/progc; echo "exit $?"
rm appc/build/exec/progc_app/libfakedep.so && appc/build/exec/progc; echo "exit $?"
```

```text
compileChez libidris2_support.so libidrisml_byo.so libidrisml.so libidrisml_tape.so progc.so progc.ss
14:(load-shared-object "libidrisml_byo.so")
15:(load-shared-object "libidrisml.so")
17:(load-shared-object "libidrisml_tape.so")
[byo] tensor_create_scalar(2, rg=0)
[byo] tensor_item -> 2
main started
True
1.5
2.0
exit 0
Exception: (while loading libidrisml_byo.so) libfakedep.so: cannot open shared object file: No such file or directory
exit 255
```

With the stand-in for libtorch deleted, the program stops while loading its libraries: `main started` is never printed, so `loadByoC` never runs and its `Nothing` branch cannot be reached. (The `[byo]` lines go to stderr, so they print before the buffered stdout.)

**Through the guarded loader**, only the core library is loaded at startup, and the backend libraries are copied by the build:

```bash
(cd appg && idris2 -p mlcore -p mltape -p mlbyo Main.idr -o progg)
A=appg/build/exec/progg_app; grep -n 'load-shared-object "libid' $A/progg.ss
appg/build/exec/progg                                       # backend libraries not copied
cp mltape/lib/libidrisml_tape.so mlbyo/lib/libidrisml_byo.so mlbyo/libfakedep.so $A/ && appg/build/exec/progg
rm $A/libfakedep.so && appg/build/exec/progg                # libtorch's stand-in missing
rm $A/libidrisml_byo.so && appg/build/exec/progg            # backend library missing
```

| case | output (stdout) | exit |
| --- | --- | --- |
| header | `14:(load-shared-object "libidrisml.so")` only; the two `load-shared-object` calls for the backends sit inside `guard` in the loaders' definitions | |
| backend libraries not copied into `_app` | `main started`, `True`, `tape unavailable` | 0 |
| all present | `main started`, `True`, `1.5`, `2.0` | 0 |
| `libfakedep.so` deleted | `main started`, `True`, `1.5`, `byo unavailable` | 0 |
| `libidrisml_byo.so` deleted | `main started`, `True`, `1.5`, `byo unavailable` | 0 |

The `scheme:` wrappers compiled before the load resolve their symbols when called, so a library loaded during `main` serves them.

Type-level runs on the same packages:

| case | result |
| --- | --- |
| `scalar {ex = Ex} {dt = F} 1.5` with `import Proto.Simple.Tape` and no `withTape` | `Error: While processing right hand side of main. Can't find an implementation for Linked TapeExecutor.` |
| (earlier run, same token shape) `scalar {ex = Ex BCpu} {dt = F BCpu} 2.0` with no `withByo` | `Can't find an implementation for Linked (ByoExecutor BCpu).` |
| (earlier run) `withByo MkByoLib $ …` | `Name Byo.Executor.MkByoLib is private.` |
| (earlier run) `scalar @{byoLinked} …` | `Name Byo.Executor.byoLinked is private.` |
| (earlier run) inside `withByo`, `scalar {ex = Ex BGpu} {dt = F64} 2.0` | `Can't find an implementation for Compatible (ByoExecutor BGpu) (Float 64).` |

Runs from earlier passes, same devShell, that still hold:

| case | result |
| --- | --- |
| `libidrisml_byo.so` linked without `-lidrisml`, loaded by `scheme --script` after `libidrisml.so`, before it, or alone | all three: `Exception: (while loading ./libidrisml_byo_noneeded.so) ./libidrisml_byo_noneeded.so: undefined symbol: _wall_ms`, exit 255 |
| `libdupa.so` (`dup_sym` returns 1) and `libdupb.so` (returns 2), both loaded, then `(foreign-procedure "dup_sym" () int)` | prints `2` when `libdupb.so` is loaded second and `1` when `libdupa.so` is: the library loaded last wins |
| `grep -o '/.*libidrisml[^ ]*' /proc/<pid>/maps \| sort \| uniq -c` with core and a backend library loaded, `LD_LIBRARY_PATH` set to `_app` as the launcher sets it | `5 …/libidrisml_byo.so` and `5 …/libidrisml.so`: one copy of core, so the `DT_NEEDED` load and Chez's own load share one set of globals |
| a package with a `C:` declaration that `main` never reaches, and `main` calling only its `scheme:` wrapper | the library is neither copied nor loaded; `Exception in foreign-procedure: no entry for "crc32"`, exit 255 |
| Chez on Linux evaluates `(load-shared-object "libidrisml.dylib")`, the literal in `Ml/Tensor/Handle.idr` `prim__initGuardianC` | `libidrisml.dylib: cannot open shared object file: No such file or directory` |

What follows for the design:

- <a id="the-loader-a-guarded-load-not-a-c-declaration"></a>**The loader: a guarded load, not a `C:` declaration.** `loadTorch` runs `(guard (e (#t 0)) (load-shared-object "libidrisml_torch.so") (idrisml_init_torch))` and returns `Nothing` on `0`. It cannot be forgotten: `Linked (TorchExecutor hw)` exists only inside `withTorch`, `withTorch` needs a `TorchLib`, and the only `TorchLib` comes from `loadTorch`. Every backend uses the same rule, tape included. `loadTorch` returning `Nothing` now covers a missing library and a missing libtorch; a missing GPU stays on today's runtime path (`toExecutorChecked` / `attemptOn`), and the `UserExecutor*` interfaces do not change. The 18 backend `C:` declarations (six each in `Ml.Executor.Tape.Nn`, `Ml.Executor.Torch.Nn` and `Ml.Executor.Mlx.Nn`) become `scheme:` wrappers, since any reachable `C:` declaration naming a backend library would put its load back before `main`.
- **The core library keeps its `C:` declarations.** It needs libc alone, so its startup load cannot fail for want of a dependency, and every backend library needs it loaded (`DT_NEEDED`). The code generator copies and loads it only when a core `C:` declaration is reachable, and a backend library without it loaded fails on its `DT_NEEDED` entry. So the guarded load is one core function, `Ml.Executor.Core.Load.loadBackend`, whose first action is a core `C:` call; every backend's `load…` goes through it, which makes the core library reachable from every program that loads a backend. (In the run, `appc` without its `wallMs` line built an `_app` directory with no `libidrisml.so`.)
- <a id="simple-per-backend-with-the-hardware-as-a-parameter"></a>**`Ml.Executor.<Backend>.Simple` with the hardware as a parameter works.** `F` reduces per hardware value (`F BGpu` to `F32`), so the `Compatible` gate still rejects F64 on the F32-only hardware, and one program used both hardware values of one backend. For torch, `F` is `F32` on `TMps` and `F64` on `TCpu` and `TCuda n`, today's `BuildConfig` table.
- **Every backend library carries `DT_NEEDED` on `libidrisml`.** On Linux Chez opens libraries without `RTLD_GLOBAL`: a library without the entry failed to load even when core was already loaded.
- **The symbol rename stays, and a gate enforces it.** All loaded libraries share one pool of foreign entries, and when two define a name the one loaded last wins. [Question 3](#3-shared-c-code) shows what the gate finds today.
- **The hard-coded `libidrisml.dylib` load goes.** It names a file that does not exist on Linux; the core `C:` declarations do the loading.

Open, with the run that answers it:

- The same runs on macOS (`@loader_path` in place of `$ORIGIN`, `DYLD_LIBRARY_PATH` from the launcher, and whether Chez's `dlopen` flags differ there): the scripts above, with `.dylib` names, on a Mac in the devShell.
- A two-backend program over the real torch library: on a host with libtorch, after step 4 of the migration, `make BACKEND=tape,torch example-transfer`; then the same binary on a copy of the `_app` directory with `LD_LIBRARY_PATH` cleared of libtorch should print the tape lines and the torch-unavailable line.

## 2. The unsuffixed "primary" symbols

**Answer: yes, they can go, and most are already gone.** The Idris side never creates a handle tagged `"primary"`, and the unsuffixed C names the `"primary"` branch would call are not exported by any library. What still depends on a primary backend is the rename header the C tools and tests are compiled with, plus the generated configuration modules.

Runs:

```bash
grep -rF 'tensor-handle-v2 \"primary' packages/*/src | wc -l
grep -rF "'tensor-handle-v2 \\\"" packages/idris-ml/src/Ml | grep -oE 'tensor-handle-v2 \\"[a-z]+' | sort | uniq -c
grep -rn 'string=? tag \\"primary\\"' packages/idris-ml/src/Ml | cut -d: -f1 | sort | uniq -c
grep -n 'tensor_release_handle ' packages/backends/rename_tape.h
```

```text
0
    122 tensor-handle-v2 \"mlx
    122 tensor-handle-v2 \"tape
    122 tensor-handle-v2 \"torch
      2 Ml/Executor/Mlx/Core.idr
     19 Ml/Executor/Mlx/Nn.idr
      2 Ml/Executor/Tape/Core.idr
     19 Ml/Executor/Tape/Nn.idr
      2 Ml/Executor/Tape/Transfer.idr
      2 Ml/Executor/Torch/Core.idr
     19 Ml/Executor/Torch/Nn.idr
      2 Ml/Executor/Torch/Transfer.idr
      3 Ml/Tensor/Handle.idr
216:#define tensor_release_handle tensor_release_handle_tape
```

Every wrapped handle carries `"tape"`, `"torch"` or `"mlx"`. The 70 copies of the `(string=? tag "primary")` branch (in the drain, retain and release helpers) are unreachable, and if one were reached it would look up `tensor_release_handle`, a name the rename header turns into `tensor_release_handle_<b>` at compile time. The link-time alias that used to restore the unsuffixed name was deleted (`mk/backends.mk`: "The former link-time unified-name alias machinery … was deleted"). The core's own helpers in `Ml/Tensor/Handle.idr` build the release symbol from the handle's tag (`(string-append "tensor_release_handle_" tag)`), so they name no backend and move to `idris-ml` unchanged once the `"primary"` branch is gone.

What still depends on a primary backend, and what replaces it:

| place | today | after |
| --- | --- | --- |
| the `"primary"` branch in wrap templates (`scripts/codegen/ffi_manifest/_helpers.py`, `check-ffi-wrap-template.py`) and `Ml/Tensor/Handle.idr` | unreachable | deleted; the tag is always a backend's `backendTag` |
| `BACKEND_RENAME_H := $(BACKENDS_DIR)/rename_$(PRIMARY).h` in `mk/backends.mk` | used by "the C tools and tests that link against the dylib by the primary's names (bench_ops, the Criterion suite)" | each tool and test is compiled with the rename header of the backend library it links |
| `BuildConfig`, `Test.Config`, `Ml.Config` | one (executor, dtype) cell from `PRIMARY` | `Ml.Config` is deleted; the two unpublished generated modules import an `Ml.Executor.<Backend>.Simple` module and name the lane's hardware (see [question 6](#6-migration)) |

`safetensors.c` no longer depends on the primary: `mk/backends.mk` compiles it once per linked backend with that backend's rename header (`SAFETENSORS_OBJS := $(foreach b,$(BACKEND_LIST),$(BUILD)/safetensors_$(b).o)`), the unsuffixed `safetensors_read_raw_bytes` lives in the backend-free `safetensors_raw.c`, and `Test.MultiCheckpoint` (in `idris-ml-tests-multi.ipkg`) saves and loads a parameter on each backend in one build.

## 3. Shared C code

**Answer: the backend-free translation units build on their own as `libidrisml`, needing nothing but libc and libm; tape builds as `libidrisml_tape` linked against it, and so would torch and mlx ([question 1](#1-loading-several-shared-libraries-under-the-chez-code-generator) built and loaded both). `shared/training` and `safetensors.c` stay per-backend, because they are per-backend by construction. BLAS is tape's dependency, not the core's.** The file table is by reading the sources and `mk/backends.mk`; the symbol results are from the run.

| file | includes (project headers) | per-backend state | goes to |
| --- | --- | --- | --- |
| `shared_utils.c` | `shared_utils.h` | none | `libidrisml` |
| `log.c` | `log.h` | none | `libidrisml` |
| `probes.c` | `probes.h` | none | `libidrisml` |
| `idx.c` | `idx.h` | none | `libidrisml` |
| cJSON (vendored) | none | none | `libidrisml` |
| `safetensors_raw.c` | `backend.h`, `cJSON.h` | none (`safetensors_read_raw_bytes` reads a file into a caller's buffer) | `libidrisml` |
| tape kernels (`backend_tape/**`) | `backend.h`, tape's own headers | tape's arena and autograd tape | `libidrisml_tape` |
| `safetensors.c` | `backend.h`, `cJSON.h`, `shared_utils.h` | calls `param_*` and `tensor_*`, renamed per backend; compiled once per backend today | each backend library |
| `shared/training/param_registry.c` | `port.h`, `backend.h` | `static ParamEntry param_registry_arr[MAX_PARAMS]`, calls through `g_active_port` (`#define g_active_port g_active_port_tape` in `rename_tape.h`) | each backend library |
| `shared/training/optimizer.c`, `ffi_shims.c`, `dtype_streamed.c` | `port.h` and/or `backend.h` | same as above | each backend library (per the `SHARED_BACKENDS_<tu>` lists) |

What the two links in question 1 show:

```bash
cc -O2 -shared -Wl,--no-undefined -o lib/libidrisml.so $B/shared_utils.o $B/log.o $B/probes.o $B/idx.o -lm && echo core-linked-no-undefined
nm -D --undefined-only lib/libidrisml.so | awk '{print $2}'
nm -D --undefined-only lib/libidrisml_tape.so | grep -v GLIBC | awk '{print $2}'
```

```text
core-linked-no-undefined
abort@GLIBC_2.2.5 calloc@GLIBC_2.2.5 __cxa_finalize@GLIBC_2.2.5 dlclose@GLIBC_2.34 dlopen@GLIBC_2.34 fclose@GLIBC_2.2.5 fopen@GLIBC_2.2.5 __fprintf_chk@GLIBC_2.3.4 fread@GLIBC_2.2.5 free@GLIBC_2.2.5 fwrite@GLIBC_2.2.5 getenv@GLIBC_2.2.5 getrusage@GLIBC_2.2.5 gettimeofday@GLIBC_2.2.5 __gmon_start__ _ITM_deregisterTMCloneTable _ITM_registerTMCloneTable log@GLIBC_2.29 malloc@GLIBC_2.2.5 memcpy@GLIBC_2.14 sincos@GLIBC_2.2.5 sqrt@GLIBC_2.2.5 __stack_chk_fail@GLIBC_2.4 stderr@GLIBC_2.2.5 strcasecmp@GLIBC_2.2.5 strstr@GLIBC_2.2.5 uname@GLIBC_2.2.5 __vfprintf_chk@GLIBC_2.3.4
bf16_bits_to_double cblas_daxpy cblas_dscal double_to_bf16_bits double_to_f16_bits f16_bits_to_double __gmon_start__ idrisml_log_resolve_level idrisml_portable_fill_normal idrisml_portable_init_seed _ITM_deregisterTMCloneTable _ITM_registerTMCloneTable _wall_ms
```

- The core library's undefined symbols are all libc and libm (`dlopen` is `probes.c` checking for CUDA and Metal). It needs no tape symbol and no BLAS.
- Tape's undefined symbols are core's (`_wall_ms`, the bf16/f16 conversions, `idrisml_log_resolve_level`, `idrisml_portable_*`) and the two CBLAS calls, so BLAS is linked into `libidrisml_tape` and nowhere else.
- The Idris core modules call only backend-free C symbols (`grep -rhoE '%foreign "C:[a-z_0-9]+' packages/idris-ml/src | grep -v Executor`): `shared_utils.c` (index arrays, RSS, `idrisml_rand`, host buffers), `log.c`, `probes.c`, `idx.c`, and `safetensors_read_raw_bytes`. Outside `Ml/Executor/{Tape,Torch,Mlx}*`, the generated modules and the test sources, no core module names `TapeExecutor` except in comments (`grep -rlE 'TapeExecutor|_tape' packages/idris-ml/src`).
- The parameter registry is per-backend today: `mk/backends.mk` compiles `shared/training/*.c` once per backend with `-include rename_<b>.h`, and `design-decisions.md` records that `Test.MultiExecutorRegistry` asserts the registries are independent. Keeping one compiled copy per backend library preserves that with no source change. A single registry in core would need `BackendPort` lookup by backend tag, which is new code and buys nothing the split needs.

### The symbol gate, run on the split libraries

The gate has two rules: (1) every symbol a backend library defines ends in `_<backend>`, and `libidrisml` defines only the symbols of the core files (`shared_utils.c`, `log.c`, `probes.c`, `idx.c`, cJSON, `safetensors_raw.c`); (2) no symbol is defined by two of the libraries a program can load together.

```bash
defs() { nm -D --defined-only "$1" | awk '{print $3}' | sort -u; }
defs lib/libidrisml.so | wc -l; defs lib/libidrisml_tape.so | wc -l
defs lib/libidrisml_tape.so | grep -v '_tape$' | wc -l
comm -12 <(defs lib/libidrisml.so) <(defs lib/libidrisml_tape.so) | wc -l
defs lib/libidrisml_tape.so | grep -v '_tape$' | head -5
```

```text
49
335
91
0
arena_alloc arena_free_all arena_reset binop_elementwise binop_elementwise_f32_disp
```

| finding | what it means |
| --- | --- |
| core passes rule 1: its 49 symbols are those of the core files | the core library is backend-free |
| rule 1 fails on `libidrisml_tape.so`: 91 symbols do not end in `_tape`, all tape internals (`make_tensor`, `shapes_equal`, `ensure_grad`, `arena_alloc`, `tensor_sum_all`, `tape_append`, `prof_*`, …) | generic names a future backend library could also define; with "the one loaded last wins" from question 1, such a pair would silently cross backends. No Idris `%foreign` binds any of the 91 (a search of `packages/*/src` finds them only in comments) |
| rule 1 fails on the bring-your-own library (an earlier pass): 22 symbols, the `byo_*` surface and its initialiser | the bring-your-own example names by prefix, not suffix; a backend package of this repository uses the suffix (`idrisml_init_torch`) |
| rule 2 passes: no name is defined in both | |

The fix for rule 1 is a linker version script per library that exports its suffix and nothing else. Run in an earlier pass on the combined core-and-tape library, where it brought the 91 to 0 and the two-library program printed the same output:

```bash
{ echo '{ global:'; echo '  *_tape;'; sed 's/$/;/; s/^/  /' corefiles.syms; echo '  local: *;'; echo '};'; } > core.map
cc -O2 -shared -Wl,--version-script=core.map -o lib-vs/libidrisml.so <same objects and flags>
```

After the split, tape's script is `{ global: *_tape; local: *; };` and core's lists the core files' symbols. The cost: the Criterion suite links against the shared library, and 11 of its test files call tape internals by name (`tape_elem_size(` 14 times, `tape_tag_from_dtag(` 14, `tape_round_to_dtype(` 13, `tape_reset(` 9, …), so those tests link the tape objects, or a static `libidrisml_tape.a`, instead. For torch and mlx the script also keeps libtorch's and mlx's inline and template instantiations out of the export list, which C++ otherwise exports by default.

Open, with the run that answers it: the gate on a real `libidrisml_torch.so`, on a host with libtorch after step 4 of the migration: `make test-integration-lint-backend-symbols` with `BACKEND=tape,torch`.

## 4. The collection's CI

**Answer: the collection's CI can build `idris-ml` once its `preinstall` hook gets cJSON without `curl`, and `idris-ml-tape` once BLAS is optional as well. It can never build `idris-ml-torch` or `idris-ml-mlx`.**

| fact | source |
| --- | --- |
| collection CI runs `pack-admin … check-collection` in `ghcr.io/stefan-hoeck/idris2-pack:latest` on `ubuntu-latest` | [`idris2-pack-db/.github/workflows/ci-db.yml`](https://github.com/stefan-hoeck/idris2-pack-db/blob/main/.github/workflows/ci-db.yml) |
| the image installs a C compiler and no BLAS or `curl`: "RUN apt-get update && apt-get install --yes gcc libc6-dev make chezscheme libgmp3-dev git" | [`idris2-pack/Dockerfile`](https://github.com/stefan-hoeck/idris2-pack/blob/main/Dockerfile), final stage |
| the workflow's apt list covers libgsl, libpq, ncurses, sqlite3, SDL, libuv, uuid, libcrypt and a few tools; it installs no BLAS | `ci-db.yml` |
| a package that needs a system library asks for it by editing the workflows: "make sure the necessary libraries are installed by adjusting all three workflows under .github/workflows" | [`idris2-pack-db/README.md`](https://github.com/stefan-hoeck/idris2-pack-db) |
| packages with a C library and a `preinstall` hook are in the collection (`sqlite3`, `uv`, `uuid-c`, and spidr's `pjrt-plugin-xla-cpu`, a backend plugin packaged separately from its core) | [`collections/HEAD.toml`](https://github.com/stefan-hoeck/idris2-pack-db/blob/main/collections/HEAD.toml) |
| there is no field that excuses a package from CI; a package that fails to build is listed under "Failing Packages" in the generated `STATUS.md` | [`STATUS.md`](https://github.com/stefan-hoeck/idris2-pack-db/blob/main/STATUS.md), `HEAD.toml` (`notice` is used for deprecation only) |
| pack runs `preinstall` hooks after a safety prompt, and copies the `lib/` directory they produce into the install | [pack README](https://github.com/stefan-hoeck/idris2-pack) "hooks may invoke arbitrary code"; `src/Pack/Runner/Install.idr` |

### The core needs no BLAS; tape builds with or without it

The core library linked with `-lm` alone ([question 3](#3-shared-c-code)). What tape uses BLAS for today, from the sources and the objects built for [question 1](#1-loading-several-shared-libraries-under-the-chez-code-generator):

```bash
nm -A --undefined-only $(find $B/backend_tape $B/shared_training_tape -name '*.o') | grep cblas_
```

```text
build/tape-mlxcpu-torchcpu-machlinux-cpu-hwcpu/backend_tape/training/optimizer.o:                 U cblas_daxpy
build/tape-mlxcpu-torchcpu-machlinux-cpu-hwcpu/backend_tape/training/optimizer.o:                 U cblas_dscal
```

- On Linux the matrix kernels (`mm.c`, `mv.c`, `bmm.c`, `bmm_3x3.c`, `linear.c`, `linear_2d.c`, `conv/conv2d_batched.c`) call BLAS only under `#ifdef __APPLE__`; every one has a plain C loop in its `#else` branch, and that loop is what Linux runs today.
- The only BLAS calls on Linux are `cblas_dscal` and `cblas_daxpy` in the Adam(W) F64 moment update in `training/optimizer.c`, taken when a parameter has 256 or more elements. Below 256 the same function already runs a scalar loop.
- On macOS, Accelerate is part of the system, so the BLAS path is always available there.

So the fallback is the code that exists: `idris-ml-tape`'s `preinstall` hook defines `IDRISML_HAVE_CBLAS` when it finds a CBLAS (`pkg-config --exists cblas` or `openblas`, or a test compile against `<cblas.h>`). Without it, `optimizer.c` does not include `<cblas.h>` and takes the scalar loop for every size. The hook then prints one line, for example `idris-ml-tape: no CBLAS found, building without BLAS (slower Adam updates); install libopenblas-dev and rebuild to use it`. The Linux slowdown is in the Adam(W) update alone, since the matrix kernels run the same loops either way.

The two paths cannot drift because CI runs the tape tests through both: `make test-unit-c-tape` and `make test` once as today and once with `TAPE_BLAS=none`, a `make` variable that withholds `IDRISML_HAVE_CBLAS` (the comment above the BLAS branch in `optimizer.c` records that "the paired tests in test_optimizers.c assert convergence within 1e-12, not bit-identical equality").

### `cJSON` without `curl`

`mk/backends.mk` fetches cJSON with `curl` from `raw.githubusercontent.com` and checks its SHA-256 with `shasum`. The pack image's apt list names no `curl`, so that rule fails there. `shasum` comes with Debian's `perl` package, which the list does not name either, and `mk/backends.mk` also uses it for its `.backends-cache-stamp`, so the hook checks hashes with `sha256sum` (coreutils) instead. The `preinstall` hook gets the pinned cJSON with `git` (in the image) at the pinned tag, or the two files return to the tree. This run hit the same rule from the other side: the sandbox refused the download (`curl: (22) The requested URL returned error: 403`).

Consequences, per package:

| package | in the collection's CI | what it needs |
| --- | --- | --- |
| `idris-ml` | builds: the image has `gcc` and `make`, and the core needs libc alone | the `curl`-free cJSON fetch, in this repository; nothing in idris2-pack-db |
| `idris-ml-tape` | builds: without a CBLAS the hook builds the fallback | the BLAS-optional build, in this repository |
| `idris-ml-torch` | fails: libtorch is not in the container, and adding a multi-gigabyte library to every collection run is not a reasonable request | stays out of the collection; users add it to their own `pack.toml` as a `git` package |
| `idris-ml-mlx` | fails: the container is Linux and mlx is macOS-only | same as torch |

Not listing the torch and mlx packages keeps the rule additive: the collection carries the core and tape, and another backend is something a program adds. A `preinstall` that builds a stub library when libtorch is missing would let `idris-ml-torch` build in CI, but it gives a program that has no torch a `TorchLib` token, which turns a missing dependency into a failure inside a torch call; this note does not recommend it. With the guarded loader, the honest outcome without libtorch is already `loadTorch` returning `Nothing`.

Open, with the run that answers it: `pack install idris-ml idris-ml-tape` in the image, against a checkout with the split, the fallback and the cJSON change done: `docker run --rm -v $PWD:/src ghcr.io/stefan-hoeck/idris2-pack:latest sh -c 'cd /src && pack install idris-ml idris-ml-tape'`. This VM has no Docker, so the image's contents above are from its Dockerfile, not a run.

## 5. Precedents

| precedent | what it does | what idris-ml takes | what it does not take |
| --- | --- | --- | --- |
| **Burn** | One crate per backend (`burn-cuda`, `burn-wgpu`, `burn-ndarray`, …), each an optional dependency switched on by a feature of the `burn` crate ([`crates/burn-core/Cargo.toml`](https://github.com/tracel-ai/burn/blob/main/crates/burn-core/Cargo.toml): `burn-cuda = { workspace = true, optional = true }`). Up to 0.20 the backend was a type parameter (`pub struct Tensor<B, const D: usize, K = Float> where B: Backend` on [docs.rs 0.20.0](https://docs.rs/burn/0.20.0/burn/tensor/struct.Tensor.html)); 0.22 removed it: "models and tensors no longer carry a backend generic" ([v0.22.0 release](https://github.com/tracel-ai/burn/releases/tag/v0.22.0)) and the device is chosen at runtime. | one package per backend, the CPU backend included; the executor as a type parameter, as Burn had through 0.20 | Cargo features (Idris has none); Burn's move to a runtime `Device`, because `Linked`, `Compatible` and the shape checks all rely on the executor being a type |
| **JAX** | Core `jax` plus `jaxlib`, with accelerators as separate plugin wheels: "Using JAX requires installing two packages: `jax`, which is pure Python and cross-platform" … "`jaxlib` which contains compiled binaries" ([installation](https://docs.jax.dev/en/latest/installation.html)). Plugins are found through the `jax_plugins` namespace or entry-point group, "JAX may have multiple backends/plugins", and a priority picks the default ([PJRT integration](https://openxla.org/xla/pjrt/pjrt_integration)). | a backend-free core (as `jax` itself is); accelerators as separate packages; several loaded in one process | the CPU backend bundled with the core (`jaxlib` carries CPU), since that would privilege tape; discovery by installation (entry points) and a priority for the default: in idris-ml a program names its backends in `depends` and its default by importing `Ml.Executor.<Backend>.Simple` |
| **PyTorch** | Kernels are registered per dispatch key; out-of-tree backends use reserved keys: "PyTorch provided three reserved dispatch keys … for prototyping out-of-tree backend extensions" ([PrivateUse1 tutorial](https://docs.pytorch.org/tutorials/advanced/privateuseone.html)), with `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)`. Since 2.5, "The extension autoloading mechanism enables PyTorch to automatically load out-of-tree backend extensions" through the `torch.backends` entry-point group ([autoload tutorial](https://docs.pytorch.org/tutorials/unstable/python_extension_autoload.html)). | out-of-tree backends use the same interface as built-in ones: after the split, tape, torch and mlx are written exactly like a bring-your-own backend (`UserExecutor*` instances, `backendTag`, `Linked`, a load token) | runtime dispatch keys (the executor is a type, resolved at compile time); autoloading, since installing a package would then change a program that does not import it |
| **Cargo features** | "features should be _additive_. That is, enabling a feature should not disable functionality, and it should usually be safe to enable any combination of features." For mutually exclusive features the listed alternatives include "Split the functionality into separate packages." ([Cargo reference, Features](https://doc.rust-lang.org/cargo/reference/features.html)) | the additive rule as the test for every choice here; separate packages as the mechanism | none; Idris has no features, so separate packages are the only option anyway |
| **Cabal flags** | [Hackage ticket 788, now haskell/cabal#778](https://github.com/haskell/cabal/issues/778), "Optionally exposed modules / APIs should be banned": "The point is that flags are not supposed to change the API of a package." ([cabal-devel, January 2011](https://mail.haskell.org/pipermail/cabal-devel/2011-January/007117.html)). The current Cabal user guide does not state this rule; the ticket is the record. | the diagnosis: `BACKEND` is a flag that changes the exposed API of `idris-ml` (which `Linked` instances exist, what `builtinExecutors` and `DefaultExecutor` are), which is exactly what the ticket rules out | none |

## 6. Migration

Each step leaves `main` green and the `make` target names unchanged (they are a public API: CI, perf scripts, docs).

| step | change | proves it |
| --- | --- | --- |
| 1 | delete the `"primary"` branch from the wrap generator, `check-ffi-wrap-template.py` and `Ml/Tensor/Handle.idr`, and the hard-coded `libidrisml.dylib` load | `make test-integration-lint-ffi-wrap-template`, `make test-unit-multi-backend` |
| 2 | add the symbol gate, `make test-integration-lint-backend-symbols`, and run it in CI. It fails when a library exports a symbol without its `_<backend>` suffix (for `libidrisml`: anything not defined by a core file), or when two libraries built together export the same name, both read with `nm -D --defined-only`. In the same step, link each library with a version script that exports its suffix and nothing else, and link the Criterion tests that call tape internals against the objects instead of the shared library. Until step 4 there is one library, so the gate checks rule 1 on it, with `_tape` allowed in it | the gate fails on today's library (91 unsuffixed tape internals, [question 3](#3-shared-c-code)) and passes after the version script; `make test-unit-c-tape` |
| 3 | turn every backend `C:` declaration (`Ml.Executor.{Tape,Torch,Mlx}.Nn`) into a `scheme:` wrapper, so only core symbols are bound through `C:` | `grep -rn '%foreign "C:[a-z_0-9]*_\(tape\|torch\|mlx\)' packages/*/src` prints nothing; `make test`, `make test-unit-multi-backend` |
| 4 | link four libraries instead of one: `libidrisml` (core files only), `libidrisml_tape`, `libidrisml_torch`, `libidrisml_mlx`, each backend library linked against `libidrisml` (`DT_NEEDED`, rpath `$ORIGIN` / `@loader_path`) and tape's against BLAS; add `idrisml_init_<b>`, the `TapeLib` / `TorchLib` / `MlxLib` tokens with their guarded `load…` and `with…`, and remove the top-level `Linked` instances they replace; copy every built library into each `_app` directory | the symbol gate over all four libraries; the open runs in question 1; `make test-unit-multi-backend` (including `Test.MultiCheckpoint`, a checkpoint round trip on each backend); `make test-e2e-examples` on all five lanes |
| 5 | make BLAS optional in tape: `IDRISML_HAVE_CBLAS` from detection, the scalar Adam(W) branch without it, the one-line notice, the `TAPE_BLAS=none` variable, and CI running the tape tests both ways | `make TAPE_BLAS=none test-unit-c-tape test` and the same without the variable, both green; `nm --undefined-only` over the tape objects lists no `cblas_` symbol in the `none` build |
| 6 | fetch cJSON with `git` at the pinned tag (or return the two files to the tree) and check every hash with `sha256sum` instead of `shasum` | `make backend` in an environment with no `curl` and no `perl` |
| 7 | move `Ml.Executor.Tape.*` to `packages/idris-ml-tape/`, `Ml.Executor.Torch.*` to `packages/idris-ml-torch/` and `Ml.Executor.Mlx.*` to `packages/idris-ml-mlx/`, each with its token, `executors` list and `Ml.Executor.<Backend>.Simple` module; move the `TapeBackend` / `TorchBackend` / `MlxBackend` tags out of `Ml.BackendLib` into `Ml.Executor.<Backend>.Core`, leaving the `BackendLib` kind and `RunsVia` in core; `Ml.Executor` re-exports only the core interfaces; delete `HwConfig.idr.in`, `HwExecutors.idr.in`, `Config.idr.in`, `Ml.Simple`, and their `mk/genconfig.mk` rules | in a fresh clone, `pack build idris-ml` succeeds with no `make` step first, and so does `pack build idris-ml-tape`; every module in `idris-ml-<b>.ipkg` starts with `Ml.Executor.<B>`, and no module in `idris-ml.ipkg` does for any backend (a `make` lint gate over the `modules` lists) |
| 8 | give each package a `preinstall` hook that builds its library into `./lib`, and `packagePath = true` on its `pack.toml` entry (the pack README asks for it when "your package uses a shared library"); add the three backend packages to `pack.toml` | `pack install idris-ml-torch` on a host with libtorch, then a program with `depends = idris-ml, idris-ml-torch` runs once its library is copied into `_app`; the open run in [question 4](#4-the-collections-ci) for `idris-ml` and `idris-ml-tape` in the pack image |
| 9 | docs: this note's lists below, `AGENTS.md`, `packages/backends/README.md`, `CHANGELOG.md` | read |

What each consumer becomes:

| consumer | today | after |
| --- | --- | --- |
| `BACKEND=…` for `make` | selects linked backends, primary, generated modules | selects which backend libraries to build and copy into `_app`, which packages to install, and which `-p idris-ml-<b>` flags `IDRIS_FLAGS` passes; there is no primary |
| examples (`idris-ml-examples`, compiled per target with `idris2 $(IDRIS_FLAGS) -o …`) | `import BuildConfig` for `ExampleExecutor` / `ExampleDType` | `BuildConfig` stays generated, see [below](#buildconfig-the-one-generated-module-left); its template re-exports the lane's `Ml.Executor.<Backend>.Simple` and fixes the hardware from `TORCH_DEVICE` / `MLX_DEVICE`, `main` wraps the run in the lane's `load…` and `with…`, and `IDRIS_FLAGS` adds that backend's package |
| `Example.Transfer`, `Example.PrecisionDemo`, `Example.MlxStreamDemo` (built only by their multi-backend targets) | need `BACKEND=tape,torch,mlx` | compiled with `-p idris-ml-tape -p idris-ml-torch -p idris-ml-mlx`; same macOS-only targets |
| `Example.DTypePitch` (in the examples ipkg; names torch and mlx executors in `Compatible` checks) | compiles under every lane, because `Compatible` instances do not depend on `BACKEND` | needs every backend package it names in scope; moves to the multi-backend targets, or keeps only its tape cells in the always-compiled set |
| `idris-ml-tests.ipkg` | `Test.Config` cell from `PRIMARY` | same generated `Test.Config` as `BuildConfig`, re-exporting `Ml.Executor.<Backend>.Simple` with the lane's hardware; the lane's backend package on the `-p` list |
| `idris-ml-tests-multi.ipkg` | `depends = contrib, idris-ml, idris-test`; needs `BACKEND=torch,tape,mlx` | `depends = contrib, idris-ml, idris-ml-tape, idris-ml-torch, idris-ml-mlx, idris-test`; `test-unit-multi-backend` installs the packages instead of forcing `BACKEND` |
| `idris-transformers` and its tests | backend-generic, plus a generated `Test.Config` | unchanged library; test config as for `idris-ml-tests` |
| `idris-ml-notebook` (`import public Ml.HwExecutors`) | build's `builtinExecutors` | depends on `idris-ml-tape` and re-exports `Ml.Executor.Tape`; a notebook that uses torch or mlx imports that backend's module, with its package on the kernel's `-p` list |
| `BUILD_KEY` per backend set | needed because generated modules and the one library differ per set | still needed for `BuildConfig` and `Test.Config`; each library is built once per hardware setting |

### `BuildConfig`, the one generated module left

After the split, `BuildConfig` (and its twin `Test.Config` in the test packages) is the only place a module is still generated from `BACKEND`, `MLX_DEVICE` and `TORCH_DEVICE`. It stays for now:

- **Why it is acceptable.** `idris-ml-examples` and the test packages are not published and never enter the collection, so no package name stands for two APIs. The generated module chooses among packages the build already depends on and adds no API to any of them; it is a lane selector for CI, which runs every example under each of the five lanes from one source tree.
- **How it goes.** Each example takes its cell from a `parameters` block (`parameters {hw : TorchHwDev} {auto b : Backend (Ex hw) (F hw)}`, which an earlier prototype ran on both hardware values of one backend), and one hand-written lane module per backend (`Lane/Tape.idr`, `Lane/Torch.idr`, `Lane/Mlx.idr`, each with a `main` that loads its backend and passes the hardware) is picked by `make` through the source path. The hardware becomes a `--device` flag read at runtime and matched (`case hw of TMps => run {hw = TMps}; …`), so `TORCH_DEVICE` and `MLX_DEVICE` stop being build variables. That is a change to every example's `main`, so it is a follow-up rather than part of this migration.

What breaks for an existing user (v0, so no compatibility shims):

- Every program adds a backend package to `depends`: `idris-ml-tape` for today's default.
- `import Ml.Simple` → `import Ml.Executor.Tape.Simple`, `Ml.Executor.Torch.Simple` (with `Ex TMps` / `F TMps`), … .
- `builtinExecutors` → `Tape.executors tape ++ Torch.executors torch` (whichever the program depends on).
- `TapeBackend`, `TorchBackend` and `MlxBackend` move from `Ml.BackendLib` to `Ml.Executor.Tape.Core`, `Ml.Executor.Torch.Core` and `Ml.Executor.Mlx.Core`, which a program already has in scope through its backend's package.
- `Ml.Config.DefaultExecutor` / `DefaultDType` → `Ex` / `F` from the chosen `Ml.Executor.<Backend>.Simple`.
- A program calls `loadTape` / `loadTorch` / `loadMlx` once per backend and runs that backend's code inside `withTape` / `withTorch` / `withMlx`; without that it does not type-check.
- A program naming `TorchExecutor` or `MlxExecutor` adds `idris-ml-torch` or `idris-ml-mlx` to `depends`.
- A program built outside `make` no longer sets `BACKEND`; each backend library it uses is copied into its `_app` directory (see [the decision](#decided-copying-a-backend-library-for-programs-built-by-pack)).

## Additivity check

| choice | adding a backend package to a program that has `idris-ml` and another backend | additive |
| --- | --- | --- |
| tape as a package, not part of the core | the core is the same for every program; adding `idris-ml-tape` adds tape exactly as adding torch adds torch | yes |
| `Linked` from a load token, for every backend | adds `loadTorch`, `TorchLib` and `withTorch`, the only source of `Linked (TorchExecutor hw)`; every other instance unchanged | yes |
| a guarded load, no backend `C:` declaration | adding a backend adds no startup load, so a program that ran without libtorch still runs; `loadTorch` returns `Nothing` there | yes |
| per-package `executors` lists | adds `Ml.Executor.Torch.executors`; `Tape.executors` unchanged | yes |
| `Ml.Executor.<Backend>.Simple` with the hardware as a parameter | adds `Ml.Executor.Torch.Simple`; `Ml.Executor.Tape.Simple` unchanged (importing both makes `Ex` ambiguous, but only by the program's own choice of imports); adding a hardware value to `TorchHwDev` adds a case to `F` and no module | yes |
| each package owns one module prefix (`Ml.Executor.Torch` for torch, the rest of `Ml` for the core), and puts nothing outside it | adds modules under `Ml.Executor.Torch` only; Idris has one flat module namespace, so a module outside the prefix (a `TorchBackend` tag in core's `Ml.BackendLib`, an `Ml.Simple.Torch` beside another package's `Ml.Simple.Tape`) would leave its name no guide to its package and could collide with another package's | yes, enforced by the module-prefix gate in [step 7](#6-migration) |
| C symbols suffixed in every backend library, exported by version script | adds `*_torch` entries; no tape or core entry is shadowed, since the last-loaded library would win any clash | yes, enforced by `make test-integration-lint-backend-symbols` in CI |
| `libidrisml_torch` linked against `libidrisml` | adds a library; core's library is unchanged | yes |
| per-backend registry and safetensors | adds torch's registry and `param_save_torch`; tape's are untouched | yes |
| no umbrella package | nothing to change when a backend is added | yes |
| BLAS optional in tape, none in the core | the core builds with a C compiler alone, and tape with a C compiler alone; installing a CBLAS adds speed and no API | yes |
| a backend loaded through a `C:` declaration (rejected) | adds a startup load, so a program that ran on a machine without libtorch now stops before `main` there | no |
| a stub torch library when libtorch is absent (rejected) | `Linked (TorchExecutor _)` with no working torch | no |
| tape in the core (rejected) | removing tape, or preferring another backend, changes the core; tape alone needs no token | no |
| `BACKEND` (today) | changes `HwConfig`, `HwExecutors` and `Ml.Config` | no |

## Changes to other documents

`design-decisions.md` is a decision log, so its entries keep their history: the split lands as a new entry, and each entry below gets a line pointing to it rather than a rewrite. `device-availability-gating.md` is a living design doc and is rewritten where it describes the build.

**`docs/develop/device-availability-gating.md`**

| lines | says today | becomes |
| --- | --- | --- |
| 5–11 | `Linked` instances "emitted per build by the generated `HwConfig` module (one per backend in `BACKEND`)"; the tape-build example | instances come from each backend's load token; the example becomes a program without `idris-ml-mlx` in `depends`, where `MlxExecutor` is not in scope |
| 12–15 | Transfer and MlxStreamDemo "live outside the always-compiled examples ipkg" | they depend on the three backend packages |
| 35–45 | `builtinExecutors`, the second generated module and `HWDEVICES_IDR` | per-package `executors` lists, concatenated by the program |
| 47–51 | "On tape … construction never fails"; "torch/mlx C++ can't be compiled in this tape-only environment" | unchanged meaning; reword around packages, and add the load token as the first runtime gate: `loadTorch` returns `Nothing` when the library or libtorch is missing |
| 52–57 | multi-GPU `TCuda n` follow-up names `builtinExecutors` | names `Ml.Executor.Torch.executors` |
| 61 | devices are scoped by backend (`TapeExecutor`, `TorchExecutor d`, …) | unchanged; each type now lives in its backend package |
| 86–90 | linkage is "compiled into this `libidrisml`", known from `BACKEND=torch,mlx` | linkage is the package graph plus the load token: "is `idris-ml-torch` a dependency, and did `loadTorch` succeed" |
| 101–104 | the crux cites the `BuildConfig` precedent | linkage no longer needs a build-time variable; the crux applies to hardware presence only |
| 129–132 | option C: `Linked` "emitted by a generated `HwConfig.idr` from the `BACKEND` list" | supplied by the backend package's `with…` |
| 227–232 | discovery's list "comes from the build's generated `builtinExecutors`" | comes from the packages' `executors` lists |
| 245, 248 | BYO table rows: built-in `Linked` withheld by generated `HwConfig.idr`; discovery from the generated module | built-in and BYO rows become identical |
| 250–253 | "The only built-in-specific magic is the generated module *withholding* `Linked` instances" | removed: there is no built-in-specific mechanism left |
| 257–261 | open question (a) resolved by baking `BACKEND` into `HwConfig.idr` | resolved by the package graph |

**`docs/develop/design-decisions.md`**

| lines | entry | change |
| --- | --- | --- |
| 904–912 | "Three-backend strategy": tape as the default with "Zero external dependencies", `BACKEND=tape\|torch\|mlx`, "All three compile to `libidrisml.dylib` — same name, same API" | pointer: each backend, tape included, is a package with its own library; there is no default backend in the core |
| 1093–1098 | "C-side multi-link": rename so backends link "into one shared library" | pointer: the rename stays, now because all libraries share Chez's foreign-entry pool |
| 1106–1123 | "`BACKEND` as a comma-separated list", the dylib-size table (primary per row), and the follow-ups (one `libidrisml` file name, "Switching primary requires …") | pointer: superseded; no primary |
| 1164 | "The link-time alias machinery … still exists but has no Idris consumers" | already untrue (the aliases were deleted); pointer to the new entry, which also retires the `"primary"` tag |
| 1172–1184 | Machine / Hardware / Backend reshape: `Preset` per "primary `Backend`", `BuildConfig` from `PRIMARY` | pointer: `Ml.Executor.<Backend>.Simple`, with the hardware as a parameter, replaces the library-side cell; `Preset` instances move with their backend |
| 1224 | three-gate model, gate 1: "`HwConfig.idr`, generated per build. The Makefile's `BACKEND=` list determines which `Linked ex` instances exist" | pointer: gate 1 is the package graph and the load token |
| 1547 | wrapped-handle ABI, "Library load timing": `initManagedHandles` loads `libidrisml.dylib` | pointer: core loads through its `C:` declarations at startup, a backend library through the guarded load behind its token |
| 1584 | device-availability entry: instances from "the generated `HwConfig` module", Transfer and MlxStreamDemo outside the examples ipkg | pointer, as for `device-availability-gating.md` |
| 1625–1650 | per-backend-set build cache: `HwConfig.idr`, `HwExecutors.idr`, `Ml/Config.idr` in the key's rationale; tape-primary vs torch-primary dylibs | pointer: those three modules are gone; the key remains for `BuildConfig` and `Test.Config` |
| new entry | "Backends are packages" | the decision, the additive rule, tape as a package, the guarded loader, and a link to this note |
