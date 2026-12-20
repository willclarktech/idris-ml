||| SafeTensors model serialization.
||| Save/load registered parameters to/from .safetensors files.
module Ml.Checkpoint

import Data.Either
import Data.List
import Data.String
import Data.Vect
import System
import System.Clock
import System.Directory
import System.File

import JSON.Parser

import Ml.DataStream
import Ml.Executor
import Ml.Tensor

%default total

-- SafeTensors I/O dispatches per-backend through `UserExecutorTraining ex`:
-- each backend's param/optimizer registry is TU-local, so `{ex}`
-- selects which one is serialized.

----------------------------------------------------------------------
-- Typed save/load surface
----------------------------------------------------------------------

||| Why a load or save failed. The first seven constructors mirror
||| `param_load`'s C return codes (see backend.h); `InsufficientMemory`
||| is tape refusing F64 parameters larger than the memory available,
||| whose estimate the loader prints; `UnknownLoadCode`
||| is the total escape hatch for codes this vocabulary doesn't know
||| yet. `SaveFailed` carries a nonzero `param_save` return code. The
||| `Json*` constructors are raised Idris-side while reading a JSON file
||| (a HuggingFace `config.json`, peft's `adapter_config.json`, the
||| `trainer_state.json` resume sidecar); `JsonUnparseable` carries the
||| parser's error with its origin and line/column bounds.
||| `HiddenNotDivisibleByHeads` is raised while building a model from a
||| `config.json`.
|||
||| A file key missing from the registry is a SKIP, not an error —
||| the warm-start path (backbone via `only`, fresh head) depends on
||| it, so there is deliberately no MissingParam constructor.
public export
data LoadError : Type where
  FileNotFound              : LoadError
  MalformedFile             : LoadError
  DtypeMismatch             : LoadError
  ShapeMismatch             : LoadError
  UnsupportedDtype          : LoadError
  ReadFailed                : LoadError
  InsufficientMemory        : LoadError
  UnknownLoadCode           : (code : Int) -> LoadError
  SaveFailed                : (code : Int) -> LoadError
  JsonUnparseable           : (err : ParseError Void) -> LoadError
  JsonFieldMissing          : (key : String) -> LoadError
  JsonFieldNotNumber        : (key : String) -> LoadError
  JsonFieldNotNat           : (key : String) -> LoadError
  JsonFieldNotString        : (key : String) -> LoadError
  JsonFieldNotStringList    : (key : String) -> LoadError
  JsonRootNotObject         : LoadError
  HiddenNotDivisibleByHeads : (hidden : Nat) -> (numHeads : Nat) -> LoadError

export
Eq LoadError where
  FileNotFound                    == FileNotFound                    = True
  MalformedFile                   == MalformedFile                   = True
  DtypeMismatch                   == DtypeMismatch                   = True
  ShapeMismatch                   == ShapeMismatch                   = True
  UnsupportedDtype                == UnsupportedDtype                = True
  ReadFailed                      == ReadFailed                      = True
  InsufficientMemory              == InsufficientMemory              = True
  UnknownLoadCode a               == UnknownLoadCode b               = a == b
  SaveFailed a                    == SaveFailed b                    = a == b
  JsonUnparseable a               == JsonUnparseable b               = a == b
  JsonFieldMissing a              == JsonFieldMissing b              = a == b
  JsonFieldNotNumber a            == JsonFieldNotNumber b            = a == b
  JsonFieldNotNat a               == JsonFieldNotNat b               = a == b
  JsonFieldNotString a            == JsonFieldNotString b            = a == b
  JsonFieldNotStringList a        == JsonFieldNotStringList b        = a == b
  JsonRootNotObject               == JsonRootNotObject               = True
  HiddenNotDivisibleByHeads h1 n1 == HiddenNotDivisibleByHeads h2 n2 = h1 == h2 && n1 == n2
  _                               == _                               = False

export
Show LoadError where
  show FileNotFound                    = "FileNotFound"
  show MalformedFile                   = "MalformedFile"
  show DtypeMismatch                   = "DtypeMismatch"
  show ShapeMismatch                   = "ShapeMismatch"
  show UnsupportedDtype                = "UnsupportedDtype"
  show ReadFailed                      = "ReadFailed"
  show InsufficientMemory              = "InsufficientMemory: build with TAPE_DTYPE=F32"
  show (UnknownLoadCode code)          = "UnknownLoadCode " ++ show code
  show (SaveFailed code)               = "SaveFailed " ++ show code
  show (JsonUnparseable err)           = "JsonUnparseable " ++ show err
  show (JsonFieldMissing key)          = "JsonFieldMissing " ++ show key
  show (JsonFieldNotNumber key)        = "JsonFieldNotNumber " ++ show key
  show (JsonFieldNotNat key)           = "JsonFieldNotNat " ++ show key
  show (JsonFieldNotString key)        = "JsonFieldNotString " ++ show key
  show (JsonFieldNotStringList key)    = "JsonFieldNotStringList " ++ show key
  show JsonRootNotObject               = "JsonRootNotObject"
  show (HiddenNotDivisibleByHeads h n) = "HiddenNotDivisibleByHeads " ++ show h ++ " " ++ show n

decodeLoadError : Int -> LoadError
decodeLoadError (-1) = FileNotFound
decodeLoadError (-2) = MalformedFile
decodeLoadError (-3) = DtypeMismatch
decodeLoadError (-4) = ShapeMismatch
decodeLoadError (-5) = UnsupportedDtype
decodeLoadError (-6) = ReadFailed
decodeLoadError (-7) = InsufficientMemory
decodeLoadError n    = UnknownLoadCode n

----------------------------------------------------------------------
-- JSON documents
----------------------------------------------------------------------

||| Parse a JSON document read from `path`. The parse error keeps the
||| path as its origin and the line/column bounds of the failure.
export
parseJsonFile : (path : String) -> (contents : String) -> Either LoadError JSON
parseJsonFile path contents = mapFst JsonUnparseable (parseJSON (FileSrc path) contents)

||| Read and parse a JSON file. A missing file is `FileNotFound`, any
||| other read failure `ReadFailed`, and text that is not JSON
||| `JsonUnparseable`.
export
-- Not total: base's `readFile` reads until end of file under `forever` fuel.
covering
readJsonFile : (path : String) -> IO (Either LoadError JSON)
readJsonFile path = do
  Right contents <- readFile path
    | Left FileNotFound => pure (Left FileNotFound)
    | Left _            => pure (Left ReadFailed)
  pure (parseJsonFile path contents)

||| Look up a top-level key of a JSON object. Keys inside nested objects
||| never match. `Right Nothing` when the key is absent.
lookupField : JSON -> (key : String) -> Either LoadError (Maybe JSON)
lookupField (JObject fields) key = Right (lookup key fields)
lookupField _                _   = Left JsonRootNotObject

requireField : JSON -> (key : String) -> Either LoadError JSON
requireField j key = lookupField j key >>= maybe (Left (JsonFieldMissing key)) Right

asNat : (key : String) -> JSON -> Either LoadError Nat
asNat key (JInteger n) = if n >= 0 then Right (integerToNat n) else Left (JsonFieldNotNat key)
asNat key (JDouble _)  = Left (JsonFieldNotNat key)
asNat key _            = Left (JsonFieldNotNumber key)

asDouble : (key : String) -> JSON -> Either LoadError Double
asDouble _   (JInteger n) = Right (cast n)
asDouble _   (JDouble d)  = Right d
asDouble key _            = Left (JsonFieldNotNumber key)

asString : (key : String) -> JSON -> Either LoadError String
asString _   (JString s) = Right s
asString key _           = Left (JsonFieldNotString key)

asStringList : (key : String) -> JSON -> Either LoadError (List String)
asStringList key (JArray xs) = traverse (\x => mapFst (const (JsonFieldNotStringList key)) (asString key x)) xs
asStringList key _           = Left (JsonFieldNotStringList key)

||| A required non-negative integer field of a JSON object, by key.
||| Missing is `JsonFieldMissing key`; a non-number `JsonFieldNotNumber
||| key`; a negative or fractional number `JsonFieldNotNat key`.
export
natField : JSON -> (key : String) -> Either LoadError Nat
natField j key = requireField j key >>= asNat key

||| Like `natField`, but `def` when the key is absent. A present value
||| that is not a non-negative integer is still an error.
export
natFieldOr : JSON -> (key : String) -> (def : Nat) -> Either LoadError Nat
natFieldOr j key def = lookupField j key >>= maybe (Right def) (asNat key)

||| A required number field of a JSON object, by key. Integers widen to
||| `Double`. Missing is `JsonFieldMissing key`; a non-number
||| `JsonFieldNotNumber key`.
export
doubleField : JSON -> (key : String) -> Either LoadError Double
doubleField j key = requireField j key >>= asDouble key

||| A required string field of a JSON object, by key.
export
stringField : JSON -> (key : String) -> Either LoadError String
stringField j key = requireField j key >>= asString key

||| A required array-of-strings field of a JSON object, by key.
export
stringListField : JSON -> (key : String) -> Either LoadError (List String)
stringListField j key = requireField j key >>= asStringList key

||| Load options. Build from `defaultLoadOpts` with record updates.
|||
||| `allowCast = False` (the safe default) errors on any on-disk vs
||| destination dtype difference; `True` reads source bytes in their
||| on-disk width, widens to doubles, and narrows into the
||| destination's storage dtype (F32 -> F64 lossless, F64 -> F32
||| precision loss, both well-defined).
|||
||| `only = Just pfx` loads only the safetensors keys whose name
||| starts with `pfx`, leaving every other in-memory param untouched
||| (warm-start: backbone under "bert.", fresh head elsewhere).
|||
||| `remap = Just f` translates registry names to on-disk keys at load
||| time: each registered param `nm` reads from the file key `f nm`
||| (`f nm = Nothing` skips that param). The symmetric inverse of
||| `saveModelMatchingRenamed`'s transform — use it to read a
||| foreign-named checkpoint (e.g. a peft adapter whose JSON keys are
||| `base_model.model.[...].lora_A.default.weight`) into registry params
||| under idris-ml names, without registering params under the foreign
||| names first. When set it takes precedence over `only` (the
||| transform is the filter). Params whose `f nm` key is absent from
||| the file are skipped, not errored.
public export
record LoadOpts where
  constructor MkLoadOpts
  allowCast : Bool
  only      : Maybe String
  remap     : Maybe (String -> Maybe String)

public export
defaultLoadOpts : LoadOpts
defaultLoadOpts = MkLoadOpts False Nothing Nothing

-- Forward declaration — `collectRenamedNames` is defined in the
-- filtered-save section below; `load`'s remap path reuses the same
-- registry walker, so its type needs to be in scope here.
collectRenamedNames : UserExecutorTraining ex =>
  (transform : String -> Maybe String) -> IO (String, String, Int)

||| Load parameters from a .safetensors file into the existing
||| registry, by name. The load mutates the C-side parameter buffers
||| in place, so subsequent forward passes see the loaded weights with
||| no further refresh needed. File keys missing from the registry are
||| skipped (not an error); per-entry failures don't abort the rest of
||| the load, and the FIRST failure becomes the returned `LoadError`.
export
load : UserExecutorTraining ex =>
       (path : String) -> LoadOpts -> IO (Either LoadError ())
load path opts = do
  let castFlag : Int
      castFlag = if opts.allowCast then 1 else 0
  rc <- case opts.remap of
          Just f  => do
            -- Walk the registry, building (registryName, onDiskKey) pairs
            -- via the same collector the renamed-save side uses. Zero
            -- matches = nothing to load (not an error, unlike save).
            (regNames, diskNames, count) <- collectRenamedNames {ex} f
            if count == 0
              then pure 0
              else primIO (primParamLoadRenamed {ex} path castFlag regNames diskNames count)
          Nothing => case opts.only of
            Nothing  => primIO (primParamLoadWithPolicy {ex} path castFlag)
            Just pfx => primIO (primParamLoadWithPrefix {ex} path castFlag pfx)
  pure (if rc == the Int 0 then Right () else Left (decodeLoadError rc))

||| Save all registered parameters to a .safetensors file — the
||| registry-wide escape hatch. Model-scoped saves arrive with the
||| models-as-records work. A nonzero C return code becomes
||| `Left (SaveFailed rc)`.
export
saveAll : UserExecutorTraining ex => String -> IO (Either LoadError ())
saveAll path = do
  rc <- primIO (primParamSave {ex} path)
  pure (if rc == 0 then Right () else Left (SaveFailed rc))

----------------------------------------------------------------------
-- Filtered save (adapter-only checkpoints)
----------------------------------------------------------------------

-- Join a list of strings with newlines (no trailing newline).
joinNewlines : List String -> String
joinNewlines []        = ""
joinNewlines [x]       = x
joinNewlines (x :: xs) = x ++ "\n" ++ joinNewlines xs

-- Walk the registry and collect names matching the predicate. Order
-- matches registry order (which the C-side preserves on disk via
-- `param_save_by_name`). Returns the matched names as a single
-- newline-joined String + the count — the shape `primParamSaveByName`
-- accepts on the C side.
collectMatchingNames : UserExecutorTraining ex =>
  (String -> Bool) -> IO (String, Int)
collectMatchingNames pred = do
  n <- getParamCount {ex}
  go (cast n) 0 []
  where
    -- `acc` accumulates kept names; we build the joined string at
    -- the end so we don't repeatedly concat-with-newline mid-walk.
    -- `remaining` counts the registry entries left to visit from `i`.
    go : (remaining : Nat) -> Int -> List String -> IO (String, Int)
    go Z _ acc             = pure (joinNewlines (reverse acc), cast (length acc))
    go (S remaining) i acc = do
      nm <- getParamName {ex} i
      let acc' = if pred nm then nm :: acc else acc
      go remaining (i + 1) acc'

||| Save only those registered params whose paramId satisfies
||| `predicate`. The C-side `param_save_by_name` builds a fresh
||| safetensors file containing only the matching tensors; on-disk
||| names are the registry names verbatim (no rename hook here —
||| if you need name remapping, register your params under the
||| target on-disk names directly).
|||
||| The order on disk matches registry order (not the order names
||| would appear if iterated in any other way). Returns False if
||| no params match (empty list is treated as an error by the C
||| layer, matching `saveModel`'s "no params registered" guard).
|||
||| Use case: LoRA adapter-only checkpoints — call
|||
|||     saveModelMatching path (\nm => isSuffixOf "lora_A" nm
|||                                 || isSuffixOf "lora_B" nm)
|||
||| to write a small `.safetensors` (~200KB for bert-tiny + r=8)
||| containing just the trainable A / B matrices while the multi-MB
||| backbone stays untouched on disk.
export
saveModelMatching : UserExecutorTraining ex =>
  (path : String) -> (predicate : String -> Bool) -> IO Bool
saveModelMatching path pred = do
  (names, count) <- collectMatchingNames {ex} pred
  if count == 0
    then pure False
    else do
      rc <- primIO (primParamSaveByName {ex} path names count)
      pure (rc == 0)

||| Convenience wrapper: save only params whose paramId ends with
||| any of the given suffixes. Common LoRA call: `saveModelSuffixes
||| path ["lora_A", "lora_B"]`.
export
saveModelSuffixes : UserExecutorTraining ex =>
  (path : String) -> (suffixes : List String) -> IO Bool
saveModelSuffixes path sfxs =
  saveModelMatching {ex} path (\nm => any (\s => isSuffixOf s nm) sfxs)

-- Walk the registry collecting matching name pairs (registryName, ondiskName).
-- The transform takes a registry name and returns `Just on_disk_name` to
-- include (with rename) or `Nothing` to skip. (Type forward-declared above
-- the `load` definition so the remap path can reuse it.)
collectRenamedNames transform = do
  n <- getParamCount {ex}
  go (cast n) 0 [] []
  where
    -- `remaining` counts the registry entries left to visit from `i`.
    go : (remaining : Nat) -> Int -> List String -> List String -> IO (String, String, Int)
    go Z _ lookups ondisks =
      pure ( joinNewlines (reverse lookups)
           , joinNewlines (reverse ondisks)
           , cast (length lookups))
    go (S remaining) i lookups ondisks = do
      nm <- getParamName {ex} i
      case transform nm of
        Nothing      => go remaining (i + 1) lookups ondisks
        Just renamed => go remaining (i + 1) (nm :: lookups) (renamed :: ondisks)

||| Like `saveModelMatching`, but the per-param transform produces
||| the on-disk name (or `Nothing` to skip). The C-side writer
||| receives both lists in lockstep: registry names for tensor
||| lookup, override names for the JSON header.
|||
||| Use case: peft-compatible LoRA adapter export. The transform
|||
|||     \nm => if endsWithLoraAorB nm
|||              then Just ("base_model.model." ++ nm ++ ".default.weight")
|||              else Nothing
|||
||| picks out the adapters and wraps them in peft's on-disk
||| decorations so the resulting file loads cleanly via
||| `peft.PeftModel.from_pretrained` in Python.
export
saveModelMatchingRenamed : UserExecutorTraining ex =>
  (path : String) -> (transform : String -> Maybe String) -> IO Bool
saveModelMatchingRenamed path transform = do
  (lookups, ondisks, count) <- collectRenamedNames {ex} transform
  if count == 0
    then pure False
    else do
      rc <- primIO (primParamSaveByNameRenamed {ex} path lookups ondisks count)
      pure (rc == 0)

||| Save optimizer state (momentum/velocity buffers) to a .safetensors file.
||| Returns True on success.
export
saveOptimizer : UserExecutorTraining ex => String -> NativeOptimizer ex -> IO Bool
saveOptimizer path opt = do
  rc <- primIO (primOptimizerSave {ex} opt.handle path)
  pure (rc == 0)

||| Load optimizer state from a .safetensors file.
||| Returns True on success.
export
loadOptimizer : UserExecutorTraining ex => String -> NativeOptimizer ex -> IO Bool
loadOptimizer path opt = do
  rc <- primIO (primOptimizerLoad {ex} opt.handle path)
  pure (rc == 0)

----------------------------------------------------------------------
-- Checkpoint policy (training-loop integration)
----------------------------------------------------------------------

-- Resume metadata rides in an HF-Trainer-style `trainer_state.json`
-- sidecar written here in pure Idris (no C change). The safetensors
-- files carry the heavy state (params + optimizer m/v buffers); the
-- sidecar carries only the scalar resume state (epoch + best metric).

||| `best` is written as `null` while no epoch has improved on the
||| initial +infinity: JSON has no literal for a non-finite number.
renderBest : Double -> String
renderBest best = if best == best && best /= 1.0 / 0.0 && best /= -1.0 / 0.0
                    then show best
                    else "null"

||| Write the resume sidecar. Returns True on success.
writeTrainerState : String -> Nat -> Double -> IO Bool
writeTrainerState path ep best = do
  now <- clockTime UTC
  let json = "{\n  \"epoch\": " ++ show ep
          ++ ",\n  \"best\": " ++ renderBest best
          ++ ",\n  \"timestamp\": " ++ show (seconds now)
          ++ "\n}\n"
  res <- writeFile path json
  pure (isRight res)

||| The resume scalars of a parsed sidecar: `(epoch, best)`, with a
||| `null` best read back as +infinity.
trainerStateFields : JSON -> Either LoadError (Nat, Double)
trainerStateFields j = do
  ep   <- natField j "epoch"
  best <- case lookupField j "best" of
            Right (Just JNull) => Right (1.0 / 0.0)
            _                  => doubleField j "best"
  pure (ep, best)

||| Read the resume sidecar. `Right Nothing` when the file is absent (a
||| fresh start); an unreadable or malformed file is an error.
-- Not total: calls `readJsonFile`, which reads through base's `readFile`
-- until end of file under `forever` fuel.
export
covering
readTrainerState : String -> IO (Either LoadError (Maybe (Nat, Double)))
readTrainerState path = do
  Right j <- readJsonFile path
    | Left FileNotFound => pure (Right Nothing)
    | Left err          => pure (Left err)
  pure (Just <$> trainerStateFields j)

||| Policy describing how the training loop persists and restores state.
||| Built by `fileCheckpoint`. The training loop (`fit`) consults the
||| policy after each epoch (periodic + keep-best) and once before the
||| loop (resume).
|||
||| `monitor` selects the scalar to keep-best on (lower is better);
||| `Nothing` tracks the per-epoch training loss the loop already has.
||| It's an `IO Double` (not `model -> IO Double`) so the policy stays
||| free of the model type — an override closes over its own eval state,
||| the same idiom the `metrics` callback uses.
||| `saveState prefix epoch best` writes the model + optimizer + sidecar
||| under `<prefix>.*`; `loadState prefix` restores them and returns the
||| `(resumeEpoch, bestMetric)` from the sidecar, `Right Nothing` for a
||| fresh start, or the error that makes the sidecar unreadable.
public export
record CheckpointPolicy where
  constructor MkCheckpointPolicy
  dir       : String
  everyN    : Nat
  keepBest  : Bool
  monitor   : Maybe (IO Double)
  saveState : String -> Nat -> Double -> IO Bool
  loadState : String -> IO (Either LoadError (Maybe (Nat, Double)))

saveCheckpointFiles : UserExecutorTraining ex => NativeOptimizer ex -> String -> String -> Nat -> Double -> IO Bool
saveCheckpointFiles opt dir pfx ep best = do
  _   <- createDir dir
  ok1 <- isRight <$> saveAll {ex} (pfx ++ ".model.safetensors")
  ok2 <- saveOptimizer {ex} (pfx ++ ".opt.safetensors") opt
  ok3 <- writeTrainerState (pfx ++ ".trainer_state.json") ep best
  pure (ok1 && ok2 && ok3)

-- Not total: calls `readTrainerState`.
covering
loadCheckpointFiles : UserExecutorTraining ex =>
  NativeOptimizer ex -> String -> IO (Either LoadError (Maybe (Nat, Double)))
loadCheckpointFiles opt pfx = do
  Right (Just epBest) <- readTrainerState (pfx ++ ".trainer_state.json")
    | other => pure other
  _ <- load {ex} (pfx ++ ".model.safetensors") defaultLoadOpts
  _ <- loadOptimizer {ex} (pfx ++ ".opt.safetensors") opt
  pure (Right (Just epBest))

||| Build a file-backed checkpoint policy. The param registry is global,
||| so saving needs only the optimizer handle (not the model value).
||| Periodic saves use the `<dir>/last` prefix; keep-best uses
||| `<dir>/best` — so a periodic save never clobbers the best one.
||| Override `monitor` via record update to keep-best on a val metric.
export
-- Not total: calls `loadCheckpointFiles`.
covering
fileCheckpoint : UserExecutorTraining ex =>
  (dir : String) -> (everyN : Nat) -> (keepBest : Bool) ->
  NativeOptimizer ex -> CheckpointPolicy
fileCheckpoint dir everyN keepBest opt =
  MkCheckpointPolicy dir everyN keepBest Nothing
    (saveCheckpointFiles opt dir)
    (loadCheckpointFiles opt)

----------------------------------------------------------------------
-- Init-manifest dump (alignment tooling)
----------------------------------------------------------------------

||| If `IDRISML_DUMP_INIT` names a path, write every registered parameter to
||| it as safetensors and exit. Call it straight after model construction:
||| the file then holds the model's *initial* state, which
||| `scripts/check-init-manifest.py` diffs against the paired reference's
||| `state_dict` to compare shapes and init moments.
|||
||| An env var rather than a flag so it costs one line per example and no
||| CLI surface. Exiting rather than returning keeps the dump honest — a run
||| that continued to train could report a manifest taken after the first
||| optimizer step.
|||
||| Names are the registry's, which follow the PyTorch `state_dict`
||| convention but are scope-derived (`conv2d_0.weight`), so they do not
||| match the reference's hand-chosen attribute names (`conv1.weight`). The
||| gate compares the ordered shape/moment sequence and reports names for
||| diagnosis only.
export
maybeDumpInit : UserExecutorTraining ex => IO ()
maybeDumpInit = do
  Just path <- getEnv "IDRISML_DUMP_INIT"
    | Nothing => pure ()
  Right () <- saveAll {ex} path
    | Left err => do putStrLn ("IDRISML_DUMP_INIT: save failed: " ++ show err)
                     exitFailure
  putStrLn ("IDRISML_DUMP_INIT: wrote " ++ path)
  exitSuccess

----------------------------------------------------------------------
-- Data-manifest dump (alignment tooling)
----------------------------------------------------------------------

-- Flat moments of a tensor, read through the backend-agnostic `primItem1d`
-- (a flat reader on all three backends — see each `core/lifecycle/item1d`).
tensorMoments : {0 ex : Executor} -> UserExecutorCore ex =>
                AnyPtr -> Nat -> (Double, Double, Double, Double, Double)
tensorMoments ptr n =
  let xs   = [ primItem1d {ex} ptr (cast i) | i <- [the Nat 0 .. n `minus` 1] ]
      cnt  = cast {to=Double} n
      mean = sum xs / cnt
      var  = sum [ (x - mean) * (x - mean) | x <- xs ] / cnt
      -- Lag-1 difference std. Batch-level mean/std barely move when iid noise
      -- is added to a structured signal (N(0, 0.1) on a waveform of std 0.82
      -- shifts the std by 0.7%), but the successive difference does: it is
      -- small for a smooth signal and inflated by sqrt(2)*sigma by the noise.
      ds   = zipWith (-) (drop 1 xs) xs
      dcnt = max 1.0 (cast {to=Double} (n `minus` 1))
      dmu  = sum ds / dcnt
      dvar = sum [ (d - dmu) * (d - dmu) | d <- ds ] / dcnt
  in (mean, sqrt var, sqrt dvar, foldl min (head' xs) xs, foldl max (head' xs) xs)
  where
    head' : List Double -> Double
    head' (x :: _) = x
    head' []       = 0.0

||| The names the oracle batch travels under. Double-underscored so they
||| cannot collide with a layer's scope-derived parameter name.
export
oracleInputName : String
oracleInputName = "__oracle.input"

export
oracleTargetName : String
oracleTargetName = "__oracle.target"

||| If `IDRISML_DUMP_DATA` is set, pull one batch from `stream`, print the
||| moments of its input and target tensors, and exit.
|||
||| The data generators are the one part of a paired example that no other
||| gate looks at: `Example.SeqClassify` generated noise-free waveforms while
||| its reference added N(0, 0.1) per timestep, so the two sides trained on
||| different difficulties for months with every init and metric check
||| passing. Values cannot be compared (the RNGs differ), so this reports
||| shape and moments, which is what distinguishes those two distributions.
export
maybeDumpBatch : {0 ex : Executor} -> UserExecutorTraining ex =>
                 {rankX, rankY : Nat} ->
                 {dimsX : Vect rankX Nat} -> {dimsY : Vect rankY Nat} ->
                 {0 dt : DType} -> {0 g : GradMode} ->
                 DataStream (Tensor dimsX ex dt g, Tensor dimsY ex dt g) -> IO ()
maybeDumpBatch stream = do
  Just _ <- getEnv "IDRISML_DUMP_DATA"
    | Nothing => pure ()
  (x, y) <- stream.next
  report "input"  (foldl (*) 1 dimsX) dimsX x.tensorPtr
  report "target" (foldl (*) 1 dimsY) dimsY y.tensorPtr
  exitSuccess
  where
    report : String -> Nat -> Vect r Nat -> AnyPtr -> IO ()
    report tag n dims ptr =
      let (mean, sd, d1, lo, hi) = tensorMoments {ex} ptr n
      in putStrLn ("DATA_MANIFEST\t" ++ tag ++ "\t" ++ show (toList dims) ++ "\t"
                   ++ show mean ++ "\t" ++ show sd ++ "\t" ++ show d1 ++ "\t"
                   ++ show lo ++ "\t" ++ show hi)

||| The general oracle load: if `IDRISML_ORACLE_LOAD` names a path, overwrite
||| every registered parameter from it and fill each named tensor in place,
||| returning True.
|||
||| The fixture travels reference -> Idris. The reference runs its own code
||| path unmodified, writes what it started from and every random value it
||| drew, and this side replays that instead of generating its own. The
||| alternative — Idris dumping and the reference replaying — makes the ground
||| truth consume the implementation's output, and inverts the order examples
||| are actually authored in.
|||
||| The file is keyed by *this* side's registry names (the reference translates
||| when it writes), so `load` needs no remap. Names in `named` carry the
||| `__oracle.` prefix so they cannot collide with a layer's scope-derived
||| parameter name; they are registered as buffers, which `load` fills and the
||| optimizer skips.
|||
||| The tensors passed in must already have the right shape — `load` writes
||| into the existing C buffers and rejects a size mismatch. Passing the ones
||| the example just generated is the intended use: same shape by
||| construction, and they keep their own values when the oracle is inactive.
||| Call after the model is built; the registry is empty until `runInit`
||| populates it.
export
maybeLoadOracleTensors : {0 ex : Executor} -> UserExecutorTraining ex =>
                         List (String, AnyPtr) -> IO Bool
maybeLoadOracleTensors named = do
  Just path <- getEnv "IDRISML_ORACLE_LOAD"
    | Nothing => pure False
  ok <- registerAll named
  when (not ok) $
    putStrLn "IDRISML_ORACLE_LOAD: buffer registration returned null"
  Right () <- load {ex} path defaultLoadOpts
    | Left err => do putStrLn ("IDRISML_ORACLE_LOAD: load failed: " ++ show err)
                     exitFailure
  putStrLn ("IDRISML_ORACLE_LOAD: read " ++ path)
  pure True
  where
    registerAll : List (String, AnyPtr) -> IO Bool
    registerAll []               = pure True
    registerAll ((k, p) :: rest) = do
      -- `ioRerun`, not a bare call: these are pure-typed FFIs with a side
      -- effect, and the compiler reorders or drops those across sibling
      -- bindings (docs/develop/gotchas.md). Threading the returned handles
      -- through `<-` pins the ordering.
      r    <- ioRerun (\_ => primParamRegisterBuffer {ex} k p)
      rest <- registerAll rest
      pure (prim__nullAnyPtr r == 0 && rest)

||| The weights-only oracle load, for examples whose training data is generated
||| identically on both sides (the RNN family's fixed pattern sequences): only
||| the parameters have to travel.
export
maybeLoadOracle : UserExecutorTraining ex => IO Bool
maybeLoadOracle = maybeLoadOracleTensors {ex} []

||| Swap `stream` for one yielding the reference's batch when the oracle is
||| active, and load its weights at the same time. Returns `stream` unchanged
||| otherwise, having consumed nothing from it.
|||
||| The batch-carrying counterpart of `maybeLoadOracle`, for examples whose
||| data is drawn from an RNG and so cannot be regenerated on this side.
export
oracleBatchStream : {0 ex : Executor} -> UserExecutorTraining ex =>
                    {rankX, rankY : Nat} ->
                    {dimsX : Vect rankX Nat} -> {dimsY : Vect rankY Nat} ->
                    {0 dt : DType} -> {0 g : GradMode} ->
                    DataStream (Tensor dimsX ex dt g, Tensor dimsY ex dt g) ->
                    IO (DataStream (Tensor dimsX ex dt g, Tensor dimsY ex dt g))
oracleBatchStream stream = do
  Just _ <- getEnv "IDRISML_ORACLE_LOAD"
    | Nothing => pure stream
  -- Pull one batch purely for its shape; `load` then overwrites its contents
  -- with the reference's. Only reached in oracle mode, so a stream whose
  -- position matters is not disturbed on a normal run.
  (x, y) <- stream.next
  _ <- maybeLoadOracleTensors {ex}
         [(oracleInputName, x.tensorPtr), (oracleTargetName, y.tensorPtr)]
  pure (generate (pure (x, y)))

||| If `IDRISML_ONE_STEP` names a path, write every registered parameter to it
||| and exit. `Ml.Fit.fit` calls this at the top of epoch 1, i.e. after exactly
||| one epoch of training has run.
|||
||| The forward/backward oracle: start both sides from identical weights on an
||| identical batch, take one step, and the updated parameters must agree to
||| numerical tolerance. That is the only check that sees forward semantics,
||| gradient semantics and the optimizer at once — the class of divergence that
||| shape and moment comparisons cannot reach (dropout left on at inference,
||| a double log-softmax, a sum where the reference means).
export
maybeDumpAfterStep : UserExecutorTraining ex => IO ()
maybeDumpAfterStep = do
  Just path <- getEnv "IDRISML_ONE_STEP"
    | Nothing => pure ()
  Right () <- saveAll {ex} path
    | Left err => do putStrLn ("IDRISML_ONE_STEP: save failed: " ++ show err)
                     exitFailure
  putStrLn ("IDRISML_ONE_STEP: wrote " ++ path)
  exitSuccess
