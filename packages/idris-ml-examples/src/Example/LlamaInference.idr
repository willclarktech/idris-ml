||| LlamaInference — load `unsloth/Llama-3.2-1B` (base; a public
||| mirror of `meta-llama/Llama-3.2-1B`'s weights, no `HF_TOKEN`) and run
||| Llama through the typed-tensor / type-safe-dependent-shape stack.
|||
||| The model is loaded with `Transformers.Llama.fromPretrained`: it reads
||| `<dir>/config.json` for the dims (GQA head counts, `rope_theta`,
||| `rms_norm_eps`), builds the model at the file's shapes, and fills
||| params from `model.safetensors`. The returned `(cfg ** model)` ties
||| the model's type to the file — nothing about Llama-3.2-1B is
||| hardcoded; `cfg.ropeBase` / `cfg.rmsNormEps` drive the RoPE tables +
||| RmsNorm eps below. (The model is built `NoGrad` — pure inference, so
||| no tape and no grad buffers; the RoPE tables are grad-mode-free
||| non-learnable constants — `RoPETables` carries no `g` index —
||| independent of the model's grad mode.)
|||
||| Four modes (all share the cache-aware decode path —
||| `genLoopCached`; the no-cache `genLoop` was dropped 2026-06-04
||| since it was correctness-equivalent and doubled Chez
||| elaboration cost):
|||
|||   --dump-final-hidden     CI gate. Fixed prompt [a few tokens].
|||                           Forward once. Print the last-position
|||                           hidden state to stdout, one float per
|||                           line. Comparator in
|||                           scripts/compare_inference.py.
|||
|||   --dump-tokens           CI gate (multi-step). Tokenize the
|||                           prompt (matches the default mode's path),
|||                           greedy-decode --num-tokens, print each
|||                           token id (Nat) one per line. Oracle is
|||                           `save_oracle_llama_generate.py` running
|||                           HF's `model.generate(do_sample=False,
|||                           use_cache=True)` on the same prompt;
|||                           comparator asserts exact sequence
|||                           match.
|||
|||   --prompt-ids <a,b,...>  Greedy-decode --num-tokens (default 8)
|||                           from these token ids, without the
|||                           tokenizer, and print every token id.
|||                           The decode `make profile-hfllama-decode`
|||                           measures.
|||
|||   (default)               User-facing demo. Reads --prompt (default
|||                           "The capital of France is") and
|||                           --num-tokens (default 8). Tokenize via
|||                           the Tokenizer subprocess, greedy-decode N
|||                           tokens, detokenize, print.
|||
||| `--model-dir <dir>` loads the model from another HF checkpoint
||| directory (default `models/unsloth/Llama-3.2-1B`); the tokenizer
||| still comes from `unsloth/Llama-3.2-1B`.
|||
||| Pre-requisites (CI handles these via the make targets):
|||   - `models/unsloth/Llama-3.2-1B/{config.json,model.safetensors}`
|||     — fetch with
|||         bash packages/idris-transformers/scripts/hf-download.sh unsloth/Llama-3.2-1B
|||     (public mirror; no `HF_TOKEN` required).
|||   - Python `transformers` available via the pytorch venv (for the
|||     Tokenizer subprocess).
module Example.LlamaInference

import Data.Fin
import Data.List
import Data.List1
import Data.String
import Data.Vect
import System
import System.Clock
import System.File

import Example.LlamaCacheGen
import Ml.Array
import Ml.Checkpoint
import Ml.Executor
import Ml.Nn.RoPE
import Ml.Tensor
import Ml.Util
import Transformers.Llama
import Transformers.Tokenizer

import BuildConfig
import Example.Common.InferenceHelper

----------------------------------------------------------------------
-- Model location (dims come from the file, not from here)
----------------------------------------------------------------------

ModelRepo : String
ModelRepo = "unsloth/Llama-3.2-1B"

modelDir : String
modelDir = "models/" ++ ModelRepo

----------------------------------------------------------------------
-- --dump-final-hidden mode
----------------------------------------------------------------------

runDumpHidden : Linked ExampleExecutor => (cfg : LlamaConfig)
             -> LlamaModel cfg ExampleExecutor ExampleDType NoGrad
             -> RoPETables MaxPos (headDim cfg) ExampleExecutor ExampleDType
             -> IO ()
runDumpHidden cfg model tables = do
  -- Fixed input: BPE("Hello") = [9906] in Llama 3 vocab.
  let inputIds = retypeGrad (mkIds (the (Vect 1 Double) [9906.0]))
  out <- hfLlamaForward {ex=ExampleExecutor} {dt=ExampleDType}
                        {seq          = 1}
                        {vocab        = vocabSize cfg}
                        {hidden       = hidden cfg}
                        {numLayers    = numLayers cfg}
                        {numHeads     = numHeads cfg}
                        {numKvHeads   = numKvHeads cfg}
                        {headDim      = headDim cfg}
                        {intermediate = intermediate cfg}
                        {maxPos       = MaxPos}
                        (rmsNormEps cfg) model tables inputIds
  lastRow <- trowSelect out 0
  printRow (cast {to=Int} (hidden cfg)) 0 lastRow.tensorPtr

----------------------------------------------------------------------
-- Default mode: greedy generation demo
----------------------------------------------------------------------

runGenerate : Linked ExampleExecutor => (cfg : LlamaConfig)
           -> Tokenizer (vocabSize cfg)
           -> LlamaModel cfg ExampleExecutor ExampleDType NoGrad
           -> RoPETables MaxPos (headDim cfg) ExampleExecutor ExampleDType
           -> (prompt : String) -> (numTokens : Nat) -> IO ()
runGenerate cfg tok model tables prompt numTokens = do
  Right (promptLen ** promptIds) <- tokenize tok prompt
    | Left err => putStrLn ("ERR: tokenize: " ++ show err)
  putStrLn ""
  putStrLn "Llama 3.2 1B greedy generation"
  putStrLn "=============================="
  putStrLn ""
  putStrLn ("Prompt:    " ++ prompt)
  putStrLn ("Tokens in: " ++ show promptLen ++ ", generating: " ++ show numTokens)
  putStrLn ""
  let promptList = toList promptIds
  finalList <- genLoopCached cfg model tables promptList numTokens
  Right text <- detokenize tok (fromList finalList)
    | Left err => putStrLn ("ERR: detokenize: " ++ show err)
  putStrLn ("Output:    " ++ text)

----------------------------------------------------------------------
-- --dump-tokens mode (multi-step generation CI gate)
----------------------------------------------------------------------

||| Greedy decode the same prompt the user-facing demo uses, then
||| dump every output token id (prompt + generated) one Nat per line
||| to stdout. The Python oracle (`save_oracle_llama_generate.py`)
||| runs HF `model.generate(do_sample=False, use_cache=True)` on the
||| same prompt; the comparator asserts exact match.
runDumpTokens : Linked ExampleExecutor => (cfg : LlamaConfig)
             -> Tokenizer (vocabSize cfg)
             -> LlamaModel cfg ExampleExecutor ExampleDType NoGrad
             -> RoPETables MaxPos (headDim cfg) ExampleExecutor ExampleDType
             -> (prompt : String) -> (numTokens : Nat) -> IO ()
runDumpTokens cfg tok model tables prompt numTokens = do
  Right (_ ** promptIds) <- tokenize tok prompt
    | Left err => do
        putStrLn ("ERR: tokenize: " ++ show err)
        exitFailure
  let promptList = toList promptIds
  finalList <- genLoopCached cfg model tables promptList numTokens
  traverse_ (putStrLn . show . finToNat) finalList

----------------------------------------------------------------------
-- --prompt-ids mode (the decode the profile target measures)
----------------------------------------------------------------------

||| Greedy-decode from comma-separated token ids, skipping the
||| tokenizer, and print every output token id one per line.
runDecodeIds : Linked ExampleExecutor => (cfg : LlamaConfig)
            -> LlamaModel cfg ExampleExecutor ExampleDType NoGrad
            -> RoPETables MaxPos (headDim cfg) ExampleExecutor ExampleDType
            -> (idsArg : String) -> (numTokens : Nat) -> IO ()
runDecodeIds cfg model tables idsArg numTokens =
  case traverse parseId (forget (split (== ',') idsArg)) of
    Nothing => do
      putStrLn ("ERR: --prompt-ids " ++ idsArg
                ++ ": expected comma-separated token ids below the vocabulary size "
                ++ show (vocabSize cfg))
      exitFailure
    Just promptList => do
      finalList <- genLoopCached cfg model tables promptList numTokens
      traverse_ (putStrLn . show . finToNat) finalList
  where
    parseId : String -> Maybe (Fin (vocabSize cfg))
    parseId str = parsePositive {a=Nat} (trim str) >>= \n => natToFin n (vocabSize cfg)

----------------------------------------------------------------------
-- main
----------------------------------------------------------------------

||| The value after `flag` in argv, if any.
extractOption : (flag : String) -> List String -> Maybe String
extractOption flag (f :: v :: rest) = if f == flag then Just v else extractOption flag (v :: rest)
extractOption _ _                   = Nothing

buildTables : Linked ExampleExecutor => Clock Monotonic -> (cfg : LlamaConfig)
           -> IO (RoPETables MaxPos (headDim cfg) ExampleExecutor ExampleDType)
buildTables t0 cfg = do
  -- Built once, reused across all forward passes / decode steps.
  -- headDim + ropeBase come from the loaded config.
  putStrLn "[stage] buildLlamaRoPETables — precomputing cos/sin tables..."
  tables <- buildLlamaRoPETables {ex=ExampleExecutor} {dt=ExampleDType}
                                  {maxPos  = MaxPos}
                                  {headDim = headDim cfg}
                                  (ropeBase cfg) llama32_1B_RopeScaling
  stageStamp "buildLlamaRoPETables ok" t0
  pure tables

||| Every mode but --prompt-ids: probe the tokenizer, then run the mode.
runWithTokenizer : Linked ExampleExecutor => Clock Monotonic -> List String -> (dumpHidden, dumpTokens : Bool)
                -> (cfg : LlamaConfig)
                -> LlamaModel cfg ExampleExecutor ExampleDType NoGrad
                -> IO ()
runWithTokenizer t0 args dumpHidden dumpTokens cfg model = do
  -- Probe the tokenizer (~1s subprocess). dump-hidden mode doesn't
  -- strictly need it, but probing keeps the failure semantics uniform.
  tokR <- mkTokenizer ModelRepo (vocabSize cfg)
  case tokR of
    Left err =>
      if not dumpHidden
        then do
          putStrLn ("ERR: mkTokenizer failed: " ++ show err)
          putStrLn ("     Likely missing tokenizer files at models/" ++ ModelRepo ++ "/")
          putStrLn ("     Run: bash packages/idris-transformers/scripts/hf-download.sh " ++ ModelRepo)
          exitFailure
        else
          putStrLn ("WARN: mkTokenizer failed (continuing — dump-hidden doesn't need it): "
                    ++ show err)
    Right _ => pure ()
  stageStamp "tokenizer probe ok" t0

  tables <- buildTables t0 cfg

  if dumpHidden
    then do
      putStrLn "[stage] forward (dump-hidden mode) — single forward pass..."
      runDumpHidden cfg model tables
      stageStamp "dump-hidden done" t0
      pure ()
    else case tokR of
      -- Unreachable in practice: dumpHidden=False + Left would have
      -- exitFailure'd at the tokenizer probe. Idris's type checker
      -- doesn't know that, so we handle Left defensively.
      Left err  => do
        putStrLn ("ERR: mkTokenizer (post-probe inconsistency): " ++ show err)
        exitFailure
      Right tok =>
        if dumpTokens
          then do
            putStrLn "[stage] runDumpTokens — greedy decode + dump token ids..."
            runDumpTokens cfg tok model tables
                          (extractPrompt "The capital of France is" args)
                          (extractNumTokens 4 args)
            stageStamp "runDumpTokens done" t0
            _ <- drainManagedHandles
            forceMajorGc
            _ <- drainManagedHandles
            stageStamp "drain + GC done" t0
            releaseAllPersistent {ex=ExampleExecutor}
            stageStamp "releaseAllPersistent done" t0
            pure ()
          else do
            putStrLn "[stage] runGenerate — greedy decode loop..."
            let numTokens = extractNumTokens 8 args
            benchT0 <- clockTime Monotonic
            runGenerate cfg tok model tables (extractPrompt "The capital of France is" args) numTokens
            benchT1 <- clockTime Monotonic
            stageStamp "runGenerate done" t0
            let benchMs =
                  let s  = cast {to=Double} (seconds benchT1 - seconds benchT0)
                      ns = cast {to=Double} (nanoseconds benchT1 - nanoseconds benchT0)
                  in s * 1000.0 + ns / 1000000.0
            putStrLn ""
            putStrLn ("PERF_GENERATE_TOKENS=" ++ show numTokens)
            putStrLn ("PERF_GENERATE_WALL_MS=" ++ show benchMs)
            releaseAllPersistent {ex=ExampleExecutor}
            stageStamp "releaseAllPersistent done" t0
            pure ()

runExample : Linked ExampleExecutor => IO ()
runExample = do
  requireMachine {m = ChosenMachine}
  args <- getArgs
  let dumpHidden = elem "--dump-final-hidden" args
  let dumpTokens = elem "--dump-tokens" args
  let dir        = fromMaybe modelDir (extractOption "--model-dir" args)
  t0 <- clockTime Monotonic

  -- Load the full Llama 3.2 1B state straight from the HF checkpoint
  -- dir: fromPretrained reads config.json for the dims, builds the
  -- model (146 params, ~1.2B values), and fills them from
  -- model.safetensors (~2.5 GB BF16, cast-on-load to F32/F64). Tape
  -- (F64-only) doesn't fit in 16 GB; the example targets F32 backends.
  putStrLn "[stage] fromPretrained — reading config.json + 146-param state (~2.5 GB BF16)..."
  Right (cfg ** model) <- fromPretrained {ex=ExampleExecutor} {dt=ExampleDType} {g=NoGrad} dir
    | Left err => do
        putStrLn ("ERR: fromPretrained " ++ dir ++ ": " ++ show err)
        exitFailure
  stageStamp "fromPretrained ok" t0

  case extractOption "--prompt-ids" args of
    Just idsArg => do
      tables <- buildTables t0 cfg
      putStrLn "[stage] runDecodeIds — greedy decode from token ids..."
      runDecodeIds cfg model tables idsArg (extractNumTokens 8 args)
      stageStamp "runDecodeIds done" t0
      releaseAllPersistent {ex=ExampleExecutor}
    Nothing => runWithTokenizer t0 args dumpHidden dumpTokens cfg model

main : IO ()
main = withExampleBackend runExample
