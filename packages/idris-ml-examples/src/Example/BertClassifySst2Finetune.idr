||| BertClassifySst2Finetune — fine-tune a pretrained
||| `google/bert_uncased_L-2_H-128_A-2` backbone on a slice of the
||| GLUE SST-2 binary-sentiment classification task.
|||
||| Layered on RT1 (attention mask) + RT2 (HfDataset TSV loader). The
||| synthetic FT3 example demonstrates the from-scratch fine-tuning
||| code path; this one demonstrates the real-text path:
|||
|||   1. Backbone init at HF-canonical names; classifier head fresh-init
|||   2. `loadModelPrefix "models/.../model.safetensors" "bert."` warm-
|||      starts the backbone (head stays at its random init)
|||   3. Real SST-2 examples (variable length) padded to a fixed seqLen
|||      with an attention mask threading through `hfBertSeqClassify
|||      Forward`
|||   4. Standard cross-entropy + AdamW
|||
||| Pre-run: tokenized SST-2 train + validation must exist under
||| `data/hf-datasets/glue-sst2/{train,validation}.tsv`. The Makefile
||| target `data-sst2` invokes `scripts/hf-download-dataset.sh` for
||| both splits. Without those files the example exits non-zero with
||| a clear message rather than training on empty data.
module Example.BertClassifySst2Finetune

import Control.Linear.LIO
import Data.Linear.Notation
import Data.List
import Data.String
import Data.Vect
import System

import Example.Common.CheckpointSizes
import Ml.Array
import Ml.Checkpoint
import Ml.Compat.Random
import Ml.Executor
import Ml.Optimizer
import Ml.Tensor
import Ml.Train
import Ml.Train.Freeze
import Ml.Util
import Transformers.Bert
import Transformers.BertForClassification
import Transformers.Dataset

import BuildConfig

----------------------------------------------------------------------
-- Config (matches google/bert_uncased_L-2_H-128_A-2)
----------------------------------------------------------------------

Vocab : Nat
Vocab = BertTinyVocab

Hidden : Nat
Hidden = 128

NumLayers : Nat
NumLayers = 2

NumHeads : Nat
NumHeads = 2

HeadDim : Nat
HeadDim = 64

Intermediate : Nat
Intermediate = 512

MaxPos : Nat
MaxPos = 512

TypeVocab : Nat
TypeVocab = 2

-- 2-class binary sentiment.
NumClasses : Nat
NumClasses = 2

-- Most SST-2 sentences fit in 32 WordPiece tokens (p95 ≈ 25). Pad/
-- truncate to this fixed length so the type-level seqLen is constant.
SeqLen : Nat
SeqLen = 32

-- BERT pad-token-id (canonical: 0 = [PAD]).
PadId : Nat
PadId = 0

record Config where
  constructor MkConfig
  lr             : Double
  epochs         : Nat
  seed           : Bits64
  freezeBackbone : Bool
  maxTrain       : Nat   -- subset of train examples to use (0 = use all)
  batchSize      : Nat
  maxDev         : Nat   -- subset of dev examples for held-out eval (0 = all)

defaultConfig : Config
-- lr=2e-5 matches HF's bert-base SST-2 tutorial; epochs=3 same.
defaultConfig = MkConfig 2.0e-5 3 42 False 256 8 256

boolFlag : String -> Bool
boolFlag v = v == "1" || v == "true" || v == "True" || v == "yes"

specs : List (ArgSpec Config)
specs = [ Arg "--lr"               (\v, c => { lr := cast v } c)
        , Arg "--epochs"           (\v, c => { epochs := castNat v } c)
        , Arg "--seed"             (\v, c => { seed := castBits64 v } c)
        , Arg "--freeze-backbone"  (\v, c => { freezeBackbone := boolFlag v } c)
        , Arg "--max-train"        (\v, c => { maxTrain := castNat v } c)
        , Arg "--batch-size"       (\v, c => { batchSize := castNat v } c)
        , Arg "--max-dev"          (\v, c => { maxDev := castNat v } c)
        ]

----------------------------------------------------------------------
-- Paths
----------------------------------------------------------------------

trainTsvPath : String
trainTsvPath = "data/hf-datasets/glue-sst2/train.tsv"

devTsvPath : String
devTsvPath = "data/hf-datasets/glue-sst2/validation.tsv"

ckptPath : String
ckptPath = "models/google/bert_uncased_L-2_H-128_A-2/model.safetensors"

----------------------------------------------------------------------
-- Model + helpers
----------------------------------------------------------------------

Model : Type
Model = BertForSequenceClassificationState
          Vocab Hidden NumLayers Intermediate MaxPos TypeVocab NumClasses
          ExampleExecutor ExampleDType WithGrad

PaddedExample : Type
PaddedExample = (Vect SeqLen Nat, Vect SeqLen Double, Nat)

-- arange(SeqLen) as a Vect of Doubles.
arangeSeqLen : Vect SeqLen Double
arangeSeqLen = build SeqLen
  where
    build : (k : Nat) -> Vect k Double
    build Z     = []
    build (S k) =
      let here = cast {to=Double} (cast {to=Integer} (minus SeqLen (S k)))
      in here :: build k

posVect : Vect SeqLen Double
posVect = arangeSeqLen

typeVect : Vect SeqLen Double
typeVect = replicate SeqLen 0.0

mkIdsTensor : Linked ExampleExecutor => Vect SeqLen Double -> IO (Tensor [SeqLen] ExampleExecutor ExampleDType WithGrad)
mkIdsTensor xs = ioRerun (\_ =>
  let raw = bulkToTensor {ex=ExampleExecutor} {dt=ExampleDType}
                         (VArray (map SArray xs))
  in tinput1d {n=SeqLen} raw)

-- Build the [SeqLen, SeqLen] attention-mask tensor from a 1D position
-- mask via toAttentionMask2d. Uses tparam2d as the available 2D
-- constructor; the param registry dedupes by name on repeated calls.
mkMaskTensor : Linked ExampleExecutor => Vect SeqLen Double
            -> IO (Tensor [SeqLen, SeqLen] ExampleExecutor ExampleDType WithGrad)
mkMaskTensor posMask = do
  let flat  = toAttentionMask2d {seqLen=SeqLen} posMask
  let nElts = cast {to=Int} (SeqLen * SeqLen)
      buf  = prim__allocDoubles nElts
      buf' = fillBuf buf 0 (toList flat)
  tparam2d {ex=ExampleExecutor} {dt=ExampleDType} {o=SeqLen} {i=SeqLen}
           "sst2.attn_mask" buf'
  where
    fillBuf : AnyPtr -> Int -> List Double -> AnyPtr
    fillBuf b _ []            = b
    fillBuf b off (v :: rest) =
      let b' = prim__setDouble b off v
      in fillBuf b' (off + 1) rest

-- One-hot Tensor [NumClasses] from a class label.
oneHotTensor : Linked ExampleExecutor => Nat -> IO (Tensor [NumClasses] ExampleExecutor ExampleDType WithGrad)
oneHotTensor lbl = ioRerun (\_ =>
  let oneHot : Vect NumClasses Double
      oneHot = case lbl of
                 0 => [1.0, 0.0]
                 _ => [0.0, 1.0]
      raw = bulkToTensor {ex=ExampleExecutor} {dt=ExampleDType}
                         (VArray (map SArray oneHot))
  in tinput1d {n=NumClasses} raw)

-- Run the full forward (with mask) on one padded example, threading the
-- (linear) model through hfBertSeqClassifyForwardL.
forwardOneL : Linked ExampleExecutor => (1 _ : Model) -> PaddedExample
           -> L IO {use = 1} (LPair (!* (Tensor [NumClasses] ExampleExecutor ExampleDType WithGrad)) Model)
forwardOneL model (ids, mask, _) = do
  (idsT, posT, typT, mskT) <-
    liftIO1 (do let idsDouble = map (\n => cast {to=Double} (cast {to=Integer} n)) ids
                idsT <- mkIdsTensor idsDouble
                posT <- mkIdsTensor posVect
                typT <- mkIdsTensor typeVect
                mskT <- mkMaskTensor mask
                pure (idsT, posT, typT, mskT))
  hfBertSeqClassifyForwardL {ex=ExampleExecutor} {dt=ExampleDType}
                            {seqLen=SeqLen}
                            {vocab=Vocab} {hidden=Hidden}
                            {numLayers=NumLayers} {numHeads=NumHeads}
                            {headDim=HeadDim} {intermediate=Intermediate}
                            {maxPos=MaxPos} {typeVocab=TypeVocab}
                            {numClasses=NumClasses}
                            model idsT posT typT (Just mskT)

-- Per-example forward → cross-entropy scalar loss, threading the model.
exampleLossL : Linked ExampleExecutor => (1 _ : Model) -> PaddedExample
            -> L IO {use = 1} (LPair (!* (Tensor [] ExampleExecutor ExampleDType WithGrad)) Model)
exampleLossL model ex@(_, _, label) = do
  (MkBang logits # model') <- forwardOneL model ex
  loss <- liftIO1 (do target <- oneHotTensor label; tnllLoss logits target)
  pure1 (MkBang loss # model')

-- Sum scalar Tensor losses.
sumScalars : Linked ExampleExecutor => Tensor [] ExampleExecutor ExampleDType WithGrad
          -> List (Tensor [] ExampleExecutor ExampleDType WithGrad)
          -> IO (Tensor [] ExampleExecutor ExampleDType WithGrad)
sumScalars acc []        = pure acc
sumScalars acc (x :: xs) = do
  acc' <- tadd acc x
  sumScalars acc' xs

-- Discard the (linear) model: its fields are ω registered-param records.
discardModel : Linked ExampleExecutor => (1 _ : Model) -> L IO ()
discardModel (MkBertForSeqClassify _ _) = pure ()

-- Run one epoch over `items` in `batchSize` chunks, threading the model
-- through each example's forward + one fused native step per chunk.
epochSst2L : Linked ExampleExecutor => NativeOptimizer ExampleExecutor
          -> (batchSize : Nat) -> (1 _ : Model) -> List PaddedExample
          -> L IO {use = 1} (LPair (!* Double) Model)
epochSst2L opt batchSize model items = go model 0.0 0 items
  where
    foldBatch : (1 _ : Model) -> List PaddedExample ->
                List (Tensor [] ExampleExecutor ExampleDType WithGrad) ->
                L IO {use = 1} (LPair (!* (List (Tensor [] ExampleExecutor ExampleDType WithGrad))) Model)
    foldBatch model []          acc = pure1 (MkBang (reverse acc) # model)
    foldBatch model (e :: rest) acc = do
      (MkBang l # model') <- exampleLossL model e
      foldBatch model' rest (l :: acc)
    go : (1 _ : Model) -> Double -> Nat -> List PaddedExample -> L IO {use = 1} (LPair (!* Double) Model)
    go model accLoss nBatches [] =
      pure1 (MkBang (if nBatches == 0 then 0.0 else accLoss / cast {to=Double} (cast {to=Integer} nBatches)) # model)
    go model accLoss nBatches all@(_ :: _) = do
      let (batch, rest) = splitAt batchSize all
      (MkBang losses # model') <- foldBatch model batch []
      v <- liftIO1 (do zero   <- tconstScalar {ex=ExampleExecutor} {dt=ExampleDType} 0.0
                       summed <- sumScalars zero losses
                       let denom = cast {to=Double} (cast {to=Integer} (length batch))
                       meanLoss <- tmulScalar summed (1.0 / denom)
                       trainStep opt meanLoss)
      go model' (accLoss + v) (S nBatches) rest

-- Greedy-argmax classification on a single padded example, threading the model.
predictClassL : Linked ExampleExecutor => (1 _ : Model) -> PaddedExample -> L IO {use = 1} (LPair (!* Nat) Model)
predictClassL model ex = do
  (MkBang logits # model') <- forwardOneL model ex
  let v0 = primItem1d {ex=ExampleExecutor} logits.tensorPtr 0
      v1 = primItem1d {ex=ExampleExecutor} logits.tensorPtr 1
  pure1 (MkBang (if v0 >= v1 then the Nat 0 else 1) # model')

heldOutAccuracyL : Linked ExampleExecutor => (1 _ : Model) -> List PaddedExample -> L IO {use = 1} (LPair (!* Double) Model)
heldOutAccuracyL model items = withNoGradL {ex=ExampleExecutor} $ do
  (MkBang nh # model') <- go model items 0 0
  let (n, hits) = nh
  pure1 (MkBang (if n == 0 then 0.0
                 else cast {to=Double} (cast {to=Integer} hits) / cast {to=Double} (cast {to=Integer} n)) # model')
  where
    go : (1 _ : Model) -> List PaddedExample -> Nat -> Nat -> L IO {use = 1} (LPair (!* (Nat, Nat)) Model)
    go model [] n hits                         = pure1 (MkBang (n, hits) # model)
    go model (ex@(_, _, label) :: rest) n hits = do
      (MkBang p # model') <- predictClassL model ex
      go model' rest (S n) (if p == label then S hits else hits)

-- Apply a Nat cap to a List (0 = no cap).
loadOrExit : String -> IO (List TokenizedExample)
loadOrExit path = do
  res <- loadHfDataset path
  case res of
    Right examples => pure examples
    Left err       => do
      putStrLn $ "ERROR: " ++ show err ++ " — run `make data-sst2` to regenerate."
      exitFailure

capAt : Nat -> List a -> List a
capAt 0 xs = xs
capAt n xs = take n xs

----------------------------------------------------------------------
-- main
----------------------------------------------------------------------

%default partial

runExample : Linked ExampleExecutor => IO ()
runExample = do
  argv <- getArgs
  let cfg = parseArgs defaultConfig specs (drop 1 argv)
  srand cfg.seed
  tsetInitSeed {ex = ExampleExecutor} cfg.seed

  putStrLn "=== BertClassifySst2Finetune ==="
  putStrLn $ "Config: lr=" ++ show cfg.lr
           ++ " epochs=" ++ show cfg.epochs
           ++ " seed=" ++ show cfg.seed
           ++ " freeze-backbone=" ++ show cfg.freezeBackbone
  putStrLn $ "Subset: max-train=" ++ show cfg.maxTrain
           ++ " max-dev=" ++ show cfg.maxDev
           ++ " batch=" ++ show cfg.batchSize

  rawTrain <- loadOrExit trainTsvPath
  rawDev   <- loadOrExit devTsvPath
  let trainItems = capAt cfg.maxTrain rawTrain
  let devItems   = capAt cfg.maxDev rawDev
  let nTrain     = length trainItems
  let nDev       = length devItems
  putStrLn $ "Loaded: train=" ++ show nTrain ++ " dev=" ++ show nDev

  if nTrain == 0 || nDev == 0
    then do
      putStrLn $ "ERROR: SST-2 not found at " ++ trainTsvPath
              ++ " — run `make data-sst2`."
      exitFailure
    else do
      let padTrain = map (padToSeqLen SeqLen PadId) trainItems
      let padDev   = map (padToSeqLen SeqLen PadId) devItems

      -- Linear surface: model born linear (bornL), backbone warm-started by
      -- name, threaded single-owner through the manual epoch loop + held-out
      -- eval, discarded.
      Control.Linear.LIO.run $ do
        model <- bornL (hfBertForSequenceClassification
                          {ex=ExampleExecutor} {dt=ExampleDType}
                          {vocab=Vocab} {hidden=Hidden} {numLayers=NumLayers}
                          {numHeads=NumHeads} {intermediate=Intermediate}
                          {maxPos=MaxPos} {typeVocab=TypeVocab}
                          {numClasses=NumClasses}
                          "bert" "classifier")
        -- On-disk weights are F32; the tape default dtype is F64. The AllowCast
        -- variant upcasts silently (mirrors BertInference).
        opt <- liftIO1 (do ok <- (== Right ()) <$> load {ex=ExampleExecutor} ckptPath ({ allowCast := True, only := Just "bert." } defaultLoadOpts)
                           if ok then putStrLn "Backbone warm-started; head at fresh init."
                                 else do putStrLn $ "ERROR: failed to load backbone from " ++ ckptPath
                                                 ++ " — run `make data-hf-bert-tiny`."
                                         exitFailure
                           o <- adamW {ex=ExampleExecutor} cfg.lr 0.01 ({ clip := NormClip 1.0 } defaultOpts)
                           when cfg.freezeBackbone $ do
                             putStrLn "Freezing `bert.*` — head-only training."
                             freezeGroup {ex=ExampleExecutor} o
                               !(namesMatching {ex=ExampleExecutor} (isPrefixOf "bert."))
                           pure o)
        let trainLoopL : (1 _ : Model) -> Nat -> Double -> L IO {use = 1} (LPair (!* Double) Model)
            trainLoopL model Z     lastLoss = pure1 (MkBang lastLoss # model)
            trainLoopL model (S k) _        = do
              (MkBang loss # model1) <- epochSst2L opt cfg.batchSize model padTrain
              (MkBang acc # model2)  <- heldOutAccuracyL model1 padDev
              liftIO1 (putStrLn $ "Epoch " ++ show (minus cfg.epochs k)
                                ++ ": loss=" ++ showFix 4 loss
                                ++ "  dev-acc=" ++ showFix 3 acc)
              trainLoopL model2 k loss
        (MkBang finalLoss # trained) <- trainLoopL model cfg.epochs 0.0
        (MkBang finalAcc # trained') <- heldOutAccuracyL trained padDev
        discardModel trained'
        liftIO1 $ do
          putStrLn ""
          putStrLn $ formatResult [ ("loss",     showFix 4 finalLoss)
                                  , ("accuracy", showFix 3 finalAcc)
                                  , ("epochs",   show cfg.epochs)
                                  , ("seed",     show cfg.seed)
                                  ]

main : IO ()
main = withExampleBackend runExample
