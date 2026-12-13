||| `TransformerBlock` — a pre-norm transformer block, the composable unit
||| of a transformer. It is a batched `Module` mapping `[seqLen, dModel] →
||| [seqLen, dModel]` (b = seqLen, i = o = dModel), so blocks **stack via
||| `Seq`** like any other layer — the elegant decomposition the monolithic
||| legacy `Transformer` couldn't express. Like `Conv2D`, the extra config
||| Nats (numHeads/headDim) lead and the `(dModel, dModel)` i/o pin trails,
||| fitting the `Module`/`Params` kind.
|||
||| Forward (pre-norm, GPT-style): `h₁ = h + attn(LN₁ h)`, then
||| `out = h₁ + FFN(LN₂ h₁)`, where FFN is a bias-free
||| `relu(x·W₁ᵀ)·W₂ᵀ` with a 4× hidden. Composes `Nn.Attention` +
||| `Nn.LayerNorm`; assemble the full model (embedding → block `Seq` →
||| norm → head) at the example level.
module Ml.Nn.Transformer

import Control.Linear.LIO
import Data.Linear
import Data.Vect

import Ml.Executor
import Ml.Nn.Attention
import Ml.Nn.Init
import Ml.Nn.LayerNorm
import Ml.Nn.Module
import Ml.Tensor

%default total

||| A pre-norm transformer block. `numHeads`/`headDim` lead; the trailing
||| `dModel dModel` are the Module i/o.
public export
data TransformerBlock : (numHeads : Nat) -> (headDim : Nat) ->
                        Nat -> Nat -> (0 _ : Executor) -> (0 _ : DType) -> (0 _ : GradMode) -> Type where
  MkTransformerBlock :
    {dModel : Nat} ->
    -- Sub-models are linear `(1 _)` fields (as `Seq`/`Residual`) so the
    -- threaded sub-layers `forward`/`reflect` return re-pack cleanly. The ff
    -- weight tensors stay ω.
    (1 _ : Attention dModel numHeads headDim ex dt g) ->
    (1 _ : LayerNorm dModel dModel ex dt g) ->
    (1 _ : LayerNorm dModel dModel ex dt g) ->
    TMat (4 * dModel) dModel ex dt g ->   -- ff1 (bias-free)
    TMat dModel (4 * dModel) ex dt g ->   -- ff2 (bias-free)
    TransformerBlock numHeads headDim dModel dModel ex dt g

||| Params. attn/norms bind at ω from the match, so each is threaded once
||| through its linear `reflect`/`attentionReflect`; the ff weights ride at ω.
public export
{numHeads, headDim : Nat} -> Params (TransformerBlock numHeads headDim) where
  params (MkTransformerBlock attn n1 n2 ff1 ff2) =
    attentionParams attn ++ params n1 ++ params n2 ++ [toParam ff1, toParam ff2]
  reflect (MkTransformerBlock attn n1 n2 ff1 ff2) =
    let (MkBang ap # attn') = attentionReflect attn
        (MkBang p1 # n1') = reflect n1
        (MkBang p2 # n2') = reflect n2 in
    MkBang (ap ++ p1 ++ p2 ++ [toParam ff1, toParam ff2])
      # MkTransformerBlock attn' n1' n2' ff1 ff2
  castGrad (MkTransformerBlock attn n1 n2 ff1 ff2) =
    MkTransformerBlock (attentionCastGrad attn) (castGrad n1) (castGrad n2)
                       (retypeGrad ff1) (retypeGrad ff2)
  discard (MkTransformerBlock attn n1 n2 _ _) = do
    attentionDiscard attn
    discard n1
    discard n2

||| `Module`. Pre-norm GPT-style forward, threading each sub-layer linearly:
||| `h₁ = h + attn(LN₁ h)`, then `out = h₁ + FFN(LN₂ h₁)`. The block is
||| returned with its (read-only) sub-layers rebuilt beside the banged output.
public export
{numHeads, headDim : Nat} -> Module (TransformerBlock numHeads headDim) where
  -- `attentionForward` is partial only because `writeCausalMask` recurses on
  -- Int counters, which rise strictly to seqLen, so the call always returns.
  forward (MkTransformerBlock attn n1 n2 ff1 ff2) h = assert_total $ do
    (MkBang (Right normed1) # n1') <- forward n1 h
      | (MkBang (Left err) # n1') => pure1 (MkBang (Left err) # MkTransformerBlock attn n1' n2 ff1 ff2)
    (MkBang attnOut # attn') <- attentionForward attn normed1
    h1                       <- taddL attnOut h
    (MkBang (Right normed2) # n2') <- forward n2 h1
      | (MkBang (Left err) # n2') => pure1 (MkBang (Left err) # MkTransformerBlock attn' n1' n2' ff1 ff2)
    out <- ioRerunL (\_ =>
      let ffHidden = primClampMin {ex} (primMm {ex} normed2.tensorPtr (primTranspose2d {ex} ff1.tensorPtr)) 0.0
          ffOut    = primMm {ex} ffHidden (primTranspose2d {ex} ff2.tensorPtr)
      in MkTensor (primAdd {ex} ffOut h1.tensorPtr) Nothing)
    pure1 (MkBang (Right out) # MkTransformerBlock attn' n1' n2' ff1 ff2)

||| Construct a pre-norm `TransformerBlock` inside an `Init` derivation.
||| Nests `attn.*` (per-head projections), `norm1`/`norm2`, and the
||| bias-free `ff1`/`ff2` (~ N(0, 1/√fan_in)) under the current scope.
export
transformerBlock : KnownGrad g => {0 ex : Executor} -> Backend ex dt => {dModel, numHeads, headDim : Nat} ->
                   Init (TransformerBlock numHeads headDim dModel dModel ex dt g)
transformerBlock = do
  -- Annotate the bound results so `g` (and the rest) flow into the bare
  -- sub-constructors up front, rather than only at the `MkTransformerBlock`
  -- field unification (which leaves `KnownGrad ?g` unsolved at the bind).
  a   <- the (Init (Attention dModel numHeads headDim ex dt g)) (scopedChild "attn" attention)
  n1  <- the (Init (LayerNorm dModel dModel ex dt g)) (named "norm1" (layerNorm {n = dModel}))
  n2  <- the (Init (LayerNorm dModel dModel ex dt g)) (named "norm2" (layerNorm {n = dModel}))
  -- Shared dense contract, U(±1/√fan_in) — the reference's ff1/ff2 are
  -- `nn.Linear(..., bias=False)` and go through `init_linear_`.
  f1n <- freshChild "ff1"
  let f1B = 1.0 / sqrt (cast {to=Double} dModel)
  ff1 <- liftIO $ param {ex} {dt} {dims=[4 * dModel, dModel]} (f1n ++ ".weight")
                        (Uniform (-f1B) f1B)
  f2n <- freshChild "ff2"
  let f2B = 1.0 / sqrt (cast {to=Double} (4 * dModel))
  ff2 <- liftIO $ param {ex} {dt} {dims=[dModel, 4 * dModel]} (f2n ++ ".weight")
                        (Uniform (-f2B) f2B)
  -- Sub-modules (attn/n1/n2) infer `g` from the record's field types; only
  -- the directly-created ff1/ff2 need weakening on the NoGrad branch.
  case sgrad {g} of
    SWithGrad => pure (MkTransformerBlock a n1 n2 ff1 ff2)
    SNoGrad   => liftIO $ Prelude.do
      ff1' <- weakenGrad ff1
      ff2' <- weakenGrad ff2
      pure (MkTransformerBlock a n1 n2 ff1' ff2')
