# Named axes: design note

`Tensor [64, 64] ex dt g` is the type of a `[seqLen, dModel]` activation in `Example.Gpt` (`SeqLen = 64`, `DModel = 64`) and also the type of its transpose. A call site that passes `[dModel, seqLen]` where `[seqLen, dModel]` is expected type-checks, runs, and computes the wrong numbers. `Example.Transformer` has the same hazard one level down: `NumHeads = 4` and `HeadDim = 4`.

This note settles the design of an opt-in name layer over the existing `Tensor` that makes such a call site fail to elaborate. It contains no code. The worked example and its failing-transpose test are separate work that follows from it. Named axes are an established idea: PyTorch's named tensors, xarray and TensorType each have a form of it.

Summary of the recommendations:

1. Names live in a separate erased index on a wrapper type, `NTensor names dims ex dt g`, and the `dims` index stays exactly as it is on `Tensor`.
2. Ops are positional, as the kernels are, and each op's type says which names it consumes, which it contracts and which it returns, in einsum terms. Names inside one shape need not be distinct in the first subset.
3. The name layer adds a few string-literal comparisons per op and no proof search. The `Nat` cost is the unnamed op's cost, unchanged. Both figures are estimates; nothing was measured.
4. `NTensor` is a single-field record over `Tensor`, so wrapping and unwrapping cost nothing at run time, and no existing signature changes.
5. The notation is two vectors, names and dimensions, with no new operator, so nothing collides with `~~>`.

## Where the first subset starts from

The typed surface has no tensor-level matmul, transpose or reshape today. `Ml.Tensor.Ops` exports `tmv` and `tlinear2d`; matrix products, transposes and reshapes inside layers (`Ml.Nn.Attention.runHeads`, `Ml.Nn.Ntm`, `Ml.Nn.Dnc`, `Ml.Nn.RoPE`) are `primMm`, `primTranspose2d` and `primReshape2d` calls on raw `AnyPtr` handles, below the point where any shape is checked. `Ml.Array` has typed `transpose` and `reshape` for host arrays only.

So the experiment needs typed unnamed wrappers for the three ops before it can name them. They are ordinary library additions (one `ioRerun` over the existing primitive each, like `tmv`), useful without names, and the named ops are then defined on top of them. This keeps every named op a pure type-level restatement of an unnamed one.

## Question 1: where do names live?

Three options were considered.

**(a) A richer shape entry.** The shape becomes `Vect rank (String, Nat)`, as in TensorType, where each cons carries a proof that the name is new in the shape or already present with the same size.

**(b) A parallel erased index on a wrapper.** A new type carries the names beside the unchanged dimensions:

```text
record NTensor (0 names : Vect rank String) (dims : Vect rank Nat)
               (0 ex : Executor) (0 dt : DType) (0 g : GradMode) where
  constructor MkNTensor
  unnamed : Tensor dims ex dt g
```

**(c) A parallel index on `Tensor` itself.** `Tensor` gains a sixth index, `names`, with unnamed tensors written at some default.

**Recommendation: (b).**

Reasons (b) beats (a):

1. Under (a), reusing an unnamed op means relating `map snd shape` to that op's `dims`. `map snd` is not injective, so the elaborator cannot solve `shape` from a known `dims`, and every call needs its full shape written out. Under (b), `dims` is literally the same index on both types, and `unnamed` is a field projection that elaborates with nothing to solve.
2. Under (a), the consistency proof compares a repeated name's sizes with `decEq` on `Nat`. Type-level `Nat` is unary, and comparing unary widths is where idris-ml's elaboration cost already sits (see question 3). Under (b), the only new comparisons are between strings.
3. Under (a), the dims index changes type, so the existing `Nn` layers, `Seq` and its `ChainFits` hint, and every op signature would need a named variant before they could accept a named tensor at all.

Reasons (b) beats (c), taking (c) in its strongest form, optional names. `Tensor` gains an index `names : Vect rank (Maybe String)` that defaults to all missing, and a missing name matches any name, which is the rule of PyTorch's named tensors. With that default, unnamed code never writes a name, so (c) forces nobody through the name layer. Its costs lie elsewhere, and each is an estimate; nothing was measured:

1. **The matching rule is a computed function, not unification.** Two names agree when they are equal or either is missing. That rule is a type-level function over `Maybe String`, so each op's type needs a proof that the function reduces to a match for the names at hand, and the elaborator finds that proof by search at every call. Under (b), names agree when two vectors unify, and no op carries a proof.
2. **Every op becomes a named op.** An unnamed op that passes names through has to state its output's names: `tmv` returns the name of its matrix's first axis, so its signature carries `names` and the matching rule, and pays the proof search of item 1. If unnamed ops instead take only all-missing names, a named tensor is stripped before it reaches one, and (c)'s interop is the same explicit crossing as (b)'s, with the extra index paid for on every tensor.
3. **A swap is reported less plainly.** Under (b), a transposed argument fails as `"seq"` against `"dmodel"`. Under (c), it fails as a constraint on the matching function that the elaborator cannot solve.

What (b) gives up: name and size of an axis are written in two places, so a reader matches them by position. The notation section below keeps the two vectors short with per-example aliases.

### What a name is

A name is a `String`, erased. Strings are primitive constants in Idris 2's core, so two literal names compare in one step, and a mismatch error prints the literal (`"seq"` against `"dmodel"`). A closed data type per model (`data Ax = Seq | DModel | Head`) was considered and rejected for the first subset: it gives better typo protection but needs a declaration and a `DecEq` per model, and the library ops would need to be polymorphic in the name type. A misspelled name is caught at the first op that meets the correct spelling, and per-example aliases (see the notation section) mean each name is spelled once.

## Interoperability

Named code calls unnamed code wherever the library has no named op, so the two choices differ most at that boundary. The call site below is `softmaxRows` from the attention sketch, taken here as an unnamed op over `Tensor`.

Under (b), `.unnamed` takes a tensor out of the name layer and `MkNTensor` with names puts one back in. Both compile to nothing, so a crossing costs no run time, only the line that states the names:

```text
attn0 <- softmaxRows scores.unnamed                  -- Tensor [s, s]: names left behind
let attn = MkNTensor {names = ["seq", "key"]} attn0  -- names restated on the way back
```

Under (c), the crossing depends on which form item 2 above takes. If `softmaxRows` passes names through, there is no crossing, and its signature carries the matching rule:

```text
attn <- softmaxRows scores                           -- Tensor [Just "seq", Just "key"] [s, s] in and out
```

If `softmaxRows` takes only all-missing names, the crossing is the same as under (b), spelled as a strip and a rename:

```text
attn0 <- softmaxRows (forgetNames scores)            -- Tensor [Nothing, Nothing] [s, s]
let attn = withNames ["seq", "key"] attn0
```

What would reopen (c): the worked example counts, in the named attention head, the boundary crossings (each `.unnamed` and each `MkNTensor` with names) against the named ops it calls (`nmatmul`, `ntranspose`, `nreshape`). If crossings outnumber named ops, the name layer is mostly boundary, and (c)'s pass-through form is worth its proof search; if named ops dominate, (b) stands.

## Question 2: how does each op pass names on?

Every named op is positional, because the kernels are. Its type uses name variables the way an einsum string uses letters: a letter that appears in two inputs must be the same name, a letter that appears in an input but not the output is contracted, and the output lists its letters in order. The checks are unification of those variables, so no op carries a proof term.

**Matmul**, einsum `ak,kb->ab`:

```text
nmatmul : NTensor [a, k] [m, n] ex dt g -> NTensor [k, b] [n, p] ex dt g
       -> IO (NTensor [a, b] [m, p] ex dt g)
```

The contracted axis must carry the same name `k` on both sides, and the same size `n`. The result takes the outer names in order. This is the op that catches the target bug: with `x : NTensor ["dmodel", "seq"] [64, 64]` passed where `NTensor ["seq", "dmodel"] [64, 64]` is expected, the sizes unify and the names do not.

**Transpose**, einsum `ab->ba`:

```text
ntranspose : NTensor [a, b] [m, n] ex dt g -> IO (NTensor [b, a] [n, m] ex dt g)
```

Names move with their sizes. A transpose is never needed to make names agree, only to make positions agree, so a stray transpose shows up as a name mismatch at the next contracting op.

**Reshape** cannot infer names, because a reshape can merge, split or regroup axes in any way whose sizes multiply out:

```text
nreshape : (0 names' : Vect r' String) -> {dims' : Vect r' Nat}
        -> {auto 0 prf : product dims' = product dims}
        -> NTensor names dims ex dt g -> IO (NTensor names' dims' ex dt g)
```

The caller states the new names, and the size condition is the one `Ml.Array.reshape` already uses. The two structured cases (merge two adjacent axes into one, split one into two, as in einops `(h d) -> h d`) are each a reshape with a narrower type, and are left out of the first subset: the attention sketch below needs only the general form once.

Rejected alternatives:

- **Name-addressed ops** (`ntranspose "seq" "dmodel"`, contraction over an axis chosen by name, as in PyTorch's named tensors or xarray). These need names to be distinct within a shape and need a lookup from name to position at the type level, which means `Elem`/`NotElem` proofs found by search. They are the natural second step once positional names prove useful, and they are what TensorType's dictionary semantics are for. They are not needed to catch a transposed argument.
- **Requiring distinct names now.** Attention scores are `[seq, seq]` in the simplest naming. Requiring distinctness forces a rename there (which the sketch does anyway, for a different reason) and adds a proof obligation to every op for no gain in the first subset.
- **Implicit name propagation for reshape** (keep the leading names, invent the rest). Any invented name defeats the check downstream.

### Renaming

A rename is `MkNTensor` applied to `unnamed`, with new names. It costs nothing and needs no op of its own. It is the escape hatch where names really do change meaning, such as the key positions of self-attention.

## Question 3: elaboration cost at real ranks

Nothing here was measured. These are estimates from the measurements recorded in [elaboration-timing.md](elaboration-timing.md) and [gotchas.md](gotchas.md), and the worked example has to measure them.

What the records show about type-level `Nat`:

- `Nat` is unary at the type level. `Example.Mnist.mkModel` spends 39.6 s unifying the widths of a nine-layer `~~>` chain, the cost scales with the size of the widths (cutting the channel counts by 8 took the definition from 68.1 s to 13.4 s), and annotating the widths made it five times slower.
- An identity layer at width 2304 once hung the compiler. On the current toolchain the same constructions elaborate in under a second, and the hazard is recorded as unconfirmed rather than gone.
- The slowest definitions in the repository are slow for a different reason: unqualified `do` blocks under `Control.Linear.LIO`, where each statement has more than one candidate bind.

What the name layer adds, under recommendation (b):

| Source of cost | Per op | At rank 2 (attention per head) | At rank 4 (`[batch, head, seq, dim]`) |
| --- | --- | --- | --- |
| Unifying the `names` vectors | one comparison per position, each between two string literals or a literal and a variable | 2–4 comparisons | 4–8 comparisons |
| Proof search for names | none (no distinctness, no `Elem`) | none | none |
| Unifying the `dims` vectors | the same as the unnamed op, since the index is the same | unchanged | unchanged |
| `nreshape`'s `product dims' = product dims` | a product of unary `Nat`s, normalized | — | the `Nat` cost class above, the same as `Ml.Array.reshape` |

Estimate: the name layer's own cost is a few constant-time comparisons per op and should not be visible at `--timing 1`. The cost that can be visible is the `Nat` side, which named code pays exactly as unnamed code does, and which reshape at large products (`seq × dModel` in the thousands) pays most. Under (a), every repeated name would add a unary `Nat` comparison on top; this is the main cost argument against it.

Two risks the estimate does not cover:

1. Two vector literals per type (`["seq", "dmodel"]` and `[64, 64]`) give the elaborator two list literals to disambiguate. `Test/pos/SingleUseCompiles.idr` already relies on aliases to avoid a `(::)` ambiguity with short `Nat` literals. Per-example aliases for whole shapes (below) avoid writing literals at the use sites.
2. Named code inside a linear `do` block pays the overloaded-bind cost like any other code there. The existing remedies apply: `Prelude.do` for plain-`IO` blocks, or a top-level function with a full signature.

The measurement plan for the worked example: `--timing 10` on the example module with names, and on the same module with `NTensor` replaced by `Tensor` and the name vectors deleted, cold, on the same build key. The difference is the cost of names. `make check-elab-budget` then guards it.

## Question 4: interop with the unnamed surface

Named tensors are opt-in and cost nothing at run time when unused or used.

- **Nothing existing changes.** `NTensor` and the three named ops live in one new module, `Ml.Tensor.Named`, that no other library module imports. `Tensor`, `Nn` layers, `Seq`, `fit`, checkpoints and the HF adapters in `idris-transformers` keep their signatures and are never forced through names.
- **Crossing the boundary is a constructor and a projection.** `MkNTensor` names an unnamed tensor with whatever names the caller states; `.unnamed` forgets them. At a layer boundary, code unwraps, calls the unnamed layer, and rewraps with the names the layer's contract implies. A named wrapper around a layer's forward is optional and per layer.
- **Run-time cost is zero.** The names are erased (`0`), and a record with one constructor and one unerased field is compiled as its field by Idris 2's newtype optimization, so `MkNTensor` and `.unnamed` are identities in the generated Scheme. This is from reading the compiler's behavior, not from inspecting idris-ml's output; the worked example confirms it with `--dumpcases`.
- **Gradients and parameters are untouched.** `NTensor` holds the `Tensor`, so `paramId`, grad mode, executor and dtype are exactly those of the wrapped tensor, and the optimizer, the registry and `KeepAlive` see the same handle.
- **No re-export.** `Notebook.Prelude` does not re-export `Ml.Tensor.Named` while it is an experiment.

Rejected alternative: making `Tensor` an alias for `NTensor` at some default names (option (c) by another route). It changes every unnamed signature's elaboration, and defaults would unify with any name, which silently disables the check at every unnamed boundary.

## Notation

TensorType writes an axis as `"seqLen" ~~> 3`. In idris-ml, `~~>` is the right-associative chain operator of `Ml.Nn.Seq`, so that spelling is not available. Recommendation (b) needs no axis operator at all: names and sizes are two vectors.

```text
NTensor ["seq", "dmodel"] [SeqLen, DModel] ex dt g
```

Each example declares its names and its common shapes once, so use sites carry neither literal:

```text
SeqAx, ModelAx, HeadAx, KeyAx : String
SeqAx = "seq"; ModelAx = "dmodel"; HeadAx = "head"; KeyAx = "key"

Activation : Type
Activation = NTensor [SeqAx, ModelAx] [SeqLen, DModel] ExampleExecutor ExampleDType WithGrad
```

Rejected: a new infix pair operator (such as `:#` or `@@`) to write `[SeqAx :# SeqLen, ModelAx :# DModel]`. It reads well, but it is a richer shape entry under another name, which is option (a), and it adds a third operator to a surface that already has `~~>` and the `+.`/`*.` family.

## Sketch: one attention head with named shapes

Text, not compiled code. It restates `runHeads` in `Ml.Nn.Attention` for one head, with the head weights in `nn.Linear`'s `[out, in]` layout as idris-ml stores them. Masking and the softmax are elementwise and keep names, so they are left out.

```text
attendHead : NTensor ["seq", "dmodel"]  [s, dm]  ex dt g     -- x
          -> NTensor ["head", "dmodel"] [hd, dm] ex dt g     -- wq
          -> NTensor ["head", "dmodel"] [hd, dm] ex dt g     -- wk
          -> NTensor ["head", "dmodel"] [hd, dm] ex dt g     -- wv
          -> NTensor ["dmodel", "head"] [dm, hd] ex dt g     -- wo
          -> IO (NTensor ["seq", "dmodel"] [s, dm] ex dt g)
attendHead x wq wk wv wo = Prelude.do
  q  <- nmatmul x !(ntranspose wq)       -- [seq, dmodel] · [dmodel, head] -> [seq, head]
  k0 <- nmatmul x !(ntranspose wk)       -- [seq, head]
  v0 <- nmatmul x !(ntranspose wv)       -- [seq, head]
  let k = MkNTensor {names = ["key", "head"]} k0.unnamed   -- key positions renamed
      v = MkNTensor {names = ["key", "head"]} v0.unnamed
  scores <- nmatmul q !(ntranspose k)    -- [seq, head] · [head, key] -> [seq, key]
  attn   <- softmaxRows scores           -- [seq, key]
  ctx    <- nmatmul attn v               -- [seq, key] · [key, head] -> [seq, head]
  nmatmul ctx !(ntranspose wo)           -- [seq, head] · [head, dmodel] -> [seq, dmodel]
```

The rename of `k` and `v` is what makes `scores` a `[seq, key]` tensor rather than `[seq, seq]`, so a transposed score matrix is also a name mismatch at `nmatmul attn v`.

### The call site that must fail

In `Example.Gpt`, `SeqLen = DModel = 64`, so the unnamed types of `x` and of its transpose are both `Tensor [64, 64]`. A caller that transposes the input by mistake:

```text
xT <- ntranspose x                       -- NTensor ["dmodel", "seq"] [64, 64]
out <- attendHead xT wq wk wv wo
```

must fail to elaborate at `attendHead xT`: the sizes unify (64 against 64), and the first name does not (`"dmodel"` against `"seq"`). The same call with `Tensor` and the unnamed equivalents type-checks and returns wrong values. The worked example captures the compiler's actual message for this call site in a negative typegate; this note does not predict its wording.

A second deliberate failure is worth the same test: `nmatmul q k`, with the transpose of `k` forgotten, fails because the contracted names are `"head"` and `"key"`. Unnamed, it fails too unless the head width equals the sequence length, so the names add nothing there in `Example.Gpt` (16 against 64); the test is for a configuration where they are equal.

## What the worked example does

1. Adds typed unnamed `tmm`, `ttranspose2d` and `treshape` over the existing primitives, each with its test.
2. Adds `Ml.Tensor.Named` with `NTensor`, `nmatmul`, `ntranspose` and `nreshape`.
3. Writes the attention head above as compiled code, checks its output against the unnamed `runHeads` on the same weights, and adds the transposed call site as a negative typegate.
4. Measures the elaboration cost of names as described under question 3, and confirms with `--dumpcases` that `MkNTensor` and `.unnamed` compile away.
