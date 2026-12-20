||| The large size constants of the HF finetune examples' checkpoints.
|||
||| Each is `export`, not `public export`, so it is opaque to the type
||| checker of every importing module: an example's model type carries
||| the name rather than a five-digit `Nat`, which the elaborator would
||| otherwise unfold, taking minutes and gigabytes to type-check. The
||| run-time value is the same either way. Small sizes (hidden width,
||| head count, head dimension) stay transparent in each example, where
||| proofs such as `hidden = numHeads * headDim` need their values.
module Example.Common.CheckpointSizes

----------------------------------------------------------------------
-- google/bert_uncased_L-2_H-128_A-2
----------------------------------------------------------------------

export
BertTinyVocab : Nat
BertTinyVocab = 30522

----------------------------------------------------------------------
-- distilgpt2
----------------------------------------------------------------------

export
DistilGpt2Vocab : Nat
DistilGpt2Vocab = 50257

export
DistilGpt2Intermediate : Nat
DistilGpt2Intermediate = 3072

export
DistilGpt2MaxPos : Nat
DistilGpt2MaxPos = 1024
