# mk/examples.mk — all example-* targets, grouped by domain, plus
# the data they need: dataset fetch rules, SST-2, tokenized corpora,
# the HF checkpoint pattern rule, HF roundtrip gates, profile, sweep.

# Datasets: file-as-target so Make skips the fetch when the data is
# already on disk (same pattern as HF_MODELS_DIR's HF safetensors).
# Sentinel files anchor the recipe — `dataset_mnist.sh` writes 4
# files in one shot; using the first as the Make target is enough
# to gate the recipe.
.PHONY: dataset-mnist dataset-tinyshakespeare example-supervised \
        example-bert-classify-finetune data-sst2 \
        example-bert-classify-sst2-finetune \
        example-bert-classify-sst2-lora data-tinyshakespeare-distilgpt2 \
        data-tinyshakespeare-bert-tiny example-gpt2-lm-finetune \
        ref-gpt2-lm-finetune example-bert-mlm-finetune \
        ref-bert-mlm-finetune example-bert-inference \
        test-e2e-bert-roundtrip example-gpt2-inference \
        example-llama-inference \
        test-integration-lint-llama-inference \
        test-integration-lint-bitnet-inference \
        test-integration-lint-hf-finetune \
        example-bitnet-inference test-e2e-bitnet-roundtrip \
        test-e2e-gpt2-roundtrip test-e2e-llama-roundtrip \
        test-e2e-llama-generate-roundtrip \
        test-e2e-transformers-oracle-llama-generate \
        profile-hfllama-decode test-e2e-hfllama-decode-host-reads \
        example-rnn \
        example-lstm example-gru example-bring-your-own example-ntm-copy \
        example-ntm-associative-recall example-dnc-copy \
        example-dnc-recall example-transformer example-tcast-demo \
        example-dtype-serialize example-index-ops example-dtype-pitch \
        example-precision-checkpoint test-integration-checkpoint-resume \
        example-mlx-stream-demo example-gpt example-gpt-full \
        example-mnist example-seq-classify example-reinforce \
        example-q-learning example-sarsa example-monte-carlo \
        example-frozen-lake example-value-iteration example-taxi example-dqn example-double-dqn \
        example-mountain-car example-mountain-car-cont example-a2c \
        example-ppo example-sac example-transfer example-precision-demo \
        example-checkpoint example-checkpoint-demo example-matmul-bench \
        example-rank-broadcast-bench example-bench example-profile sweep \
        sweep-quick

TINYSHAKESPEARE_FILE := data/tinyshakespeare/input.txt
MNIST_SENTINEL       := data/mnist/train-images-idx3-ubyte

$(TINYSHAKESPEARE_FILE):
	bash scripts/dataset_tinyshakespeare.sh

$(MNIST_SENTINEL):
	bash scripts/dataset_mnist.sh

# Convenience phony aliases preserving the public `make dataset-*`
# interface. Existing CI / docs / users referencing these names keep
# working; they just no-op when the data is already on disk.
dataset-mnist: $(MNIST_SENTINEL)

# Download tinyshakespeare corpus (~1 MB, 65-char vocab) for the GPT
# convergence run. Smoke gate uses the small embedded corpus and does
# not need this file.
dataset-tinyshakespeare: $(TINYSHAKESPEARE_FILE)

# Build and run examples (require: make install)
example-supervised: install
	$(IDRIS2) $(IDRIS_FLAGS) -o supervised $(EXAMPLE_SRC)/Example/Supervised.idr
	cp $(LIB) $(BUILD)/exec/supervised_app/
	./$(BUILD)/exec/supervised $(SEED_FLAG) $(SUPERVISED_ARGS)

# BERT classification fine-tune on a synthetic 3-class task. Demonstrates
# the FT1+FT2 surface (`BertForSequenceClassification` head + optional
# `freezeByPrefix`). Tiny config (vocab=64, hidden=32, layers=1) so the
# example converges from-scratch in seconds without a pretrained
# checkpoint; the real-text warm-start workflow is parked as a
# follow-up TODO row.
example-bert-classify-finetune: install install-transformers
	$(IDRIS2) $(IDRIS_FLAGS) -p idris-transformers -o bert-classify-finetune $(EXAMPLE_SRC)/Example/BertClassifyFinetune.idr
	cp $(LIB) $(BUILD)/exec/bert-classify-finetune_app/
	./$(BUILD)/exec/bert-classify-finetune $(SEED_FLAG) $(BERT_FINETUNE_ARGS)

# SST-2 dataset pattern: $(SST2_DATA_DIR)/{train,validation}.tsv. Pattern
# rule fires when either file is missing; downloader is idempotent.
SST2_DATA_DIR := data/hf-datasets/glue-sst2

$(SST2_DATA_DIR)/train.tsv:
	bash packages/idris-transformers/scripts/hf-download-dataset.sh glue train sst2

$(SST2_DATA_DIR)/validation.tsv:
	bash packages/idris-transformers/scripts/hf-download-dataset.sh glue validation sst2

# Convenience alias for fetching both splits.
data-sst2: $(SST2_DATA_DIR)/train.tsv $(SST2_DATA_DIR)/validation.tsv

# Real-text fine-tune: warm-starts the bert_uncased_L-2_H-128_A-2 backbone
# from disk, fine-tunes on SST-2 with attention-mask threading. Deps on
# the bert-tiny checkpoint (via the HF pattern rule defined further down
# — hardcode `models/...` since HF_MODELS_DIR := assignment lands later
# in the file) plus the SST-2 TSV files (via the dataset rule above).
example-bert-classify-sst2-finetune: install install-transformers \
		models/google/bert_uncased_L-2_H-128_A-2/model.safetensors \
		$(SST2_DATA_DIR)/train.tsv $(SST2_DATA_DIR)/validation.tsv
	$(IDRIS2) $(IDRIS_FLAGS) -p idris-transformers -o bert-classify-sst2-finetune \
		$(EXAMPLE_SRC)/Example/BertClassifySst2Finetune.idr
	cp $(LIB) $(BUILD)/exec/bert-classify-sst2-finetune_app/
	./$(BUILD)/exec/bert-classify-sst2-finetune $(SEED_FLAG) $(BERT_SST2_ARGS)

# LoRA fine-tune variant: same backbone + dataset + classifier, but
# freezes the backbone weights and trains only the LoRA adapters
# (Q+V projections, rank=8 default) + the classifier head. Trainable
# param count drops from ~4.4M to ~6K (~0.13% of the model). Saved
# adapter is ~80KB on disk and round-trips with HF peft via
# `make validate-lora-adapter` (cross-tool gate).
example-bert-classify-sst2-lora: install install-transformers \
		models/google/bert_uncased_L-2_H-128_A-2/model.safetensors \
		$(SST2_DATA_DIR)/train.tsv $(SST2_DATA_DIR)/validation.tsv
	$(IDRIS2) $(IDRIS_FLAGS) -p idris-transformers -o bert-classify-sst2-lora \
		$(EXAMPLE_SRC)/Example/BertClassifySst2Lora.idr
	cp $(LIB) $(BUILD)/exec/bert-classify-sst2-lora_app/
	./$(BUILD)/exec/bert-classify-sst2-lora $(SEED_FLAG) $(BERT_SST2_LORA_ARGS)

# Tokenize Tiny Shakespeare via distilgpt2's BPE for use by the GPT-2
# LM continued-pretraining example. Lands a flat comma-separated
# integer token-id file (~338K tokens). Skipped if file is already on
# disk (the script's `[[ -s OUT_PATH ]]` check guards re-tokenization).
data/tinyshakespeare/input.distilgpt2.tokens: data/tinyshakespeare/input.txt
	bash packages/idris-transformers/scripts/tokenize-text-corpus.sh \
		data/tinyshakespeare/input.txt distilgpt2 \
		data/tinyshakespeare/input.distilgpt2.tokens

data-tinyshakespeare-distilgpt2: data/tinyshakespeare/input.distilgpt2.tokens

# Tokenize Tiny Shakespeare via google/bert_uncased_L-2_H-128_A-2's
# WordPiece for use by the BERT MLM continued-pretraining example
# (~289K tokens).
data/tinyshakespeare/input.bert-tiny.tokens: data/tinyshakespeare/input.txt
	bash packages/idris-transformers/scripts/tokenize-text-corpus.sh \
		data/tinyshakespeare/input.txt google/bert_uncased_L-2_H-128_A-2 \
		data/tinyshakespeare/input.bert-tiny.tokens

data-tinyshakespeare-bert-tiny: data/tinyshakespeare/input.bert-tiny.tokens

# GPT-2 LM continued pretraining: distilgpt2 backbone + sliding-window
# next-token CE loss on Tiny Shakespeare. Deps on the distilgpt2
# checkpoint (HF pattern rule) + the tokenized corpus.
example-gpt2-lm-finetune: install install-transformers \
		models/distilgpt2/model.safetensors \
		data/tinyshakespeare/input.distilgpt2.tokens
	$(IDRIS2) $(IDRIS_FLAGS) -p idris-transformers -o gpt2-lm-finetune \
		$(EXAMPLE_SRC)/Example/Gpt2LmFinetune.idr
	cp $(LIB) $(BUILD)/exec/gpt2-lm-finetune_app/
	./$(BUILD)/exec/gpt2-lm-finetune $(SEED_FLAG) $(GPT2_LM_ARGS)

ref-gpt2-lm-finetune: models/distilgpt2/model.safetensors \
		data/tinyshakespeare/input.distilgpt2.tokens
	cd packages/pytorch && uv run python -m torch_ref.scripts.gpt2_lm_finetune $(GPT2_LM_ARGS)

# BERT MLM continued pretraining: bert-tiny backbone + MLM head; 80/10/10
# masking + position-selective CE loss on Tiny Shakespeare-via-WordPiece.
example-bert-mlm-finetune: install install-transformers \
		models/google/bert_uncased_L-2_H-128_A-2/model.safetensors \
		data/tinyshakespeare/input.bert-tiny.tokens
	$(IDRIS2) $(IDRIS_FLAGS) -p idris-transformers -o bert-mlm-finetune \
		$(EXAMPLE_SRC)/Example/BertMlmFinetune.idr
	cp $(LIB) $(BUILD)/exec/bert-mlm-finetune_app/
	./$(BUILD)/exec/bert-mlm-finetune $(SEED_FLAG) $(BERT_MLM_ARGS)

ref-bert-mlm-finetune: models/google/bert_uncased_L-2_H-128_A-2/model.safetensors \
		data/tinyshakespeare/input.bert-tiny.tokens
	cd packages/pytorch && uv run python -m torch_ref.scripts.bert_mlm_finetune $(BERT_MLM_ARGS)

# HuggingFace BERT inference example. Loads google/bert_uncased_L-2_H-128_A-2
# weights via the HF-aligned HfBert layer module (from idris-transformers)
# and dumps the 128-dim pooled [CLS] output to stdout, one value per line.
# The checkpoint is fetched on demand via the pattern rule below.
# Pattern rule for any HuggingFace single-file checkpoint. Make-native
# dep tracking: each example/gate declares the weights file as a
# prerequisite; Make skips the recipe when the weights are already on
# disk. The target is the weights, not config.json: a download that died
# after its first file (or a cache saved from one) leaves config.json
# alone, and that directory must still count as missing. A failed
# download removes the weights so the next run fetches again.
# Replaces the older shape (unconditional `bash hf-download.sh …` in
# every recipe + an internal cache check inside the script).
#
# `%` matches the HF repo path (e.g. `meta-llama/Llama-3.2-1B`). HF_TOKEN
# is checked here (the one place that actually fetches) rather than in
# every consumer recipe. Gated models that need the token surface a
# clear error; ungated models (BERT-tiny, distilgpt2) ignore the check.
# (HF_MODELS_DIR itself is defined in mk/config.mk — tests.mk parses
# before this fragment and declares fixture prerequisites under it.)

$(HF_MODELS_DIR)/%/model.safetensors:
	@if echo "$*" | grep -q '^meta-llama/' && [ -z "$$HF_TOKEN" ]; then \
		echo "ERR: HF_TOKEN must be set ($* is gated)."; \
		echo "     1. Accept the license at https://huggingface.co/$*"; \
		echo "     2. Get a token at https://huggingface.co/settings/tokens"; \
		echo "     3. export HF_TOKEN=hf_..."; \
		exit 1; \
	fi
	bash packages/idris-transformers/scripts/hf-download.sh $* || { rm -f $@; exit 1; }

# Prefetch the small tokenizer-test fixtures (bert-tiny + distilgpt2)
# without building anything. Run by the CI HF job so the shared
# hf-models cache carries them for the test-unit legs' restore.
.PHONY: hf-fixtures
hf-fixtures: $(TRANSFORMERS_TEST_FIXTURES)

example-bert-inference: install $(HF_MODELS_DIR)/google/bert_uncased_L-2_H-128_A-2/model.safetensors
	$(IDRIS2) $(IDRIS_FLAGS) -o bert-inference $(EXAMPLE_SRC)/Example/BertInference.idr
	cp $(LIB) $(BUILD)/exec/bert-inference_app/
	./$(BUILD)/exec/bert-inference

# Cross-language correctness gate for HfBert: regenerates the Python
# oracle via save_oracle.py, then runs the Idris example and compares
# stdout against the oracle within F32 tolerance.
test-e2e-bert-roundtrip: install $(HF_MODELS_DIR)/google/bert_uncased_L-2_H-128_A-2/model.safetensors
	cd packages/pytorch && uv run pytest \
		../idris-transformers/scripts/test_save_oracle.py -v
	$(IDRIS2) $(IDRIS_FLAGS) -o bert-inference $(EXAMPLE_SRC)/Example/BertInference.idr
	cp $(LIB) $(BUILD)/exec/bert-inference_app/
	./$(BUILD)/exec/bert-inference --dump-pooled > $(BUILD)/bert-idris-out.txt
	cd packages/pytorch && uv run python \
		../idris-transformers/scripts/compare_inference.py \
		../../$(BUILD)/bert-idris-out.txt \
		../../models/bert-tiny-oracle.safetensors \
		1e-3

# Build + run Example/Gpt2Inference. Fetches distilgpt2 once via the
# pattern rule above.
example-gpt2-inference: install $(HF_MODELS_DIR)/distilgpt2/model.safetensors
	$(IDRIS2) $(IDRIS_FLAGS) -o gpt2-inference $(EXAMPLE_SRC)/Example/Gpt2Inference.idr
	cp $(LIB) $(BUILD)/exec/gpt2-inference_app/
	./$(BUILD)/exec/gpt2-inference

# Cross-language correctness gate for HfGpt2: regenerate the Python
# oracle from distilgpt2 + run the Idris example + compare
# stdout against the oracle within F32 tolerance. The Idris example
# prints the final-position hidden state (the `last_hidden_state[-1]`
# row) which the comparator diffs elementwise.
# Build + run the Llama 3.2 1B inference example. Requires HF_TOKEN
# with Llama 3.2 license accepted on huggingface.co. The first
# invocation fetches the ~2.5 GB safetensors; subsequent runs reuse
# the cached file (Make's existence check handles it — the pattern
# rule's recipe doesn't fire).
#
# Tape lane (F64) doesn't fit in 16 GB; build with
# `BACKEND=torch TORCH_DEVICE=mps make example-llama-inference`
# or `BACKEND=mlx MLX_DEVICE=gpu make example-llama-inference` for
# the F32 / GPU paths.
#
# HF inference targets auto-set TORCH_DTYPE/MLX_DTYPE/TAPE_DTYPE
# to F32 (see the MAKECMDGOALS conditional near BUILD_KEY); the
# 1.24B-param Llama at F64 is ~10 GB which doesn't fit comfortably
# on a 16 GB VM. Override by setting TORCH_DTYPE=F64 (etc) on the
# command line if you genuinely want F64 (e.g. for numerical
# bisection vs the F64 oracle in `save_oracle_llama.py`).
# The --check pre-pass elaborates Example.LlamaCacheGen (the
# hfLlamaForwardLmStep implicit chain) in its OWN idris2 process; the
# -o pass then reads its warm ttc and only elaborates the rest of the
# example. Splitting the two heavy forward chains across processes
# caps the per-process Chez elaboration peak (the "Reduce idris2/Chez
# elaboration memory peak" TODO row, lever (a)).
example-llama-inference: install $(HF_MODELS_DIR)/unsloth/Llama-3.2-1B/model.safetensors
	$(IDRIS2) $(IDRIS_FLAGS) --check $(EXAMPLE_SRC)/Example/LlamaCacheGen.idr
	$(IDRIS2) $(IDRIS_FLAGS) -o llama-inference $(EXAMPLE_SRC)/Example/LlamaInference.idr
	cp $(LIB) $(BUILD)/exec/llama-inference_app/
	./$(BUILD)/exec/llama-inference

# Fast feedback loop for LlamaInference: type-check only (`--check`),
# skip Scheme codegen + linking. Turns around in tens of seconds vs the
# multi-minute `example-llama-inference` build. Useful when iterating
# on the typed surface (signatures, implicit-resolution, totality)
# without caring about an executable binary yet.
#
# Same install dep as the full build so dependent libraries (idris-ml,
# idris-transformers) are present; the difference is that the example
# file itself is `--check`ed rather than `-o`'d.
#
# Shares $(BUILD) with the example builds (not an isolated check dir):
# elaborating LlamaInference cold peaks past CI runner RAM — it
# OOM-killed the Ubuntu test-integration leg and burned the macOS
# leg's whole 60-min budget in run 27373449876. With the shared dir
# the check is nearly free whenever the example (or the roundtrip
# gate) already elaborated in this build set, and the --check ttc
# warms the later `-o` build in turn.
test-integration-lint-llama-inference: install
	IDRIS2_PREFIX=$(IDRIS2_LOCAL) $(IDRIS2) -p contrib -p elab-util $(IDRIS_JSON_PKGS) -p linear -p idris-random -p idris-ml -p idris-gym -p idris-transformers \
		--build-dir $(BUILD) --source-dir $(EXAMPLE_SRC) \
		--check $(EXAMPLE_SRC)/Example/LlamaInference.idr

# Same fast --check feedback loop for BitNetInference (see the llama
# note above). The 1.18 GB model download isn't needed to type-check, so
# this gates the typed surface (incl. the NoGrad inference path) without
# fetching the checkpoint — the cheapest CI proof for this example.
test-integration-lint-bitnet-inference: install
	IDRIS2_PREFIX=$(IDRIS2_LOCAL) $(IDRIS2) -p contrib -p elab-util $(IDRIS_JSON_PKGS) -p linear -p idris-random -p idris-ml -p idris-gym -p idris-transformers \
		--build-dir $(BUILD) --source-dir $(EXAMPLE_SRC) \
		--check $(EXAMPLE_SRC)/Example/BitNetInference.idr

# --check gate for the five HF finetune examples. Like the two inference
# examples above they depend on idris-transformers, so they are NOT in
# idris-ml-examples.ipkg and no other target compiles them — all four
# adamW call sites rotted for five weeks (Undefined name adamW, broken
# by 2c752d59) before this gate existed. Type-check only: no checkpoint
# or dataset download needed.
HF_FINETUNE_EXAMPLES := BertClassifyFinetune BertClassifySst2Finetune \
	BertClassifySst2Lora BertMlmFinetune Gpt2LmFinetune

test-integration-lint-hf-finetune: install
	for ex in $(HF_FINETUNE_EXAMPLES); do \
		IDRIS2_PREFIX=$(IDRIS2_LOCAL) $(IDRIS2) -p contrib -p elab-util $(IDRIS_JSON_PKGS) -p linear -p idris-random -p idris-ml -p idris-gym -p idris-transformers \
			--build-dir $(BUILD) --source-dir $(EXAMPLE_SRC) \
			--check $(EXAMPLE_SRC)/Example/$$ex.idr || exit 1; \
	done

# Build + run Example/BitNetInference. Fetches microsoft/bitnet-b1.58-2B-4T
# once via the pattern rule (1.18 GB, not gated). Default mode runs the
# fixed-prompt forward and prints the top 5 logits; `--dump-logits` mode
# prints all 128256 logits for the roundtrip gate.
#
# Tape lane (F64) won't fit in 16 GB; build with
# `BACKEND=torch TORCH_DEVICE=mps make example-bitnet-inference` or
# `BACKEND=mlx MLX_DEVICE=gpu make example-bitnet-inference`.
example-bitnet-inference: install $(HF_MODELS_DIR)/microsoft/bitnet-b1.58-2B-4T/model.safetensors
	$(IDRIS2) $(IDRIS_FLAGS) -o bitnet-inference $(EXAMPLE_SRC)/Example/BitNetInference.idr
	cp $(LIB) $(BUILD)/exec/bitnet-inference_app/
	./$(BUILD)/exec/bitnet-inference

# Cross-language correctness gate for HfBitNet: regenerate the Python
# oracle from microsoft/bitnet-b1.58-2B-4T, run the Idris example
# in --dump-logits mode, compare stdout against the oracle.
# Tolerance is 1.0 max-abs-diff + an argmax-match assertion. The
# tolerance is loose because BitNet's BF16-storage + ternary-weight
# noise compounds across 30 decoder blocks: per-element diff at the
# logits layer settles at ~0.7 even with the kernel math correct.
# The argmax-match assertion catches the meaningful regression class
# (the model picking a different next token) without burdening the
# gate with the per-element noise floor.
test-e2e-bitnet-roundtrip: install $(HF_MODELS_DIR)/microsoft/bitnet-b1.58-2B-4T/model.safetensors
	cd packages/pytorch && uv run python \
		../idris-transformers/scripts/save_oracle_bitnet.py
	$(IDRIS2) $(IDRIS_FLAGS) -o bitnet-inference $(EXAMPLE_SRC)/Example/BitNetInference.idr
	cp $(LIB) $(BUILD)/exec/bitnet-inference_app/
	./$(BUILD)/exec/bitnet-inference --dump-logits > $(BUILD)/bitnet-idris-out.txt
	cd packages/pytorch && uv run python \
		../idris-transformers/scripts/compare_inference.py \
		../../$(BUILD)/bitnet-idris-out.txt \
		../../models/bitnet-2b-4t-oracle.safetensors \
		1.0 --argmax-match

test-e2e-gpt2-roundtrip: install $(HF_MODELS_DIR)/distilgpt2/model.safetensors
	cd packages/pytorch && uv run pytest \
		../idris-transformers/scripts/test_save_oracle_gpt2.py -v
	$(IDRIS2) $(IDRIS_FLAGS) -o gpt2-inference $(EXAMPLE_SRC)/Example/Gpt2Inference.idr
	cp $(LIB) $(BUILD)/exec/gpt2-inference_app/
	./$(BUILD)/exec/gpt2-inference --dump-final-hidden > $(BUILD)/gpt2-idris-out.txt
	cd packages/pytorch && uv run python \
		../idris-transformers/scripts/compare_inference.py \
		../../$(BUILD)/gpt2-idris-out.txt \
		../../models/distilgpt2-oracle.safetensors \
		1e-3

# Cross-language correctness gate for HfLlama: regenerate the Python
# oracle from unsloth/Llama-3.2-1B (public mirror of Meta's weights;
# no license-gate / no HF_TOKEN required), run the Idris example in
# --dump-final-hidden mode, compare stdout
# against the oracle's last-position hidden state. Tolerance is 1.0
# max-abs-diff — Llama 3.2 1B is 16 layers × hidden=2048 with on-disk
# BF16 cast to F32, so per-element drift accumulates; the gate's job
# is catching macro regressions (broken forward, broken param load,
# bad RoPE), not pinning numerics to BF16-noise-floor precision.
# Tighten if measurements show consistent tighter alignment.
test-e2e-llama-roundtrip: install $(HF_MODELS_DIR)/unsloth/Llama-3.2-1B/model.safetensors
	cd packages/pytorch && uv run pytest \
		../idris-transformers/scripts/test_save_oracle_llama.py -v
	$(IDRIS2) $(IDRIS_FLAGS) -o llama-inference $(EXAMPLE_SRC)/Example/LlamaInference.idr
	cp $(LIB) $(BUILD)/exec/llama-inference_app/
	./$(BUILD)/exec/llama-inference --dump-final-hidden > $(BUILD)/llama-idris-out.txt
	cd packages/pytorch && uv run python \
		../idris-transformers/scripts/compare_inference.py \
		../../$(BUILD)/llama-idris-out.txt \
		../../models/llama-3.2-1b-oracle.safetensors \
		1.0

# Multi-step generation gate for HfLlama. Regenerates the Python
# oracle by greedy-decoding 8 tokens from `model.generate(do_sample=
# False, use_cache=True)` on the same prompt the user-facing demo
# uses ("The capital of France is"), runs the Idris example in
# --dump-tokens mode for the same prompt + budget, and asserts the
# resulting token-ID sequences match element-wise. Catches
# generation-path drift the single-forward
# `test-e2e-llama-roundtrip` can't see.
#
# Budget bumped 2026-06-04 from 4 to 8 after the KV cache landed
# (commits `b5443135` ... `3b87291f`): with cached decode each step
# is constant-cost in Q/K/V projection (vs the no-cache path's
# growing prefix), so 8 tokens is cheap.
#
# Tape lane (F64) doesn't fit in 16 GB; build with
# `BACKEND=torch TORCH_DEVICE=cpu` for CI or
# `BACKEND=torch TORCH_DEVICE=mps` / `BACKEND=mlx MLX_DEVICE=gpu`
# for paired-lane dev verification.
test-e2e-llama-generate-roundtrip: install $(HF_MODELS_DIR)/unsloth/Llama-3.2-1B/model.safetensors
	cd packages/pytorch && uv run pytest \
		../idris-transformers/scripts/test_save_oracle_llama_generate.py -v
	$(IDRIS2) $(IDRIS_FLAGS) -o llama-inference $(EXAMPLE_SRC)/Example/LlamaInference.idr
	cp $(LIB) $(BUILD)/exec/llama-inference_app/
	./$(BUILD)/exec/llama-inference --dump-tokens --num-tokens 8 > $(BUILD)/llama-tokens-out.txt
	cd packages/pytorch && uv run python \
		../idris-transformers/scripts/compare_inference.py \
		../../$(BUILD)/llama-tokens-out.txt \
		../../models/llama-3.2-1b-generate-oracle.safetensors \
		--token-sequence

# Manual oracle-regen entry point (pytest harness pairs with
# `test-e2e-llama-generate-roundtrip` above). Useful when bumping
# the budget after KV cache lands.
test-e2e-transformers-oracle-llama-generate: $(HF_MODELS_DIR)/unsloth/Llama-3.2-1B/model.safetensors
	cd packages/pytorch && uv run pytest \
		../idris-transformers/scripts/test_save_oracle_llama_generate.py -v

# Where HfLlama's decode spends its time and memory
# (docs/develop/hfllama-decode-gap.md): greedy-decode
# HFLLAMA_PROFILE_TOKENS tokens from HFLLAMA_PROMPT_IDS, the Llama 3 ids
# of "The capital of France is" with BOS, with the torch backend's decode
# profile on (backend_torch/training/decode_profile.h). Writes
# HFLLAMA_PROFILE_OUT and prints its table to stderr.
# HFLLAMA_MODEL_DIR=$(BUILD)/tiny-llama swaps in a tiny random checkpoint
# for a CPU smoke run; its vocabulary is 256, so give it ids below that.
HFLLAMA_MODEL_DIR ?= $(HF_MODELS_DIR)/unsloth/Llama-3.2-1B
HFLLAMA_PROMPT_IDS ?= 128000,791,6864,315,9822,374
HFLLAMA_PROFILE_TOKENS ?= 8
HFLLAMA_PROFILE_MEASURES ?= all
HFLLAMA_PROFILE_OUT ?= $(BUILD)/hfllama-decode-profile.json

profile-hfllama-decode: install $(HFLLAMA_MODEL_DIR)/model.safetensors
	@test "$(PRIMARY)" = torch || { echo "profile-hfllama-decode: the decode profile lives in the torch backend; run with BACKEND=torch (got $(PRIMARY))" >&2; exit 1; }
	$(IDRIS2) $(IDRIS_FLAGS) -o llama-inference $(EXAMPLE_SRC)/Example/LlamaInference.idr
	cp $(LIB) $(BUILD)/exec/llama-inference_app/
	IDRISML_DECODE_PROFILE=$(HFLLAMA_PROFILE_MEASURES) IDRISML_DECODE_PROFILE_OUT=$(HFLLAMA_PROFILE_OUT) \
		./$(BUILD)/exec/llama-inference --model-dir $(HFLLAMA_MODEL_DIR) \
		--prompt-ids $(HFLLAMA_PROMPT_IDS) --num-tokens $(HFLLAMA_PROFILE_TOKENS)

# The greedy decode's argmax stays on the device: one host read a step,
# the winning index, not one per vocabulary entry. Runs the profile on
# the tiny checkpoint and fails on any other per-step count.
HFLLAMA_HOST_READS_OUT := $(BUILD)/hfllama-decode-host-reads.json

test-e2e-hfllama-decode-host-reads: $(BUILD)/tiny-llama/model.safetensors
	$(MAKE) profile-hfllama-decode HFLLAMA_MODEL_DIR=$(BUILD)/tiny-llama \
		HFLLAMA_PROMPT_IDS=1,17,42,99,7,200 HFLLAMA_PROFILE_TOKENS=8 \
		HFLLAMA_PROFILE_MEASURES=ops HFLLAMA_PROFILE_OUT=$(HFLLAMA_HOST_READS_OUT)
	python3 -c 'import json, sys; reads = [s["host_reads"] for s in json.load(open(sys.argv[1]))["steps"]]; sys.exit(None if reads and all(n == 1 for n in reads) else f"host reads per decode step: {reads}, want 1 each")' $(HFLLAMA_HOST_READS_OUT)

$(BUILD)/tiny-llama/model.safetensors: packages/idris-transformers/scripts/make_tiny_llama.py | $(BUILD)
	python3 $< $(@D)

example-rnn: install
	$(IDRIS2) $(IDRIS_FLAGS) -o rnn $(EXAMPLE_SRC)/Example/Rnn.idr
	cp $(LIB) $(BUILD)/exec/rnn_app/
	./$(BUILD)/exec/rnn $(SEED_FLAG) $(RNN_ARGS)

example-lstm: install
	$(IDRIS2) $(IDRIS_FLAGS) -o lstm $(EXAMPLE_SRC)/Example/Lstm.idr
	cp $(LIB) $(BUILD)/exec/lstm_app/
	./$(BUILD)/exec/lstm $(SEED_FLAG) $(LSTM_ARGS)

example-gru: install
	$(IDRIS2) $(IDRIS_FLAGS) -o gru $(EXAMPLE_SRC)/Example/Gru.idr
	cp $(LIB) $(BUILD)/exec/gru_app/
	./$(BUILD)/exec/gru $(SEED_FLAG) $(GRU_ARGS)

# BringYourOwn — worked example of a user-supplied backend. Builds
# libbyo.dylib alongside the active libidrisml so the example app
# can dlopen both: the BYO instance dispatches to `byo_*` symbols
# in libbyo, and the built-in CPU instance dispatches to unified
# names in libidrisml. See packages/backends/backend_byo.c +
# Example/BringYourOwn.idr.
$(BUILD)/libbyo.$(LIB_EXT): $(BACKENDS_DIR)/backend_byo.c | $(BUILD)
	cc -O2 -shared -fPIC -o $@ $<

example-bring-your-own: install $(BUILD)/libbyo.$(LIB_EXT)
	$(IDRIS2) $(IDRIS_FLAGS) -o bring-your-own $(EXAMPLE_SRC)/Example/BringYourOwn.idr
	cp $(LIB) $(BUILD)/libbyo.$(LIB_EXT) $(BUILD)/exec/bring-your-own_app/
	./$(BUILD)/exec/bring-your-own

example-ntm-copy: install
	$(IDRIS2) $(IDRIS_FLAGS) -o ntm-copy $(EXAMPLE_SRC)/Example/NtmCopy.idr
	cp $(LIB) $(BUILD)/exec/ntm-copy_app/
	$(STDBUF) ./$(BUILD)/exec/ntm-copy $(SEED_FLAG) $(NTM_COPY_ARGS)

example-ntm-associative-recall: install
	$(IDRIS2) $(IDRIS_FLAGS) -o ntm-associative-recall $(EXAMPLE_SRC)/Example/NtmAssociativeRecall.idr
	cp $(LIB) $(BUILD)/exec/ntm-associative-recall_app/
	$(STDBUF) ./$(BUILD)/exec/ntm-associative-recall $(SEED_FLAG) $(NTM_ASSOCIATIVE_RECALL_ARGS)

example-dnc-copy: install
	$(IDRIS2) $(IDRIS_FLAGS) -o dnc-copy $(EXAMPLE_SRC)/Example/DncCopy.idr
	cp $(LIB) $(BUILD)/exec/dnc-copy_app/
	$(STDBUF) ./$(BUILD)/exec/dnc-copy $(SEED_FLAG) $(DNC_COPY_ARGS)

example-dnc-recall: install
	$(IDRIS2) $(IDRIS_FLAGS) -o dnc-recall $(EXAMPLE_SRC)/Example/DncAssociativeRecall.idr
	cp $(LIB) $(BUILD)/exec/dnc-recall_app/
	$(STDBUF) ./$(BUILD)/exec/dnc-recall $(SEED_FLAG) $(DNC_RECALL_ARGS)

example-transformer: install
	$(IDRIS2) $(IDRIS_FLAGS) -o transformer $(EXAMPLE_SRC)/Example/Transformer.idr
	cp $(LIB) $(BUILD)/exec/transformer_app/
	./$(BUILD)/exec/transformer $(SEED_FLAG) $(TRANSFORMER_ARGS)

example-tcast-demo: install
	$(IDRIS2) $(IDRIS_FLAGS) -o tcast-demo $(EXAMPLE_SRC)/Example/TCastDemo.idr
	cp $(LIB) $(BUILD)/exec/tcast-demo_app/
	./$(BUILD)/exec/tcast-demo $(TCAST_DEMO_ARGS)

# Cross-language dtype serialization demo. Forces BACKEND=torch (bf16/f16/
# int are Compatible only on torch), writes a multi-dtype .safetensors from
# Idris, then verifies the byte layout via the reference safetensors.torch
# reader (Python). Verifier is skipped if the pytorch venv is absent.
example-dtype-serialize:
	$(MAKE) BACKEND=torch install >/dev/null
	$(IDRIS2) $(IDRIS_FLAGS) -o dtype-serialize $(EXAMPLE_SRC)/Example/DTypeSerialize.idr
	cp $(LIB) $(BUILD)/exec/dtype-serialize_app/
	./$(BUILD)/exec/dtype-serialize $(SCRATCH_DIR)/idrisml-dtypes.safetensors
	@if [ -x packages/pytorch/.venv/bin/python3 ]; then \
		echo "=== cross-language verify (safetensors.torch) ==="; \
		packages/pytorch/.venv/bin/python3 packages/idris-ml-examples/scripts/verify_dtypes.py $(SCRATCH_DIR)/idrisml-dtypes.safetensors; \
	else \
		echo "=== cross-language verify SKIPPED (pytorch venv not found) ==="; \
	fi

# Type-safe integral index API demo. Forces BACKEND=torch (an I64 index
# tensor is Compatible only on torch-cpu/cuda), then runs the typed
# targsort/tgather/tscatterAdd round-trip with order-sensitive readouts.
# The whole recipe must run under the torch build key: an inner
# `$(MAKE) BACKEND=torch install` alone leaves IDRIS_FLAGS/BUILD/LIB
# expanded for the caller's backend, and the example then elaborates
# against a tree whose generated HwConfig lacks
# Linked (TorchExecutor TCpu) — latent since the constraint-bundle
# sweep put Linked inside Backend; surfaced in CI run 27434768856
# once the ttc cache fixes let test-integration reach this step.
ifeq ($(BACKEND),torch)
example-index-ops: install
	$(IDRIS2) $(IDRIS_FLAGS) -o index-ops $(EXAMPLE_SRC)/Example/IndexOps.idr
	cp $(LIB) $(BUILD)/exec/index-ops_app/
	./$(BUILD)/exec/index-ops
else
example-index-ops:
	$(MAKE) BACKEND=torch example-index-ops
endif

# Compile-time (device, dtype) Compatible gate demo. The example's `ok*`
# witnesses typecheck against the real constructor across all backends;
# main constructs on the build-selected cell, so it runs on any BACKEND.
example-dtype-pitch: install
	$(IDRIS2) $(IDRIS_FLAGS) -o dtype-pitch $(EXAMPLE_SRC)/Example/DTypePitch.idr
	cp $(LIB) $(BUILD)/exec/dtype-pitch_app/
	./$(BUILD)/exec/dtype-pitch

# Cross-dtype SafeTensors round-trip smoke test for L63.
#   1. Save F32 (BACKEND=mlx MLX_DEVICE=gpu): writes a checkpoint with
#      "dtype":"F32" headers and 4-byte-per-element data.
#   2. Load-strict in F64 (BACKEND=mlx): expects to FAIL with a dtype
#      mismatch — `loadModel` returns False, the example exits nonzero.
#   3. Load-cast in F64 (BACKEND=mlx): expects to PASS — bytes widened
#      f32 -> f64 at load time, eval loss reproduces the trained loss.
example-precision-checkpoint:
	@rm -f $(SCRATCH_DIR)/precision-checkpoint.safetensors
	@echo "=== Step 1: save F32 (BACKEND=mlx MLX_DEVICE=gpu) ==="
	$(MAKE) BACKEND=mlx MLX_DEVICE=gpu install >/dev/null
	$(IDRIS2) $(IDRIS_FLAGS) -o precision-checkpoint $(EXAMPLE_SRC)/Example/PrecisionCheckpoint.idr
	cp $(LIB) $(BUILD)/exec/precision-checkpoint_app/
	./$(BUILD)/exec/precision-checkpoint --mode save --path $(SCRATCH_DIR)/precision-checkpoint.safetensors --expect pass
	@echo ""
	@echo "=== Step 2: load-strict into F64 (BACKEND=mlx), expect FAIL ==="
	$(MAKE) BACKEND=mlx install >/dev/null
	$(IDRIS2) $(IDRIS_FLAGS) -o precision-checkpoint $(EXAMPLE_SRC)/Example/PrecisionCheckpoint.idr
	cp $(LIB) $(BUILD)/exec/precision-checkpoint_app/
	./$(BUILD)/exec/precision-checkpoint --mode load-strict --path $(SCRATCH_DIR)/precision-checkpoint.safetensors --expect fail
	@echo ""
	@echo "=== Step 3: load-cast into F64 (BACKEND=mlx), expect PASS ==="
	./$(BUILD)/exec/precision-checkpoint --mode load-cast --path $(SCRATCH_DIR)/precision-checkpoint.safetensors --expect pass
	@echo ""
	@echo "All three steps passed (PrecisionCheckpoint L63 round-trip)."

# The fit epilogue (PERF_MS_PER_EP + C profile report) is INFO-level
# output; IDRISML_LOG_LEVEL=warn must silence it (notebooks-refresh
# depends on the suppression for deterministic committed outputs).
# See scripts/test-log-level-profile-gate.sh.
test-integration-log-level-profile-gate: install
	$(IDRIS2) $(IDRIS_FLAGS) -o supervised $(EXAMPLE_SRC)/Example/Supervised.idr
	cp $(LIB) $(BUILD)/exec/supervised_app/
	bash scripts/test-log-level-profile-gate.sh ./$(BUILD)/exec/supervised

# Training-loop checkpoint/resume smoke test (tape backend, fast).
# Trains gpt 10 epochs to a checkpoint dir, resumes to 20, asserts the
# sidecar epoch + resume log + completion. Gates the Train/Checkpoint
# integration. See scripts/test-checkpoint-resume.sh.
test-integration-checkpoint-resume: install
	$(IDRIS2) $(IDRIS_FLAGS) -o gpt $(EXAMPLE_SRC)/Example/Gpt.idr
	cp $(LIB) $(BUILD)/exec/gpt_app/
	bash scripts/test-checkpoint-resume.sh ./$(BUILD)/exec/gpt

# Mlx-only: cross-stream MlxCpu F64 / MlxGpu F32 smoke test. Builds
# under any BACKEND list that includes mlx; references MlxCpu / MlxGpu
# directly, so won't link under tape-only or torch-only builds.
example-mlx-stream-demo: install
	$(IDRIS2) $(IDRIS_FLAGS) -o mlx-stream-demo $(EXAMPLE_SRC)/Example/MlxStreamDemo.idr
	cp $(LIB) $(BUILD)/exec/mlx-stream-demo_app/
	./$(BUILD)/exec/mlx-stream-demo $(MLX_STREAM_DEMO_ARGS)

example-gpt: install
	$(IDRIS2) $(IDRIS_FLAGS) -o gpt $(EXAMPLE_SRC)/Example/Gpt.idr
	cp $(LIB) $(BUILD)/exec/gpt_app/
	$(STDBUF) ./$(BUILD)/exec/gpt $(SEED_FLAG) $(GPT_ARGS)

# Full-corpus convergence run (~hours on tape). Default `make example-gpt`
# is a ~30s embedded-corpus demo; this target is the real char-LM
# convergence target (matching nanoGPT/train_shakespeare_char.py).
example-gpt-full: install $(TINYSHAKESPEARE_FILE)
	$(IDRIS2) $(IDRIS_FLAGS) -o gpt $(EXAMPLE_SRC)/Example/Gpt.idr
	cp $(LIB) $(BUILD)/exec/gpt_app/
	$(STDBUF) ./$(BUILD)/exec/gpt $(SEED_FLAG) --corpus tinyshakespeare --epochs 1000 $(GPT_ARGS)

example-mnist: install $(MNIST_SENTINEL)
	$(IDRIS2) $(IDRIS_FLAGS) -o mnist $(EXAMPLE_SRC)/Example/Mnist.idr
	cp $(LIB) $(BUILD)/exec/mnist_app/
	$(STDBUF) ./$(BUILD)/exec/mnist $(SEED_FLAG) $(MNIST_ARGS)

example-seq-classify: install
	$(IDRIS2) $(IDRIS_FLAGS) -o seq-classify $(EXAMPLE_SRC)/Example/SeqClassify.idr
	cp $(LIB) $(BUILD)/exec/seq-classify_app/
	$(STDBUF) ./$(BUILD)/exec/seq-classify $(SEED_FLAG) $(SEQ_CLASSIFY_ARGS)

example-reinforce: install
	$(IDRIS2) $(IDRIS_FLAGS) -o reinforce $(EXAMPLE_SRC)/Example/Reinforce.idr
	cp $(LIB) $(BUILD)/exec/reinforce_app/
	./$(BUILD)/exec/reinforce $(SEED_FLAG) $(REINFORCE_ARGS)

example-q-learning: install
	$(IDRIS2) $(IDRIS_FLAGS) -o q-learning $(EXAMPLE_SRC)/Example/QLearning.idr
	cp $(LIB) $(BUILD)/exec/q-learning_app/
	./$(BUILD)/exec/q-learning $(SEED_FLAG) $(Q_LEARNING_ARGS)

example-sarsa: install
	$(IDRIS2) $(IDRIS_FLAGS) -o sarsa $(EXAMPLE_SRC)/Example/Sarsa.idr
	cp $(LIB) $(BUILD)/exec/sarsa_app/
	./$(BUILD)/exec/sarsa $(SEED_FLAG) $(SARSA_ARGS)

example-monte-carlo: install
	$(IDRIS2) $(IDRIS_FLAGS) -o monte-carlo $(EXAMPLE_SRC)/Example/MonteCarlo.idr
	cp $(LIB) $(BUILD)/exec/monte-carlo_app/
	./$(BUILD)/exec/monte-carlo $(SEED_FLAG) $(MONTE_CARLO_ARGS)

example-frozen-lake: install
	$(IDRIS2) $(IDRIS_FLAGS) -o frozen-lake $(EXAMPLE_SRC)/Example/FrozenLake.idr
	cp $(LIB) $(BUILD)/exec/frozen-lake_app/
	./$(BUILD)/exec/frozen-lake $(SEED_FLAG) $(FROZEN_LAKE_ARGS)

# Model-based planning from FrozenLake's transition probabilities; no
# backend tensors, and no PyTorch peer (nothing is trained).
example-value-iteration: install
	$(IDRIS2) $(IDRIS_FLAGS) -o value-iteration $(EXAMPLE_SRC)/Example/ValueIteration.idr
	cp $(LIB) $(BUILD)/exec/value-iteration_app/
	./$(BUILD)/exec/value-iteration $(SEED_FLAG) $(VALUE_ITERATION_ARGS)

example-taxi: install
	$(IDRIS2) $(IDRIS_FLAGS) -o taxi $(EXAMPLE_SRC)/Example/Taxi.idr
	cp $(LIB) $(BUILD)/exec/taxi_app/
	./$(BUILD)/exec/taxi $(SEED_FLAG) $(TAXI_ARGS)

example-dqn: install
	$(IDRIS2) $(IDRIS_FLAGS) -o dqn $(EXAMPLE_SRC)/Example/Dqn.idr
	cp $(LIB) $(BUILD)/exec/dqn_app/
	$(STDBUF) ./$(BUILD)/exec/dqn $(SEED_FLAG) $(DQN_ARGS)

example-double-dqn: install
	$(IDRIS2) $(IDRIS_FLAGS) -o double-dqn $(EXAMPLE_SRC)/Example/DoubleDqn.idr
	cp $(LIB) $(BUILD)/exec/double-dqn_app/
	$(STDBUF) ./$(BUILD)/exec/double-dqn $(SEED_FLAG) $(DOUBLE_DQN_ARGS)

example-mountain-car: install
	$(IDRIS2) $(IDRIS_FLAGS) -o mountain-car $(EXAMPLE_SRC)/Example/MountainCar.idr
	cp $(LIB) $(BUILD)/exec/mountain-car_app/
	$(STDBUF) ./$(BUILD)/exec/mountain-car $(SEED_FLAG) $(MOUNTAIN_CAR_ARGS)

example-mountain-car-cont: install
	$(IDRIS2) $(IDRIS_FLAGS) -o mountain-car-cont $(EXAMPLE_SRC)/Example/MountainCarCont.idr
	cp $(LIB) $(BUILD)/exec/mountain-car-cont_app/
	$(STDBUF) ./$(BUILD)/exec/mountain-car-cont $(SEED_FLAG) $(MOUNTAIN_CAR_CONT_ARGS)

example-a2c: install
	$(IDRIS2) $(IDRIS_FLAGS) -o a2c $(EXAMPLE_SRC)/Example/A2c.idr
	cp $(LIB) $(BUILD)/exec/a2c_app/
	$(STDBUF) ./$(BUILD)/exec/a2c $(SEED_FLAG) $(A2C_ARGS)

example-ppo: install
	$(IDRIS2) $(IDRIS_FLAGS) -o ppo $(EXAMPLE_SRC)/Example/Ppo.idr
	cp $(LIB) $(BUILD)/exec/ppo_app/
	$(STDBUF) ./$(BUILD)/exec/ppo $(SEED_FLAG) $(PPO_ARGS)

example-sac: install
	$(IDRIS2) $(IDRIS_FLAGS) -o sac $(EXAMPLE_SRC)/Example/Sac.idr
	cp $(LIB) $(BUILD)/exec/sac_app/
	$(STDBUF) ./$(BUILD)/exec/sac $(SEED_FLAG) $(SAC_ARGS)

# Live cross-backend Tensor transfer demo. References
# TapeExecutor/TorchExecutor/MlxExecutor directly, so it needs all three
# backends both linked into the dylib and present in the build's HwConfig.
# Gated on $(HAVE_ALL_MULTI_BACKENDS) (mk/config.mk): builds + runs against
# the SELECTED multi-backend tree when all of $(MULTI_BACKEND_REQUIRED) are
# in BACKEND; clean-skips (exit 0) otherwise. Opt in with
# `make BACKEND=tape,torch,mlx example-transfer`. No force-build: a stray
# cross-backend hop in a single-backend build is now a compile-time
# `Linked` error, not a runtime FFI-resolution crash. Every leg constructs
# in its declared dtype directly — `primCreateFromHost` threads the
# RuntimeDType dtag through each backend's `tensor_create_streamed`, so the
# F32 hop needs no cast workaround and the primary choice carries no dtype
# significance.
ifeq ($(HAVE_ALL_MULTI_BACKENDS),yes)
example-transfer: install
	$(IDRIS2) $(IDRIS_FLAGS) -o transfer $(EXAMPLE_SRC)/Example/Transfer.idr
	cp $(LIB) $(BUILD)/exec/transfer_app/
	./$(BUILD)/exec/transfer $(TRANSFER_ARGS)
else
example-transfer:
	@echo "skipped: example-transfer needs $(MULTI_BACKEND_REQUIRED) linked (e.g. BACKEND=tape,torch,mlx); have BACKEND=$(BACKEND)"
endif

# F32/F64 precision artifact + cross-backend hop demo. References
# TapeExecutor/TorchExecutor/MlxExecutor directly, so it needs all three
# backends linked (same gate as `example-transfer`). Unblocked by tape's
# F32 storage + kernel coverage — every cell is first-class for both
# precisions.
ifeq ($(HAVE_ALL_MULTI_BACKENDS),yes)
example-precision-demo: install
	$(IDRIS2) $(IDRIS_FLAGS) -o precision-demo $(EXAMPLE_SRC)/Example/PrecisionDemo.idr
	cp $(LIB) $(BUILD)/exec/precision-demo_app/
	./$(BUILD)/exec/precision-demo $(PRECISION_DEMO_ARGS)
else
example-precision-demo:
	@echo "skipped: example-precision-demo needs $(MULTI_BACKEND_REQUIRED) linked (e.g. BACKEND=tape,torch,mlx); have BACKEND=$(BACKEND)"
endif

# SafeTensors checkpoint demo (formerly the Example/Transfer.idr
# content). Per-phase BACKEND= invocation; `example-checkpoint-demo`
# drives the tape→mlx→torch on-disk round-trip via three calls.
example-checkpoint: install
	$(IDRIS2) $(IDRIS_FLAGS) -o checkpoint $(EXAMPLE_SRC)/Example/Checkpoint.idr
	cp $(LIB) $(BUILD)/exec/checkpoint_app/
	./$(BUILD)/exec/checkpoint $(SEED_FLAG) $(CHECKPOINT_ARGS)

example-checkpoint-demo:
	@echo "=== Phase 1: Train on tape ==="
	$(MAKE) BACKEND=tape example-checkpoint CHECKPOINT_ARGS="--mode train --epochs 500 --save $(SCRATCH_DIR)/checkpoint.safetensors"
	@echo ""
	@echo "=== Phase 2: Continue on mlx ==="
	$(MAKE) BACKEND=mlx example-checkpoint CHECKPOINT_ARGS="--mode continue --load $(SCRATCH_DIR)/checkpoint.safetensors --epochs 500 --save $(SCRATCH_DIR)/checkpoint2.safetensors"
	@echo ""
	@echo "=== Phase 3: Infer on torch ==="
	$(MAKE) BACKEND=torch example-checkpoint CHECKPOINT_ARGS="--mode infer --load $(SCRATCH_DIR)/checkpoint2.safetensors"

example-matmul-bench: install
	$(IDRIS2) $(IDRIS_FLAGS) -o matmul-bench $(EXAMPLE_SRC)/Example/MatmulBench.idr
	cp $(LIB) $(BUILD)/exec/matmul-bench_app/
	$(STDBUF) ./$(BUILD)/exec/matmul-bench $(MATMUL_BENCH_ARGS)

# Idris-level rank-3 broadcast microbench. Counterpart to the
# `bench-rank3-broadcast{,-wrapped}` C harnesses; calls `primMul` in a
# tight loop on `[6, 32, 32] x [6, 1, 32]` — same shape and iteration
# counts. The delta vs the wrapped C bench is the Scheme wrap layer
# (cached foreign-procedure dispatch + tensor-handle-v2 unwrap/wrap +
# guardian register). Identical wrap structure across all three
# backends — any wrap-layer overhead measured here applies symmetrically.
example-rank-broadcast-bench: install
	$(IDRIS2) $(IDRIS_FLAGS) -o rank-broadcast-bench $(EXAMPLE_SRC)/Example/RankBroadcastBench.idr
	cp $(LIB) $(BUILD)/exec/rank-broadcast-bench_app/
	$(STDBUF) ./$(BUILD)/exec/rank-broadcast-bench $(RANK_BROADCAST_BENCH_ARGS)

example-bench: install
	$(IDRIS2) $(IDRIS_FLAGS) -o bench $(EXAMPLE_SRC)/Example/Bench.idr
	cp $(LIB) $(BUILD)/exec/bench_app/
	@# Each benchmark runs in its own process. Sharing one process across
	@# all six accumulates allocator state that nondeterministically trips
	@# the unresolved tape stale-reader bug (high priority, unresolved).
	@for b in supervised rnn ntm ntm-copy ntm-copy-1k ntm-recall; do \
	    ./$(BUILD)/exec/bench $$b || exit $$?; \
	done

example-profile: install
	$(IDRIS2) $(IDRIS_FLAGS) -o profile $(EXAMPLE_SRC)/Example/Profile.idr
	cp $(LIB) $(BUILD)/exec/profile_app/
	./$(BUILD)/exec/profile

sweep: backend
	python3 scripts/sweep.py --parallel 4

sweep-quick: backend
	python3 scripts/sweep.py --parallel 4 --quick
