# Tape F64 large-LM memory: which fix to take

On the tape backend's default F64, HfLlama-3.2-1B dies partway through greedy decode on a 16 GB VM with Chez's `Exception: invalid memory reference`, and HfBitNet-2B-4T died the same way in its one recorded F64 run. This note answers two questions:

1. Which of the three fix options to take: (a) declare tape F64 large-LM inference out of scope on a 16 GB machine, (b) let `resetForEval` release arena chunks beyond a working budget, or (c) back persistent params with an `mmap` of the safetensors file.
2. Would packed-ternary storage on tape remove HfBitNet's per-forward F64 dequant intermediate?

**Answers: take (a), and packed-ternary storage would remove nothing, because tape already stores and reads the BitLinear weights packed.** No code changes with this note.

## How the crash happens

`arena_new_chunk` in `packages/backends/backend_tape/arena.c` calls `malloc` for a new chunk and does not check the result. When the process is near the machine's memory ceiling, `malloc` returns `NULL`, `arena_alloc` hands back an offset from `NULL`, and the first write through it faults. Chez reports the fault as `invalid memory reference`, with no hint that memory ran out.

`resetForEval` (tape: `backend_reset_for_eval` → `tape_reset` → `arena_reset`) sets each chunk's `used` to zero and keeps every chunk. A later forward reuses a kept chunk only if it is large enough; otherwise `arena_alloc` splices a new chunk in front of it, so the arena holds the largest forward seen so far plus any undersized chunks left behind.

## Where HfLlama's memory goes

Llama-3.2-1B has 1.24 B parameters. Tape stores every float parameter as an 8-byte `double` at F64, and as a 4-byte `float` at F32:

| | F64 | F32 |
|---|---:|---:|
| parameters | 9.9 GB | 4.9 GB |
| one forward's arena, recorded at the crash | about 5 GB | about 2.5 GB |
| working set | about 15 GB | about 7.5 GB |

The parameters alone take 62% of a 16 GB VM at F64, before the operating system, the Chez heap and the arena. The load path adds a transient on top: `load_entry_into` in `packages/backends/safetensors.c` reads each tensor's raw bytes and converts them into a separate `double` buffer before copying into the parameter, so loading the 128256 × 2048 embedding briefly holds about 0.5 GB of BF16 plus 2.1 GB of `double` beside the 2.1 GB parameter.

## The three options

### (a) Out of scope on 16 GB: take this

`TAPE_DTYPE=F32` already halves tape's storage, and both models complete greedy decode on the 16 GB VM with it: HfLlama in about a minute, and HfBitNet in 10 m 57 s (perf log, 2026-07-28, `"tape_dtype": "F32"`). `docs/develop/llm-inference.md` already lists tape F32 as the HfLlama command and says the default F64 does not fit.

F64 has nothing to offer an inference run of a BF16 checkpoint: the weights carry 8 significant bits, and F32's 24 already hold them exactly. F64 earns its cost in gradient checks and small training examples, which are far below this size. So tape F64 inference of a model with a billion or more parameters is out of scope on a 16 GB machine, and F32 is the supported tape path for it.

The build already acts on this. `mk/config.mk` sets `TAPE_DTYPE := F32` (and the torch and mlx equivalents) for every target in `HF_GOALS`, which includes `example-llama-inference`, `example-bitnet-inference` and their roundtrip gates, unless the command line sets a dtype. A tape F64 large-LM run happens only when someone asks for F64 explicitly, or builds outside those targets with the default dtype.

### (b) Release arena chunks between forwards: not now

Releasing chunks beyond a budget in `resetForEval` bounds what the arena keeps between forwards. It does not bound what one forward needs, and it does not touch the 9.9 GB of parameters. At F64 the parameters and one forward's arena together are already about 15 GB, so on a 16 GB machine (b) moves the crash by at most a decode step or two. It would also change the arena's reuse behavior for every tape example, training included, where today's keep-everything policy avoids a `malloc` per step.

It stays worth doing for its own reason, which is § Every growing resource has a bound: the arena has no stated bound today. That is a separate change with its own measurement, not a fix for this crash.

### (c) `mmap` the safetensors file: does not apply to F64

An `mmap` lets the kernel page parameters in from the file instead of holding a private copy, but only when the bytes on disk are the bytes the backend computes with. Both checkpoints store their float tensors in BF16 (2 bytes), and tape F64 needs `double` (8 bytes), so every parameter must be converted into new memory regardless of how the file is read. The mapping would save the read buffer during load and nothing after it.

(c) applies only where the on-disk dtype equals tape's storage dtype, such as an F32 checkpoint on tape F32. It also requires the parameter code to tell mapped storage from `malloc`ed storage when freeing, and to keep mapped parameters read-only. None of the current checkpoints is in that case.

## HfBitNet and packed-ternary storage

The backlog described each tape BitLinear forward as dequantizing its ternary weight into an `[out, in]` F64 temporary, about 1.4 GB per forward across the 210 BitLinears, and asked whether packed-ternary storage would remove it.

**Tape already stores and computes with packed ternary weights.** `tensor_create_ternary_from_hf_packed_2d` (`packages/backends/backend_tape/nn/quantization/bitlinear.c`) repacks HF's `[(o+3)/4, i]` bytes into a `DT_TERNARY` tensor of `o × ((i+3)/4)` bytes, 2 bits per weight. `tensor_bitlinear_fwd_hf_quant_tape_f64` reads that buffer directly: for each output row it decodes one 2-bit slot at a time inside the dot product (`decode_slot(row, k)`). The only buffers it allocates are two `[in]` vectors (the RMS-normed and the quantized activations), freed before it returns, and the `[out]` result in the arena. `applyBitLinearHf2d` in `Transformers/BitNet.idr` calls it once per sequence row. No `[out, in]` float tensor exists at any point, so there is no intermediate for packed storage to remove.

By arithmetic from BitNet-2B-4T's shapes (hidden 2560, intermediate 6912, 30 layers, 20 query heads and 5 KV heads of 128), tape F64 holds:

| tensor | size |
|---|---:|
| `embed_tokens`, 128256 × 2560 `double`, also the LM head | 2.6 GB |
| 2.08 B ternary weights at 2 bits | 0.52 GB |
| the placeholder ternary weights `makeBitLinearHf` builds before the load replaces them | 0.52 GB |
| RMSNorm weights and scales | under 3 MB |

That is about 3.7 GB before the first forward, a quarter of HfLlama's F64 footprint. It does not account for the 2026-06-02 crash on the first BitLinear forward. That perf-log entry names commit `d9510bb`, which in this history resolves to an unrelated commit without `Transformers/BitNet.idr`, so the code that crashed cannot be read back. Tape F64 HfBitNet has no run recorded since; whether it fits today is a measurement this note does not make.

Two comments in `packages/idris-ml-examples/src/Example/BitNetInference.idr` (the module header and `genOneStep`) still say each forward dequantizes the ternary weights to float. They describe a path the tape kernel does not take.

## What follows from this

- Tape F64 inference of models with a billion or more parameters is out of scope on a 16 GB machine; `TAPE_DTYPE=F32` is the tape path for HfLlama and HfBitNet, and the HF make targets already default to it.
- An unchecked `malloc` in `arena_new_chunk` turns out-of-memory into `invalid memory reference`. Checking it and aborting with a message that names the allocation size and suggests `TAPE_DTYPE=F32` costs a few lines and makes the next out-of-memory say what it is.
- A bound on the tape arena, option (b), is its own change, measured on training examples as well as inference.
- `mmap`-backed parameters, option (c), wait for a case where the on-disk dtype matches tape's storage dtype.
