# On-demand weight loading: a survey, and which approach fits idris-ml

Can idris-ml run a model whose parameters do not fit in the machine's memory, by loading weights from disk as the forward needs them? This page surveys the open-source projects that do this, says what each one loads and when, what it costs per token in disk reads, and how large a model each reports on how little memory. It then says which approach fits tape, torch and MLX and the safetensors loader, and names a first slice with the measurement that shows it works.

**Answer: yes, for inference, in two steps.** The first is a memory-mapped checkpoint in the compute dtype on tape F32 (the llama.cpp approach), because it is a backend-local change and needs no change to the Idris model records. Layer-by-layer streaming (the AirLLM and Accelerate disk-offload approach) is the second, because it is the only approach that reaches a GPU device's memory. Sparsity-aware and mixture-of-experts loading waits for a model that has the sparsity. No code changes with this page.

Facts about each project were read on 2026-12-16 from the page each row links. Model sizes and speeds are what each project reports about itself; none was reproduced here.

## What has to fit today

HfLlama-3.2-1B (`unsloth/Llama-3.2-1B`) has 1.24 B parameters, stored as BF16 in a 2.5 GB `model.safetensors`. Its embedding (128256 × 2048) is tied to the LM head, so every decode step reads the whole 1.05 GB embedding at F32 once, in the LM head's matrix product.

| at tape F32 | size |
|---|---:|
| parameters, 4 bytes each | 4.9 GB |
| one forward's arena, recorded at the F64 crash and halved | about 2.5 GB |
| load transient, largest tensor (BF16 read buffer and `double` buffer) | about 2.6 GB |

Three things put the whole model in memory at once, and an on-demand loader has to remove all three:

1. **Construction fills every parameter.** `Transformers.Llama.fromPretrained` builds the model with `hfLlamaModel`, whose `makeLlamaLinear` and `makeLlamaEmbedding` call `tparam2dNormal`, a normal(0, 0.02) fill. Every page of the 4.9 GB is written before the checkpoint is opened.
2. **The load copies into those parameters.** `load_entry_into` in `packages/backends/safetensors.c` reads each tensor's bytes with `fread`, widens them into a `double` buffer and calls `param_load_data`, which narrows into the parameter's own storage.
3. **The parameters are `malloc`ed and owned.** Tape's `Tensor.data` is "owned, heap-allocated" (`backend_tape/tensor.h`); torch's `create.cpp` builds a parameter with `torch::from_blob(...).clone()`; MLX's parameters are evaluated arrays. Nothing lets the operating system drop a parameter's pages and read them back.

Accelerate's guide names the same first two steps for PyTorch ("we load a full version of the model in RAM, and spend some time randomly initializing the weights (which will be discarded in step 3)") and answers them with `init_empty_weights`, which builds the model on PyTorch's `meta` device, where a tensor has a shape and no storage.

## The approaches

The projects fall into four families by what decides which bytes are in memory.

1. **Memory-mapped checkpoint.** The file is mapped into the address space and the parameters point into the mapping. The kernel reads a page on first touch and may drop a clean page under memory pressure, because the file still holds it. Nothing in the program decides what is resident; the page cache does. It works only when the bytes on disk are the bytes the kernel computes with.
2. **Layer-by-layer streaming.** The program reads one layer's weights (or a few) into memory just before that layer's forward and frees them after it. The program decides what is resident, so the bound is chosen and named: one layer, plus whatever is prefetched. The bytes can be converted on the way in, so the on-disk dtype need not match the compute dtype.
3. **Tiered offload with a placement policy.** Each layer or tensor is assigned to GPU, CPU memory or disk ahead of time, by a fixed map or by a cost model, and copied to the compute device for its forward. These systems target a GPU, and most of them earn their speed from large batches that reuse each loaded weight many times.
4. **Sparsity-aware and expert-aware loading.** Only the weights a token activates are read: the routed experts of a mixture-of-experts layer, or the feed-forward neurons a predictor expects to be non-zero. A cache keeps the frequently used ones. Per-token reads are a fraction of the model, but only for models that have this sparsity.

## The projects

| project | family | licence | last release | what is loaded, and when | disk reads per token | largest reported, on what memory |
|---|---|---|---|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | 1, 3 | MIT | v1.2.0, 2026-12-16 | maps the GGUF file; pages are read on first touch and dropped by the kernel under pressure. `--mlock` pins them; `-ngl` puts the first N layers on the GPU, `--cpu-moe` / `-ot` keep chosen tensors (experts) in CPU memory | none once resident; when the file exceeds free memory, up to the whole file per token (a user on a 16 GB machine saw the full weights re-read for each token, [discussion 638](https://github.com/ggml-org/llama.cpp/discussions/638)) | no figure for a model larger than memory; the project says an oversized mapped model runs but is slow |
| [safetensors](https://github.com/huggingface/safetensors) | 1 | Apache-2.0 | 0.8.0, 2026-06-09 | a format and reader: an 8-byte header length, a JSON header of offsets, raw tensor bytes. `safe_open(...).get_tensor(key)` reads one tensor; the README notes lazy loading and that on CPU, with the file in the page cache, loading "can truly be zero-copy" | whatever the caller touches | not a runner |
| [PyTorch `torch.load(mmap=True)`](https://docs.pytorch.org/docs/stable/generated/torch.load.html) | 1 | BSD-3-Clause | (PyTorch) | "the file is mapped rather than loading all the storages into memory"; storages are read when accessed | as llama.cpp | not a runner |
| [MLX](https://github.com/ml-explore/mlx) `mx.load` | 1, lazily | MIT | 0.32.5, 2026-11-25 | `load_safetensors` (`mlx/io/safetensors.cpp`) reads only the header; each array is a `Load` primitive holding the reader and the byte offset, and its bytes are read when the array is evaluated. Once evaluated, the array owns a buffer | each weight once, at first evaluation | not a runner |
| [mlx-flash](https://github.com/matt-k-wong/mlx-flash) | 2 | MIT | none published (roadmap names v0.4.0) | wraps each layer of an MLX model, maps the safetensors lazily, evaluates layer by layer, and paces `pread`s ahead of the layer that needs them | up to the whole model when it exceeds memory | Nemotron-30B (17.8 GB) on a 16 GB MacBook Air; "70B+ on 32 GB+" is claimed without a measurement. Decode at half of plain MLX's speed on a model that fits (51.1 against 101.1 tok/s) |
| [AirLLM](https://github.com/lyogavin/airllm) | 2 | Apache-2.0 | 4.0.1, 2026-11-23 | first splits the checkpoint into one file per decoder layer on disk; then holds "one layer on the GPU at a time", prefetching the next (Llama only). Optional 4- or 8-bit block quantization shrinks what is read | the whole model per token ("each new token streams all layers from disk") | Llama-3 70B on a 4 GB GPU; README claims up to DeepSeek-V3 (671B) on about 12 GB and a 2.8 T model on 3.72 GB of VRAM. No tokens per second published |
| [Accelerate](https://huggingface.co/docs/accelerate/concept_guides/big_model_inference) big-model inference | 2, 3 | Apache-2.0 | 1.16.0, 2026-11-16 | `init_empty_weights` builds on the `meta` device; `device_map` places each module on a GPU, `"cpu"` or `"disk"` (fill GPUs, then CPU memory, then disk). Hooks move a module's weights to the GPU before its forward and free them after; disk-offloaded weights are memory-mapped arrays written to an offload folder. No prefetch | every offloaded byte, every forward | the guide's example is BLOOM-176B across 8 × 80 GB; disk offload "might be very slow" without NVMe |
| [FlexGen / FlexLLMGen](https://github.com/FMInference/FlexLLMGen) | 3 | Apache-2.0 | archived 2024-12-01, no releases | a linear-programming cost model places weights, activations and KV cache across GPU, CPU and disk; a block schedule reuses each loaded weight across many sequences and overlaps I/O with compute; weights and cache compressed to 4 bits | the whole offloaded model per forward, amortized over the batch | OPT-175B on a 16 GB T4 with 208 GB of DRAM and 1.5 TB of SSD, 0.69 tok/s (1.12 compressed), throughput at large batch |
| [DeepSpeed ZeRO-Inference](https://github.com/deepspeedai/DeepSpeedExamples/blob/master/inference/huggingface/zero_inference/README.md) | 3 | Apache-2.0 | DeepSpeed 0.20.3, 2026-12-11 | weights offloaded to CPU memory or NVMe and fetched to the GPU per layer; optional pinned memory; 4-bit weights; KV cache offload | the whole offloaded model per forward, amortized over the batch | OPT-175B and BLOOM-176B on one 48 GB A6000 with 252 GB of host memory; OPT-175B at 2.26 tok/s, batch 24 |
| [vLLM](https://github.com/vllm-project/vllm) `--cpu-offload-gb` | 3 | Apache-2.0 | v0.35.0, 2026-12-08 | keeps that many GiB of each GPU's weights in CPU memory and reads them over unified virtual addressing in every forward ("a virtual way to increase the GPU memory size"); `--offload-group-size` with `prefetch` offloads layer groups with asynchronous prefetch | the offloaded GiB, per forward, over the CPU-GPU link | help text: a 13 B BF16 model (26 GB) on a 24 GB GPU with 10 GiB offloaded |
| [LLM in a flash](https://arxiv.org/abs/2312.11514) (Apple, ACL 2024) | 4 | paper | v3, 2024-07-30 | keeps parameters in flash; predicts which feed-forward neurons a token activates, reads only those, keeps recently used neurons ("windowing"), and stores each neuron's up and down rows together so a read is one larger contiguous chunk ("row-column bundling") | a fraction of the feed-forward weights, set by the model's activation sparsity | models up to twice the available DRAM; 4–5× faster than naive loading on CPU, 20–25× on GPU |
| [PowerInfer](https://github.com/SJTU-IPADS/PowerInfer) | 4 | MIT | none published | profiles which neurons are "hot" (activated for most inputs) and preloads them on the GPU; "cold" neurons run on the CPU; predictors decide per token; `--vram-budget` caps the GPU share | none from disk; the model lives in CPU and GPU memory together | OPT-175B evaluated on one 24 GB RTX 4090; 13.20 tok/s average across its models. PowerInfer-2 runs TurboSparse-Mixtral-47B on a phone at 11.68 tok/s. Needs ReLU-sparse models |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) | 3, 4 | Apache-2.0 | v0.7.2, 2026-10-15 | mixture-of-experts: hot experts on the GPU, cold experts on the CPU | none from disk | DeepSeek-R1 / V3 on one 24 GB GPU with 382 GB of DRAM |
| [flash-moe](https://github.com/danveloper/flash-moe) | 4 | none stated | none published | dense weights (5.5 GB) mapped and resident; the 4 routed experts per layer (about 6.75 MB each) read with parallel `pread` per token; caching left to the page cache (about 71% hit rate). Mapping the expert files was about 5× slower than `pread` | about 1.6 GB of experts touched per token, about 0.5 GB of it from SSD at that hit rate (derived from its figures) | Qwen3.5-397B-A17B (120 GB quantized) on a 48 GB M3 Max, 4.36 tok/s at 4-bit experts |
| [Colibri](https://github.com/JustVugg/colibri) | 4 | Apache-2.0 | release badge, no date shown | one C file; the dense backbone (9.9 GB at int4) resident; routed experts read from NVMe as the router selects them, behind a per-layer LRU cache, a learned "hot store" of pinned experts, and the page cache | about 11 GB of routed experts change between tokens; reads depend on the cache | GLM-5.2 (744 B, 40 B active) in about 25 GB of RAM at 0.05–0.1 tok/s cold, 2–4 tok/s warm; 1.83 tok/s on a 128 GB CPU-only machine |
| [ds4](https://github.com/antirez/ds4) `--ssd-streaming` | 4 | not stated on the page read | not stated | non-routed weights resident; routed experts in a bounded cache (`--ssd-streaming-cache-experts 32GB`, or a slot count), misses read from the GGUF file | not stated | GLM 5.3 Flash Q4_K (177.8 GiB) on a 128 GB M5 Max at 11.9–14.9 tok/s |

Projects that were found but are not rows: Janas-LLM and pytllm (expert streaming, self-reported figures only), and Petals (splits a model across machines over a network, which is a different problem from one machine's memory).

### Per-token disk reads for a dense model

For a dense model such as HfLlama, families 1 and 2 read the same bytes. Each decode step uses every weight once, in layer order, so when the weights exceed what memory can cache, the step reads about `weights − resident` bytes, and a least-recently-used cache facing a cyclic scan larger than itself keeps almost nothing useful (each page is evicted just before its next use). The llama.cpp report of the full file read for every token is this case. A program that pins a fixed prefix (the embedding, the first k layers) and streams the rest does better than the page cache, because the pinned bytes are never evicted to make room for bytes that will themselves be evicted.

For HfLlama at F32 on a machine with 4 GB free, that is roughly 4.9 GB minus whatever the arena leaves free, read per token. At 2–3 GB/s of NVMe throughput that is one to two seconds per token before any compute, against tens of tokens per second when the model fits. The approach unlocks models that otherwise do not run; it does not make them fast. Family 4 is what makes large models usable at speed, and it needs a model whose structure lets a token skip most of its weights.

## What fits idris-ml

### Tape

Tape computes on its own storage: `void* data` in the parameter's dtype. Its BF16 and F16 are held as `double` internally (the `TAPE_DTYPE` comment in `mk/config.mk`: "F32 is the only sub-F64 dtype that actually halves storage"). So tape can point a parameter into a mapping only when the file holds F32 for tape F32, or F64 for tape F64. The HF checkpoints hold BF16.

[tape-f64-large-lm-memory.md](tape-f64-large-lm-memory.md) set the mapping aside for this reason: converting BF16 to the compute dtype needs new memory. Two of the surveyed projects remove that objection by converting ahead of the read, not after it:

- **Convert once, on disk.** AirLLM rewrites the checkpoint into per-layer files before the first run, and Accelerate writes disk-offloaded weights as memory-mapped arrays into an offload folder. An F32 copy of HfLlama's checkpoint is a 4.9 GB file; tape F32 maps it, and the conversion costs disk space, not memory. The same holds for F64 (a 9.9 GB file), which reopens option (c) of that note for any machine with the disk, though F64 still has nothing to offer a BF16 checkpoint's inference.
- **Convert per layer, on load.** A streaming loader reads one layer's BF16 bytes, converts them into that layer's F32 or F64 parameters, and frees them after the forward. Memory holds one layer's converted weights, not the model's.

The first needs no change to the Idris model: the parameters are the same handles, and only where their bytes live changes. The second needs the forward to load and release each block, which touches `applyBlocks` and the linear model records.

### Torch

On CPU, libtorch computes on any tensor that `from_blob` wraps, including one inside a mapping, so the change is the same as tape's: skip the `.clone()` for a mapped parameter. With `TORCH_DTYPE=BF16`, whose storage is a real 2-byte BF16 (`mk/config.mk`: "Llama-3.2-1B drops 5 GB → 2.5 GB"), torch could map the original HF file with no conversion. On MPS or CUDA the weights must be copied into device memory before a kernel reads them, so a mapping helps only the load; the device needs family 2 or 3.

### MLX

MLX's `load_safetensors` already defers each tensor's read to evaluation, which removes the load transient but not the resident copy: once evaluated, the array owns a buffer, and on Apple silicon that buffer is unified memory the kernel cannot drop. mlx-flash gets on-demand behavior by evaluating one layer at a time and letting the arrays go; that is family 2, done in Python above MLX. In idris-ml it would be the same streaming forward as tape's second step, with each block's weights re-created from the `Load` arrays per forward.

### The safetensors loader

The format already allows a mapped load: the data region starts at `8 + header_size`, and each tensor sits at a byte offset in it. A parameter can point into the mapping if its offset is aligned to its element width; the writer in `param_save_core` pads the header to 8 bytes, and in an all-F32 file every offset is a multiple of 4. A mapped load replaces `fread` and the `double` buffer with a pointer, and the dtype gate it keeps is strict: a mapped parameter's on-disk dtype must equal its storage dtype, with no `allow_cast`.

## Recommendation

1. **Now: mapped parameters on tape F32 (family 1), inference only.** It is the smallest change that runs a model larger than memory, it sits inside the C backend and the safetensors loader, and the page cache handles eviction without a policy of idris-ml's own.
2. **Next: the same on torch CPU**, including BF16 against the unconverted HF file.
3. **Then: a streaming forward (family 2)** that loads, converts and frees one block at a time, with prefetch of the next block. It serves GPU devices on all three backends and keeps the memory bound in the program, chosen and named, rather than in the page cache. It is a design change to the `Nn` model records and needs its own design note first.
4. **Later, and only with a model that has the sparsity: expert-aware loading (family 4).** idris-transformers has no mixture-of-experts model today.

Family 3's batch-amortized offload (FlexGen, ZeRO-Inference) is not recommended: idris-ml's inference examples decode one sequence, so there is no batch to amortize a weight read over.

### First slice

Run HfLlama-3.2-1B at tape F32 to the end of its greedy decode on a machine with less free memory than its 4.9 GB of F32 weights. It has three parts, each small:

1. **A converter** that writes an F32 copy of a safetensors file one tensor at a time, so it runs in the memory of the largest tensor (about 1 GB for the embedding at F32), not the model.
2. **A mapped load on tape** for a `NoGrad` model: map the file read-only (`PROT_READ`, `MAP_PRIVATE`), point each parameter's `data` at its tensor's offset, and mark the tensor as not owning its data, so freeing it unmaps instead of calling `free`. Restricting it to `NoGrad` makes a write through a mapped parameter (an optimizer step) unrepresentable rather than a fault at runtime.
3. **Construction without the fill**: `fromPretrained` builds parameters that take their storage from the load, instead of `tparam2dNormal` writing 4.9 GB that the load overwrites. Without this, the fill alone exceeds the machine's memory before the file is opened.

### The measurement that shows it works

Build with memory unconstrained, then run the example binary under a memory limit below the weights. On Linux with cgroup v2:

```sh
systemd-run --user --scope --property=MemoryMax=4G --property=MemorySwapMax=0 \
	/usr/bin/time --verbose <the example's built binary and arguments>
```

A cgroup limit counts the page cache, and the kernel reclaims a clean mapped page before it kills the process, so the mapped run stays under the limit by re-reading weights. Without a cgroup, a VM with 4 GB of memory and no swap does the same.

- **Red, before the slice:** the same command is killed by the out-of-memory killer during construction (`oom_kill 1` in the scope's `memory.events`), or the tape arena's unchecked `malloc` turns the failure into `invalid memory reference`.
- **Green, after it:** exit 0, and the greedy token ids equal those of an unconstrained tape F32 run of the same prompt.
- **Recorded, through `scripts/perf-run.sh` into the perf log:** tokens per second; `Maximum resident set size`, `Major (requiring I/O) page faults` and `File system inputs` from `time --verbose`; and bytes read per decode step, from `File system inputs` × 512 divided by the tokens decoded. The expectation from the arithmetic above is several GB per step: that number, not the speed, is what the slice exists to show is bounded by the file and not by memory.

## Proposed issues

- feat: add a converter that writes an F32 copy of a safetensors checkpoint one tensor at a time
- feat: load a NoGrad model's tape parameters from a memory-mapped safetensors file
- feat: build a pretrained model's parameters without the random-init fill the load overwrites
- chore: measure HfLlama-1B tape F32 decode under a 4 GB memory limit with mapped parameters
- feat: map torch CPU parameters from safetensors without the clone, including BF16 from the HF file
- docs: design a block-streaming forward that loads, converts and frees one block at a time, with prefetch
- feat: stream HfLlama blocks on MLX GPU and torch MPS under a stated memory bound
