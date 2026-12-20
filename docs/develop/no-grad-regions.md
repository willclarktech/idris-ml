# No-grad brackets as regions

Design for a no-grad bracket (`withNoGrad`, `withNoGradL`, `withNoGradKeep`) that frees the tensors it created when it exits, without a garbage collection. The principle: reclaiming memory costs time in proportion to the garbage a bracket created, never in proportion to what is live.

Today every bracket exit runs `forceMajorGc`, which is `(collect 4)`, then drains the tensor guardian, on every backend. A major collection traces the whole live Chez heap. [idris-per-op-overhead.md](idris-per-op-overhead.md#the-reinforcement-learning-examples) measured it on tape: the six bracketed RL examples spend 60 to 85 % of their time there, action selection grows with the replay buffer, and removing the call changes no result.

The first half of this page says what each backend frees at a bracket exit today. The second half designs the region. The last two sections say how the result is checked and list the implementation steps.

## What a bracket exit frees today

### The Idris side

`withNoGrad` (`Ml.Tensor.Handle`) and `withNoGradL` (`Ml.Tensor.Linear`) run the same sequence:

1. `primNoGradBegin`
2. the action
3. `forceMajorGc`: `(collect 4)`, a full collection of every generation
4. `drainManagedHandles`: pop every wrap the guardian has queued as dead and call `tensor_release_handle_<tag>` on its raw pointer
5. `primNoGradEnd`

`withNoGradKeep` adds `keepAliveRetain result` before step 3 and `keepAliveRelease result` after step 5. `withNoGradL` has no keep variant; its result must carry no tensor made inside the bracket.

Every tensor-returning FFI wraps its raw C pointer in a Chez vector `#(tensor-handle-v2 "TAG" raw)`, registers the vector with the guardian, and calls `tensor_retain_handle_<tag>` ([tensor-lifecycle.md](tensor-lifecycle.md)). The guardian learns that a wrap is dead only when a collection finds it unreachable, which is why the bracket forces one.

### tape

| call | what it does |
|---|---|
| `tensor_retain_handle`, `tensor_release_handle` | nothing (`core/lifecycle/free.c`) |
| `tensor_no_grad_begin` / `_end` | increment / decrement `no_grad_depth`; nothing else |
| `tensor_epoch_begin` / `_end` | nothing |

Tensors made inside a no-grad bracket are bump-allocated in the arena (`make_scalar`, `make_tensor`, `make_tensor_arena`). `tape_append` skips the entry while `no_grad_depth > 0`. The arena is rewound only by `tape_reset`, which `optimizer_step` and `backend_reset_for_eval` call. `tensor_create_scalar`, and `tensor_create` with `requires_grad = 1`, allocate with `malloc`, and no bracket exit or optimizer step frees them.

So on tape the forced collection and the drain free no C memory at all. They reclaim Chez heap (the wrap vectors), which Chez's own allocation-triggered collections reclaim anyway. A no-grad bracket's C allocations live until the next optimizer step; in an eval loop with no optimizer step (the final greedy evaluation every RL example runs) the arena grows for the whole evaluation. `tensor_live_count` on tape reports tape entries, so it cannot see any of this.

### torch

| call | what it does |
|---|---|
| `tensor_retain_handle`, `tensor_release_handle` | nothing (`core/lifecycle/retain.cpp`) |
| `tensor_no_grad_begin` / `_end` | nesting counter; the outermost begin creates a `torch::NoGradGuard`, the outermost end drops it |
| `tensor_epoch_begin` / `_end` | nothing |

Every `from_tensor` pushes its `at::Tensor*` box onto `intermediates_torch`, inside a no-grad bracket too (`tracking_enabled_torch` is never set false). The list is emptied by `free_intermediates` in `optimizer_step`, or by `tensor_sweep_intermediates`, which frees everything not marked by `tensor_keep_intermediate` (the decode loop's step-scoped free). Parameters go through `from_tensor_persistent` and are never on the list.

So on torch, too, the collection and the drain free no C memory. A no-grad bracket's boxes live until the next optimizer step.

### mlx

| call | what it does |
|---|---|
| `tensor_retain_handle` | `refcount++` |
| `tensor_release_handle` | `refcount--`; never deletes |
| `tensor_no_grad_begin` | at depth 0, record `g_nograd_block_start` (the next `create_id`); depth++ |
| `tensor_no_grad_end` | depth--; at depth 0 only, `mlx_sweep_generation(g_nograd_block_start)` |
| `tensor_epoch_begin` / `_end` | push / pop a marker on `g_gen_stack`; every `end` sweeps from its marker |

Each `Tensor` gets a monotonic `create_id` in its constructor and is appended to `all_tensors`. `mlx_sweep_generation(start)`:

1. `mx::eval` of `data` (and `grad`) of every tensor in `all_tensors`, so the deletions below are leaf decrements rather than recursive teardown of lazy graphs;
2. for each tensor in `all_tensors`:
   - `refcount == 1` and `create_id >= start`: the wrap's own retain is the only holder. The tensor is made a husk: its `data` and `grad` are pointed at one shared empty scalar, which drops its device buffer, but the struct stays allocated, because its wrap is still registered with the guardian and a later drain will call `tensor_release_handle` on that address;
   - `refcount == 0`, any `create_id`: deleted;
   - otherwise kept;
3. `mx::clear_cache()`.

The forced collection matters on mlx in one way: when it runs just before the sweep, the drain brings every unreachable wrap's tensor to `refcount == 0`, so the sweep deletes it outright instead of leaving a husk, and husks left by earlier sweeps are deleted once their wraps are collected. Device buffers are dropped by the sweep either way; the collection only bounds the number of husk structs in `all_tensors`.

Steps 1 and 2 walk all of `all_tensors`, parameters and long-lived state included, so even without the collection the sweep is proportional to the live tensor count, not to the bracket's garbage.

`Ml.Train.Engine.withEpoch` and `Ml.Fit.runPass` also call `forceMajorGc` and drain, gated to mlx, before an epoch sweep and after every batch respectively.

### The guardian, the generation-scoped free and `KeepAlive`

- The guardian is the only path by which a wrap's retain is ever released. On tape and torch that release does nothing; on mlx it is what turns a husk or a wrap-held tensor into a deletable one.
- The generation-scoped free exists only on mlx. It runs at the outermost no-grad exit and at every `tensor_epoch_end` (`withEpoch`, `withGenFree`, `withGenFreeL`), and it is independent of the collection: membership is `create_id >= start`, not reachability. It drops device buffers immediately but cannot free the structs it husks without a later collection.
- `KeepAlive` retains a result's tensors before the sweep and releases them after it. On mlx the tensor is at `refcount == 2` during the sweep and is spared; afterwards it is back at 1 with its original `create_id`, so the next enclosing epoch sweep husks it unless something retains it again. On tape and torch, `keepAliveRetain` and `keepAliveRelease` do nothing, and nothing would have freed the tensor anyway.

The `withNoGrad` comment says the exit "deletes every wrap-only handle created inside the block". That is true on mlx at the outermost exit (as a husk, not a delete), and on no backend at a nested exit.

## The region

A region is a contiguous run of allocations, opened by a bracket's begin and closed by its end. The bracket's exit frees every member that has not escaped, by walking the region, never the live heap.

### Membership

A tensor belongs to the innermost open region at the moment its C constructor runs. Each backend already orders its allocations, so membership is a mark taken at begin:

| backend | mark | members at exit |
|---|---|---|
| tape | arena position (chunk, `used`) plus the arena's reset count; plus the length of a new per-region list of `malloc`'d tensors (`tensor_create_scalar`, grad-tracked `tensor_create`) | arena bytes above the mark, and the list's tail |
| torch | `intermediates_torch.size()` and `all_pairs_torch.size()` | the tail of each list |
| mlx | the next `create_id` | the tail of `all_tensors` with `create_id >= mark`, found by binary search (the vector is in `create_id` order, and every sweep compacts it in order) |

This includes C-internal temporaries that never got a wrap. Tensors made before the bracket opened, such as the observation tensor `dqn` builds just before its action-selection bracket, are outside it.

On the Scheme side, each open region also holds a list of the wraps created in it. The FFI wrapper template pushes the new wrap onto the current region's list when a region is open, and registers it with the guardian only when none is.

### Escape

Linear types do not stop a tensor from leaving a bracket. Only models are linear; tensors are unrestricted ([linear-types-and-effects.md](linear-types-and-effects.md#why-tensors-stay-unrestricted-the-principled-boundary)), so a bracket's result type can hold one. What linearity does give is that the threaded model is returned, not kept by a stale handle. The design makes every escape explicit and checks the rest at run time:

1. **Every bracket result has a `KeepAlive` instance.** `withNoGrad` and `withNoGradKeep` become one function with a `KeepAlive a` constraint, and `withNoGradL` gains the same constraint on its result, the threaded model included. Scalars, strings, `()` and host vectors keep their no-op instances, so the common bracket pays nothing. A result type that holds tensors and has no instance does not compile.
2. **Models get `KeepAlive` instances** that walk the tensors a model carries outside the parameter registry (recurrent state, running statistics, masks). Registered parameters need no keep: they are C-owned (below).
3. **`keepAliveRetain` marks a wrap as kept in the current region.** At exit the kept tensor moves to the parent region: it stays allocated, and its wrap moves to the parent's list. At the outermost exit, a kept tensor is unscoped again: its wrap is registered with the guardian, and it has exactly the lifetime an unscoped tensor has today on its backend (the arena until `tape_reset`, the intermediates list until `optimizer_step`, the refcount on mlx). `keepAliveRelease` is no longer needed and goes away.
4. **C ownership is an escape.** On mlx, a member with `refcount` above its wrap's own retain is held by a tape entry or the parameter registry; it moves to the parent like a kept tensor. On tape and torch, registered tensors are never region members (`malloc` and `from_tensor_persistent` respectively), so the case does not arise. Registering an arena tensor as a parameter inside an open no-grad region on tape is refused with an abort that names the parameter.
5. **A freed tensor's wrap is disarmed.** At exit, slot 2 of every wrap in the region's list whose tensor was freed is set to 0. A later use passes a null pointer to C instead of reading freed or recycled memory; a later guardian drain calls release on 0, which every backend already ignores. Under a check flag in the template, the Scheme unwrap tests slot 2 and raises an error naming the FFI, so a missing `KeepAlive` is reported at its first use.

Disarming the wrap is what lets mlx delete a member outright instead of making a husk: the husk exists only so that a later drain does not write to freed memory, and a disarmed wrap no longer points at that memory.

### Exit

`tensor_region_end` takes the region's wraps as one bytevector of raw pointers, each with a kept flag, frees every member that is neither kept nor C-owned, and writes back for each wrap the pointer it now holds: the same one, a relocated one (tape), or 0. The Scheme side copies those values into slot 2 and appends the surviving wraps to the parent's list. One FFI call per exit, whatever the region's size.

| backend | work at exit |
|---|---|
| tape | copy the kept tensors (struct, data, shape) to scratch, rewind the arena to the mark, copy them back (they now sit in the parent's part of the arena), free the region's `malloc`'d tensors. If `tape_reset` ran since the mark (its reset count moved), the region's arena is already reclaimed and only the `malloc` list is freed. Grad-mode regions do not rewind: tape entries point into the arena, and `tape_reset` already frees them per step. |
| torch | for the tail of `intermediates_torch`: keep the kept boxes, compacted to the mark, and `delete` the rest; delete the tail of `all_pairs_torch`. Deleting a box drops one reference; an autograd graph that still holds the tensor keeps its storage. |
| mlx | `mx::eval` of the region's members only, then delete every member that is neither kept nor C-owned, compact the tail, and run `mx::clear_cache()` at the outermost exit only. |

**mlx device buffers.** Deleting a member drops its `mx::array` references. A buffer that a pending graph still uses (a kept tensor's, or a pre-region tensor updated in place, as in SAC's Polyak sync) stays alive through mlx's own reference count until that graph is evaluated, and command buffers in flight hold their inputs until they complete. Freed buffers return to mlx's allocator cache, and `clear_cache` at the outermost exit returns them to Metal, which keeps the per-process buffer count bounded as the sweep does today. Evaluating only the members, rather than all of `all_tensors`, relies on the members' graphs being the only ones whose teardown the exit triggers; pre-region tensors whose lazy graphs reference members hold their own references. The intermittent mlx-gpu teardown crash that motivated evaluating everything is the regression to watch (step 6 below runs the transformer on mlx-gpu).

### Nesting

Regions form a stack, one per backend in C and one in Scheme, and every exit frees its own region, not only the outermost. A kept tensor moves one level out per exit, so an inner region never frees what an outer one still needs.

On mlx this replaces both `g_nograd_block_start` and `g_gen_stack` with one stack, so a no-grad region inside an epoch region (or the reverse) frees in strict last-in, first-out order. The no-grad state (tape's depth counter, torch's guard, mlx's depth counter) is unchanged and independent of the region stack.

`ppo` opens a bracket per rollout step and recurses inside it, so 256 brackets nest and exit back to back when the rollout returns. With regions, each exit frees one step's tensors: 256 exits cost 256 steps' worth of freeing, against 256 full collections today. Peak memory still holds all 256 steps, because the recursion keeps every level open; moving the recursive call outside the per-step bracket (a change to the example, listed below) makes the peak one step.

### Why no collection is needed

- Membership comes from allocation order, so finding a region's tensors reads the region's own range.
- Escape is declared (`KeepAlive`) or visible to C (a refcount, a registration), so deciding what survives needs no reachability.
- A freed tensor's wrap is disarmed, so nothing has to wait for Chez to prove the wrap dead before the C memory is freed.

The cost of an exit is the region's member count plus its kept tensors on torch and mlx, and the kept bytes on tape (the rewind itself is constant). The replay buffer, the parameters and every other live object are never visited. Chez still collects the dead wrap vectors on its own allocation-driven schedule; they die young, so the young-generation collections that find them stay cheap.

### The guardian afterwards

The guardian is registered only for wraps created outside any region and for kept tensors leaving the outermost region: parameters, long-lived state, results deliberately kept across brackets. Its drain runs where it does today. Once grad-mode brackets also become regions (the last step), the forced collections in `withEpoch` and `Ml.Fit.runPass` go too, and the guardian is the backstop for long-lived tensors only.

## How the result is checked

1. **Results.** For each of `dqn`, `mountain-car`, `mountain-car-cont`, `sac`, `a2c` and `ppo`, run `scripts/perf-run.sh <name> <lane> --seed 42` (with `--epochs 150` for `mountain-car` and `--epochs 12000` for `sac`, as in the probe) on tape, torch, mlx and mlx-gpu, before and after. The `RESULT` line is identical on each lane.
2. **Speed.** On tape, `PERF_MS_PER_EP` is near the probe's "collection removed" figures: `dqn` 160.3, `mountain-car` 310.5, `mountain-car-cont` 5.73, `sac` 5.79, `a2c` 3.58, `ppo` 435.2 ms/epoch (machine noise aside, within about 10 %).
3. **Memory.** The epoch log's `handles=`, `peakhandles=` and `cur=` stay flat over the run on every lane. On tape, whose live count reports tape entries, a new arena probe (`tensor_arena_used_bytes`, logged beside them) stays flat across the final evaluation, where today it grows.
4. **Step time.** A test in `make test` times a fixed bracket (a few tensor ops on a small batch) over a few hundred exits twice: with a small live heap, then with a large one (a few million live Chez objects standing in for a replay buffer). It fails if the second mean exceeds twice the first. The probe's `dqn` stamps show the forced collection failing it: action selection grows from 2.5 to 5.6 ms as the buffer fills, against 63 to 99 µs without the collection. A companion C unit test per backend (`make test-unit-c-{tape,torch,mlx}`) checks the region semantics: members freed, kept tensors moved to the parent, C-owned tensors untouched, nested regions freed in order, and the live count back to its value before the region.
5. **Escapes.** The full example matrix (`make test-e2e-examples`) under the template's check flag, so a missing `KeepAlive` raises at its first use instead of passing on tape and torch.

## Implementation steps

Each line is a proposed issue, in order.

1. Gate the forced collection in `withNoGrad`, `withNoGradL` and `withNoGradKeep` to mlx, as `fit` does, since it frees no C memory on tape or torch, with the step-time test above.
2. Add a tape arena probe (`tensor_arena_used_bytes`) and log it beside `handles=` so tape's no-grad memory is visible.
3. Add `tensor_region_begin` / `tensor_region_end` to `backend.h` and the three backends (arena mark and rewind, intermediates tail, `create_id` tail), with C unit tests on each.
4. Make the FFI wrapper template push new wraps onto the open region's list instead of the guardian, and write back slot 2 at region exit.
5. Require `KeepAlive` on every no-grad bracket result, merge `withNoGrad` into `withNoGradKeep`, and give models instances for the tensors they carry outside the registry.
6. Switch `withNoGrad` and `withNoGradL` to regions and delete their forced collection, checked by the six RL `RESULT` lines, ms/epoch and flat memory on every lane, the transformer included on mlx-gpu.
7. Add the template's check flag that raises on a disarmed wrap, and run the example matrix under it.
8. Move `ppo`'s recursive rollout call outside the per-step no-grad bracket so the rollout's peak memory is one step.
9. Put `withGenFree`, `withEpoch` and `fit`'s per-batch mlx drain on the region stack, and delete mlx's husks and the remaining forced collections.
10. Rewrite [tensor-lifecycle.md](tensor-lifecycle.md) and add the decision to [design-decisions.md](design-decisions.md) once regions ship.
