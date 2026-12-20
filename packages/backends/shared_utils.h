/* shared_utils.h — typedef + signatures for the backend-agnostic
 * helpers in shared_utils.c. The struct definition lives here so
 * mnist.c (which keeps the tensor-touching `mnist_get_image` /
 * `mnist_free`) and shared_utils.c (which owns the rest) agree
 * on the layout. */

#ifndef IDRISML_SHARED_UTILS_H
#define IDRISML_SHARED_UTILS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Seeded per-stream index array (DataStream). Opaque handle carrying its
 * own xoshiro256** state; reproducible from `seed`, independent of the
 * process-global rand(). See shared_utils.c for the lifecycle. */
void* create_seeded_index_array(int n, unsigned long long seed);
void* seeded_index_array_shuffle(void* handle);
int seeded_index_array_get(void* handle, int i);

/* RSS reporting. */
int get_rss_mb(void);
int get_current_rss_mb(void);

/* Bytes the machine can hand out without swapping (Linux MemAvailable;
   macOS free + inactive + purgeable pages), or 0 when the platform does
   not say. IDRISML_MEMORY_LIMIT_BYTES, when set to a whole number,
   replaces the machine's figure. */
uint64_t available_memory_bytes(void);

/* IDX-format dataset helpers (MNIST + similar) live in idx.{c,h};
 * they are deliberately outside this header because they have their
 * own struct (IdxDataset) and live outside the per-backend dispatch
 * surface (no rename header, no backend.h declaration). */

/* Process-global PRNG. SplitMix64, not libc `rand()`, whose stream is
 * implementation-defined and so differs between the Linux and macOS CI legs
 * from the same seed. Backs `Ml.Compat.Random` and the dropout mask seed. */
void idrisml_srand(uint64_t seed);
uint64_t idrisml_rand64(void);
int idrisml_rand(void);

/* Dropout mask seed — one draw from the generator above. */
int dropout_random_seed(int x);

/* Wall-clock provider — gettimeofday-based monotonic-ish millisecond
   reading. Single unified definition (compile-once, no per-backend
   rename) so multi-link builds avoid duplicate-symbol collisions
   when several backends route through the shared training port. */
double _wall_ms(void);

/* C buffer helpers (host malloc / free / element read/write).
 * Backend-agnostic; one definition for all backends. */
double* tensor_alloc_doubles(int n);
void tensor_free_doubles(double* buf);
double tensor_read_double(double* buf, int idx);
void* tensor_write_double_return(void* buf, int off, double val);

int* tensor_alloc_ints(int n);
void tensor_free_ints(int* buf);
int* tensor_write_int_return(int* buf, int off, int val);

/* Byte buffer helpers (BitNet b1.58, step B2: packed-ternary input to
 * tensor_create_ternary_packed_2d). Mirrors the int helpers above but
 * for unsigned 8-bit values. */
uint8_t* tensor_alloc_bytes(int n);
void tensor_free_bytes(uint8_t* buf);
uint8_t* tensor_write_byte_return(uint8_t* buf, int off, int val);

/* Tensor-pointer arrays (the Idris-side staging buffer used by
 * stack/cat). Stores opaque void* handles; the per-backend
 * `tensor_stack_from_array` / `tensor_cat_from_array` consumers
 * reinterpret as TensorHandle* internally. */
void** tensor_ptr_array_alloc(int n);
void* tensor_ptr_array_set_return(void* arr, int idx, void* t);
void tensor_ptr_array_free(void** arr);

/* bf16 / f16 <-> double bit conversions.
 *
 * bf16 is the high 16 bits of an IEEE-754 binary32. f16 is IEEE-754 binary16.
 * Both go through `float` then widen/narrow to `double`. Used by
 * safetensors.c (on-disk half-precision I/O) and backend_tape.c
 * (Phase 4 `tape_round_to_dtype` for DT_BF16 / DT_F16). Backend-agnostic
 * so they live here, one definition for the dylib. */
double bf16_bits_to_double(uint16_t h);
uint16_t double_to_bf16_bits(double d);
double f16_bits_to_double(uint16_t h);
uint16_t double_to_f16_bits(double d);

/* Ternary {-1, 0, +1} packing (BitNet b1.58).
 *
 * Storage: 2 bits per element, 4 elements per byte. Encoding chosen as
 * 2-bit two's complement so a sign-extending fetch of a slot yields
 * the original integer:
 *
 *   00 -> 0    01 -> +1    11 -> -1    10 -> reserved / invalid
 *
 * Within a byte, slot 0 lives in bits 0..1 (low) and slot 3 in bits
 * 6..7 (high). Inputs outside {-1, 0, +1} abort.
 *
 * `ternary_pack(values, n, out)` writes ceil(n/4) bytes to `out` and
 * returns that byte count. Trailing slots in the final byte (when
 * n % 4 != 0) are zero-padded.
 *
 * `ternary_unpack(packed, n, out)` reads ceil(n/4) bytes from `packed`
 * and writes n elements to `out`. */
int ternary_pack(const int8_t* values, int n, uint8_t* out);
void ternary_unpack(const uint8_t* packed, int n, int8_t* out);

/* Portable parameter-init RNG — opt-in cross-backend reproducibility.
 *
 * Random *parameter* init is the one construction path that historically
 * differed per backend: tape filled a host buffer from its own
 * xoshiro256++ + Box-Muller, torch called `torch::nn::init::normal_`
 * under `torch::manual_seed`, and mlx called `mx::random::normal` under
 * `mx::random::seed`. Three unrelated generators means the same seed
 * produced different weights on each backend, so no from-scratch run
 * could be compared across backends (this is what let a two-month TODO
 * row misread divergent init as a libtorch backward bug).
 *
 * Only *normal* init needed fixing: `Uniform` is filled Idris-side via
 * `randomRIO` (libc `rand`, identical everywhere), and Const/Zeros/
 * FromVect are deterministic.
 *
 * These symbols are compile-once and unified (no rename header), so
 * every backend in a multi-link dylib shares one generator and one
 * state. The generator is xoshiro256++ seeded through splitmix64, with
 * paired Box-Muller normals — the algorithm tape has always used, so
 * tape's numerics are unchanged by routing through it.
 *
 * `idrisml_portable_init_enabled()` reads the `IDRISML_PORTABLE_INIT`
 * env var once and caches it: unset/0/false/no/off → 0, anything else →
 * 1. Backends whose native init is faster (torch, mlx use fused
 * in-place kernels) consult it and only take the host-buffer path when
 * it is on; tape always uses this generator. */
int idrisml_portable_init_enabled(void);
void idrisml_portable_init_seed(unsigned long long seed);
void idrisml_portable_fill_normal(double* out, int n, double mean, double std);

#ifdef __cplusplus
}
#endif

#endif /* IDRISML_SHARED_UTILS_H */
