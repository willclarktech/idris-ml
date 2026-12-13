/* backend_tape/tensor.h — Tensor struct + internal dtype tags +
 * element-size / tag-translation / rounding helpers.
 *
 * Public header for multi-TU compile. Function definitions live in
 * tensor.c.
 */

#ifndef IDRISML_BACKEND_TAPE_TENSOR_H
#define IDRISML_BACKEND_TAPE_TENSOR_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>  /* fprintf for TAPE_ABORT_IF */
#include <stdlib.h> /* abort for TAPE_ABORT_IF */

/* Internal tape dtype tags. Deliberately dense (0..N) **F64 = 0** so that
   every memset/calloc-zeroed Tensor defaults to F64 without touching the
   ~27 constructors. This is NOT the cross-language RuntimeDType ABI, which
   uses the kind-major layout (closed 2026-05-23: 1=Bool, 4=U8, 8-11=I8..I64,
   13-15=F16/F32/F64, 17=BF16; 24=Binary, 25=Ternary; 0 reserved as invalid).
   The ABI dtag is mapped to/from this internal tag only at the create/cast
   boundary via `tape_tag_from_dtag`. Non-F64 tape tensors are inference/
   storage-only except F32 — F32 has real 4-byte float storage + autograd
   kernels; the rest store doubles rounded through the dtype's precision
   (the `double` lingua franca).

   Sub-byte tags (`DT_BINARY`, `DT_TERNARY`, BitNet b1.58) are reserved
   here but no kernel writes them in B1 — the tape arena's sub-byte
   storage path lands in B3 along with `tensor_bitlinear_fwd`. The
   ABI-to-internal mapping is in place so a future cast-into-Ternary
   call has a deterministic abort site rather than UB. */
enum {
	DT_F64 = 0,
	DT_F32,
	DT_BF16,
	DT_F16,
	DT_I8,
	DT_I16,
	DT_I32,
	DT_I64,
	DT_U8,
	DT_BOOL,
	DT_BINARY,
	DT_TERNARY
};

typedef struct {
	void* data; /* owned, heap-allocated; element type per dtype_tag */
	int* shape; /* owned, heap-allocated (NULL for scalar) */
	int rank;   /* 0 = scalar, 1 = vector, 2 = matrix */
	int numel;
	int requires_grad;
	int tape_idx;   /* index into tape (-1 if not tracked) */
	void* grad;     /* gradient storage (same shape/dtype as data), NULL if not allocated */
	int persistent; /* 1 = param tensor (malloc'd), 0 = intermediate (arena) */
	int dtype_tag;  /* internal DT_* tag; 0 = DT_F64 (default for zeroed structs) */
} Tensor;

/* Byte size of one element of the given internal DT_* tag. */
size_t tape_elem_size(int tag);

/* ABI RuntimeDType tag -> internal DT_* tag. Unknown dtags abort loudly. */
int tape_tag_from_dtag(int dtag);

/* Round a value through the internal dtype's representable precision,
   staying in `double` (the lingua-franca storage). */
double tape_round_to_dtype(double v, int tag);

/* Fatal precondition guard for invalid-input aborts. Logs to stderr and
   abort()s when `cond` holds. Written as ONE statement so gcov attributes the
   whole expansion (the abort included) to the single invocation line — which
   every normal-input test already executes when it evaluates the condition.
   That makes the guard line covered with NO `// GCOVR_EXCL` marker and NO
   SIGABRT death test (gcov's same-line-guard rule; see
   docs/develop/coverage-policy.md "Principled exclusions"). Use this for tape's
   loud invalid-input guards instead of an own-line fprintf+abort wrapped in
   GCOVR_EXCL. */
#define TAPE_ABORT_IF(cond, ...)                                                                   \
	do {                                                                                           \
		if (cond) {                                                                                \
			fprintf(stderr, __VA_ARGS__);                                                          \
			abort();                                                                               \
		}                                                                                          \
	} while (0)

#endif /* IDRISML_BACKEND_TAPE_TENSOR_H */
