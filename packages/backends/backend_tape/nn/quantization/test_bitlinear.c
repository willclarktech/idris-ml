/* Tape-only Criterion suite for packed ternary weights loaded from HF layout.
 *
 * Loaded weights outlive every decode step, so they must not live in the
 * bump arena: `backend_reset_for_eval` rewinds it (`arena_reset`), and the
 * next forward's scratch allocations would reuse the weights' bytes.
 */

#include <criterion/criterion.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "backend.h"
#include "backend_tape/tensor.h"

#ifdef BACKEND_TAPE

enum {
	OUT_DIM = 8,
	IN_DIM = 16,
	HF_ROWS = (OUT_DIM + 3) / 4,
	PACKED_BYTES = OUT_DIM * (IN_DIM / 4)
};

Test(tape_bitlinear_hf_packed, weights_survive_reset_for_eval) {
	param_clear();

	uint8_t hf[HF_ROWS * IN_DIM];
	for (int n = 0; n < HF_ROWS * IN_DIM; n++)
		hf[n] = n % 2 ? 0x96 : 0x25;
	TensorHandle W = tensor_create_ternary_from_hf_packed_2d(hf, OUT_DIM, IN_DIM);
	Tensor* weight = (Tensor*)W;
	const uint8_t* packed = (const uint8_t*)weight->data;
	uint8_t before[PACKED_BYTES];
	memcpy(before, packed, PACKED_BYTES);

	double x_data[IN_DIM];
	for (int k = 0; k < IN_DIM; k++)
		x_data[k] = 0.25 * (double)(k + 1);
	double scale_data[OUT_DIM];
	for (int j = 0; j < OUT_DIM; j++)
		scale_data[j] = 1.0;
	TensorHandle x = tensor_create(x_data, (int[]){IN_DIM}, 1, 0);
	TensorHandle scale = tensor_create(scale_data, (int[]){OUT_DIM}, 1, 0);
	double y_before[OUT_DIM];
	tensor_to_doubles(tensor_bitlinear_fwd(W, scale, x, NULL), y_before);

	backend_reset_for_eval();

	double scratch[256];
	for (int n = 0; n < 256; n++)
		scratch[n] = -7.5;
	tensor_create(scratch, (int[]){256}, 1, 0);
	x = tensor_create(x_data, (int[]){IN_DIM}, 1, 0);
	scale = tensor_create(scale_data, (int[]){OUT_DIM}, 1, 0);

	cr_assert(memcmp(packed, before, PACKED_BYTES) == 0,
	          "packed ternary weights changed after reset_for_eval + scratch allocation");
	double y_after[OUT_DIM];
	tensor_to_doubles(tensor_bitlinear_fwd(W, scale, x, NULL), y_after);
	for (int j = 0; j < OUT_DIM; j++)
		cr_assert_float_eq(y_after[j], y_before[j], 1e-12, "y[%d]: got %.6f, want %.6f", j,
		                   y_after[j], y_before[j]);

	free(weight->data);
	free(weight->shape);
	free(weight);
	param_clear();
}

Test(tape_bitlinear_packed, weights_survive_reset_for_eval) {
	param_clear();

	uint8_t raw[PACKED_BYTES];
	for (int n = 0; n < PACKED_BYTES; n++)
		raw[n] = n % 2 ? 0x4D : 0x31;
	TensorHandle W = tensor_create_ternary_packed_2d(raw, PACKED_BYTES, OUT_DIM, IN_DIM, 0);
	Tensor* weight = (Tensor*)W;
	const uint8_t* packed = (const uint8_t*)weight->data;
	uint8_t before[PACKED_BYTES];
	memcpy(before, packed, PACKED_BYTES);

	double x_data[IN_DIM];
	for (int k = 0; k < IN_DIM; k++)
		x_data[k] = 0.25 * (double)(k + 1);
	double scale_data[OUT_DIM];
	for (int j = 0; j < OUT_DIM; j++)
		scale_data[j] = 1.0;
	TensorHandle x = tensor_create(x_data, (int[]){IN_DIM}, 1, 0);
	TensorHandle scale = tensor_create(scale_data, (int[]){OUT_DIM}, 1, 0);
	double y_before[OUT_DIM];
	tensor_to_doubles(tensor_bitlinear_fwd(W, scale, x, NULL), y_before);

	backend_reset_for_eval();

	double scratch[256];
	for (int n = 0; n < 256; n++)
		scratch[n] = -7.5;
	tensor_create(scratch, (int[]){256}, 1, 0);
	x = tensor_create(x_data, (int[]){IN_DIM}, 1, 0);
	scale = tensor_create(scale_data, (int[]){OUT_DIM}, 1, 0);

	cr_assert(memcmp(packed, before, PACKED_BYTES) == 0,
	          "packed ternary weights changed after reset_for_eval + scratch allocation");
	double y_after[OUT_DIM];
	tensor_to_doubles(tensor_bitlinear_fwd(W, scale, x, NULL), y_after);
	for (int j = 0; j < OUT_DIM; j++)
		cr_assert_float_eq(y_after[j], y_before[j], 1e-12, "y[%d]: got %.6f, want %.6f", j,
		                   y_after[j], y_before[j]);

	free(weight->data);
	free(weight->shape);
	free(weight);
	param_clear();
}

#endif /* BACKEND_TAPE */
