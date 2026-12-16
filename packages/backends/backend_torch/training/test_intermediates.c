/* torch-only Criterion suite for the step-scoped sweep (intermediates.cpp):
 * tensor_keep_intermediate + tensor_sweep_intermediates free every tracked
 * intermediate except the kept ones, which keep their values. */

#include <criterion/criterion.h>
#include "backend.h"
#include "test_helpers.h"

#ifdef BACKEND_TORCH

static TensorHandle one_step(TensorHandle carried) {
	double xd[] = {1.0, 1.0, 1.0, 1.0};
	TensorHandle x = mk2d(2, 2, xd, 0);
	TensorHandle doubled = tensor_add(x, x);
	return tensor_add(carried, doubled);
}

Test(torch_intermediates, sweep_keeps_marked_and_frees_the_rest) {
	double zd[] = {0.0, 0.0, 0.0, 0.0};
	TensorHandle carried = mk2d(2, 2, zd, 0);
	int live_after_first = -1;
	for (int step = 0; step < 4; step++) {
		carried = one_step(carried);
		tensor_keep_intermediate(carried);
		tensor_sweep_intermediates();
		if (step == 0) live_after_first = tensor_live_count();
		cr_assert_eq(tensor_live_count(), live_after_first,
		             "live count grew at step %d: %d after step 0, %d now", step, live_after_first,
		             tensor_live_count());
	}
	cr_assert_leq(live_after_first, 1, "only the kept handle survives: %d live", live_after_first);
	cr_assert_float_eq(tensor_item_1d(carried, 0), 8.0, 1e-9, "kept value after 4 steps");
}

Test(torch_intermediates, sweep_without_marks_frees_everything) {
	double xd[] = {1.0, 2.0, 3.0, 4.0};
	TensorHandle x = mk2d(2, 2, xd, 0);
	(void)tensor_add(x, x);
	tensor_sweep_intermediates();
	cr_assert_eq(tensor_live_count(), 0, "intermediates left after an unmarked sweep");
}

#endif
