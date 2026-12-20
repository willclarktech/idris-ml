/* Criterion suite — the tape train step's time per call stays flat over
 * a long run.
 *
 * A parameter whose gradient is exactly zero (a dead ReLU unit's weights)
 * keeps decaying Adam's first moment, m <- beta1 * m. After about 7,000
 * steps that product leaves the normal doubles, and the smallest
 * subnormal times 0.9 rounds back to itself, so m would stay subnormal for
 * the rest of the run and every later step would pay for subnormal
 * arithmetic on that parameter. The test drives one 64x64 parameter into
 * exactly that state and compares the median step time early in the run
 * with the median past the point where m underflows.
 */

#include <criterion/criterion.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>
#include "backend.h"

#ifdef BACKEND_TAPE

#define STEP_TIME_ROWS 64
#define STEP_TIME_COLS 64
#define STEP_TIME_NUMEL (STEP_TIME_ROWS * STEP_TIME_COLS)
#define STEP_TIME_WINDOW 400
#define STEP_TIME_EARLY_START 500
#define STEP_TIME_LATE_START 7600
#define STEP_TIME_STEPS (STEP_TIME_LATE_START + STEP_TIME_WINDOW)
#define STEP_TIME_MAX_RATIO 3.0

static double monotonic_us(void) {
	struct timespec now;
	clock_gettime(CLOCK_MONOTONIC, &now);
	return (double)now.tv_sec * 1e6 + (double)now.tv_nsec / 1e3;
}

static int compare_doubles(const void* left, const void* right) {
	double a = *(const double*)left;
	double b = *(const double*)right;
	return (a > b) - (a < b);
}

static double median_of(double* values, int count) {
	qsort(values, (size_t)count, sizeof(double), compare_doubles);
	return values[count / 2];
}

/* One step on a loss that does not reach `dead`, so its gradient is zero. */
static double timed_step_with_dead_param(OptimizerHandle opt, TensorHandle live) {
	double start = monotonic_us();
	TensorHandle loss = tensor_mul(live, live);
	native_train_step(opt, 0, 0.0, loss, 0.0);
	return monotonic_us() - start;
}

Test(tape_optimizer_step_time, adam_step_time_flat_with_zero_grad_param) {
	param_clear();
	double* init = malloc(STEP_TIME_NUMEL * sizeof(double));
	for (int i = 0; i < STEP_TIME_NUMEL; i++)
		init[i] = 0.5;
	/* The creator takes ownership of `init` and frees it. */
	TensorHandle dead = tensor_create_param_2d_f64(STEP_TIME_ROWS, STEP_TIME_COLS, init);
	TensorHandle live = tensor_create_scalar(1.0, 1);
	param_register("step_time_dead", dead);
	param_register("step_time_live", live);
	OptimizerHandle opt = optimizer_create_adam(1e-3, 0.9, 0.999, 1e-8);

	/* Step 1 gives `dead` a gradient of 1 everywhere, so m = 0.1; every
	   later step leaves its gradient at zero and m only decays. */
	native_train_step(opt, 0, 0.0, tensor_add(tensor_sum(dead), tensor_mul(live, live)), 0.0);

	static double early[STEP_TIME_WINDOW];
	static double late[STEP_TIME_WINDOW];
	for (int step = 2; step <= STEP_TIME_STEPS; step++) {
		double elapsed = timed_step_with_dead_param(opt, live);
		if (step >= STEP_TIME_EARLY_START && step < STEP_TIME_EARLY_START + STEP_TIME_WINDOW)
			early[step - STEP_TIME_EARLY_START] = elapsed;
		if (step >= STEP_TIME_LATE_START && step < STEP_TIME_LATE_START + STEP_TIME_WINDOW)
			late[step - STEP_TIME_LATE_START] = elapsed;
	}
	double early_median = median_of(early, STEP_TIME_WINDOW);
	double late_median = median_of(late, STEP_TIME_WINDOW);
	cr_assert_lt(late_median, STEP_TIME_MAX_RATIO * early_median,
	             "train step slowed from %.2f us to %.2f us per call over %d steps", early_median,
	             late_median, STEP_TIME_STEPS);

	static double moments[STEP_TIME_NUMEL];
	optimizer_get_m(opt, 0, moments);
	int subnormal = 0;
	for (int i = 0; i < STEP_TIME_NUMEL; i++)
		if (fpclassify(moments[i]) == FP_SUBNORMAL) subnormal++;
	cr_assert_eq(subnormal, 0, "%d of %d first-moment entries are subnormal", subnormal,
	             STEP_TIME_NUMEL);

	optimizer_free(opt);
	param_clear();
}

#endif /* BACKEND_TAPE */
