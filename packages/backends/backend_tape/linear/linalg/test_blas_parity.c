/* Criterion suite `tape_blas_parity` — tape's matrix kernels against a
 * plain-loop reference, at the MNIST MLP's first-layer size
 * ([64,784] @ [784,256]).
 *
 * Tape has two paths for these kernels: CBLAS (Accelerate on macOS, a
 * CBLAS found at build time on Linux) and plain C loops (`TAPE_BLAS=none`).
 * `make BACKEND=tape test-unit-c` on Linux runs this suite through both,
 * so each path is held to the same bound and the two cannot drift apart.
 *
 * Tolerance: |got - ref| <= 2 * (n + 1) * u * sum_p |a_ip| * |b_pp'|, the
 * standard dot-product rounding bound (Higham, "Accuracy and Stability of
 * Numerical Algorithms", eq. 3.5) doubled to cover the reference's own
 * rounding, where n is the inner dimension and u the unit roundoff of the
 * kernel's dtype (2^-53 for F64, 2^-24 for F32). Summation order is the
 * only freedom a BLAS has, and this bound holds for every order.
 */

#ifdef BACKEND_TAPE

#include <criterion/criterion.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include "backend.h"
#include "test_helpers.h"

enum { ROWS = 64, INNER = 784, COLS = 256, BATCH = 3, DTAG_F32 = 14 };

static const double U_F64 = DBL_EPSILON / 2;
static const double U_F32 = FLT_EPSILON / 2;

/* Uniform in [-1, 1) with all 53 bits of the mantissa used, so the F64
   sums round and their order shows (inputs on a coarse grid sum exactly
   in every order, and both paths would match the reference to the bit). */
static double* fill(int n, uint64_t seed) {
	double* out = malloc((size_t)n * sizeof(double));
	uint64_t state = seed;
	for (int i = 0; i < n; i++) {
		state = state * 6364136223846793005u + 1442695040888963407u;
		out[i] = (double)(state >> 11) * 0x1.0p-52 - 1.0;
	}
	return out;
}

/* The same, rounded to F32 so the F32 case starts from the reference's
   own inputs. */
static double* fill_f32(int n, uint64_t seed) {
	double* out = fill(n, seed);
	for (int i = 0; i < n; i++)
		out[i] = (float)out[i];
	return out;
}

/* r[i,j] = sum_p a[i*a_row + p*a_col] * b[p*b_row + j*b_col], with the
   matching bound sum_p |a| |b| in `abs_sum`. Strides let one reference
   cover a @ b, a @ b^T and a^T @ b. */
static void reference(const double* a, int a_row, int a_col, const double* b, int b_row, int b_col,
                      int m, int n, int k, double* r, double* abs_sum) {
	for (int i = 0; i < m; i++)
		for (int j = 0; j < k; j++) {
			double s = 0, t = 0;
			for (int p = 0; p < n; p++) {
				double x = a[i * a_row + p * a_col], y = b[p * b_row + j * b_col];
				s += x * y;
				t += fabs(x) * fabs(y);
			}
			r[i * k + j] = s;
			abs_sum[i * k + j] = t;
		}
}

static void assert_within_bound(const char* what, const double* got, const double* ref,
                                const double* abs_sum, int count, int n, double u) {
	for (int i = 0; i < count; i++) {
		double tol = 2.0 * (n + 1) * u * abs_sum[i];
		cr_assert(fabs(got[i] - ref[i]) <= tol,
		          "%s[%d]: got %.17g, reference %.17g, tolerance %.3g", what, i, got[i], ref[i],
		          tol);
	}
}

static double* read_all(TensorHandle t, int count) {
	double* out = malloc((size_t)count * sizeof(double));
	tensor_to_doubles(t, out);
	return out;
}

/* tape's tensor_grad returns only element 0, so read through the registry. */
static double* read_grad(int param_index, int count) {
	double* out = malloc((size_t)count * sizeof(double));
	for (int i = 0; i < count; i++)
		out[i] = param_grad_item_at(param_index, i);
	return out;
}

Test(tape_blas_parity, mm_f64_forward_and_backward) {
	param_clear();
	double* a = fill(ROWS * INNER, 1);
	double* b = fill(INNER * COLS, 2);
	double* w = fill(ROWS * COLS, 3);
	int a_shape[] = {ROWS, INNER}, b_shape[] = {INNER, COLS}, w_shape[] = {ROWS, COLS};
	TensorHandle ta = tensor_create(a, a_shape, 2, 1);
	TensorHandle tb = tensor_create(b, b_shape, 2, 1);
	TensorHandle tw = tensor_create(w, w_shape, 2, 0);
	param_register("a", ta);
	param_register("b", tb);

	TensorHandle c = tensor_mm(ta, tb);
	double* ref = malloc((size_t)ROWS * INNER * sizeof(double));
	double* bound = malloc((size_t)ROWS * INNER * sizeof(double));
	double* got = read_all(c, ROWS * COLS);
	reference(a, INNER, 1, b, COLS, 1, ROWS, INNER, COLS, ref, bound);
	assert_within_bound("mm f64", got, ref, bound, ROWS * COLS, INNER, U_F64);
	free(got);

	/* loss = sum(c * w), so d_a = w @ b^T and d_b = a^T @ w. */
	tensor_backward(tensor_sum(tensor_mul(c, tw)));
	got = read_grad(0, ROWS * INNER);
	reference(w, COLS, 1, b, 1, COLS, ROWS, COLS, INNER, ref, bound);
	assert_within_bound("mm f64 d_a", got, ref, bound, ROWS * INNER, COLS, U_F64);
	free(got);

	double* ref_b = malloc((size_t)INNER * COLS * sizeof(double));
	double* bound_b = malloc((size_t)INNER * COLS * sizeof(double));
	got = read_grad(1, INNER * COLS);
	reference(a, 1, INNER, w, COLS, 1, INNER, ROWS, COLS, ref_b, bound_b);
	assert_within_bound("mm f64 d_b", got, ref_b, bound_b, INNER * COLS, ROWS, U_F64);

	free(got);
	free(ref_b);
	free(bound_b);
	free(ref);
	free(bound);
	free(a);
	free(b);
	free(w);
	param_clear();
}

Test(tape_blas_parity, mm_f32_forward) {
	param_clear();
	double* a = fill_f32(ROWS * INNER, 4);
	double* b = fill_f32(INNER * COLS, 5);
	TensorHandle ta =
	    tensor_create_2d_streamed(ROWS, INNER, hcopy(a, ROWS * INNER), 0, 0, DTAG_F32);
	TensorHandle tb =
	    tensor_create_2d_streamed(INNER, COLS, hcopy(b, INNER * COLS), 0, 0, DTAG_F32);
	double* ref = malloc((size_t)ROWS * COLS * sizeof(double));
	double* bound = malloc((size_t)ROWS * COLS * sizeof(double));
	double* got = read_all(tensor_mm(ta, tb), ROWS * COLS);
	reference(a, INNER, 1, b, COLS, 1, ROWS, INNER, COLS, ref, bound);
	assert_within_bound("mm f32", got, ref, bound, ROWS * COLS, INNER, U_F32);
	free(got);
	free(ref);
	free(bound);
	free(a);
	free(b);
	param_clear();
}

Test(tape_blas_parity, linear_2d_f64_forward) {
	param_clear();
	double* x = fill(ROWS * INNER, 6);
	double* w = fill(COLS * INNER, 7);
	int x_shape[] = {ROWS, INNER}, w_shape[] = {COLS, INNER};
	TensorHandle tx = tensor_create(x, x_shape, 2, 0);
	TensorHandle tw = tensor_create(w, w_shape, 2, 0);
	double* ref = malloc((size_t)ROWS * COLS * sizeof(double));
	double* bound = malloc((size_t)ROWS * COLS * sizeof(double));
	double* got = read_all(tensor_linear_2d(tw, tx, NULL), ROWS * COLS);
	reference(x, INNER, 1, w, 1, INNER, ROWS, INNER, COLS, ref, bound);
	assert_within_bound("linear_2d f64", got, ref, bound, ROWS * COLS, INNER, U_F64);
	free(got);
	free(ref);
	free(bound);
	free(x);
	free(w);
	param_clear();
}

Test(tape_blas_parity, bmm_f64_forward) {
	param_clear();
	double* a = fill(BATCH * ROWS * INNER, 8);
	double* b = fill(INNER * COLS, 9);
	int a_shape[] = {BATCH, ROWS, INNER}, b_shape[] = {INNER, COLS};
	TensorHandle ta = tensor_create(a, a_shape, 3, 0);
	TensorHandle tb = tensor_create(b, b_shape, 2, 0);
	double* ref = malloc((size_t)BATCH * ROWS * COLS * sizeof(double));
	double* bound = malloc((size_t)BATCH * ROWS * COLS * sizeof(double));
	double* got = read_all(tensor_bmm(ta, tb), BATCH * ROWS * COLS);
	reference(a, INNER, 1, b, COLS, 1, BATCH * ROWS, INNER, COLS, ref, bound);
	assert_within_bound("bmm f64", got, ref, bound, BATCH * ROWS * COLS, INNER, U_F64);
	free(got);
	free(ref);
	free(bound);
	free(a);
	free(b);
	param_clear();
}

Test(tape_blas_parity, mv_f64_forward) {
	param_clear();
	double* m = fill(COLS * INNER, 10);
	double* v = fill(INNER, 11);
	int m_shape[] = {COLS, INNER}, v_shape[] = {INNER};
	TensorHandle tm = tensor_create(m, m_shape, 2, 0);
	TensorHandle tv = tensor_create(v, v_shape, 1, 0);
	double ref[COLS], bound[COLS];
	double* got = read_all(tensor_mv(tm, tv), COLS);
	reference(m, INNER, 1, v, 1, 0, COLS, INNER, 1, ref, bound);
	assert_within_bound("mv f64", got, ref, bound, COLS, INNER, U_F64);
	free(got);
	free(m);
	free(v);
	param_clear();
}

#endif
