/* backend_tape/training/optimizer.c — tape's optimizer implementation.
 *
 * Owns the flat-buffer `Optimizer` struct (one `double* m` + `double* v`
 * spanning every registered param's elements; offsets computed by
 * walking `param_count()` in order) plus the per-element SGD /
 * RMSprop / Adam / AdamW math the tape adapter exposes via the shared
 * port. All public-facing entry points (the FFI-named
 * `optimizer_create_*`, `optimizer_step`, etc.) live in
 * shared/training/optimizer.c as tiny trampolines that dispatch
 * through `g_active_port.optimizer_*` — the entry-point names below
 * are backend-internal and bound into the port struct by
 * backend_tape/training/adapter.c.
 *
 * F64 byte-identical: the per-step math sequence + ordering matches
 * what was in the monolithic backend_tape.c verbatim (preserved
 * through the modular split + Phase 2.3 shared lift + this re-
 * extraction). Moment buffers stay F64 regardless of param dtype —
 * standard mixed-precision practice that keeps F32 param updates
 * exact to the F32-grad mantissa width without polluting the
 * historically-tested F64 trajectory.
 *
 * Adam β1/β2: standard first/second-moment + bias-correction.
 * RMSprop: lr OUTSIDE the momentum buffer (matches
 *   torch.optim.RMSprop under LR schedules; folding lr into the
 *   buffer coincides with PyTorch only at constant lr).
 * AdamW: decoupled weight decay applied to the PRE-step weight, then
 *   the Adam update — matches torch.optim.AdamW (_single_tensor_adamw
 *   runs param.mul_(1 - lr*wd) before the addcdiv_ step).
 *
 * Epoch boundary (DEBUG_LSTM_TRAJ dump → tape_reset → re-register
 * params on the fresh tape → prof_optimizer_ms accounting → bump
 * epoch counter) is folded into the step function. Backends with
 * no Wengert list (torch/mlx) skip the reset.
 */

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h> // IWYU pragma: keep — umbrella; provides cblas_*
#elif defined(TAPE_HAVE_CBLAS)
#include <cblas.h>
#endif
#include "../arena.h"
#include "../tape.h"
#include "../tensor.h"
#include "../../backend.h"

typedef struct {
	double lr;
	int type; /* 0=SGD, 1=RMSprop, 2=Adam, 3=AdamW */
	double alpha, eps, weight_decay, momentum;
	double beta1, beta2;
	double* v; /* second moment (RMSprop/Adam) */
	double* m; /* first moment (Adam) / momentum buffer (RMSprop) */
	int t;     /* step count */
	int allocated;
	double* param_lr; /* per-param LR overrides; NULL = use opt->lr */
	int param_lr_count;
	char** owned;    /* exact owned param names (empty = manages all) */
	int owned_count; /* see optimizer_own_param / opt_owns_param */
} TapeOptimizer;

/* From training/profiling.c — tape's prof_* accumulators. */
extern double prof_optimizer_ms;
extern int prof_forward_ops;
extern int prof_epochs;
extern double prof_epoch_start;
extern double prof_op_t_prev;

/* From training/diagnostics.c — DEBUG_LSTM_TRAJ pre-reset dump. */
extern void _dbg_dump_lstm_traj_if_enabled(void);

/* Empty owned-set => manages every registered param (single-optimizer
 * default). Otherwise the param is owned iff its exact name is in the set
 * — no prefix logic, so `q1_` can't leak into `q1tgt_`. */
static int opt_owns_param(TapeOptimizer* opt, int i) {
	if (opt->owned_count == 0) return 1;
	const char* nm = param_name(i);
	for (int k = 0; k < opt->owned_count; k++)
		if (strcmp(nm, opt->owned[k]) == 0) return 1;
	return 0;
}

/* A moment entry that decays below the normal doubles is set to zero. A
 * param whose gradient stays exactly zero (a dead ReLU unit's weights)
 * decays m by beta1 every step; once m is subnormal, the smallest
 * subnormal times 0.9 rounds back to itself, so it never reaches zero and
 * every later step pays for subnormal arithmetic on that param (the step
 * on `dqn` went from 120 to 520 µs per call after about 7,000 steps). The
 * update a subnormal moment would make is below the rounding of any
 * weight above about 1e-287, so flushing it changes no result. */
static inline double flush_subnormal(double x) {
	return fabs(x) < DBL_MIN ? 0.0 : x;
}

static int param_total_elements(void) {
	int total = 0;
	for (int i = 0; i < param_count(); i++)
		total += ((Tensor*)param_tensor(i))->numel;
	return total;
}

static int param_element_offset(int param_idx) {
	int off = 0;
	for (int i = 0; i < param_idx; i++)
		off += ((Tensor*)param_tensor(i))->numel;
	return off;
}

static void optimizer_ensure_buffers(TapeOptimizer* opt) {
	if (opt->allocated) return;
	int n = param_total_elements();
	/* calloc(0, ...) is implementation-defined; treat zero-param state
	 * as a no-op and let `allocated` stay 0 so the next call retries
	 * after params are registered. */
	if (n <= 0) return;
	opt->v = calloc((size_t)n, sizeof(double));
	opt->m = calloc((size_t)n, sizeof(double));
	opt->allocated = 1;
}

/* ----------------------------------------------------------------------
   Constructors.
   ---------------------------------------------------------------------- */

void* tape_optimizer_create_sgd(double lr) {
	TapeOptimizer* opt = calloc(1, sizeof(TapeOptimizer));
	opt->lr = lr;
	opt->type = 0;
	return opt;
}

void* tape_optimizer_create_rmsprop(double lr, double alpha, double eps, double weight_decay,
                                    double momentum) {
	TapeOptimizer* opt = calloc(1, sizeof(TapeOptimizer));
	opt->lr = lr;
	opt->type = 1;
	opt->alpha = alpha;
	opt->eps = eps;
	opt->weight_decay = weight_decay;
	opt->momentum = momentum;
	return opt;
}

void* tape_optimizer_create_adam(double lr, double beta1, double beta2, double eps) {
	TapeOptimizer* opt = calloc(1, sizeof(TapeOptimizer));
	opt->lr = lr;
	opt->type = 2;
	opt->beta1 = beta1;
	opt->beta2 = beta2;
	opt->eps = eps;
	return opt;
}

void* tape_optimizer_create_adamw(double lr, double beta1, double beta2, double eps,
                                  double weight_decay) {
	TapeOptimizer* opt = calloc(1, sizeof(TapeOptimizer));
	opt->lr = lr;
	opt->type = 3;
	opt->beta1 = beta1;
	opt->beta2 = beta2;
	opt->eps = eps;
	opt->weight_decay = weight_decay;
	return opt;
}

void tape_optimizer_free(void* h) {
	TapeOptimizer* opt = (TapeOptimizer*)h;
	free(opt->v);
	free(opt->m);
	free(opt->param_lr);
	for (int k = 0; k < opt->owned_count; k++)
		free(opt->owned[k]);
	free((void*)opt->owned);
	free(opt);
}

/* Add one exact param name to this optimizer's owned-set. The typed
 * replacement for the prefix scope set by the deleted create_adam_group:
 * `Train.Freeze.restrictTo` calls this once per name the optimizer owns. */
void tape_optimizer_own_param(void* h, const char* name) {
	TapeOptimizer* opt = (TapeOptimizer*)h;
	char** grown =
	    (char**)realloc((void*)opt->owned, (size_t)(opt->owned_count + 1) * sizeof(char*));
	opt->owned = grown;
	opt->owned[opt->owned_count++] = strdup(name);
}

void tape_optimizer_set_lr(void* h, double lr) {
	((TapeOptimizer*)h)->lr = lr;
}

void tape_optimizer_set_param_lr(void* h, const char* name, double lr) {
	TapeOptimizer* opt = (TapeOptimizer*)h;
	if (opt->param_lr == NULL || opt->param_lr_count < param_count()) {
		int new_count = param_count() > 64 ? param_count() : 64;
		double* new_lr = realloc(opt->param_lr, new_count * sizeof(double));
		for (int i = opt->param_lr_count; i < new_count; i++)
			new_lr[i] = -1.0;
		opt->param_lr = new_lr;
		opt->param_lr_count = new_count;
	}
	for (int i = 0; i < param_count(); i++) {
		if (strcmp(param_name(i), name) == 0) {
			opt->param_lr[i] = lr;
			return;
		}
	}
}

/* ----------------------------------------------------------------------
   Adam/AdamW foreach fast path — default for F64-tagged params.

   Replaces the per-element Adam(W) inner loop with a BLAS-1 moment update
   for F64 params. Math sequence preserved: m ← β1·m + (1-β1)·g and
   v ← β2·v + (1-β2)·g² landed before the bias-correct + weight update.
   The BLAS-1 path may differ from the scalar path by ULP via Accelerate
   FMA inside cblas_daxpy; the paired tests in test_optimizers.c assert
   convergence within 1e-12, not bit-identical equality.

   Adam (`opt->type == 2`) reuses this path: `tape_optimizer_create_adam`
   `calloc`s the struct so `weight_decay == 0`, and the pre-step wd term
   self-zeroes (`w_decayed = w - lr * 0 * w = w`) to the Adam expression.

   F32-tagged params fall through to the scalar inner switch's case 2/3
   (mixed-dtype foreach is out of scope; the per-call BLAS overhead
   isn't worth a widen-narrow staging pass for the F32 case).
   ---------------------------------------------------------------------- */
static void adamw_foreach_param(TapeOptimizer* opt, Tensor* t, int base, double lr) {
	int n = t->numel;
	double* g = (double*)t->grad;
	double* w = (double*)t->data;
	double* m = opt->m + base;
	double* v = opt->v + base;

	/* m ← β1·m + (1-β1)·g — BLAS-1 (dscal + daxpy). For tiny n the BLAS
	   call overhead outweighs the vectorized inner; gate by n ≥ 256
	   (smaller params keep the scalar autovectorized loop). */
#ifdef TAPE_HAVE_CBLAS
	if (n >= 256) {
		// NOLINTNEXTLINE(misc-include-cleaner): BLAS symbols via Accelerate umbrella
		cblas_dscal(n, opt->beta1, m, 1);
		// NOLINTNEXTLINE(misc-include-cleaner): BLAS symbols via Accelerate umbrella
		cblas_daxpy(n, 1.0 - opt->beta1, g, 1, m, 1);
	} else
#endif
	{
		for (int j = 0; j < n; j++)
			m[j] = opt->beta1 * m[j] + (1.0 - opt->beta1) * g[j];
	}

	/* v ← β2·v + (1-β2)·g² — single scalar pass that also flushes both
	   moments; compiler autovectorizes, no scratch buffer required. */
	for (int j = 0; j < n; j++) {
		m[j] = flush_subnormal(m[j]);
		v[j] = flush_subnormal(opt->beta2 * v[j] + (1.0 - opt->beta2) * g[j] * g[j]);
	}

	/* Per-element weight update — same expression as the scalar path so
	   the bias-correct factors round identically. */
	double bc1 = 1.0 - pow(opt->beta1, opt->t);
	double bc2 = 1.0 - pow(opt->beta2, opt->t);
	for (int j = 0; j < n; j++) {
		double mhat = m[j] / bc1;
		double vhat = v[j] / bc2;
		/* Decoupled weight decay on the PRE-step weight, then the Adam
		   update (torch.optim.AdamW order). Self-zeroes for Adam
		   (type 2, weight_decay == 0): w_decayed == w[j]. */
		double w_decayed = w[j] - lr * opt->weight_decay * w[j];
		w[j] = w_decayed - lr * mhat / (sqrt(vhat) + opt->eps);
	}
}

/* ----------------------------------------------------------------------
   Step — per-element flat-buffer math + tape epoch hygiene.
   ---------------------------------------------------------------------- */
void tape_optimizer_step(void* h) {
	extern double _wall_ms(void);
	double t0_opt = _wall_ms();
	TapeOptimizer* opt = (TapeOptimizer*)h;
	optimizer_ensure_buffers(opt);
	opt->t++;

	/* SKIP_LSTM_INIT diagnostic — skips updating params whose names end
	   in `_h0` / `_c0` (LSTM learned initial state). */
	int skip_lstm_init = getenv("SKIP_LSTM_INIT") != NULL;

	/* Adam/AdamW foreach: default for F64 params; F32 params fall through
	   to the scalar inner switch. Adam (type 2) and AdamW (type 3) share
	   the same foreach body — `tape_optimizer_create_adam` `calloc`s the
	   struct so `weight_decay == 0` for Adam, and the foreach's pre-step
	   wd term self-zeroes (`w - lr * 0 * w = w`) to the Adam expression. The
	   paired tests in test_optimizers.c use the env-var opt-out
	   (`TAPE_OPTIMIZER_FOREACH=0`) to force scalar for one phase. */
	int use_adam_foreach = (opt->type == 2 || opt->type == 3);
	const char* env = getenv("TAPE_OPTIMIZER_FOREACH");
	if (env && env[0] == '0') use_adam_foreach = 0;

	for (int i = 0; i < param_count(); i++) {
		if (!opt_owns_param(opt, i)) continue;
		if (param_is_buffer(i)) continue; /* non-learnable buffer — never stepped */
		if (skip_lstm_init) {
			const char* nm = param_name(i);
			size_t L = strlen(nm);
			if (L >= 3 && (strcmp(nm + L - 3, "_h0") == 0 || strcmp(nm + L - 3, "_c0") == 0)) {
				continue;
			}
		}
		Tensor* t = (Tensor*)param_tensor(i);
		if (!t->grad) continue;
		int base = param_element_offset(i);

		double lr = opt->lr;
		if (opt->param_lr && i < opt->param_lr_count && opt->param_lr[i] >= 0)
			lr = opt->param_lr[i];

		if (use_adam_foreach && t->dtype_tag != DT_F32) {
			adamw_foreach_param(opt, t, base, lr);
			continue;
		}

		for (int j = 0; j < t->numel; j++) {
			double g = tape_grad_load_d(t, j);
			int idx = base + j;

			double w = tape_load_d(t, j);
			switch (opt->type) {
			case 0:
				tape_store_d(t, j, w - lr * g);
				break;
			case 1: {
				opt->v[idx] =
				    flush_subnormal(opt->alpha * opt->v[idx] + (1.0 - opt->alpha) * g * g);
				double avg = sqrt(opt->v[idx]) + opt->eps;
				if (opt->momentum > 0) {
					opt->m[idx] = flush_subnormal(opt->momentum * opt->m[idx] + g / avg);
					tape_store_d(t, j, w - lr * opt->m[idx]);
				} else {
					tape_store_d(t, j, w - lr * g / avg);
				}
				break;
			}
			case 2: {
				opt->m[idx] = flush_subnormal(opt->beta1 * opt->m[idx] + (1.0 - opt->beta1) * g);
				opt->v[idx] =
				    flush_subnormal(opt->beta2 * opt->v[idx] + (1.0 - opt->beta2) * g * g);
				double mhat = opt->m[idx] / (1.0 - pow(opt->beta1, opt->t));
				double vhat = opt->v[idx] / (1.0 - pow(opt->beta2, opt->t));
				tape_store_d(t, j, w - lr * mhat / (sqrt(vhat) + opt->eps));
				break;
			}
			case 3: {
				opt->m[idx] = flush_subnormal(opt->beta1 * opt->m[idx] + (1.0 - opt->beta1) * g);
				opt->v[idx] =
				    flush_subnormal(opt->beta2 * opt->v[idx] + (1.0 - opt->beta2) * g * g);
				double mhat = opt->m[idx] / (1.0 - pow(opt->beta1, opt->t));
				double vhat = opt->v[idx] / (1.0 - pow(opt->beta2, opt->t));
				/* Decoupled wd on the PRE-step weight, then Adam update
				   (torch.optim.AdamW order). */
				double w_decayed = w - lr * opt->weight_decay * w;
				tape_store_d(t, j, w_decayed - lr * mhat / (sqrt(vhat) + opt->eps));
				break;
			}
			default:
				// GCOVR_EXCL_START — abort path; covered by the SIGABRT death test
				// tape_optimizer_edge.unknown_type_aborts (test_optimizer_tape.c).
				// abort() skips the gcov flush in the forked Criterion child, so
				// these lines can't register as covered despite firing.
				fprintf(stderr, "tape optimizer: unknown opt->type=%d\n", opt->type);
				// NOLINTNEXTLINE(misc-include-cleaner): macOS SDK: abort via _abort.h umbrella
				abort();
				// GCOVR_EXCL_STOP
			}
		}
	}

	/* Tape epoch hygiene (formerly port.epoch_boundary). */
	_dbg_dump_lstm_traj_if_enabled();
	prof_forward_ops = tape_size;
	tape_reset();
	for (int j = 0; j < param_count(); j++) {
		Tensor* t = (Tensor*)param_tensor(j);
		t->tape_idx = -1;
		/* Width by dtype: an F32 param's grad buffer is numel * 4 bytes —
		   the sizeof(double) form overflowed it by numel * 4 (caught by
		   the ASAN lane via the F32 gradcheck oracle, 2026-06-12). */
		if (t->grad) memset(t->grad, 0, t->numel * tape_elem_size(t->dtype_tag));
		tape_append(OP_CONST, t, NULL, NULL, 0);
	}
	prof_optimizer_ms += _wall_ms() - t0_opt;
	prof_epochs++;
	double t_next = _wall_ms();
	prof_epoch_start = t_next;
	prof_op_t_prev = t_next;
}

/* ----------------------------------------------------------------------
   Serialization — flat-buffer m/v access + 9-double meta vector.
   ---------------------------------------------------------------------- */

int tape_optimizer_buf_count(void* h) {
	(void)h;
	return param_count();
}

void tape_optimizer_get_m(void* h, int idx, double* out) {
	TapeOptimizer* opt = (TapeOptimizer*)h;
	int numel = ((Tensor*)param_tensor(idx))->numel;
	if (!opt->allocated) {
		memset(out, 0, numel * sizeof(double));
		return;
	}
	int offset = param_element_offset(idx);
	memcpy(out, opt->m + offset, numel * sizeof(double));
}

void tape_optimizer_get_v(void* h, int idx, double* out) {
	TapeOptimizer* opt = (TapeOptimizer*)h;
	int numel = ((Tensor*)param_tensor(idx))->numel;
	if (!opt->allocated) {
		memset(out, 0, numel * sizeof(double));
		return;
	}
	int offset = param_element_offset(idx);
	memcpy(out, opt->v + offset, numel * sizeof(double));
}

void tape_optimizer_set_m(void* h, int idx, const double* data) {
	TapeOptimizer* opt = (TapeOptimizer*)h;
	optimizer_ensure_buffers(opt);
	int offset = param_element_offset(idx);
	int numel = ((Tensor*)param_tensor(idx))->numel;
	memcpy(opt->m + offset, data, numel * sizeof(double));
}

void tape_optimizer_set_v(void* h, int idx, const double* data) {
	TapeOptimizer* opt = (TapeOptimizer*)h;
	optimizer_ensure_buffers(opt);
	int offset = param_element_offset(idx);
	int numel = ((Tensor*)param_tensor(idx))->numel;
	memcpy(opt->v + offset, data, numel * sizeof(double));
}

void tape_optimizer_get_meta(void* h, double* out9) {
	TapeOptimizer* opt = (TapeOptimizer*)h;
	out9[0] = (double)opt->type;
	out9[1] = opt->lr;
	out9[2] = opt->beta1;
	out9[3] = opt->beta2;
	out9[4] = opt->eps;
	out9[5] = opt->alpha;
	out9[6] = opt->weight_decay;
	out9[7] = opt->momentum;
	out9[8] = (double)opt->t;
}

void tape_optimizer_set_meta(void* h, const double* in9) {
	TapeOptimizer* opt = (TapeOptimizer*)h;
	opt->type = (int)in9[0];
	opt->lr = in9[1];
	opt->beta1 = in9[2];
	opt->beta2 = in9[3];
	opt->eps = in9[4];
	opt->alpha = in9[5];
	opt->weight_decay = in9[6];
	opt->momentum = in9[7];
	opt->t = (int)in9[8];
}

/* ----------------------------------------------------------------------
   Prefix-scoped grad clipping. Walks only the params this optimizer
   owns (opt->prefix == ""  means "every registered param"). Used by
   SAC's multi-optimizer training to keep each opt's clip from
   touching other opts' params.
   ---------------------------------------------------------------------- */

void tape_optimizer_clip_grad_value_filtered(void* h, double max_val) {
	TapeOptimizer* opt = (TapeOptimizer*)h;
	for (int i = 0; i < param_count(); i++) {
		if (!opt_owns_param(opt, i)) continue;
		if (param_is_buffer(i)) continue;
		Tensor* t = (Tensor*)param_tensor(i);
		if (!t->grad) continue;
		for (int j = 0; j < t->numel; j++) {
			double v = tape_grad_load_d(t, j);
			if (v > max_val)
				tape_grad_store_d(t, j, max_val);
			else if (v < -max_val)
				tape_grad_store_d(t, j, -max_val);
		}
	}
}

double tape_optimizer_clip_grad_norm_filtered(void* h, double max_norm) {
	TapeOptimizer* opt = (TapeOptimizer*)h;
	double total = 0;
	for (int i = 0; i < param_count(); i++) {
		if (!opt_owns_param(opt, i)) continue;
		if (param_is_buffer(i)) continue;
		Tensor* t = (Tensor*)param_tensor(i);
		if (!t->grad) continue;
		for (int j = 0; j < t->numel; j++)
			total += tape_grad_load_d(t, j) * tape_grad_load_d(t, j);
	}
	double norm = sqrt(total);
	if (norm > max_norm) {
		double scale = max_norm / norm;
		for (int i = 0; i < param_count(); i++) {
			if (!opt_owns_param(opt, i)) continue;
			if (param_is_buffer(i)) continue;
			Tensor* t = (Tensor*)param_tensor(i);
			if (!t->grad) continue;
			for (int j = 0; j < t->numel; j++)
				tape_grad_store_d(t, j, tape_grad_load_d(t, j) * scale);
		}
	}
	return norm;
}
