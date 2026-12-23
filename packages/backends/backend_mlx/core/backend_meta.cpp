/* Backend meta surface — mlx.
 *
 *   - backend_name              "mlx"
 *   - idrisml_init              1: the library opened and its dependencies
 *                               resolved, which is all the loader checks.
 *   - backend_reset_for_eval    tape_reset + re-anchor each param as
 *                               an OP_CONST entry so backward sees the
 *                               (now-cleared-grad) params on the next
 *                               forward.
 *   - tensor_print              std::cout the realized mx::array.
 *   - tensor_mlx_compile_enabled   gate from $MLX_COMPILE (1/true/yes).
 *   - tensor_mlx_compile_invocations / _reset_stats
 *                               read/clear g_compile_invocations
 *                               (defined here; backward.cpp + optimizer.cpp
 *                               extern-bump it on each cached trace).
 */
#include "../tensor.h"
#include "../tape.h"
#include <cstdlib>
#include <cstring>
#include <iostream>

extern "C" int param_count(void);
extern "C" void* param_tensor(int i);
extern "C" void param_clear(void);

extern "C" const char* backend_name(void) {
	return "mlx";
}

extern "C" int idrisml_init(void) {
	return 1;
}

/* See backend.h: explicit pre-exit cleanup. No-op on mlx today —
 * an initial attempt (param_clear + mx::clear_cache) regressed
 * HfLlama mlx-cpu from 15:17 → 20:24 because `tensor_release_handle`
 * on mlx only decrements refcount (doesn't delete), so param_clear
 * didn't actually free any mx::array storage; only the synchronous
 * mx::clear_cache call added wall (likely flushing the host
 * allocator pool against running Idris work). The real fix would
 * expose `mlx_sweep_generation` (static in `autograd.cpp`) and walk
 * `all_tensors` here, deleting each Tensor* — but that's a wider
 * lifecycle refactor. Documented as a follow-up TODO. mlx-cpu's
 * post-main tail (~14 min on 1.2B Llama) is comparable to the
 * torch-cpu baseline pre-fix; the GPU lanes are unaffected. */
extern "C" void backend_release_all_persistent(void) {
	/* deliberately no-op until mlx_sweep_generation is publicly callable */
}

/* See backend.h: mlx frees through handle refcounts, so a step-scoped
 * sweep has nothing to do. */
extern "C" void tensor_keep_intermediate(TensorHandle t) {
	(void)t;
}
extern "C" void tensor_sweep_intermediates(void) {
}

extern "C" void backend_reset_for_eval(void) {
	tape_reset();
	for (int i_ = 0; i_ < param_count(); i_++) {
		auto* p_tensor = (Tensor*)param_tensor(i_);
		p_tensor->tape_idx = -1;
		p_tensor->has_grad = false;
		tape_append(OP_CONST, p_tensor, nullptr, nullptr, 0);
	}
}

extern "C" void tensor_print(TensorHandle h) {
	auto* t = (Tensor*)h;
	mx::eval(t->data);
	std::cout << t->data << '\n';
}

extern "C" int tensor_mlx_compile_enabled(void) {
	const char* v = std::getenv("MLX_COMPILE");
	if (v == nullptr) return 0;
	if (v[0] == '1' && v[1] == '\0') return 1;
	if (std::strcmp(v, "true") == 0) return 1;
	if (std::strcmp(v, "yes") == 0) return 1;
	return 0;
}

/* Counter g_compile_invocations — incremented on each cached
   mx::compile trace by training/backward.cpp + training/optimizer.cpp.
   Non-static so those TUs can extern it. */
int g_compile_invocations = 0;
extern "C" int tensor_mlx_compile_invocations(void) {
	return g_compile_invocations;
}
extern "C" void tensor_mlx_compile_reset_stats(void) {
	g_compile_invocations = 0;
}
