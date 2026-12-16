/* Intermediate tensor tracking + bulk cleanup for the torch backend.
 *
 * Params go via from_tensor_persistent and are never tracked here, so
 * free_intermediates can bulk-delete without filtering. (A previous
 * version built an unordered_set<at::Tensor*> from param_registry per
 * call as a safety net — that was a hot-path hash build for thousands
 * of intermediates on DNC-class workloads.)
 *
 * `freed_by_cleanup` is the per-call set torch's lifecycle helpers can
 * consult to skip already-deleted pointers; tensor_free is a no-op
 * today (see backend_torch/core/lifecycle/free.cpp) so the set isn't
 * read externally, but keeping it here keeps the contract local to
 * the cleanup path. */
#include <algorithm>
#include <unordered_set>
#include "intermediates.h"
#include "profiling.h"

std::vector<at::Tensor*> intermediates_torch;
std::vector<TensorPair*> all_pairs_torch;
bool tracking_enabled_torch = true;
long g_torch_peak_live_intermediates = 0;

namespace {
struct _ReserveIntermediates {
	_ReserveIntermediates() {
		intermediates_torch.reserve(4096);
		all_pairs_torch.reserve(256);
	}
};
// cert-err58-cpp suppressed: the ctor only reserve()s two vectors; a
// bad_alloc at static init is unrecoverable at startup regardless.
_ReserveIntermediates _reserve_intermediates_instance; // NOLINT(cert-err58-cpp)
} // namespace

static std::unordered_set<void*> freed_by_cleanup;

void free_intermediates(void) {
	freed_by_cleanup.clear();
	freed_by_cleanup.reserve(intermediates_torch.size());
	for (auto* p : intermediates_torch) {
		if (p != nullptr) {
			freed_by_cleanup.insert(p);
			delete p;
		}
	}
	intermediates_torch.clear();
	for (auto* p : all_pairs_torch)
		delete p;
	all_pairs_torch.clear();
}

/* Handles marked to survive the next sweep. A set, so marking a handle
 * twice costs nothing and the marks never outnumber the live handles. */
static std::unordered_set<at::Tensor*> kept_by_sweep;

extern "C" void tensor_keep_intermediate(TensorHandle h) {
	kept_by_sweep.insert(static_cast<at::Tensor*>(h));
}

extern "C" void tensor_sweep_intermediates(void) {
	auto freed =
	    std::remove_if(intermediates_torch.begin(), intermediates_torch.end(), [](at::Tensor* p) {
		    if (kept_by_sweep.count(p) != 0) return false;
		    delete p;
		    return true;
	    });
	intermediates_torch.erase(freed, intermediates_torch.end());
	kept_by_sweep.clear();
	for (auto* p : all_pairs_torch)
		delete p;
	all_pairs_torch.clear();
}

extern "C" int tensor_live_count(void) {
	return (int)intermediates_torch.size();
}
extern "C" int tensor_peak_live_count(void) {
	return (int)g_torch_peak_live_intermediates;
}

// `from_tensor` / `from_tensor_persistent` live here so they remain
// co-located with the intermediates list they push into. Declared in
// backend_torch/tensor.h; called from every per-op .cpp that builds a
// new at::Tensor.
TensorHandle from_tensor(at::Tensor t) {
	auto* p = new at::Tensor(std::move(t));
	if (tracking_enabled_torch) {
		intermediates_torch.push_back(p);
		g_torch_peak_live_intermediates =
		    std::max(g_torch_peak_live_intermediates, (long)intermediates_torch.size());
	}
	/* Op-submission counter — count graph nodes per forward
	 * by counting at::Tensor wraps. Read via tensor_perf_op_count and
	 * reset via tensor_perf_reset (both in profiling.cpp). */
	prof_op_count_torch++;
	return static_cast<TensorHandle>(p);
}

// Persistent variant: not tracked for cleanup (survives optimizer_step).
TensorHandle from_tensor_persistent(at::Tensor t) {
	auto* p = new at::Tensor(std::move(t));
	return static_cast<TensorHandle>(p);
}
