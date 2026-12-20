/* Device surface — torch.
 *
 * EAFP availability gate: a device-pin to absent/invalid hardware
 * (e.g. "cuda:1" on a 1-GPU box, or MPS on a non-Apple host) makes
 * libtorch's `.to()` throw a c10::Error. Unguarded, that exception
 * crosses the C->Chez FFI boundary and becomes std::terminate/SIGABRT.
 * Catch it here and return a NULL handle; the Idris side lifts NULL ->
 * Left ExecutorError. This is the one source of truth for availability —
 * no separate is_available probe to drift. All torch device-pinning
 * (primCreateFromHost, primIntraMigrate, primCreate's post-create
 * migration) routes through here, so this single guard covers them.
 */
#include "tensor.h"
#include <torch/cuda.h>
#include <torch/torch.h>
#include <cstdio>
#include <string>

/* libtorch's `.to()` of a requires_grad leaf (a param) on another device
   returns a non-leaf copy: backward then fills the grad of the orphaned
   source and the migrated handle's `.grad` stays undefined, so a param
   created on the CPU and moved to MPS or CUDA never trained. Re-leaf the
   copy, as `nn.Module.to()` does for its params. A tensor with autograd
   history still migrates through the graph, and a same-device `.to()`
   returns the leaf itself, so neither changes. */
static torch::Tensor migrate(const torch::Tensor& t, const char* device) {
	torch::Tensor out = t.to(std::string(device));
	if (t.is_leaf() && t.requires_grad() && !out.is_leaf()) {
		// GCOVR_EXCL_START — a non-leaf copy needs an MPS or CUDA target; CI runs the CPU device
		out = out.detach().requires_grad_(true);
		// GCOVR_EXCL_STOP
	}
	return out;
}

extern "C" TensorHandle tensor_to_device(TensorHandle h, const char* device) {
	try {
		return from_tensor(migrate(*to_tensor(h), device));
		// GCOVR_EXCL_START — c10::Error catch fires only on absent/invalid device (MPS/CUDA); CI
		// runs the CPU device
	} catch (const std::exception& e) {
		fprintf(stderr, "[torch] tensor_to_device(%s) failed: %s\n", device, e.what());
		return nullptr;
	} catch (...) {
		fprintf(stderr, "[torch] tensor_to_device(%s) failed: unknown\n", device);
		return nullptr;
		// GCOVR_EXCL_STOP
	}
}

/* Param-lifetime migration: same semantics as tensor_to_device but the
   result is NOT pushed onto the intermediates vector, so it survives
   optimizer_step's free_intermediates(). The create-then-migrate
   primCreateScalar / primCreateFromHost / primIntraMigrate overrides
   route through this — their results are params or user-held tensors;
   the tracked variant made every such tensor a use-after-free once the
   first step's cleanup ran (Idris suite crash + Hpo.LrFinder SIGABRT,
   root-caused 2026-06-12). */
extern "C" TensorHandle tensor_to_device_persistent(TensorHandle h, const char* device) {
	try {
		return from_tensor_persistent(migrate(*to_tensor(h), device));
		// GCOVR_EXCL_START — c10::Error catch fires only on absent/invalid device (MPS/CUDA); CI
		// runs the CPU device
	} catch (const std::exception& e) {
		fprintf(stderr, "[torch] tensor_to_device_persistent(%s) failed: %s\n", device, e.what());
		return nullptr;
	} catch (...) {
		fprintf(stderr, "[torch] tensor_to_device_persistent(%s) failed: unknown\n", device);
		return nullptr;
		// GCOVR_EXCL_STOP
	}
}

extern "C" const char* tensor_device(TensorHandle h) {
	static thread_local std::string device_str;
	auto d = to_tensor(h)->device();
	device_str = d.str();
	return device_str.c_str();
}

/* libtorch's count of CUDA devices; 0 on a CPU-only or Metal build of
   libtorch, which reports no CUDA runtime rather than throwing. */
extern "C" int cuda_device_count(void) {
	try {
		return static_cast<int>(torch::cuda::device_count());
		// GCOVR_EXCL_START — device_count throws only on a broken CUDA runtime; CI has none
	} catch (...) {
		return 0;
		// GCOVR_EXCL_STOP
	}
}
