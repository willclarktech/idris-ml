/* Decode profile for the torch backend: where a decode spends its time
 * and memory, one decode step at a time.
 *
 * Off unless `IDRISML_DECODE_PROFILE` names at least one measurement,
 * as a comma-separated list:
 *
 *   ops   wall time per op class: the tagged kernels (OpClassScope),
 *         every other libtorch op ("other", through a RecordFunction
 *         callback), and the remainder of the step ("host": Idris, the
 *         FFI and anything outside libtorch). Also counts host reads
 *         (`aten::_local_scalar_dense`) and casts or device moves
 *         (`aten::_to_copy`) per step.
 *   live  live intermediate tensors per step: at its start, its peak,
 *         and at its end with their storage bytes.
 *   rss   the process's resident memory, sampled on a thread through
 *         the whole run and at the end of every step.
 *   sync  with ops: synchronise the device at the end of every tagged
 *         op, so its time includes the device work it queued.
 *   all   ops, live and rss.
 *
 * A step is the span from `tensor_perf_reset` to `tensor_perf_op_count`,
 * the pair a decode loop already calls around each step to count its
 * ops. At process exit the profile is written as JSON to
 * `IDRISML_DECODE_PROFILE_OUT` (default `decode-profile.json`) and a
 * summary table goes to stderr.
 *
 * Off, each hook is one load of a bool that is false. */
#ifndef IDRISML_BACKEND_TORCH_DECODE_PROFILE_H
#define IDRISML_BACKEND_TORCH_DECODE_PROFILE_H

#include <chrono>
#include <cstdint>

enum class OpClass : std::uint8_t { Matmul, Attention, Norm, Embedding, Sampling };

extern bool g_decode_profile_ops;

void decode_profile_step_begin(void);
void decode_profile_step_end(long op_count);
void decode_profile_enter_op(void);
void decode_profile_record_op(OpClass op_class, std::chrono::steady_clock::time_point start);

/* Times one call of a tagged kernel as its op class. Nested scopes
 * count once, in the outermost one. */
class OpClassScope {
  public:
	explicit OpClassScope(OpClass op_class) : op_class_(op_class), active_(g_decode_profile_ops) {
		if (active_) {
			decode_profile_enter_op();
			start_ = std::chrono::steady_clock::now();
		}
	}
	~OpClassScope() {
		if (active_) decode_profile_record_op(op_class_, start_);
	}
	OpClassScope(const OpClassScope&) = delete;
	OpClassScope& operator=(const OpClassScope&) = delete;
	OpClassScope(OpClassScope&&) = delete;
	OpClassScope& operator=(OpClassScope&&) = delete;

  private:
	OpClass op_class_;
	bool active_;
	std::chrono::steady_clock::time_point start_;
};

#endif /* IDRISML_BACKEND_TORCH_DECODE_PROFILE_H */
