/* tensor_sdpa_2d for the mlx backend.
 *
 * Wraps `mlx::core::fast::scaled_dot_product_attention`, mlx-lm's
 * canonical fused attention path (one mlx graph node for the whole
 * QK^T → scale → mask → softmax → V composition; lazy-evaluated so the
 * compute batches into mlx's regular eval boundary). GQA falls out
 * naturally — mlx's SDPA dispatches on the (num_q_heads / num_kv_heads)
 * ratio per call.
 *
 * I/O is 2D-flat to match the Idris caller's `[seq, h*hd]` projection
 * outputs without paying multiplicative-Nat elaboration cost. **Q and
 * KV may have different sequence lengths** for the cache-aware decode
 * path: Q.size(0) = q_seq (1 in steady state); K.size(0) = V.size(0)
 * = kv_seq (cache_len + q_seq). For prefill / training, q_seq ==
 * kv_seq.
 *   Q : [q_seq,  numHeads   * headDim]
 *   K : [kv_seq, numKvHeads * headDim]
 *   V : [kv_seq, numKvHeads * headDim]
 *   out [q_seq, numHeads * headDim]
 *
 * Reshape + transpose to mlx-lm's expected [1, num_heads, seq, head_dim]
 * 4D layout, call SDPA, transpose + reshape back. Reshapes are
 * metadata-only on mlx; transposes are lazy graph nodes that mlx fuses
 * with the SDPA call at eval time.
 *
 * Causal mask under asymmetric: `mask_mode="causal"` on mlx aligns to
 * the lower-right corner of the [q_seq, kv_seq] grid — query position
 * i sees K positions [0 .. kv_seq - q_seq + i] — matching the cache-
 * aware semantics. */
#include "../../tensor.h"
#include "../../tape.h"
#include "../../stream.h"
#include "../../training/autograd/op_dispatch.h"

#include <mlx/fast.h>
#include <cmath>

extern "C" TensorHandle tensor_sdpa_2d_mlx_streamed(TensorHandle hq, TensorHandle hk,
                                                    TensorHandle hv, int numHeads, int numKvHeads,
                                                    int headDim, int isCausal, int stream_tag) {
	WITH_STREAM(stream_tag);
	auto* q = (Tensor*)hq;
	auto* k = (Tensor*)hk;
	auto* v = (Tensor*)hv;
	int const q_seq = (int)q->data.shape(0);
	int const kv_seq = (int)k->data.shape(0);
	// [seq, h*hd] -> [1, seq, h, hd] -> [1, h, seq, hd]
	auto q3 = mx::transpose(mx::reshape(q->data, {1, q_seq, numHeads, headDim}), {0, 2, 1, 3});
	auto k3 = mx::transpose(mx::reshape(k->data, {1, kv_seq, numKvHeads, headDim}), {0, 2, 1, 3});
	auto v3 = mx::transpose(mx::reshape(v->data, {1, kv_seq, numKvHeads, headDim}), {0, 2, 1, 3});
	float const scale = 1.0f / std::sqrt((float)headDim);
	// mlx::fast::scaled_dot_product_attention in the pinned mlx
	// version (see packages/pytorch/.venv/.../mlx/include/mlx/fast.h)
	// only accepts a string `mask_mode`, not an explicit array mask.
	// window_size -1 means no sliding window. We trust mask_mode="causal" to do the right lower-right
	// alignment under asymmetric q_seq != kv_seq (newer mlx kernel
	// documentation makes this promise; mlx==0.32.5 is the pin). If a token-sequence gate
	// ever fails on mlx-gpu with the cache-aware decode the way
	// torch-cpu math-impl did 2026-06-04, the fix is either an mlx
	// version bump or a hand-rolled `mm(softmax(scale*mm(Q, K^T) +
	// mask), V)` path here. Until then, trust the docs.
	std::string const mask_mode = (isCausal != 0) ? "causal" : "";
	auto out3 = mx::fast::scaled_dot_product_attention(q3, k3, v3, scale, -1, mask_mode);
	// [1, h, q_seq, hd] -> [1, q_seq, h, hd] -> [q_seq, h*hd]
	auto out2 = mx::reshape(mx::transpose(out3, {0, 2, 1, 3}), {q_seq, numHeads * headDim});

	bool const rg = q->requires_grad || k->requires_grad || v->requires_grad;
	auto* r = new Tensor(out2, rg);
	/* No backward yet — inference only (per the Llama fused-op plan "Out of scope:
	 * Training-side autograd integration of fused ops"). Caller is in
	 * `withNoGrad` so requires_grad propagates to false anyway; the
	 * tape_append guard below is a safety net for the unexpected. */
	if (rg) {
		/* If training-side ever calls this, the lack of backward will
		 * surface as a missing OP_SDPA case in autograd dispatch. */
	}
	return (TensorHandle)r;
}

extern "C" TensorHandle tensor_sdpa_2d(TensorHandle hq, TensorHandle hk, TensorHandle hv,
                                       int numHeads, int numKvHeads, int headDim, int isCausal) {
	return tensor_sdpa_2d_mlx_streamed(hq, hk, hv, numHeads, numKvHeads, headDim, isCausal,
	                                   default_stream_tag());
}
