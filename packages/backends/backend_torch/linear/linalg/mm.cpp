/* tensor_mm for the torch backend (matrix-matrix, 2D). */
#include "../../tensor.h"
#include "../../training/decode_profile.h"

extern "C" TensorHandle tensor_mm(TensorHandle a, TensorHandle b) {
	const OpClassScope scope(OpClass::Matmul);
	return from_tensor(torch::mm(*to_tensor(a), *to_tensor(b)));
}
