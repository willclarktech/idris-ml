/* tensor_matmul for the torch backend. */
#include "../../tensor.h"
#include "../../training/decode_profile.h"

extern "C" TensorHandle tensor_matmul(TensorHandle a, TensorHandle b) {
	const OpClassScope scope(OpClass::Matmul);
	return from_tensor(torch::matmul(*to_tensor(a), *to_tensor(b)));
}
