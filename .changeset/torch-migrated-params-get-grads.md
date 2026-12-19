---
default: patch
---

# idris-ml's torch backend keeps a parameter moved to MPS or CUDA a leaf, so it receives its gradient

libtorch's `.to()` of a tensor that requires grad returns a non-leaf copy on another device. The torch backend builds tensors on the CPU and moves them with `tensor_to_device` / `tensor_to_device_persistent`, so a parameter created that way on `TMps` or `TCuda n` had no gradient after backward: the gradient went to the orphaned CPU original. Both migrations now detach such a copy and mark it as requiring grad, as `nn.Module.to()` does. A tensor with autograd history still migrates through the graph, and the CPU lane is unchanged.
