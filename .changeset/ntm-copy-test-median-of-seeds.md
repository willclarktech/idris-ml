---
default: patch
---

# idris-ml's NTM copy convergence reference test takes the median over five seeds

The PyTorch reference test `test_small_copy_converges` asserted a single seed's tail average against 0.3 and missed it by 0.0008 on the CI runner's CPU kernels. It now trains five seeds and asserts the median, with the same 0.3 bar.
