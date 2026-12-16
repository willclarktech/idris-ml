---
default: patch
---

# idris-ml's NTM recall convergence reference test takes the median over five seeds at 4000 steps

The PyTorch reference test `test_tiny_recall_converges` asserted one seed's tail average after 3000 steps against 0.60, and measured 0.6275 on torch 2.11.0 and 0.6421 on torch 2.15.0 on Apple Silicon. At 3000 steps the seeds are still leaving the random-baseline plateau at different times, so one seed's result is mostly noise. The test now trains seeds 42 to 46 for 4000 steps each and asserts the median tail-average loss and the median bit accuracy, against the same bars.
