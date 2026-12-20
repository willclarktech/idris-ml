---
default: patch
---

# idris-ml's tape optimizer step stays flat over a long run

The tape optimizer sets an Adam, AdamW or RMSprop moment entry to zero once it decays below the normal doubles. A parameter whose gradient stays exactly zero, such as a dead ReLU unit's weights, used to leave its first moment stuck at the smallest subnormal after about 7,000 steps, and every later step paid for subnormal arithmetic on it: `dqn`'s optimizer step went from 120 to about 520 µs per call. The update such a moment would make is below the rounding of the weight, so no result changes.
