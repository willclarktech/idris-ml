---
default: patch
---

# idris-ml-examples solves FrozenLake by value iteration

The new `make example-value-iteration` runs Bellman-optimality value iteration on FrozenLake's transition probabilities from idris-gym, then plays the greedy policy on the environment. It exits non-zero if the values do not converge or the greedy policy is not stable under one more backup.
