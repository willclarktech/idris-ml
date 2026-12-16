---
default: minor
---

# idris-gym exposes FrozenLake's transition probabilities for planning

`Gym.Env` gains a `ModelBasedEnv` interface whose `transitions` lists every possible result of an action, with its probability, reward, next observation and outcome, in the shape of Gymnasium's toy-text `env.P`. FrozenLake implements it.
