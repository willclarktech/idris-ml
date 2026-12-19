---
default: patch
---

# idris-gym's FrozenLake reset no longer replays its slip stream across episodes

`reset` now splits the caller's source, giving the episode its own slip stream and handing back one that shares no draws with it. Before, a caller threading `reset` from one episode to the next saw each episode's slips as the previous episode's shifted by one draw.
