---
default: patch
---

# idris-gym's Blackjack reset no longer replays its deck across episodes

`reset` now splits the caller's source, giving the episode its own deck and handing back a source that shares no draws with it. Before, a caller threading `reset` from one episode to the next was handed the deck's own source, so the next episode drew the cards the previous deck went on to draw.
