---
default: patch
---

# idris-ml builds the tape backend with a C compiler alone

The tape backend needs no BLAS library: without a CBLAS the build says so in one line and the Adam(W) moment update takes its scalar loop for every size. `TAPE_BLAS=none` builds tape that way on a host that has a CBLAS, replacing `TAPE_CBLAS=0`, so both paths run on one machine.
