# Development workflows

Procedures for the tasks that need more than [AGENTS.md](../../AGENTS.md)'s short rules: adding an example, picking a test layer, writing the verification procedure, and measuring performance.

## Adding new examples

1. Find a paper or implementation for ground truth and cite it beside the example (the NTM and DNC papers are listed in [ntm.md](ntm.md#papers)).
2. Port to `packages/pytorch/torch_ref/models/`, add tests + benchmark. Verify `make test-e2e-pytorch-ref && make ref-lint && make ref-typecheck`.
3. Implement in `packages/idris-ml-examples/src/Example/`, add to `Bench.idr` + Makefile (`mk/examples.mk` target + `<NAME>_ARGS`), author the `.expect` file for `test-e2e-examples`, and wire a `perf-run.sh` case arm. Verify `make test && make bench-compare`.
4. Register the pair in `scripts/paired_examples.py` — mandatory, not bookkeeping: `check-example-pairing.py` fails CI for a campaign example with no entry, and the same row drives the flag-default, metric-key, init-manifest and data-manifest parity gates.
5. Wire the step oracle (every paired example carries one). Reference side: `PAIRED_PARAMS` + a branch under `IDRISML_ORACLE_DUMP` that dumps the pre-step fixture, runs exactly one recorded optimizer step, writes the `.replay` draws (`write_replay`), and dumps post-step. Idris side: a `--replay` flag feeding `loadReplay`, plus `oracleBatchStream` when the batch can't be regenerated cross-side and must travel in the fixture. Then measure the floor at `--tolerance 0`, pin the entry's `tolerance` ~1000× above it, and plant two probes — a corrupted replay draw and reference lr×1.01 must both diverge. Record floor + probe values in the entry comment.
6. Run both sides to convergence on ≥ 5 seeds; add the rows to `docs/develop/convergence-campaign.tsv` / `convergence-campaign-ref.tsv`.

Commit at each step. PyTorch is the correctness oracle at two levels: `check-step-oracle.py` proves both sides compute the same optimizer step; the multi-seed campaign proves the shared experiment converges.

## Choosing a test layer

The TDD rules themselves are in AGENTS.md; this is where the test goes.

Pick the layer the change drives:
- **C unit tests** (criterion `test_*.c`, `make test-unit-c-{tape,torch,mlx}`) — backend dtype/kernel/lifetime work; verify on **all three** backends, not just the primary.
- **F32 gradcheck oracle** (tape T29 block) — extending F32 routing: paired F32-vs-F64 contract (tag-propagation + forward-tol + grad-tol).
- **Idris unit tests** (`packages/idris-ml/test`, `make test`) — typed-surface / smart-constructor / training-loop work.
- **`.expect` outputs** (`make test-e2e-examples`) — user-visible example behaviour; author the expected stdout first (`<EXAMPLE>_READY` gates the skip-flag shape).
- **Step-oracle parity** (`make test-integration-lint-step-oracle`) — Idris-vs-reference agreement on one recorded optimizer step, at the per-example measured tolerance in `scripts/paired_examples.py` (procedure in [reference-alignment.md](reference-alignment.md#policy)). The red is a measured divergence (planted probe, or the floor moving), never a load failure.

**Coverage policy** — the "covered" definition, principled-exclusion list, and new-op checklist live in [`coverage-policy.md`](coverage-policy.md). `make test-coverage-gap-probe` shows OP_*/FFI-symbol gaps; the three-axis target (symbol + OP_* backward + F32 oracle) is the yardstick, C-line % advisory.

## Verification procedure

**Every completed change ends with an explicit, runnable verification procedure handed to the user** — the actual commands to confirm the change does what was claimed, cheapest-first, with expected output per layer. Not "it should work" / "the tests passed". Three layers (pick what matches):

- **Cheapest — CI gate**: name the `make test-*` / `scripts/check-*` target + expected pass line. No covering target = a hole; wire one in this commit (or record the gap as open work, not "skip verification") — an unverified gate is not a gate.
- **End-to-end — observable behavior**: the user-facing invocation (`make example-X` / perf-run / roundtrip) with the env+flags that exercise the change and what to look for (stdout / disk / perf log). Wrap heavy commands per the heavy-command convention; >few-seconds runs need a paired `perf-run.sh` entry.
- **External-tool inspection** (for artifacts users interrogate): the Python/shell snippet that loads the artifact and shows the expected shape/keys/values.

**Verification ≠ TDD**: red-then-green is *during* implementation; verification is what the user runs *after*. **Don't outsource it** — "run `make test`" is a regression check, not verification; name the specific assertion/line/artifact that proves *this* change works. Tone: terse, copy-paste ready; tables for >2 flags/levels.

## Performance documentation regime

Four files, distinct roles (don't conflate; schema + jq cookbook in `perf-log.md`):
`perf-log.jsonl` (**append-only** raw measurements, auto-appended by the perf
scripts — **never edit prior entries**, they're regression evidence),
`perf-log.md` (JSONL schema), `perf-baseline.md` (current-state ratio table,
re-written not appended), `perf-changes.md` (**append-only** log of each perf
change, incl. reverted attempts — negative results save future redoing).

## Performance optimization workflow

**Post-change measurement (required after every landable commit)**: use the
auto-logging scripts so results land in `perf-log.jsonl`. **Never** hand-write
JSONL; **never** gate on `make bench-compare` (it doesn't log).
- `scripts/perf-run.sh <example-key> <backend>` — single measurement.
- `scripts/perf-baseline.sh <example-key> <backend>` — Idris-vs-PyTorch ratio.
- `scripts/perf-sweep.sh [--examples …] [--cells …]` — **canonical for
  cross-backend cascade changes**; a single-backend `bench-compare` hides
  per-backend regressions and leaves no log entry.

Ad-hoc grids: `python3 scripts/sweep.py`, then update `docs/develop/performance-analysis.md`.

**No expensive run without a perf log.** Any inference/training run over a few
seconds — correctness, eyeballing, debugging, ad-hoc — MUST land in
`perf-log.jsonl` via `perf-run.sh` (wire the example into the script first if
missing; case arms are one line). Build-only (`make install`/`backend`) is
exempt; correctness gates (`test-e2e-bert-roundtrip` …) need a paired
`perf-run.sh` entry. Re-running a logged measurement is fine; missing ones aren't.

**Heavy-command convention** — wrap any >~1-min command (real-example
elaboration, full rebuild, perf sweeps, multi-example test runs):

```bash
caffeinate -i nice -n 19 env MAKEFLAGS=-j2 make …
```

`caffeinate -i` stops idle-sleep killing the build; `nice -n 19` keeps the host
responsive; `MAKEFLAGS=-j2` caps the parallel
C++ compile (the elaboration phase is single-threaded). (Chez elaboration
historically peaked 17-23 GB; the 2026-07-27 measurement found the current
stack far lower — see perf-changes.md — but the convention stays for the
C++ compile fan-out and multi-example runs.) `scripts/perf-run-quiet.sh`
bakes all three in — default for any perf-style run; inline the trio for
Make-target gates. Exempt: hot-tree `make install`/`backend`, short debug
targets, anything finishing in seconds.
