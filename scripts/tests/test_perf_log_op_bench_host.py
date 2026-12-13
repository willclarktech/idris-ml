#!/usr/bin/env python3
"""Tests for the host fields of perf-log `kind="op_bench"` rows.

Run via:
    python3 scripts/tests/test_perf_log_op_bench_host.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from mltools.perf_log import append_op_bench, iter_entries, main  # noqa: E402


def test_row_records_host_and_blas() -> None:
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "perf-log.jsonl"
        append_op_bench(
            axis="A",
            runtime="tape",
            section="s",
            label="l",
            wall_ms=2.0,
            iters=4,
            commit="abc",
            blas="none",
            log_path=log,
        )
        (row,) = list(iter_entries(log))
        assert row["blas"] == "none", row
        assert isinstance(row["os"], str) and row["os"], row
        assert isinstance(row["cpu"], str) and row["cpu"], row


def test_parse_op_bench_cli_passes_blas() -> None:
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "perf-log.jsonl"
        out = Path(d) / "bench.txt"
        out.write_text("--- Matrix multiply ---\nmatmul 64x64x64:\t8.5 ms (500 iters)\n")
        rc = main(
            [
                "--log-path",
                str(log),
                "parse-op-bench",
                "--axis",
                "A",
                "--runtime",
                "tape",
                "--commit",
                "abc",
                "--blas",
                "none",
                "--input",
                str(out),
            ]
        )
        assert rc == 0
        rows = list(iter_entries(log))
        assert rows and all(r["blas"] == "none" for r in rows), rows


def test_pytorch_row_has_host_but_no_blas() -> None:
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "perf-log.jsonl"
        append_op_bench(
            axis="A",
            runtime="pytorch",
            section="s",
            label="l",
            wall_ms=2.0,
            iters=4,
            commit="abc",
            log_path=log,
        )
        (row,) = list(iter_entries(log))
        assert "blas" not in row and row["os"] and row["cpu"], row


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
