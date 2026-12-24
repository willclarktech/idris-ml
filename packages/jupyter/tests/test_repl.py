"""Integration tests for Idris2REPL — requires built backend + idris2."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from idris_ml_kernel.repl import Idris2REPL

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def repl() -> Iterator[Idris2REPL]:
    """Start a REPL once for the whole test module."""
    r = Idris2REPL(project_root=PROJECT_ROOT)
    yield r
    r.close()


def test_repl_starts(repl: Idris2REPL) -> None:
    """REPL spawns and reaches a prompt."""
    assert repl.is_alive()


def test_type_query(repl: Idris2REPL) -> None:
    result = repl.send(":t MkTensor")
    assert "AnyPtr" in result
    assert "Tensor" in result


def test_doc_query(repl: Idris2REPL) -> None:
    result = repl.send(":doc MkTensor")
    assert "Tensor" in result


def test_module_import(repl: Idris2REPL) -> None:
    result = repl.send(":module Ml.Nn.Linear")
    assert "Imported" in result


def test_let_definition(repl: Idris2REPL) -> None:
    repl.send(":let myTestFn : Int -> Int")
    repl.send(":let myTestFn x = x + 42")
    result = repl.send(":t myTestFn")
    assert "Int -> Int" in result


def test_expression_eval(repl: Idris2REPL) -> None:
    result = repl.send("2 + 3")
    assert "5" in result


def test_ffi_tensor_create(repl: Idris2REPL) -> None:
    """Core FFI test: create a scalar tensor and read its value."""
    result = repl.send(
        ":exec do { putStrLn (show (primItem {ex=TapeExecutor} "
        "(primCreateScalar {ex=TapeExecutor} 3.14 0))) }"
    )
    # The error path quotes the source line (which contains 3.14), so a
    # bare substring check can false-pass — also require a clean result.
    assert "3.14" in result
    assert "Error" not in result and "Exception" not in result


def test_ffi_tensor_arithmetic(repl: Idris2REPL) -> None:
    """FFI test: tensor multiply (6.0 appears nowhere in the source)."""
    result = repl.send(
        ":exec do { putStrLn (show (primItem {ex=TapeExecutor} "
        "(primMul {ex=TapeExecutor} "
        "(primCreateScalar {ex=TapeExecutor} 2.0 1) "
        "(primCreateScalar {ex=TapeExecutor} 3.0 0)))) }"
    )
    assert "6.0" in result


def test_exec_has_tape_linked(repl: Idris2REPL) -> None:
    """A typed tape tensor needs `Linked TapeExecutor`, which the kernel's
    `:exec` gets from `loadTape` and `withTape`, as a program's `main` does."""
    result = repl.send(
        ":exec do { a <- tconstScalar {ex=TapeExecutor} {dt=F64} 2.0; "
        "b <- tconstScalar {ex=TapeExecutor} {dt=F64} 3.0; "
        "c <- tadd a b; putStrLn (show (tensorItem c)) }"
    )
    assert "Error" not in result and "Exception" not in result, result
    assert "5.0" in result


def test_definition_takes_tape_linked(repl: Idris2REPL) -> None:
    """A definition that builds tape tensors takes `Linked TapeExecutor =>`
    and is usable from an `:exec`."""
    repl.send(":let five : Linked TapeExecutor => IO Double")
    repl.send(":let five = map tensorItem (tconstScalar {ex=TapeExecutor} {dt=F64} 5.0)")
    result = repl.send(":exec five >>= printLn")
    assert "Error" not in result and "Exception" not in result, result
    assert "5.0" in result


def test_ffi_exec_after_let(repl: Idris2REPL) -> None:
    """Verify :let definitions are usable in :exec."""
    repl.send(":let double : Double -> Double")
    repl.send(":let double x = x * 2.0")
    result = repl.send(":exec putStrLn (show (double 21.0))")
    assert "42.0" in result


def test_error_handling(repl: Idris2REPL) -> None:
    """Type error should return error text, not crash."""
    result = repl.send(":t nonexistentName")
    assert "Error" in result or "Undefined" in result
    # REPL should still be alive. (Not `1 + 1`: at the raw-REPL layer the
    # literal 1 elaborates to the linear Usage type, which has no Num. The
    # kernel layer retries that collision — see test_kernel_exec.py — but
    # this suite talks to the REPL directly, below the retry.)
    result2 = repl.send("3 + 4")
    assert "7" in result2


def test_browse(repl: Idris2REPL) -> None:
    result = repl.send(":browse Ml.Tensor")
    assert "MkTensor" in result
    assert "NativeOptimizer" in result


@pytest.mark.parametrize(
    ("module", "executor"),
    [("Ml.Executor.Mlx", "MlxExecutor MGpu"), ("Ml.Executor.Torch", "TorchExecutor TCpu")],
)
def test_backend_module_names_its_executor(repl: Idris2REPL, module: str, executor: str) -> None:
    """A notebook comparing backends imports each one's module and names its
    executor, on any host: a `Compatible` witness needs no backend library."""
    assert "Imported" in repl.send(f":module {module}")
    repl.send(":let compatOK : Compatible ex dt => ()")
    repl.send(":let compatOK = ()")
    result = repl.send(f":exec putStrLn (show (compatOK {{ex={executor}}} {{dt=F32}}))")
    assert "Error" not in result and "Exception" not in result, result
    assert "()" in result
