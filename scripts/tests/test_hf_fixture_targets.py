#!/usr/bin/env python3
"""Tests that `make hf-fixtures` treats a model directory as complete only
once its weights are on disk, by dry-running it against a scratch
`HF_MODELS_DIR`.

Run via:
    make test-integration-py-scripts             # pytest collects this
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BERT = Path("google") / "bert_uncased_L-2_H-128_A-2"
GPT2 = Path("distilgpt2")


def write_model(models: Path, model: Path, files: list[str]) -> None:
    directory = models / model
    directory.mkdir(parents=True)
    for name in files:
        (directory / name).write_text("{}\n")


def dry_run_fixtures(models: Path) -> str:
    result = subprocess.run(
        ["make", "--dry-run", "hf-fixtures", f"HF_MODELS_DIR={models}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def test_model_without_weights_is_fetched_again() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        models = Path(scratch)
        write_model(models, BERT, ["config.json", "model.safetensors"])
        write_model(models, GPT2, ["config.json"])
        output = dry_run_fixtures(models)
    assert "hf-download.sh distilgpt2" in output
    assert "hf-download.sh google/bert_uncased_L-2_H-128_A-2" not in output


def test_model_with_weights_is_complete() -> None:
    with tempfile.TemporaryDirectory() as scratch:
        models = Path(scratch)
        write_model(models, BERT, ["config.json", "model.safetensors"])
        write_model(models, GPT2, ["config.json", "model.safetensors"])
        output = dry_run_fixtures(models)
    assert "hf-download.sh" not in output
