from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src import synthetic
from src.latency_study import INPUT_POOL, check_parity, make_inputs, summarize
from src.overhead_study import build_variant

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_make_inputs_is_seeded_and_in_range() -> None:
    first = make_inputs([10, 3], dense_dim=2, batch=16, seed=1)
    second = make_inputs([10, 3], dense_dim=2, batch=16, seed=1)
    assert len(first) == INPUT_POOL
    for (cat_a, dense_a), (cat_b, dense_b) in zip(first, second):
        assert np.array_equal(cat_a, cat_b) and np.array_equal(dense_a, dense_b)
        assert cat_a.min() >= 1
        assert (cat_a.max(axis=0) < [10, 3]).all()


def test_summarize_uses_median_and_range_across_processes() -> None:
    rows = [
        {"engine": "onnxruntime", "threads": 1, "batch": 1, "p50_us": p50, "p99_us": p50 * 2}
        for p50 in (10.0, 30.0, 12.0)
    ]
    assert summarize(rows) == [
        {
            "threads": 1,
            "batch": 1,
            "engine": "onnxruntime",
            "p50_us": 12.0,
            "p50_us_min": 10.0,
            "p50_us_max": 30.0,
            "p99_us": 24.0,
        }
    ]


def test_synthetic_export_matches_pytorch(tmp_path, monkeypatch) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    monkeypatch.setattr(synthetic, "CARDINALITIES", {name: 20 for name in synthetic.CARDINALITIES})
    checkpoint, exported = tmp_path / "model.pt", tmp_path / "model.onnx"
    torch.save(synthetic.build_bundle(), checkpoint)
    subprocess.run(
        [sys.executable, "src/export.py", "--checkpoint", str(checkpoint), "--output", str(exported)],
        check=True,
        cwd=PROJECT_ROOT,
        capture_output=True,
    )
    # Exported with batch size 1, checked at 64 to confirm the batch axis is dynamic.
    assert check_parity(str(checkpoint), str(exported), batch=64)["max_abs_logit_diff"] < 1e-5


def test_functional_variant_matches_module(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(synthetic, "CARDINALITIES", {name: 20 for name in synthetic.CARDINALITIES})
    bundle = synthetic.build_bundle()
    checkpoint = tmp_path / "model.pt"
    torch.save(bundle, checkpoint)
    eager, _ = build_variant("eager", str(checkpoint), "")
    functional, _ = build_variant("functional", str(checkpoint), "")
    for batch in (0, 1, 64):
        pair = make_inputs(bundle["cardinalities"], bundle["dense_dim"], batch, seed=3)[0]
        assert np.array_equal(eager(*pair), functional(*pair))
