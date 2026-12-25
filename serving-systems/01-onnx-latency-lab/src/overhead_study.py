"""Separate per-call overhead from per-row compute in CPU inference.

A zero-row batch runs the whole call path with no rows to compute, so its latency
estimates the fixed cost per call. The variants remove PyTorch layers one by one:

- eager: the nn.Module as written
- functional: the same tensor operations without nn.Module calls
- compile: torch.compile
- onnxruntime: the exported model

Every (variant, repeat) runs in its own process, one at a time, on one thread.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.latency_study import INPUT_POOL, build_predictor, cpu_model, make_inputs

VARIANTS = ("eager", "functional", "compile", "onnxruntime")


def functional_forward(state: dict, cross_layers: int, deep_layers: int, embeddings: int):
    """DCN-V2 inference written directly on tensors, without nn.Module dispatch."""
    import torch
    from torch.nn.functional import embedding, linear

    tables = [state[f"backbone.embeddings.{i}.weight"] for i in range(embeddings)]
    cross = [
        (state[f"cross.{i}.rank_down.weight"], state[f"cross.{i}.rank_up.weight"], state[f"cross.{i}.bias"])
        for i in range(cross_layers)
    ]
    # Each deep block is Linear, ReLU, Dropout, so linear layers sit at every third index.
    deep = [(state[f"deep.{3 * i}.weight"], state[f"deep.{3 * i}.bias"]) for i in range(deep_layers)]
    head_weight, head_bias = state["head.weight"], state["head.bias"]

    def forward(categorical, dense):
        parts = [embedding(categorical[:, i], table) for i, table in enumerate(tables)]
        base = torch.cat([*parts, dense], dim=1)
        crossed = base
        for down, up, bias in cross:
            crossed = crossed + base * linear(linear(crossed, down), up) + bias
        hidden = base
        for weight, bias in deep:
            hidden = torch.relu(linear(hidden, weight, bias))
        return linear(torch.cat([crossed, hidden], dim=1), head_weight, head_bias).squeeze(-1)

    return forward


def build_variant(variant: str, checkpoint: str, onnx_model: str):
    import torch

    from src.runtime import load_ranking_bundle, load_ranking_model

    direct = {"eager": "pytorch_eager", "compile": "torch_compile", "onnxruntime": "onnxruntime"}
    if variant in direct:
        return build_predictor(direct[variant], checkpoint, onnx_model, 1)

    torch.set_num_threads(1)
    bundle = load_ranking_bundle(checkpoint)
    model = load_ranking_model(bundle)
    config = bundle["model_config"]
    call = functional_forward(
        model.state_dict(), config["cross_layers"], len(config["deep_dims"]), len(bundle["cardinalities"])
    )

    def predict(categorical, dense):
        with torch.inference_mode():
            return call(torch.from_numpy(categorical), torch.from_numpy(dense)).numpy()

    return predict, bundle


def run_worker(args: argparse.Namespace) -> None:
    predict, bundle = build_variant(args.variant, args.checkpoint, args.onnx_model)
    rows = []
    for batch in args.batch_sizes:
        inputs = make_inputs(bundle["cardinalities"], bundle["dense_dim"], batch, args.seed)
        for i in range(args.warmup):
            predict(*inputs[i % INPUT_POOL])
        samples = np.empty(args.iterations)
        for i in range(args.iterations):
            pair = inputs[i % INPUT_POOL]
            start = time.perf_counter_ns()
            predict(*pair)
            samples[i] = (time.perf_counter_ns() - start) / 1000.0
        rows.append({"variant": args.variant, "batch": batch, "p50_us": float(np.percentile(samples, 50))})
    print("RESULT " + json.dumps(rows))


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for variant in VARIANTS:
        for batch in sorted({r["batch"] for r in rows}):
            values = [r["p50_us"] for r in rows if r["variant"] == variant and r["batch"] == batch]
            if values:
                summary.append(
                    {
                        "variant": variant,
                        "batch": batch,
                        "p50_us": statistics.median(values),
                        "p50_us_min": min(values),
                        "p50_us_max": max(values),
                    }
                )
    return summary


def count_operator_calls(checkpoint: str) -> dict[str, int]:
    """Count the operators PyTorch dispatches in one eager forward pass."""
    from torch.profiler import ProfilerActivity, profile

    predict, bundle = build_variant("eager", checkpoint, "")
    pair = make_inputs(bundle["cardinalities"], bundle["dense_dim"], 1, 0)[0]
    predict(*pair)
    with profile(activities=[ProfilerActivity.CPU]) as profiler:
        predict(*pair)
    return {e.key: e.count for e in profiler.key_averages() if e.key.startswith("aten::")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="artifacts/synthetic_dcnv2.pt")
    parser.add_argument("--onnx-model", default="artifacts/dcnv2.onnx")
    parser.add_argument("--batch-sizes", type=lambda s: [int(v) for v in s.split(",")], default=[0, 1, 32, 128, 512])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="results/overhead_study.json")
    parser.add_argument("--variant", choices=VARIANTS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.variant:
        run_worker(args)
        return

    import onnxruntime
    import torch

    jobs = [(variant, repeat) for repeat in range(args.repeats) for variant in VARIANTS]
    random.Random(args.seed).shuffle(jobs)
    rows = []
    for number, (variant, repeat) in enumerate(jobs, 1):
        command = [sys.executable, __file__, "--variant", variant]
        command += ["--checkpoint", args.checkpoint, "--onnx-model", args.onnx_model]
        command += ["--batch-sizes", ",".join(map(str, args.batch_sizes))]
        command += ["--iterations", str(args.iterations), "--warmup", str(args.warmup), "--seed", str(args.seed)]
        output = subprocess.run(
            command, check=True, stdout=subprocess.PIPE, text=True, env={**os.environ, "OMP_NUM_THREADS": "1"}
        ).stdout
        payload = next(line for line in output.splitlines() if line.startswith("RESULT "))
        rows += [{**row, "repeat": repeat} for row in json.loads(payload[len("RESULT "):])]
        print(f"[{number}/{len(jobs)}] {variant}", file=sys.stderr, flush=True)

    report = {
        "date": date.today().isoformat(),
        "environment": {
            "cpu": cpu_model(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnxruntime": onnxruntime.__version__,
        },
        "settings": {
            "threads": 1,
            "repeats": args.repeats,
            "iterations": args.iterations,
            "warmup": args.warmup,
            "seed": args.seed,
        },
        "eager_operator_calls": count_operator_calls(args.checkpoint),
        "summary": summarize(rows),
        "runs": rows,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in report["summary"]:
        spread = f"{row['p50_us_min']:.1f}-{row['p50_us_max']:.1f}"
        print(f"{row['variant']:<12} batch={row['batch']:<4} p50={row['p50_us']:.1f} us ({spread})")
    print("eager operator calls:", sum(report["eager_operator_calls"].values()))


if __name__ == "__main__":
    main()
