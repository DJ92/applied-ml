"""Compare CPU latency of PyTorch eager, torch.compile, and ONNX Runtime.

Each (engine, threads, repeat) runs in its own process, one at a time and in
shuffled order. Timings start and end with NumPy arrays for every engine.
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

ENGINES = ("pytorch_eager", "torch_compile", "onnxruntime")
INPUT_POOL = 32


def make_inputs(cardinalities: list[int], dense_dim: int, batch: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return [
        (
            np.stack([rng.integers(1, size, batch) for size in cardinalities], axis=1).astype(np.int64),
            rng.standard_normal((batch, dense_dim)).astype(np.float32),
        )
        for _ in range(INPUT_POOL)
    ]


def build_predictor(engine: str, checkpoint: str, onnx_model: str, threads: int):
    import torch

    from src.runtime import load_ranking_bundle, load_ranking_model

    torch.set_num_threads(threads)
    bundle = load_ranking_bundle(checkpoint)
    if engine == "onnxruntime":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(onnx_model, options, providers=["CPUExecutionProvider"])

        def predict(categorical, dense):
            return session.run(None, {"categorical_features": categorical, "dense_features": dense})[0]

        return predict, bundle

    model = load_ranking_model(bundle)
    if engine == "torch_compile":
        model = torch.compile(model, dynamic=True)

    def predict(categorical, dense):
        with torch.inference_mode():
            return model(torch.from_numpy(categorical), torch.from_numpy(dense)).numpy()

    return predict, bundle


def run_worker(args: argparse.Namespace) -> None:
    predict, bundle = build_predictor(args.engine, args.checkpoint, args.onnx_model, args.threads)
    rows = []
    for batch in args.batch_sizes:
        inputs = make_inputs(bundle["cardinalities"], bundle["dense_dim"], batch, args.seed)
        for i in range(args.warmup):
            predict(*inputs[i % INPUT_POOL])
        samples = np.empty(args.iterations)
        for i in range(args.iterations):
            categorical, dense = inputs[i % INPUT_POOL]
            start = time.perf_counter_ns()
            predict(categorical, dense)
            samples[i] = (time.perf_counter_ns() - start) / 1000.0
        rows.append(
            {
                "engine": args.engine,
                "threads": args.threads,
                "batch": batch,
                "p50_us": float(np.percentile(samples, 50)),
                "p95_us": float(np.percentile(samples, 95)),
                "p99_us": float(np.percentile(samples, 99)),
                "mean_us": float(samples.mean()),
            }
        )
    print("RESULT " + json.dumps(rows))


def check_parity(checkpoint: str, onnx_model: str, batch: int = 512) -> dict[str, float]:
    reference, bundle = build_predictor("pytorch_eager", checkpoint, onnx_model, 1)
    candidate, _ = build_predictor("onnxruntime", checkpoint, onnx_model, 1)
    inputs = make_inputs(bundle["cardinalities"], bundle["dense_dim"], batch, seed=7)
    worst = max(float(np.abs(reference(*pair) - candidate(*pair)).max()) for pair in inputs)
    return {"rows": batch * INPUT_POOL, "max_abs_logit_diff": worst}


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def summarize(rows: list[dict]) -> list[dict]:
    summary = []
    for key in sorted({(r["threads"], r["batch"], r["engine"]) for r in rows}):
        group = [r for r in rows if (r["threads"], r["batch"], r["engine"]) == key]
        p50 = [r["p50_us"] for r in group]
        summary.append(
            {
                "threads": key[0],
                "batch": key[1],
                "engine": key[2],
                "p50_us": statistics.median(p50),
                "p50_us_min": min(p50),
                "p50_us_max": max(p50),
                "p99_us": statistics.median(r["p99_us"] for r in group),
            }
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="artifacts/synthetic_dcnv2.pt")
    parser.add_argument("--onnx-model", default="artifacts/dcnv2.onnx")
    parser.add_argument("--batch-sizes", type=lambda s: [int(v) for v in s.split(",")], default=[1, 8, 32, 128, 512])
    parser.add_argument("--thread-counts", type=lambda s: [int(v) for v in s.split(",")], default=[1, 4])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="results/latency_study.json")
    parser.add_argument("--engine", choices=ENGINES, help=argparse.SUPPRESS)
    parser.add_argument("--threads", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.engine:
        run_worker(args)
        return

    import onnxruntime
    import torch

    jobs = [(e, t, r) for r in range(args.repeats) for t in args.thread_counts for e in ENGINES]
    random.Random(args.seed).shuffle(jobs)
    rows = []
    for number, (engine, threads, repeat) in enumerate(jobs, 1):
        command = [sys.executable, __file__, "--engine", engine, "--threads", str(threads)]
        command += ["--checkpoint", args.checkpoint, "--onnx-model", args.onnx_model]
        command += ["--batch-sizes", ",".join(map(str, args.batch_sizes))]
        command += ["--iterations", str(args.iterations), "--warmup", str(args.warmup), "--seed", str(args.seed)]
        env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
        output = subprocess.run(command, check=True, capture_output=True, text=True, env=env).stdout
        payload = next(line for line in output.splitlines() if line.startswith("RESULT "))
        rows += [{**row, "repeat": repeat} for row in json.loads(payload[len("RESULT "):])]
        print(f"[{number}/{len(jobs)}] {engine} threads={threads}", file=sys.stderr, flush=True)

    report = {
        "date": date.today().isoformat(),
        "environment": {
            "cpu": cpu_model(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnxruntime": onnxruntime.__version__,
            "numpy": np.__version__,
        },
        "settings": {
            "repeats": args.repeats,
            "iterations": args.iterations,
            "warmup": args.warmup,
            "seed": args.seed,
        },
        "parity": check_parity(args.checkpoint, args.onnx_model),
        "summary": summarize(rows),
        "runs": rows,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("| Threads | Batch | Engine | p50 (us) | p50 range | p99 (us) |")
    print("| --- | --- | --- | --- | --- | --- |")
    for row in report["summary"]:
        print(
            f"| {row['threads']} | {row['batch']} | {row['engine']} | {row['p50_us']:.0f} "
            f"| {row['p50_us_min']:.0f}-{row['p50_us_max']:.0f} | {row['p99_us']:.0f} |"
        )
    print(json.dumps(report["parity"]))


if __name__ == "__main__":
    main()
