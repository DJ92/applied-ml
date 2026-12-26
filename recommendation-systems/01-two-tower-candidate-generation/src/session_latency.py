"""Time one-session retrieval of 100 items on one CPU thread.

The two-tower model is untrained here because weights do not change the work done.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.session_data import Examples, clean_sessions, load_clicks, split_by_time
from src.session_models import SessionTwoTower, session_matrix
from src.session_study import END, START, TEST, Fold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clicks", required=True)
    parser.add_argument("--output", default="results/session_latency.json")
    parser.add_argument("--requests", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1)

    clicks = pd.read_parquet(args.clicks) if args.clicks.endswith(".parquet") else load_clicks(args.clicks)
    train, test = split_by_time(clean_sessions(clicks[clicks["ts"] >= pd.Timestamp(START)]), START, TEST, END)
    fold = Fold(train, test, TEST)
    study = json.loads((Path(__file__).resolve().parents[1] / "results/session_study.json").read_text())
    knn = fold.fit("item_knn", study["selected"]["item_knn"], seed=0, epochs=0)
    tower = SessionTwoTower(fold.categories).eval()
    items = tower.all_item_vectors()
    chosen = np.random.default_rng(0).choice(len(fold.evaluation.target), args.requests, replace=False)
    histories = [fold.evaluation.history[index : index + 1] for index in chosen]

    def two_tower(history: np.ndarray) -> None:
        with torch.inference_mode():
            torch.topk(tower.session_vector(torch.from_numpy(history)) @ items.T, 100)

    def item_knn(history: np.ndarray) -> None:
        # Stays sparse, unlike ItemKNN.score, which builds a dense matrix for evaluation
        row = session_matrix(Examples(history, history[:, 0], history[:, 0]), fold.num_items, knn.decay) @ knn.similarity
        if row.nnz > 100:
            row.indices[np.argpartition(-row.data, 100)[:100]]

    runs = {"two_tower": [], "item_knn": []}
    for _ in range(args.repeats):
        for name, call in (("two_tower", two_tower), ("item_knn", item_knn)):
            for history in histories[:200]:
                call(history)
            times = []
            for history in histories:
                began = time.perf_counter_ns()
                call(history)
                times.append((time.perf_counter_ns() - began) / 1000)
            runs[name].append({"p50_us": round(float(np.percentile(times, 50)), 1), "p95_us": round(float(np.percentile(times, 95)), 1)})
    report = {
        "items": fold.num_items - 1,
        "threads": 1,
        "requests_per_repeat": args.requests,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "item_vectors_mb": round(items.numel() * 4 / 1e6, 1),
        "item_knn_matrix_mb": round((knn.similarity.data.nbytes + knn.similarity.indices.nbytes + knn.similarity.indptr.nbytes) / 1e6, 1),
        "runs": runs,
        "median_p50_us": {name: float(np.median([run["p50_us"] for run in rows])) for name, rows in runs.items()},
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
