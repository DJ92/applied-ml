"""Compare next-click retrieval models on YooChoose. See README.md for how to get the data.

Settings are chosen by validation recall@100. Each model is then refit on training plus
validation days and scored once on the test days.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.session_data import Examples, build_examples, build_vocabulary, clean_sessions, item_categories, load_clicks, split_by_time
from src.session_metrics import paired_difference, rank_targets, summarize
from src.session_models import ItemKNN, MatrixFactorization, Popularity, incidence, train_two_tower

START, VALIDATION, TEST, END = "2014-09-02", "2014-09-26", "2014-09-28", "2014-10-01"
VALIDATION_SESSIONS = 8000
SEEDS = [0, 1, 2]
TEMPERATURES = (0.05, 0.07, 0.1)

GRIDS = {
    "popularity": [{"days": days} for days in (1, 3, 7, 26)],
    "item_knn": [{"alpha": alpha, "decay": decay} for alpha in (0.25, 0.5, 0.75) for decay in (0.3, 0.5, 0.8)],
    "matrix_factorization": [{"alpha": alpha, "decay": decay} for alpha in (0.0, 0.3, 0.5, 0.7) for decay in (0.5, 0.8)],
    # The objective in train.py: cosine scores straight into the loss, so there is nothing to tune.
    "two_tower_bce_no_temperature": [{"objective": "bce", "temperature": 1.0}],
    "two_tower_bce": [{"objective": "bce", "temperature": value} for value in TEMPERATURES],
    "two_tower_softmax": [{"objective": "softmax", "temperature": value} for value in TEMPERATURES],
    "two_tower_softmax_logq": [{"objective": "softmax_logq", "temperature": value} for value in TEMPERATURES],
}
SEEDED = {name for name in GRIDS if name.startswith("two_tower")}


class Fold:
    def __init__(self, train: pd.DataFrame, evaluation: pd.DataFrame, cut: str) -> None:
        self.vocabulary = build_vocabulary(train)
        self.num_items = len(self.vocabulary) + 1
        self.categories = item_categories(train, self.vocabulary)
        self.examples = build_examples(train, self.vocabulary, keep_unseen_targets=False)
        self.evaluation = build_examples(evaluation, self.vocabulary, keep_unseen_targets=True)
        items = train["item"].map(self.vocabulary).fillna(0).to_numpy(dtype=np.int64)
        known = items > 0
        self.items = items[known]
        self.age_days = ((pd.Timestamp(cut) - train["ts"]).dt.total_seconds() / 86400).to_numpy()[known]
        self.incidence = incidence(train["session"].to_numpy()[known], self.items, self.num_items)

    def fit(self, name: str, settings: dict, seed: int, epochs: int):
        if name == "popularity":
            return Popularity(self.items[self.age_days <= settings["days"]], self.num_items)
        if name == "item_knn":
            return ItemKNN(self.incidence, **settings)
        if name == "matrix_factorization":
            return MatrixFactorization(self.incidence, dim=64, seed=seed, **settings)
        return train_two_tower(self.examples, self.categories, seed=seed, epochs=epochs, **settings)


def sample_sessions(examples: Examples, count: int) -> Examples:
    sessions = np.unique(examples.session)
    if len(sessions) <= count:
        return examples
    keep = np.isin(examples.session, np.random.default_rng(0).choice(sessions, count, replace=False))
    return Examples(examples.history[keep], examples.target[keep], examples.session[keep])


def describe(fold: Fold) -> dict:
    return {
        "items": fold.num_items - 1,
        "training_examples": len(fold.examples.target),
        "evaluation_examples": len(fold.evaluation.target),
        "evaluation_sessions": int(len(np.unique(fold.evaluation.session))),
        "unseen_target_share": float((fold.evaluation.target == 0).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clicks", required=True, help="yoochoose-clicks.dat, or a parquet copy of load_clicks() output")
    parser.add_argument("--output", default="results/session_study.json")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--save-ranks", default=None, help="Optional .npz file for the per-example ranks")
    args = parser.parse_args()

    clicks = pd.read_parquet(args.clicks) if args.clicks.endswith(".parquet") else load_clicks(args.clicks)
    clicks = clean_sessions(clicks[clicks["ts"] >= pd.Timestamp(START)])
    train, validation = split_by_time(clicks, START, VALIDATION, TEST)
    tuning = Fold(train, validation, VALIDATION)
    tuning.evaluation = sample_sessions(tuning.evaluation, VALIDATION_SESSIONS)
    report = {"validation_data": describe(tuning), "validation": {}, "selected": {}}
    for name, grid in GRIDS.items():
        rows = []
        for settings in grid:
            model = tuning.fit(name, settings, seed=SEEDS[0], epochs=args.epochs)
            rows.append({"settings": settings, **summarize(*rank_targets(model, tuning.evaluation, tuning.num_items))})
            print(name, settings, round(rows[-1]["recall@100"], 4), flush=True)
        report["validation"][name] = rows
        report["selected"][name] = max(rows, key=lambda row: row["recall@100"])["settings"]

    train, test = split_by_time(clicks, START, TEST, END)
    final = Fold(train, test, TEST)
    report["test_data"] = describe(final)
    report["test"], ranks = {}, {}
    for name in GRIDS:
        runs = []
        for seed in SEEDS if name in SEEDED else SEEDS[:1]:
            began = time.perf_counter()
            model = final.fit(name, report["selected"][name], seed=seed, epochs=args.epochs)
            seconds = time.perf_counter() - began
            result, coverage = rank_targets(model, final.evaluation, final.num_items)
            ranks.setdefault(name, []).append(result)
            runs.append({"seed": seed, "fit_seconds": round(seconds, 1), **summarize(result, coverage)})
            print("TEST", name, runs[-1], flush=True)
        report["test"][name] = runs
    sessions = final.evaluation.session
    report["paired_recall_differences_seed_0"] = {
        f"{a} - {b} @ {k}": paired_difference(ranks[a][0], ranks[b][0], sessions, k)
        for a, b in [
            ("two_tower_softmax_logq", "item_knn"),
            ("two_tower_softmax", "item_knn"),
            ("two_tower_softmax_logq", "two_tower_softmax"),
            ("two_tower_softmax", "two_tower_bce"),
            ("two_tower_bce", "two_tower_bce_no_temperature"),
        ]
        for k in (20, 100, 500)
    }
    report["setup"] = {
        "split": {"train_start": START, "validation_start": VALIDATION, "test_start": TEST, "test_end": END},
        "epochs": args.epochs,
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.save_ranks:
        np.savez_compressed(args.save_ranks, sessions=sessions, **{f"{n}_{i}": r for n, rs in ranks.items() for i, r in enumerate(rs)})


if __name__ == "__main__":
    main()
