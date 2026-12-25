"""Create a ranking checkpoint with untrained weights for latency benchmarks.

The bundle has the same structure as a trained checkpoint, so it runs through the
same export and serving code. Its scores are meaningless.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.runtime import load_module, ranking_project_root

# Assumed vocabulary sizes. Change these to match your own catalog.
CARDINALITIES = {
    "user_id": 100_000,
    "product_id": 50_000,
    "category_id": 500,
    "device_type": 4,
    "user_x_category": 200_000,
}


def build_bundle(config_path: str | Path | None = None, seed: int = 42) -> dict:
    path = Path(config_path) if config_path else ranking_project_root() / "configs" / "dcnv2.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    data = config["data"]
    categorical = [*data["categorical_features"], *(cross["name"] for cross in data["cross_features"])]
    cardinalities = [CARDINALITIES[name] + 1 for name in categorical]
    dense = list(data["dense_features"])
    models = load_module(ranking_project_root() / "src" / "models.py", "ranking_models_synthetic")
    torch.manual_seed(seed)
    model = models.build_model(config["model"]["name"], cardinalities, len(dense), config["model"])
    return {
        "model_name": config["model"]["name"],
        "state_dict": model.state_dict(),
        "model_config": config["model"],
        "encoder": {
            "categorical_features": categorical,
            "dense_features": dense,
            "target": data["target"],
            "group_column": data["group_column"],
            "category_maps": {
                name: {f"{name}_{i}": i for i in range(1, CARDINALITIES[name] + 1)} for name in categorical
            },
        },
        "cardinalities": cardinalities,
        "dense_dim": len(dense),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Write an untrained ranking checkpoint for benchmarking.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--output", default="artifacts/synthetic_dcnv2.pt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(build_bundle(args.config, args.seed), output)
    print(output)


if __name__ == "__main__":
    main()
