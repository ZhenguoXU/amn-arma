"""Learn node representations from a multi-relation JSON file."""

import argparse
import json
from pathlib import Path

from .training import fit


def sample():
    return {
        "features": [
            [0, 0, 0],
            [1, 0, 1],
            [2, 0, 0],
            [0, 1, 1],
            [1, 1, 0],
            [2, 1, 1],
            [0, 2, 0],
            [1, 2, 1],
            [2, 2, 0],
        ],
        "relations": {
            "row": [[0, 1], [1, 2], [3, 4], [4, 5], [6, 7], [7, 8]],
            "column": [[0, 3], [3, 6], [1, 4], [4, 7], [2, 5], [5, 8]],
        },
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path)
    cli.add_argument(
        "--output", type=Path, help="Optional new JSON file for embeddings and attention"
    )
    cli.add_argument("--epochs", type=int, default=10)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    raw = json.loads(args.input.read_text(encoding="utf-8-sig")) if args.input else sample()
    z, weights, loss = fit(raw, args.epochs, args.seed)
    names = list(raw["relations"])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(
                dict(embeddings=z.tolist(), relations=names, attention=weights.tolist()),
                f,
                allow_nan=False,
            )
    print(
        json.dumps(
            {
                "nodes": len(z),
                "dimensions": z.size(1),
                "training_loss": loss,
                "mean_attention": dict(zip(names, weights.mean(0).tolist())),
            },
            indent=2,
            allow_nan=False,
        )
    )
