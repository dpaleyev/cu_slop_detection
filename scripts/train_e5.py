"""Train E5 classifiers on paired human and generated documents."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.training import train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("dataset/pairs.parquet"))
    p.add_argument("--output-dir", type=Path, default=Path("weights"))
    p.add_argument(
        "--weights-dir", type=Path, help="Base weights if different from output-dir"
    )
    p.add_argument(
        "--models", nargs="+", choices=["ft", "pair"], default=["ft", "pair"]
    )
    p.add_argument(
        "--batch-size", type=int, default=32, help="Documents per batch (even)"
    )
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--rank-weight", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--exclude-generator", help="Exclude all train/val pairs for this generator"
    )
    p.add_argument("--offline", action="store_true")
    train(p.parse_args())


if __name__ == "__main__":
    main()
