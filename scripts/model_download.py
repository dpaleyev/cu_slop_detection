"""Download pinned model checkpoints before running the offline predictor."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.weights import REVISIONS, fetch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights-dir", default="weights")
    p.add_argument(
        "--models", nargs="+", choices=list(REVISIONS), default=list(REVISIONS)
    )
    args = p.parse_args()
    for name in args.models:
        print(f"Downloading {name} {REVISIONS[name]}", flush=True)
        fetch(name, args.weights_dir)


if __name__ == "__main__":
    main()
