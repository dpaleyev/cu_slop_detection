"""Represent document endings and intermediate-layer content without boundary whitespace."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.io import read_documents
from src.models.neural import TextScorer
from src.models.windows import windows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--window", choices=["first", "last"], default="last")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--weights-dir", type=Path, default=Path("weights"))
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    ids, texts = read_documents(args.input)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    net = TextScorer("giga", args.weights_dir, args.device, offline=True)
    vectors = windows(net, texts, args.batch_size, args.window)
    np.savez_compressed(args.output_dir / (args.window + ".npz"), id=ids, **vectors)


if __name__ == "__main__":
    main()
