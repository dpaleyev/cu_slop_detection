"""Cache conditional token statistics using the judge's local Qwen weights."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.io import read_documents
from src.models.surprise import FEATURE_NAMES, extract_surprise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, default=Path("weights"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument(
        "--chunk-size",
        type=int,
        default=1024,
        help="Positions per vocabulary projection",
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    ids, texts = read_documents(args.input)
    values = extract_surprise(
        texts,
        args.weights_dir,
        args.batch_size,
        args.device,
        offline=args.offline,
        chunk_size=args.chunk_size,
    )
    args.output_dir.mkdir(exist_ok=True, parents=True)
    path = args.output_dir / "surprise.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, id=ids, surprise=values, names=np.asarray(FEATURE_NAMES))
    tmp.replace(path)
    print(f"Saved {path}: {values.shape}", flush=True)


if __name__ == "__main__":
    main()
