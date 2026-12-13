"""Create one .npz per model. The shard option selects zero-based interleaved rows."""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.io import read_documents
from src.models.neural import SCORERS, extract


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, default=Path("weights"))
    p.add_argument(
        "--models", nargs="+", choices=SCORERS, default=["e5", "judge", "giga"]
    )
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--shard",
        default="0/1",
        help="e.g. 0/2 or 1/2, use separate output directories",
    )
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    part, total = map(int, args.shard.split("/"))
    if not 0 <= part < total:
        p.error("Expected --shard I/N with 0 <= I < N")
    ids, texts = read_documents(args.input)
    ids, texts = ids[part::total], texts[part::total]
    args.output_dir.mkdir(exist_ok=True, parents=True)
    for name in args.models:
        result = extract(
            name,
            texts,
            args.weights_dir,
            args.batch_size,
            args.device,
            offline=args.offline,
        )
        path = args.output_dir / f"{name}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, id=ids, **result)
        tmp.replace(path)
        print(f"Saved {path}", flush=True)
        del result


if __name__ == "__main__":
    main()
