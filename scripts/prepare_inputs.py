"""Prepare the four transformer inputs without changing text or row order, except the rstrip control."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = ["id", "text"]
TRAINING = DOCUMENT + ["split", "group_id", "label", "generator"]
STANDARD = ("e5", "giga", "judge", "ft", "pair")
CACHES = {
    "public": (*STANDARD, "last", "surprise"),
    "trimmed": ("giga",),
    "pairs": STANDARD,
    "robustness": STANDARD,
}
FEATURES = {
    "e5": {"e5": (768,)},
    "giga": {"giga": (), "eos": (4096,)},
    "last": {name: (4096,) for name in ("eos", "mid", "mean")},
    "surprise": {"surprise": (126,)},
}


def inputs(public, dataset):
    frame = pd.read_parquet(public, columns=DOCUMENT)
    yield "public", frame
    yield "trimmed", frame.assign(text=frame.text.map(str.rstrip))
    yield "pairs", pd.read_parquet(dataset / "pairs.parquet", columns=TRAINING)
    yield (
        "robustness",
        pd.read_parquet(dataset / "robustness.parquet", columns=DOCUMENT),
    )


def check_features(directory, split, ids):
    for name in CACHES[split]:
        path = directory / split / f"{name}.npz"
        with np.load(path, allow_pickle=False) as arrays:
            if not np.array_equal(arrays["id"], ids):
                raise ValueError(f"{path}: unexpected document IDs or row order")
            for key, shape in FEATURES.get(name, {name: ()}).items():
                values = arrays[key]
                if values.shape != (len(ids), *shape) or not np.isfinite(values).all():
                    raise ValueError(
                        f"{path}: invalid feature {key}, shape {values.shape}"
                    )
            if name == "surprise" and len(set(arrays["names"])) != 126:
                raise ValueError(f"{path}: expected 126 distinct feature names")
        print(f"Checked {path.name} for {split}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--public", type=Path, default=ROOT / "data/public/public.parquet"
    )
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/input")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/cache")
    parser.add_argument(
        "--check", action="store_true", help="Compare existing inputs without writing"
    )
    parser.add_argument(
        "--check-cache",
        choices=list(CACHES),
        nargs="+",
        help="Also validate cached tensors. Implies --check.",
    )
    args = parser.parse_args()
    check = args.check or args.check_cache
    if not check:
        args.output_dir.mkdir(exist_ok=True, parents=True)
    for name, frame in inputs(args.public, args.dataset):
        if not frame.id.is_unique or not all(
            isinstance(s, str) for c in DOCUMENT for s in frame[c]
        ):
            raise ValueError(
                f"{name}: expected unique string IDs and non-null text strings"
            )
        path = args.output_dir / f"{name}.parquet"
        if check:
            pd.testing.assert_frame_equal(
                frame, pd.read_parquet(path), check_exact=True
            )
        else:
            frame.to_parquet(path, index=False)
        if name == "public":
            jsonl = path.with_suffix(".jsonl")
            if check:
                actual = pd.read_json(
                    jsonl,
                    lines=True,
                    dtype={"id": str, "text": str},
                    convert_dates=False,
                )
                pd.testing.assert_frame_equal(frame, actual, check_exact=True)
            else:
                frame.to_json(jsonl, orient="records", lines=True, force_ascii=False)
        print(f"{name}: {len(frame)} documents, {list(frame.columns)}")
        if args.check_cache and name in args.check_cache:
            check_features(args.cache_dir, name, frame.id.to_numpy())


if __name__ == "__main__":
    main()
