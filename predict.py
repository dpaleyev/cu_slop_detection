"""Predict document scores from local weights, without network access."""

import argparse
import csv
import os
from pathlib import Path

import joblib

from src.models import PREDICT_BATCH_SIZE, predict_from_features, required_models
from src.models.io import read_documents


def predict(model, texts, weights_dir, batch_size=PREDICT_BATCH_SIZE, device="auto"):
    needed = required_models(model["columns"])
    cache = {}
    if needed:
        from src.models.neural import extract

        for name in needed:
            features = extract(
                name,
                texts,
                weights_dir,
                batch_size,
                device,
                offline=True,
                columns=model["columns"],
            )
            cache.update({k: v for k, v in features.items() if k in model["columns"]})
            del features
    return predict_from_features(model, texts, cache)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input",
        type=Path,
        required=True,
        help="UTF-8 JSONL or Parquet with id and text",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, default=Path("weights"))
    p.add_argument("--batch-size", type=int, default=PREDICT_BATCH_SIZE)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    ids, texts = read_documents(args.input)
    # As with pickle, only load joblib files from trusted sources.
    model = joblib.load(args.weights_dir / "model.joblib")
    scores, preds = (
        predict(model, texts, args.weights_dir, args.batch_size, args.device)
        if texts
        else ([], [])
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["id", "score", "pred"])
        writer.writerows(zip(ids, scores, preds, strict=True))


if __name__ == "__main__":
    main()
