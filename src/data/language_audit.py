"""List passages where independent language identification disagrees with source labels."""

from __future__ import annotations

import argparse
import csv

from src.common_crawl.extract import load_lid
from src.data.assemble import accepted, load, read_outputs
from src.data.sources import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", action="store_true")
    args = parser.parse_args()
    model = load_lid()
    primary = list(load(ROOT / "originals.jsonl"))
    large = list(load(ROOT / "large_sources.jsonl"))
    if args.generated:
        primary += list(load(ROOT / "transforms.jsonl"))
        v, _, _ = accepted(primary, read_outputs(ROOT / "pred"), 1)
        extra, _, _ = accepted(large, read_outputs(ROOT / "large"))
        records = [(r, text) for r, text, _, _ in v + extra]
        name = "language_review_generated.csv"
    else:
        records = [(r, r["human"]) for r in primary + large]
        name = "language_review.csv"
    labels, confidence = model.predict([t.replace("\n", " ") for _, t in records])
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source_id", "assigned", "observed", "score"])
        for (row, _), pred, prob in zip(records, labels, confidence, strict=True):
            lang = pred[0].removeprefix("__label__")
            if lang != row["lang"]:
                writer.writerow([row["source_id"], row["lang"], lang, float(prob[0])])


if __name__ == "__main__":
    main()
