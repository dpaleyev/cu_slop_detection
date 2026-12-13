"""Cross-fitted web detector for prevalence estimation, using no URL or date as a feature."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def fit(out):
    from src.evaluation.adapt import fit_linear, labels
    from src.evaluation.protocol import cache_array, folds, predictions, slices

    d = labels()
    x = cache_array("data/cache/trimmed", "eos", d.id)
    y = d.label.to_numpy()
    scores = np.full(len(d), np.nan)
    w, b = [], []
    for tr, va in folds(d):
        scale, head = fit_linear(x[tr], y[tr], 0.01).steps
        scale, head = scale[1], head[1]
        linear = head.coef_[0] / scale.scale_
        bias = head.intercept_[0] - linear @ scale.mean_
        w.append(linear)
        b.append(bias)
        scores[va] = x[va] @ linear + bias
    # Fixed posterior cutoff. No evaluation on the rows fitting these coefficients.
    pooled = predictions(d.id, scores, (scores >= 0).astype(int))
    print(slices(d, scores, pooled.pred.to_numpy()))
    pooled.to_csv(out / "calibration.csv", index=False)
    np.savez(out / "folds.npz", w=np.stack(w), b=np.asarray(b))


def score(args):
    import csv

    from src.models.io import read_documents
    from src.models.neural import TextScorer

    ids, texts = read_documents(args.input)
    texts = [t[:12000].rstrip() for t in texts]
    with np.load(args.output / "folds.npz") as f:
        w, b = f["w"], f["b"]
    # Independent deterministic fold for each CC record. Same train size and
    # threshold as calibration, no averaging that would change the operating point.
    idx = np.array(
        [int(hashlib.sha256(i.encode()).hexdigest()[:16], 16) % len(w) for i in ids]
    )
    net = TextScorer("giga", args.weights_dir, offline=True)
    order = np.argsort([len(t) for t in texts], kind="stable")
    scores = np.full(len(ids), np.nan)
    for start in range(0, len(ids), 2048):
        rows = order[start : start + 2048]
        x = net.score([texts[i] for i in rows], args.batch_size)["eos"]
        scores[rows] = np.einsum("ij,ij->i", x, w[idx[rows]]) + b[idx[rows]]
        print(f"Total {start + len(rows)}/{len(ids)}", flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite score")
    with (args.output / "predictions.csv").open(
        "w", encoding="utf-8", newline=""
    ) as out:
        writer = csv.writer(out)
        writer.writerow(["id", "score", "pred"])
        writer.writerows(zip(ids, scores, (scores >= 0).astype(int), strict=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "score"])
    p.add_argument("--weights-dir", type=Path, default=Path("weights"))
    p.add_argument("--input", type=Path, default=Path("data/cc/documents.parquet"))
    p.add_argument("--output", type=Path, default=Path("data/cc"))
    p.add_argument("--batch-size", type=int, default=48)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.action == "fit":
        fit(args.output)
    else:
        score(args)
