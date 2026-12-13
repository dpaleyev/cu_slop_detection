"""Metrics on untouched paired domains, perturbations and matched generator triplets."""

import numpy as np
import pandas as pd

from src.evaluation.measure import OUT, PRED, attacks, rows
from src.evaluation.protocol import slices


def load_scored(frame, name):
    pred = pd.read_csv(PRED / f"{name}.csv", dtype={"id": str})
    if not frame.id.is_unique or not pred.id.is_unique or set(pred.id) != set(frame.id):
        raise ValueError(f"{name}: mismatched ids")
    if not np.isfinite(pred.score).all() or not pred.pred.isin([0, 1]).all():
        raise ValueError("Invalid prediction")
    return frame.merge(pred, on="id", validate="one_to_one")


def append(name, records):
    path = OUT / f"{name}.csv"
    other = pd.read_csv(path)
    pd.concat(
        [other[other.method != "adapted"], pd.DataFrame(records)], ignore_index=True
    ).to_csv(path, index=False)


def evaluate_transfer():
    d = (
        pd.read_parquet("dataset/pairs.parquet")
        .query("split == 'test'")
        .assign(corpus="pairs")
    )
    r = pd.read_parquet("dataset/robustness.parquet").assign(corpus="robustness")
    test = load_scored(pd.concat([d, r], ignore_index=True), "held")
    args = (test, test.score.to_numpy(), test.pred.to_numpy(), "adapted")
    append("robustness", rows(*args))
    append("attacks", attacks(*args))


def matched():
    d = load_scored(pd.read_parquet("dataset/modern.parquet"), "modern")
    if not d.groupby("group_id").length.nunique().eq(1).all():
        raise ValueError("Length mismatch")
    models = sorted(d.loc[d.label == 1, "generator"].unique())
    rng = np.random.default_rng(42)
    rows, differences = [], []
    for field in ("all", "ru", "en", "rewrite", "topic", "continue", "summary"):
        df = d if field == "all" else d[(d.lang == field) | (d["mode"] == field)]
        for model in models:
            part = df[(df.label == 0) | (df.generator == model)]
            rows.append(
                dict(
                    generator=model,
                    slice=field,
                    **slices(part, part.score.to_numpy(), part.pred.to_numpy()),
                )
            )
        decisions = df.pivot(index="group_id", columns="generator", values="pred")
        delta = (decisions[models[1]] - decisions[models[0]]).values
        if not np.isfinite(delta).all():
            raise ValueError("Each generator must have one row per source")
        lo, hi = np.quantile(
            rng.choice(delta, (5000, len(delta))).mean(1), [0.025, 0.975]
        )
        differences.append(
            {
                "slice": field,
                "n": len(delta),
                "tpr_delta": delta.mean(),
                "ci_lo": lo,
                "ci_hi": hi,
                "detected_only_old": (delta == -1).sum(),
                "detected_only_new": (delta == 1).sum(),
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "modern.csv", index=False)
    pd.DataFrame(differences).to_csv(OUT / "modern_delta.csv", index=False)


if __name__ == "__main__":
    evaluate_transfer()
    matched()
