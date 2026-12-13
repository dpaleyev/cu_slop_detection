"""Fit on pairs, select combinations on validation and freeze before public adaptation."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.protocol import (
    BASE,
    SEED,
    cache_array,
    candidates,
    combine,
    crossfit,
    f1_threshold,
    fit_stack,
    folds,
)
from src.features import make_catboost, make_tfidf, style_features
from src.models import predict_from_features

CACHE = Path("data/cache")
OUT = Path("results")
WEIGHTS = Path("weights")
PATHS = {
    "pairs": "dataset/pairs.parquet",
    "public": "data/public/public.parquet",
    "robustness": "dataset/robustness.parquet",
}


def load_sets():
    frames = []
    for key, path in PATHS.items():
        d = pd.read_parquet(path).assign(corpus=key)
        if key == "public":
            d["split"] = "public"
            d["group_id"] = d.id
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    if d.id.duplicated().any() or d.groupby("group_id").split.nunique().max() > 1:
        raise ValueError("Check IDs and split leakage")
    return d


def train_heads(d, names):
    train = (d.split == "train").to_numpy()
    y = d.label.to_numpy()[train]
    scores = d.drop(columns=["text"]).copy()
    heads = {}
    for key in names:
        print(f"Extracting {key}", flush=True)
        if key == "char":
            x = d.text.to_numpy()
            heads[key] = make_tfidf().fit(x[train], y)
        elif key == "style":
            x = style_features(d.text)
            heads[key] = make_catboost().fit(x[train], y)
        else:
            x = np.concatenate(
                [cache_array(CACHE / k, key, d.loc[d.corpus == k, "id"]) for k in PATHS]
            )
            if key in ("e5", "eos"):
                heads[key] = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=0.1, max_iter=500, random_state=SEED),
                ).fit(x[train], y)
        if key == "style":
            scores[key] = heads[key].predict(x, prediction_type="RawFormulaVal")
        elif key in heads:
            scores[key] = heads[key].decision_function(x)
        else:
            scores[key] = x
        del x
        if not np.isfinite(scores[key]).all():
            raise ValueError(key)
    return scores, heads


def freezing(scores, heads, cols):
    x = scores[list(cols)].to_numpy(dtype=float)
    y = scores.label.to_numpy()
    stack = fit_stack(x, y)
    threshold = f1_threshold(y, combine(stack, x))
    return {
        "columns": list(cols),
        "threshold": threshold,
        "stack": stack,
        "heads": {k: heads[k] for k in cols if k in heads},
    }


def apply_to_table(model, table):
    x = table[model["columns"]].to_numpy(dtype=float)
    v = combine(model["stack"], x)
    return v, (v >= model["threshold"]).astype(int)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=BASE, default=list(BASE))
    parser.add_argument(
        "--reuse", action="store_true", help="Reuse fitted base heads and table"
    )
    parser.add_argument(
        "--extend",
        action="store_true",
        help="Add scores from the specified methods to previous cache",
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    WEIGHTS.mkdir(exist_ok=True)
    d = load_sets()
    if args.reuse or args.extend:
        base = pd.read_parquet(CACHE / "base.parquet")
        heads = joblib.load(CACHE / "heads.joblib")
        if not np.array_equal(d.id, base.id):
            raise ValueError("ID order changed, rebuild the cache")
        if args.extend:
            extra, new_heads = train_heads(d, args.methods)
            heads.update(new_heads)
            for name in args.methods:
                base[name] = extra[name]
    else:
        base, heads = train_heads(d, args.methods)
    base.to_parquet(CACHE / "base.parquet", index=False)
    joblib.dump(heads, CACHE / "heads.joblib", compress=1)
    names = [name for name in BASE if name in base]
    val = base[base.split == "val"].reset_index(drop=True)
    splits = list(folds(val))
    results = []
    for cols in candidates(names):
        _, _, stats = crossfit(val, cols, splits)
        results.append({"columns": "+".join(cols), **stats})
    ranks = pd.DataFrame(results).sort_values(
        ["points", "macro_tpr", "ap24"], ascending=False
    )
    ranks.to_csv(OUT / "validation.csv", index=False)
    print(ranks.round(4).to_string(index=False), flush=True)
    best = ranks.iloc[0]["columns"].split("+")
    chosen = freezing(val, heads, best)
    joblib.dump(chosen, WEIGHTS / "paired.joblib", compress=2)
    small = np.flatnonzero(d.split == "test")[:32]
    inputs = {
        n: cache_array(CACHE / "pairs", n, d.id.iloc[small])
        for n in best
        if n not in ("char", "style")
    }
    check = predict_from_features(chosen, d.text.iloc[small].tolist(), inputs)
    ref = apply_to_table(chosen, base.iloc[small])
    np.testing.assert_allclose(check[0], ref[0], atol=1e-4)
    np.testing.assert_array_equal(check[1], ref[1])
    thresholds = {
        n: f1_threshold(val.label.to_numpy(), val[n].to_numpy()) for n in names
    }
    thresholds["paired"] = chosen["threshold"]
    (OUT / "thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n")


if __name__ == "__main__":
    main()
