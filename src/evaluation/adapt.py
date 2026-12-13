"""Public adaptation. Fit supervised heads inside each outer split."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.protocol import (
    SEED,
    cache_array,
    class_weights,
    combine,
    f1_threshold,
    fit_stack,
    folds,
    objective,
    predictions,
    slices,
)

PUBLIC = Path("data/public/public.parquet")
OUT = Path("results")
CACHE = Path("data/cache/public")


def labels(path=PUBLIC):
    frame = pd.read_parquet(path)
    frame["group_id"] = [
        (urlparse(u).hostname or i).lower().removeprefix("www.")
        for u, i in zip(frame.url, frame.id)
    ]
    return frame


def fit_linear(z, y, c=0.1):
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=c, max_iter=500, random_state=SEED)
    ).fit(z, y, logisticregression__sample_weight=class_weights(y))


def fit_head(x, y, train, valid, name):
    if x.ndim == 1:
        return x[valid]
    return fit_linear(x[train], y[train], 0.01).decision_function(x[valid])


def oof_base(d, features, split=None):
    """Fixed columns are independent scores trained outside the public set."""
    base = pd.DataFrame(index=d.index, columns=list(features), dtype=float)
    y = d.label.to_numpy()
    for tr, va in split if split is not None else folds(d):
        for name, x in features.items():
            base.loc[d.index[va], name] = fit_head(x, y, tr, va, name)
    if base.isna().any().any():
        raise ValueError("Missing OOF predictions")
    return base


def nested_scores(d, features, configs, split=None):
    """Calibrate only against inner OOF scores, including the F1 threshold."""
    collected = {k: [] for k in configs}
    for tr, va in split if split is not None else folds(d):
        inner = oof_base(d.iloc[tr], {k: x[tr] for k, x in features.items()})
        y = d.label.to_numpy()
        outer = {name: fit_head(x, y, tr, va, name) for name, x in features.items()}
        for name, cols in configs.items():
            xtr = inner[cols].to_numpy(dtype=float)
            stack = fit_stack(xtr, y[tr])
            t = f1_threshold(y[tr], combine(stack, xtr))
            s = combine(stack, np.column_stack([outer[c] for c in cols]))
            collected[name].append(predictions(d.id.iloc[va], s, (s >= t).astype(int)))
    return {
        name: pd.concat(parts).set_index("id").loc[d.id].reset_index()
        for name, parts in collected.items()
    }


def public_logo(d, features, configs):
    """Each positive generator and each human test fold are absent during adaptation."""
    rows = []
    for g in sorted(d.loc[d.label == 1, "generator"].unique()):
        idx = np.flatnonzero((d.label == 0) | (d.generator == g))
        # Never fit on the held-out generator, nor on hosts of the validation documents.
        # Positive examples are distributed over folds, just as the human controls are.
        splits = []
        for tr, va in folds(d):
            train = tr[d.generator.iloc[tr].to_numpy() != g]
            splits.append((train, va))
        tables = nested_scores(d, features, configs, splits)
        for name, tab in tables.items():
            rows.append(
                dict(
                    method=name,
                    generator=g,
                    **slices(
                        d.iloc[idx], tab.score.to_numpy()[idx], tab.pred.to_numpy()[idx]
                    ),
                )
            )
    return pd.DataFrame(rows)


def fit_bundle(d, features, cols, frozen_heads):
    y = d.label.to_numpy()
    data = {n: features[n] for n in cols}
    x = oof_base(d, data)[cols].to_numpy()
    stack = fit_stack(x, y)
    threshold = f1_threshold(y, combine(stack, x))
    heads = {n: fit_linear(z, y, 0.01) for n, z in data.items() if z.ndim == 2}
    heads.update(
        {k: v for k, v in frozen_heads.items() if k in cols and k not in heads}
    )
    return {"columns": cols, "heads": heads, "threshold": threshold, "stack": stack}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Include supervised scores trained on the paired corpus",
    )
    parser.add_argument("--logo", action="store_true")
    args = parser.parse_args()
    d = labels()
    features = {n: cache_array(CACHE, n, d.id) for n in ["eos", "giga", "e5", "judge"]}
    configs = {k: [k] for k in features}
    configs.update(
        {
            "giga_eos": ["giga", "eos"],
            "neural": ["giga", "eos", "e5"],
            "with_judge": ["giga", "eos", "e5", "judge"],
        }
    )
    heads = {}
    if args.full:
        raw = pd.read_parquet("data/cache/base.parquet").set_index("id").loc[d.id]
        heads = joblib.load("data/cache/heads.joblib")
        for key in ["pair", "ft"]:
            features[key] = cache_array(CACHE, key, d.id)
        for key in ["char", "style"]:
            features[key] = raw[key].to_numpy()
        configs["pair_stack"] = ["giga", "eos", "e5", "pair", "ft"]
        configs["hybrid"] = ["giga", "eos", "e5", "pair", "ft", "style", "char"]
        configs["full"] = list(features)
        features["clean"] = cache_array("data/cache/trimmed", "eos", d.id)
        with np.load(CACHE / "last.npz") as f:
            if not np.array_equal(f["id"], d.id):
                raise ValueError("Check window alignment")
            for key, col in [("tail", "eos"), ("middle", "mid"), ("content", "mean")]:
                features[key] = f[col].astype(np.float32)
        configs.update(
            {
                "clean": ["clean"],
                "normalized": ["clean", "middle", "content"],
                "two_views": ["eos", "content"],
                "multiview": ["eos", "middle", "content", "tail"],
                "dual": ["eos", "middle", "content"],
                "contrast": ["eos", "clean", "middle", "content", "tail"],
                "adapt_ft": ["eos", "middle", "content", "ft"],
                "adapt_pair": [
                    "eos",
                    "middle",
                    "content",
                    "ft",
                    "pair",
                    "style",
                    "char",
                ],
            }
        )
    rows = []
    path = OUT / "predictions"
    path.mkdir(exist_ok=True, parents=True)
    tables = nested_scores(d, features, configs)
    for name, p in tables.items():
        p.to_csv(path / f"oof_{name}.csv", index=False)
        row = dict(
            method=name,
            **slices(d, p.score.to_numpy(), p.pred.to_numpy()),
            **objective(
                d.label.to_numpy(),
                p.score.to_numpy(),
                p.pred.to_numpy(),
                d.generator.to_numpy(),
            ),
        )
        rows.append(row)
    summary = pd.DataFrame(rows)
    print(summary.round(4).to_string(index=False), flush=True)
    summary.to_csv(OUT / "adaptation.csv", index=False)
    if args.logo or args.full:
        logo = public_logo(d, features, configs)
        logo.to_csv(OUT / "public_logo.csv", index=False)
        print(
            logo.pivot(
                index="generator", columns="method", values="tpr_at_fpr_1pct"
            ).round(3),
            flush=True,
        )
    if args.full:
        # Select a predefined candidate by a weighted score on out-of-fold public predictions.
        # True holdouts remain the separate paired test and the organisers' closed set.
        from src.evaluation.selection import choose

        best = choose(summary, logo, configs)
        print("Public adaptation:", best)
        bundle = fit_bundle(d, features, configs[best], heads)
        joblib.dump(bundle, "weights/model.joblib", compress=2)
        (OUT / "model.json").write_text(
            json.dumps(
                {"method": best, "threshold": bundle["threshold"], "configs": configs},
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
