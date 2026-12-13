"""Leave one generator out of supervised fitting and threshold selection."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.protocol import SEED, cache_array, f1_threshold, slices
from src.features import make_catboost, make_tfidf, style_features

COLUMNS = [
    "generator",
    "method",
    "n",
    "n_llm",
    "pr_auc",
    "roc_auc",
    "f1",
    "tpr_at_fpr_1pct",
    "fpr",
    "tpr",
    "threshold",
]


def generator_splits(df):
    """Drop both sides of held-out pairs from train and val, keep all test negatives."""
    if df.group_id.isna().any() or df.groupby("group_id").split.nunique().max() > 1:
        raise ValueError("Missing or overlapping groups")
    positive = df.label == 1
    for generator in sorted(df.loc[positive, "generator"].unique()):
        held = positive & (df.generator == generator)
        allowed = ~df.group_id.isin(df.loc[held, "group_id"])
        train = np.flatnonzero((df.split == "train") & allowed)
        val = np.flatnonzero((df.split == "val") & allowed)
        test = np.flatnonzero((df.split == "test") & (~positive | held))
        if any(df.label.iloc[idx].nunique() != 2 for idx in (train, val, test)):
            raise ValueError(f"Missing class in split for {generator}")
        yield generator, train, val, test


def fit_and_score(name, x, y, train, target):
    # Frozen scores are reused. Only their thresholds depend on this fold.
    if name in ("judge", "giga"):
        return x[target]
    if name == "style":
        head = make_catboost(seed=SEED).fit(x[train], y[train])
        return head.predict(x[target], prediction_type="RawFormulaVal")
    if name == "char":
        head = make_tfidf(seed=SEED)
    elif name in ("e5", "eos"):
        head = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=500, random_state=SEED)
        )
    else:
        raise ValueError(f"Unknown method: {name}")
    head.fit(x[train], y[train])
    return head.decision_function(x[target])


def evaluate_generators(df, cache_dir):
    inputs = {"char": df.text.to_numpy(), "style": style_features(df.text)}
    for key in ("e5", "eos", "judge", "giga"):
        inputs[key] = cache_array(cache_dir, key, df.id)
    y = df.label.to_numpy()
    rows = []
    for generator, train, val, test in generator_splits(df):
        target = np.concatenate((val, test))
        for name, x in inputs.items():
            print(f"Holding out {generator}: {name}", flush=True)
            scores = fit_and_score(name, x, y, train, target)
            threshold = f1_threshold(y[val], scores[: len(val)])
            test_scores = scores[len(val) :]
            binary = (test_scores >= threshold).astype(int)
            rows.append(
                {
                    "generator": generator,
                    "method": name,
                    "threshold": threshold,
                    **slices(df.iloc[test], test_scores, binary),
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("dataset/pairs.parquet"))
    p.add_argument("--cache-dir", type=Path, default=Path("data/cache/pairs"))
    p.add_argument("--output", type=Path, default=Path("results/logo.csv"))
    args = p.parse_args()
    result = evaluate_generators(pd.read_parquet(args.input), args.cache_dir)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
