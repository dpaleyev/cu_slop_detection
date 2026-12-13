"""Measure label leakage before/after matching using only coarse nuisance variables."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.assemble import ATTACKS, validate
from src.data.controls import features
from src.data.sources import SEED
from src.data.trace import TraceIndex


def leakage(df, raw=False):
    train = (df.split == "train").to_numpy()
    test = (df.split == "test").to_numpy()
    y = df.label.to_numpy()
    feat = pd.DataFrame(
        [
            json.loads(r.raw_controls) if raw else features(r.text, r.lang)
            for r in df.itertuples()
        ]
    )
    result = {}
    for kind, columns in [
        ("length", ["log_length"]),
        ("language", ["lang"]),
        ("format", ["has_newline", "list", "markdown"]),
        ("topic", ["topic"]),
        ("combined", feat.columns.tolist()),
    ]:
        classifier = make_pipeline(
            DictVectorizer(sparse=False),
            StandardScaler(),
            LogisticRegression(max_iter=500, random_state=SEED),
        )
        cols = feat[columns]
        classifier.fit(cols[train].to_dict("records"), y[train])
        s = classifier.decision_function(cols[test].to_dict("records"))
        result[kind] = {
            "roc_auc": float(roc_auc_score(y[test], s)),
            "pr_auc": float(average_precision_score(y[test], s)),
        }
    freq = pd.crosstab(feat.topic, y, normalize="columns")
    result["topic_total_variation"] = float((freq[0] - freq[1]).abs().sum() / 2)
    result["median_characters"] = [
        float(df.loc[y == v, "raw_length" if raw else "length"].median())
        for v in (0, 1)
    ]
    for key in ("list", "markdown", "has_newline"):
        result[key + "_share"] = [float(feat.loc[y == v, key].mean()) for v in (0, 1)]
    return result


def compare_versions(pairs):
    # Compare controls on exactly the same accepted pairs in each version.
    lengths = pairs.pivot(index="group_id", columns="label", values="length")
    gap = (lengths[1] - lengths[0]).abs()
    stats = {
        "before": leakage(pairs, raw=True),
        "after": leakage(pairs),
        "absolute_length_gap_quantiles": dict(
            zip(["median", "p95", "max"], gap.quantile([0.50, 0.95, 1]).tolist())
        ),
    }
    return stats


def overlap(pairs, public):
    # Keep public first and use the exact same threshold as source selection.
    idx = TraceIndex()
    for r in public.itertuples():
        idx.add("public", r.id, r.label, r.text)
    counts, examples = Counter(), []
    for r in pairs.sort_values("id").itertuples():
        for (split, group, other_label), kind, jac, cov in idx.matches(r.text):
            if split == "public":
                bucket = "public"
            elif group == r.group_id:
                bucket = "inside_pair"
            elif split != r.split:
                bucket = "cross_split"
            else:
                bucket = "same_split"
            counts[bucket + "_" + kind] += 1
            if len(examples) < 20:
                examples.append(
                    {
                        "id": r.id,
                        "match": group,
                        "type": kind,
                        "partition": bucket,
                        "jaccard": jac,
                        "coverage": cov,
                    }
                )
        idx.add(r.split, r.group_id, r.label, r.text)
    return {"counts": dict(counts), "examples": examples}


def robustness(df, pairs):
    base = pairs.set_index("id")
    if not set(df.loc[df.attack.isin(ATTACKS), "parent_id"]) <= set(base.index):
        raise ValueError("Missing parent")
    stats = {
        "counts": df.groupby(["attack", "lang", "label"])
        .size()
        .rename("n")
        .reset_index()
        .to_dict("records")
    }
    for attack in ATTACKS:
        subset = df[df.attack == attack]
        parent = base.loc[subset.parent_id].reset_index(drop=True)
        if (
            not (parent.split == "test").all()
            or not (parent.group_id.to_numpy() == subset.group_id.to_numpy()).all()
        ):
            raise ValueError("Incorrect parent partition or ID")
        if not (parent.label.to_numpy() == subset.label.to_numpy()).all():
            raise ValueError("Unexpected label change")
        stats[attack] = {
            "n": len(subset),
            "unchanged": int((parent.text.to_numpy() == subset.text.to_numpy()).sum()),
        }
        # Compare ordered word sequences including punctuation, without popularity filtering.
        ratios = np.array(
            [
                SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()
                for a, b in zip(parent.text, subset.text, strict=True)
            ]
        )
        stats[attack]["median_token_similarity"] = {
            lang: float(np.median(ratios[subset.lang.to_numpy() == lang]))
            for lang in sorted(subset.lang.unique())
        }
        stats[attack]["similarity_ge_80pct"] = int((ratios >= 0.8).sum())
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--destination", type=Path, default=Path("dataset"))
    p.add_argument("--public", type=Path, default=Path("data/public/public.parquet"))
    args = p.parse_args()
    pairs = pd.read_parquet(args.destination / "pairs.parquet")
    robust = pd.read_parquet(args.destination / "robustness.parquet")
    validate(pairs)
    validate(robust, robust=True)
    public = pd.read_parquet(args.public)
    checks = {
        "counts": pairs.groupby(["split", "lang", "label"])
        .size()
        .rename("n")
        .reset_index()
        .to_dict("records"),
        "generated": pairs.query("label==1")
        .groupby(["generator", "mode"])
        .size()
        .rename("n")
        .reset_index()
        .to_dict("records"),
        "domain_counts": pairs.groupby("split").domain.nunique().to_dict(),
        "length_public": {
            "roc_auc": float(roc_auc_score(public.label, public.length)),
            "pr_auc": float(average_precision_score(public.label, public.length)),
        },
        "balance": compare_versions(pairs),
        "robustness": robustness(robust, pairs),
        "overlap": overlap(pairs, public),
        "artifacts": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                args.destination / "pairs.parquet",
                args.destination / "robustness.parquet",
            ]
        },
    }
    text = json.dumps(checks, indent=2, sort_keys=True, allow_nan=False)
    (args.destination / "quality.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
