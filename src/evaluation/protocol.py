"""Scoring rules for paired validation and public out-of-fold calibration."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import core

SEED = 42
PRIOR = 0.24
BASE = ("char", "style", "e5", "judge", "giga", "eos", "ft", "pair")


def class_weights(y, prior=PRIOR):
    p = np.mean(y)
    if not 0 < p < 1:
        raise ValueError("Both classes are required")
    return np.where(y == 1, prior / p, (1 - prior) / (1 - p))


def f1_threshold(y, scores, prior=PRIOR):
    """F1 optimum at fixed target prevalence. Ties favour higher precision."""
    p, r, thresholds = precision_recall_curve(
        y, scores, sample_weight=class_weights(y, prior)
    )
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def slices(df, scores, pred):
    y = df.label.to_numpy()
    return dict(n=len(df), n_llm=int(y.sum()), **core(y, scores, pred))


def objective(y, score, pred, generator):
    """Estimate 35 rubric points without using leaderboard rank.

    TPR here is a validation proxy (all negatives vs each positive source).
    A proper generator holdout is measured separately.
    """
    w = class_weights(y)
    ap = average_precision_score(y, score, sample_weight=w)
    f1 = 2 * w[(pred == 1) & (y == 1)].sum() / (w[pred == 1].sum() + w[y == 1].sum())
    recalls = []
    for g in np.unique(generator[y == 1]):
        sel = (generator == g) | (y == 0)
        fpr, tpr, _ = roc_curve(y[sel], score[sel])
        recalls.append(tpr[fpr <= 0.01].max())
    recall = np.mean(recalls)
    v = np.clip([(ap - 0.82) / 0.15, (recall - 0.31) / 0.59, (f1 - 0.74) / 0.19], 0, 1)
    return {
        "points": float(v @ [20, 10, 5]),
        "ap24": ap,
        "macro_tpr": recall,
        "f1_24": f1,
    }


def folds(df, k=5):
    groups = df.group_id.to_numpy()
    splitter = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
    for train, valid in splitter.split(df, df.label, groups):
        if not set(groups[train]).isdisjoint(groups[valid]):
            raise ValueError("Group leakage")
        yield train, valid


def fit_stack(x, y):
    if x.shape[1] == 1:
        return None
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.25,
            max_iter=500,
            random_state=SEED,
        ),
    ).fit(x, y, logisticregression__sample_weight=class_weights(y))


def combine(stack, x):
    return x[:, 0].astype(float) if stack is None else stack.decision_function(x)


def crossfit(df, cols, splits):
    """All base scores must be out of sample before entering this function."""
    x = df[list(cols)].to_numpy(dtype=float)
    y = df.label.to_numpy()
    scores = np.full(len(df), np.nan)
    pred = np.zeros(len(df), dtype=int)
    for train, valid in splits:
        head = fit_stack(x[train], y[train])
        threshold = f1_threshold(y[train], combine(head, x[train]))
        scores[valid] = combine(head, x[valid])
        pred[valid] = scores[valid] >= threshold
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete OOF scores")
    stats = objective(y, scores, pred, df.generator.to_numpy())
    return scores, pred, stats


def candidates(names):
    for name in names:
        yield (name,)
    seen = set()
    for parts in (
        ("giga", "eos"),
        ("giga", "pair"),
        ("giga", "eos", "pair"),
        ("giga", "eos", "pair", "ft", "style"),
        ("giga", "eos", "e5", "char", "style"),
        ("giga", "eos", "e5", "char", "style", "ft", "pair"),
        ("e5", "char", "style", "ft", "pair"),
        names,
    ):
        cols = tuple(n for n in names if n in parts)
        if len(cols) > 1 and cols not in seen:
            yield cols
            seen.add(cols)


def cache_array(directory, key, ids):
    path = Path(directory) / (("giga" if key == "eos" else key) + ".npz")
    with np.load(path, allow_pickle=False) as data:
        idx = pd.Index(data["id"])
        if not idx.is_unique or not pd.Index(ids).is_unique:
            raise ValueError(f"{path}: duplicate document")
        order = idx.get_indexer(ids)
        if (order < 0).any():
            raise ValueError(f"{path}: missing documents")
        x = data[key][order]
    if not np.isfinite(x).all():
        raise ValueError(f"{path}: nonfinite features")
    return x


def predictions(ids, score, pred):
    if (
        len(set(ids)) != len(ids)
        or not np.isfinite(score).all()
        or not np.isin(pred, [0, 1]).all()
    ):
        raise ValueError("Invalid prediction")
    return pd.DataFrame({"id": np.asarray(ids), "score": score, "pred": pred})
