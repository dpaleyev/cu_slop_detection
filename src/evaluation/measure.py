"""Generate tables for the report. The official evaluator is imported unchanged."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from evaluate import evaluate
from src.evaluation.fit import apply_to_table, freezing
from src.evaluation.protocol import BASE, predictions, slices

OUT = Path("results")
CACHE = Path("data/cache")
PRED = OUT / "predictions"


def public_metric(task):
    name, n_boot = task
    p = pd.read_csv(PRED / f"{name}.csv", dtype={"id": str})
    d = pd.read_parquet("data/public/public.parquet")
    if len(p) != len(d) or p.id.duplicated().any() or set(d.id) != set(p.id):
        raise ValueError(f"{name}: mismatch with public ids")
    stats = evaluate(d, p, n_boot=n_boot, seed=0)
    (OUT / "metrics" / f"{name}.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n"
    )
    return dict(
        method=name,
        **{k: v for k, v in stats.items() if not isinstance(v, (dict, list))},
        **{
            f"ap_{key}": bound
            for key, bound in zip(("lo", "hi"), stats.get("pr_auc_ci95", []))
        },
    )


def rows(d, score, pred, name):
    test = d.split.eq("test")
    web = d.corpus.eq("pairs") & test
    for part in ["all", "ru", "en", "short", "rewrite", "topic", "continue", "summary"]:
        m = web.copy()
        if part in ("ru", "en"):
            m &= d.lang.eq(part)
        elif part == "short":
            m &= d.length.lt(1000)
        elif part != "all":
            m &= d["mode"].eq(part)
        if d.loc[m, "label"].nunique() == 2:
            yield dict(method=name, slice=part, **slices(d[m], score[m], pred[m]))
    for part in ["forum", "qa", "science", "code", "large"]:
        m = d.attack.eq(part)
        if d.loc[m, "label"].nunique() == 2:
            yield dict(method=name, slice=part, **slices(d[m], score[m], pred[m]))
    # The same control documents are used before/after paraphrasing.
    for part in ["paraphrase", "edit"]:
        a = d[d.attack.eq(part)]
        if a.empty:
            continue
        parent = d.id.isin(a.parent_id) & web
        if parent.sum() != len(a):
            raise ValueError(f"Unmatched {part} parents")
        other = web & d.group_id.isin(a.group_id) & ~parent
        for label, m in [
            ("before", parent | other),
            ("after", d.attack.eq(part) | other),
        ]:
            yield dict(
                method=name, slice=f"{part}_{label}", **slices(d[m], score[m], pred[m])
            )


def attacks(d, score, pred, name):
    for part in ["paraphrase", "edit"]:
        ix = np.flatnonzero(d.attack.eq(part))
        if not len(ix):
            continue
        p = pd.Index(d.id).get_indexer(d.parent_id.iloc[ix])
        assert (p >= 0).all() and (
            d.group_id.iloc[p].values == d.group_id.iloc[ix].values
        ).all()
        yield {
            "method": name,
            "attack": part,
            "n": len(p),
            "before": pred[p].mean(),
            "after": pred[ix].mean(),
            "delta": float((pred[ix] - pred[p]).mean()),
            "errors": int((pred[ix] != d.label.to_numpy()[ix]).sum()),
            "lost": int(((pred[p] == 1) & (pred[ix] == 0)).sum()),
            "gained": int(((pred[p] == 0) & (pred[ix] == 1)).sum()),
            "median_score_change": np.median(score[ix] - score[p]),
        }


def tables():
    base = pd.read_parquet(CACHE / "base.parquet")
    test = base.split.eq("test").to_numpy()
    pub = base.corpus.eq("public").to_numpy()
    val = base[base.split == "val"]
    names = [k for k in BASE if k in base]
    model = joblib.load("weights/paired.joblib")
    robust, perturb, ablation = [], [], []
    methods = {n: freezing(val, {}, [n]) for n in names}
    methods["paired"] = model
    for name, m in methods.items():
        score, pred = apply_to_table(m, base)
        predictions(base.id[pub], score[pub], pred[pub]).to_csv(
            PRED / f"{name}.csv", index=False
        )
        robust.extend(rows(base, score, pred, name))
        perturb.extend(attacks(base, score, pred, name))
    for remove in [None] + names:
        cols = [k for k in names if k != remove]
        if not cols:
            continue
        score, pred = apply_to_table(freezing(val, {}, cols), base)
        for part, mask in [
            ("public", pub),
            ("test", test & base.corpus.eq("pairs").to_numpy()),
        ]:
            ablation.append(
                dict(
                    dataset=part,
                    removed=remove or "none",
                    **slices(base[mask], score[mask], pred[mask]),
                )
            )
    pd.DataFrame(robust).to_csv(OUT / "robustness.csv", index=False)
    pd.DataFrame(perturb).to_csv(OUT / "attacks.csv", index=False)
    pd.DataFrame(ablation).to_csv(OUT / "ablation.csv", index=False)
    return list(methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--include", nargs="*", default=[])
    parser.add_argument(
        "--only", nargs="+", help="Update metrics of these public prediction files only"
    )
    a = parser.parse_args()
    PRED.mkdir(exist_ok=True, parents=True)
    (OUT / "metrics").mkdir(exist_ok=True)
    names = a.only or (tables() + a.include)
    with ProcessPoolExecutor(max_workers=a.workers) as executor:
        full = pd.DataFrame(executor.map(public_metric, [(n, a.n_boot) for n in names]))
    file = OUT / "metrics.csv"
    if a.only and file.exists():
        old = pd.read_csv(file)
        full = pd.concat([old[~old.method.isin(names)], full], ignore_index=True)
    full.to_csv(file, index=False)
    print(full.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
