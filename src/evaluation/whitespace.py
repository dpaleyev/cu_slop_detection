"""Measure the newline artefact without using it as a decision rule."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.adapt import CACHE, fit_linear, labels
from src.evaluation.protocol import cache_array, f1_threshold, folds, slices


def main():
    d = labels()
    ends = d.text.str.endswith("\n")
    counts = pd.crosstab(d.label, ends).reindex(columns=[False, True], fill_value=0)
    counts.columns = ["no_final_lf", "final_lf"]
    counts.to_csv("results/endings.csv")
    print(counts)
    features = {
        "raw": cache_array(CACHE, "eos", d.id),
        "trimmed": cache_array(Path("data/cache/trimmed"), "eos", d.id),
    }
    y = d.label.to_numpy()
    results = []
    for tr_source, x in features.items():
        scores = {k: np.full(len(y), np.nan) for k in features}
        preds = {k: np.zeros(len(y), int) for k in features}
        for tr, va in folds(d):
            clf = fit_linear(x[tr], y[tr], 0.01)
            t = f1_threshold(y[tr], clf.decision_function(x[tr]))
            for test_source, z in features.items():
                scores[test_source][va] = clf.decision_function(z[va])
                preds[test_source][va] = scores[test_source][va] >= t
        diff = int((preds["raw"] != preds["trimmed"]).sum())
        for test_source, score in scores.items():
            results.append(
                {
                    "train": tr_source,
                    "input": test_source,
                    "changed": diff,
                    **slices(d, score, preds[test_source]),
                }
            )
    table = pd.DataFrame(results)
    table.to_csv("results/endings_ablation.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
