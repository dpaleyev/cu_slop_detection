"""Public cross-validation of the fixed GigaCheck representations."""

import numpy as np
import pandas as pd

from src.evaluation.adapt import CACHE, fit_linear, labels
from src.evaluation.protocol import cache_array, folds, slices


def get_windows(d):
    x = {"first": cache_array("data/cache/trimmed", "eos", d.id)}
    with np.load(CACHE / "last.npz") as f:
        assert np.array_equal(f["id"], d.id)
        x.update({k: f[k].astype(np.float32) for k in ("eos", "mid", "mean")})
    return x


def main():
    d = labels()
    x = get_windows(d)
    x["avg"] = (x["first"] + x["eos"]) / 2
    oof = {}
    for k, z in x.items():
        s = np.full(len(d), np.nan)
        y = d.label.to_numpy()
        for tr, va in folds(d):
            s[va] = fit_linear(z[tr], y[tr], 0.01).decision_function(z[va])
        oof[k] = s
        print(k, slices(d, s, s >= 0), flush=True)
    oof["first_last"] = (oof["first"] + oof["eos"]) / 2
    oof["combined"] = (oof["first"] + oof["eos"] + oof["mean"] + oof["mid"]) / 4
    stats = pd.DataFrame([dict(name=k, **slices(d, v, v >= 0)) for k, v in oof.items()])
    stats.to_csv("results/windows.csv", index=False)
    print(stats.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
