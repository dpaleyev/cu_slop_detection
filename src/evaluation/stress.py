"""Re-run the selected public OOF model with the final whitespace removed at test time."""

import json

import numpy as np
import pandas as pd

from src.evaluation.adapt import CACHE, OUT, fit_bundle, labels
from src.evaluation.protocol import cache_array, folds, predictions, slices
from src.models import predict_from_features


def main():
    cfg = json.loads((OUT / "model.json").read_text())
    key = cfg["method"]
    cols = cfg["configs"][key]
    d = labels()
    x = {n: cache_array(CACHE, n, d.id) for n in ("eos", "giga")}
    with np.load(CACHE / "last.npz") as f:
        assert np.array_equal(f["id"], d.id)
        x.update(
            {
                name: f[k].astype(np.float32)
                for name, k in [("tail", "eos"), ("middle", "mid"), ("content", "mean")]
            }
        )
    clean = cache_array("data/cache/trimmed", "eos", d.id)
    other = dict(
        x, eos=clean, clean=clean, giga=cache_array("data/cache/trimmed", "giga", d.id)
    )
    x["clean"] = clean
    scores = np.full((2, len(d)), np.nan)
    pred = np.zeros((2, len(d)), int)
    for tr, va in folds(d):
        m = fit_bundle(d.iloc[tr], {k: x[k][tr] for k in cols}, cols, {})
        for i, features in enumerate([x, other]):
            scores[i, va], pred[i, va] = predict_from_features(
                m, d.text.iloc[va].tolist(), {k: features[k][va] for k in cols}
            )
    folder = OUT / "predictions"
    ref = (
        pd.read_csv(folder / f"oof_{key}.csv", dtype={"id": str})
        .set_index("id")
        .loc[d.id]
    )
    np.testing.assert_array_equal(pred[0], ref.pred)
    np.testing.assert_allclose(scores[0], ref.score, atol=1e-4)
    output = predictions(d.id, scores[1], pred[1])
    output.to_csv(folder / "oof_stripped.csv", index=False)
    stats = []
    for i, condition in enumerate(["original", "rstrip"]):
        stats.append(
            dict(
                method=key,
                condition=condition,
                changed=int((pred[0] != pred[i]).sum()),
                **slices(d, scores[i], pred[i]),
            )
        )
    print(pd.DataFrame(stats))
    pd.DataFrame(stats).to_csv(OUT / "stress.csv", index=False)


if __name__ == "__main__":
    main()
