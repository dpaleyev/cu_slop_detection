"""Public host-held-out baselines with a fixed zero-logit decision threshold."""

import numpy as np

from src.evaluation.adapt import CACHE, OUT, labels, oof_base
from src.evaluation.protocol import SEED, cache_array, folds, predictions, slices
from src.features import make_catboost, make_tfidf, style_features


def baseline_scores(d):
    """Keep the vocabulary, IDF and class weights specific to the training fold."""
    texts = d.text.to_numpy()
    style = style_features(texts)
    surprise = cache_array(CACHE, "surprise", d.id)
    y = d.label.to_numpy()
    scores = {
        "oof_char": np.full(len(d), np.nan),
        "oof_style": np.full(len(d), np.nan),
        "judge_zero": cache_array(CACHE, "judge", d.id),
        "oof_surprise": oof_base(d, {"surprise": surprise}).surprise.to_numpy(),
    }
    for i, (train, valid) in enumerate(folds(d, k=5), 1):
        print(f"Fold {i}: train={len(train)}, held out={len(valid)}", flush=True)
        linear = make_tfidf(seed=SEED).fit(texts[train], y[train])
        scores["oof_char"][valid] = linear.decision_function(texts[valid])
        trees = make_catboost(seed=SEED).fit(style[train], y[train])
        scores["oof_style"][valid] = trees.predict(
            style[valid], prediction_type="RawFormulaVal"
        )
    return scores


def main():
    d = labels()
    folder = OUT / "predictions"
    folder.mkdir(exist_ok=True, parents=True)
    for name, score in baseline_scores(d).items():
        pred = (score >= 0).astype(int)
        predictions(d.id, score, pred).to_csv(folder / f"{name}.csv", index=False)
        print(name, slices(d, score, pred))


if __name__ == "__main__":
    main()
