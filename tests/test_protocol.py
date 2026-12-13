import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from src.evaluation.adapt import labels, nested_scores
from src.evaluation.protocol import class_weights, f1_threshold, folds, predictions
from src.evaluation.selection import choose


def test_threshold_ties_and_prior():
    rng = np.random.default_rng(42)
    y = np.tile([0, 1], 40)
    s = np.round(rng.normal(size=len(y)), 1)
    w = class_weights(y)
    assert w[y == 1].sum() / w.sum() == pytest.approx(0.24)
    brute = max((f1_score(y, s >= t, sample_weight=w), t) for t in np.unique(s))
    assert f1_threshold(y, s) == brute[1]


def test_hosts_and_nested_holdouts(tmp_path):
    i = np.arange(120)
    d = pd.DataFrame(
        {
            "id": i.astype(str),
            "url": [
                f"https://{'www.' if j % 2 else ''}host{j // 2}.org/{j}" for j in i
            ],
            "label": i % 2,
        }
    )
    p = tmp_path / "labels.parquet"
    d.to_parquet(p)
    d = labels(p)
    assert d.group_id.nunique() == 60
    splits = list(folds(d))
    assert all(not set(d.group_id.iloc[a]) & set(d.group_id.iloc[b]) for a, b in splits)
    rng = np.random.default_rng(7)
    x = {"encoder": rng.normal(size=(len(d), 6)), "fixed": rng.normal(size=len(d))}
    configs = {"model": list(x)}
    normal = nested_scores(d, x, configs, splits)["model"]
    test = splits[0][1]
    d.loc[test, "label"] = 1 - d.loc[test, "label"]
    changed = nested_scores(d, x, configs, splits)["model"]
    pd.testing.assert_frame_equal(normal.iloc[test], changed.iloc[test])
    assert np.array_equal(normal.id, d.id)


def test_select_model_at_equal_rubric_scores():
    configs = {
        "a": ["eos", "content"],
        "b": ["eos", "clean", "content"],
        "c": ["eos", "middle", "tail"],
    }
    stats = pd.DataFrame(
        {"method": list(configs), "pr_auc": [0.98, 0.99, 0.98], "f1": [0.94] * 3}
    )
    logo = pd.DataFrame(
        {"method": list(configs), "tpr_at_fpr_1pct": [0.92, 0.98, 0.93]}
    )
    assert choose(stats, logo, configs) == "c"


@pytest.mark.parametrize(
    "ids,scores,preds",
    [(["a", "a"], [1, 2], [1, 1]), (["a"], [np.inf], [1]), (["a"], [0.1], [2])],
)
def test_bad_predictions(ids, scores, preds):
    with pytest.raises(ValueError):
        predictions(ids, scores, preds)
