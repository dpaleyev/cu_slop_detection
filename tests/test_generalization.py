import numpy as np
import pandas as pd
import pytest

from src.evaluation.generalization import COLUMNS, evaluate_generators, generator_splits


def paired_data():
    rows = []
    for split in ("train", "val", "test"):
        for generator in ("a", "b", "c"):
            for i in range(3):
                group = f"{generator}_{split}_{i}"
                for label in (0, 1):
                    rows.append(
                        {
                            "id": f"{group}_{label}",
                            "group_id": group,
                            "split": split,
                            "generator": generator if label else "human",
                            "label": label,
                            "text": "Short sentence."
                            if label
                            else "Длинный текст, несколько слов.",
                        }
                    )
    return pd.DataFrame(rows).sample(frac=1, random_state=12)


def test_splits_remove_paired_negatives_but_keep_all_test_humans():
    df = paired_data()
    splits = list(generator_splits(df))
    assert len(splits) == 3
    for g, train, val, test in splits:
        for split, idx in [("train", train), ("val", val)]:
            sub = df.iloc[idx]
            assert sub.split.eq(split).all() and len(sub) == 12
            assert not sub.group_id.str.startswith(g).any()
        held = df.iloc[test]
        assert held.split.eq("test").all()
        assert held.generator.value_counts().to_dict() == {"human": 9, g: 3}


def test_splits_reject_group_leakage():
    df = paired_data()
    df.loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="overlapping"):
        list(generator_splits(df))


def test_refit_and_threshold_use_disjoint_partitions(tmp_path):
    df = paired_data()
    reverse = df.iloc[::-1]
    ids = reverse.id.to_numpy(dtype=str)
    # A perfect ranking with different score scales by split exposes test-tuned thresholds.
    score = (
        reverse.label.to_numpy()
        + reverse.split.map({"train": 10, "val": 2, "test": 0}).to_numpy()
    )
    matrix = reverse.label.to_numpy().reshape(-1, 1).astype(float)
    np.savez(tmp_path / "e5.npz", id=ids, e5=matrix)
    np.savez(tmp_path / "giga.npz", id=ids, eos=matrix, giga=score)
    np.savez(tmp_path / "judge.npz", id=ids, judge=score)
    results = evaluate_generators(df, tmp_path)
    assert list(results) == COLUMNS and len(results) == 18
    assert results.n.eq(12).all() and results.n_llm.eq(3).all()
    assert results.pr_auc.eq(1).all()
    frozen = results[results.method.isin(["giga", "judge"])]
    assert frozen.threshold.eq(3).all() and frozen.f1.eq(0).all()
