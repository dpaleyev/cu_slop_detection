import gzip

import numpy as np
import pandas as pd
import pytest

from src.common_crawl.download import intervals
from src.common_crawl.estimate import (
    calibration_draws,
    correction,
    estimate_cell,
    export_calibration,
    historical,
    host_groups,
    load_predictions,
    summarize,
)
from src.common_crawl.extract import clean_text, content_key, url_fields, wet_records
from src.common_crawl.sample import deduplicate, draw, exclude_sources


def test_circular_selection_size():
    for seed in range(100):
        windows = list(intervals(100, "file", seed, 0.2))
        assert sum(b - a for a, b in windows) == 20
        assert all(0 <= a < b <= 100 for a, b in windows)


def test_wet_at_arbitrary_offsets():
    text = "Заголовок и текст страницы"
    data = text.encode("utf-8")
    headers = (
        f"WARC/1.0\r\nWARC-Type: conversion\r\nContent-Length: {len(data)}\r\n\r\n"
    ).encode()
    record = gzip.compress(headers + data + b"\r\n\r\n")
    rows = list(wet_records(record[5:] + record + record + record[:-9]))
    assert [payload for _, payload in rows] == [text, text]


def test_year_specific_dedup_and_references():
    row = "English prose with more than forty characters to keep after cleanup."
    assert clean_text(f"Menu\n{row}\n{row}") == row
    domain, url_key = url_fields("http://www.example.co.uk/sample/#fragment")
    assert domain == "example.co.uk"
    df = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "year": [2018, 2018, 2019, 2019],
            "text_hash": [
                content_key(row),
                content_key(row),
                content_key(row),
                "different",
            ],
            "url_hash": ["same", "other", "same", url_key],
        }
    )
    unique = deduplicate(df)
    assert list(unique.id) == ["a", "c", "d"]
    reference = pd.DataFrame(
        {"url": ["https://example.co.uk/sample"], "text": [row.upper()]}
    )
    assert exclude_sources(unique, reference).empty


def test_annual_sample_independent_of_domain_caps():
    df = pd.DataFrame(
        {
            "id": range(100),
            "year": 2021,
            "lang": "ru",
            "domain": ["x"] * 60 + ["y"] * 40,
        }
    )
    cfg = {
        "seed": 55,
        "domains_per_lang": 1,
        "docs_per_year_lang": 15,
        "docs_per_domain": 20,
    }
    a, top = draw(df, cfg)
    b, _ = draw(df.iloc[::-1], {**cfg, "docs_per_domain": 10})
    assert set(a.id[a.annual]) == set(b.id[b.annual])
    assert len(set(a.id[a.annual])) == 15
    assert a.site.sum() == 20
    assert list(top.domain) == ["x"]


def test_correction_and_identifiability():
    assert np.isclose(correction(0.26, 0.10, 0.90), 0.20)
    assert correction(0.05, 0.1, 0.9) < 0
    with pytest.raises(ValueError):
        correction(0.9, 0.3, 0.3)


def test_public_export_preserves_bins_without_original_ids():
    source = pd.DataFrame(
        {
            "id": list("abcde"),
            "url": ["https://example.org/" + k for k in "abcde"],
            "lang": ["ru", "en", "other", "ru", "en"],
            "length": [199, 999, 800, 3012, 1000],
            "host_group": [1, 2, 3, 4, 2],
            "label": [0, 1, 1, 0, 0],
            "score": [-1.5, 3.2, 2.7, -0.2, -1.1],
            "pred": [0, 1, 1, 0, 0],
        }
    )
    exported = export_calibration(source)
    pd.testing.assert_frame_equal(exported, export_calibration(source.iloc[::-1]))
    assert "url" not in exported
    assert exported.id.tolist() == [1, 2, 3]
    assert exported.length.tolist() == [200, 1000, 3000]
    assert exported.host_group.tolist() == [2, 2, 4]
    assert exported.score.tolist() == [3.2, -1.1, -0.2]


def test_joint_bootstrap_and_dedicated_views():
    calibration = pd.DataFrame(
        {
            "id": range(200),
            "url": range(200),
            "lang": "ru",
            "length": 1200,
            "label": [0] * 100 + [1] * 100,
            "pred": [0] * 90 + [1] * 100 + [0] * 10,
        }
    )
    pages = pd.DataFrame(
        {
            "id": range(101),
            "length": 1200,
            "lang": "ru",
            "year": 2024,
            "domain": [f"site{i // 5}" for i in range(101)],
            "annual": [True] * 100 + [False],
            "site": [False] * 100 + [True],
            "pred": [1] * 26 + [0] * 75,
        }
    )
    cells, trace = summarize(pages, calibration, seed=3, n_boot=100)
    repeat, _ = summarize(pages.iloc[::-1], calibration.iloc[::-1], seed=3, n_boot=100)
    pd.testing.assert_frame_equal(cells, repeat)
    annual, singleton = cells.iloc[0], cells.iloc[1]
    assert annual.n_docs == 100
    assert annual.n_clusters == 20
    assert np.isclose(annual.corrected_share, 0.20)
    assert annual.ci_low < 0.2 < annual.ci_high
    assert singleton.n_docs == 1
    assert singleton.corrected_share == 0 and singleton.ci_high > 0
    assert trace.pooled.tolist() == [True, False, True]
    with pytest.raises(ValueError, match="independent"):
        calibration_draws(
            calibration.assign(url="same"), np.random.default_rng(), n_boot=20
        )


def test_strata_weighting_precedes_clipping():
    sample = pd.DataFrame({"domain": ["a", "b"], "length": [500, 1400], "pred": [0, 1]})
    rates = np.tile(np.array([[0.2, 0.6], [0.1, 1.0], [0.1, 1.0]]), (100, 1, 1))
    result = estimate_cell(sample, rates, np.random.default_rng(42), "domain")
    assert np.isclose(result["corrected_share"], 0.25)


def test_reject_incomplete_or_duplicate_predictions(tmp_path):
    path = tmp_path / "pred.csv"
    frame = pd.DataFrame({"id": ["a", "b"]})
    for rows in ("a,2,1\n", "a,2,1\na,1,1\n", "a,2,1\nb,nan,1\n", "a,2,1\nb,3,2\n"):
        path.write_text("id,score,pred\n" + rows)
        with pytest.raises(ValueError):
            load_predictions(frame, path)


def test_language_specific_calibration_handles_unreliable_length_slice():
    cal = pd.DataFrame(
        {
            "url": range(100),
            "length": [600] * 40 + [2000] * 60,
            "label": [0] * 20 + [1] * 20 + [0] * 30 + [1] * 30,
            "pred": [0] * 70 + [1] * 30,
        }
    )
    rates, diagnostics = calibration_draws(cal, np.random.default_rng(42), 100)
    assert diagnostics[0]["pooled"]
    assert np.allclose(rates[0, 0], [0.0, 0.6])
    assert np.allclose(rates[0, 1], [0.0, 1.0])
    with pytest.raises(ValueError, match="separate"):
        calibration_draws(cal.assign(pred=0), np.random.default_rng(42), 100)


def test_prediction_id_is_a_string(tmp_path):
    path = tmp_path / "pred.csv"
    path.write_text("id,score,pred\n077,-3,0\n77,1,1\n")
    scores = load_predictions(pd.DataFrame({"id": ["77", "077"]}), path)
    assert list(scores.pred) == [1, 0]


def test_repeated_hosts_are_resampled_as_a_cluster():
    cal = pd.DataFrame(
        {
            "url": [f"https://www.host{i // 2}.org/{i}" for i in range(120)],
            "length": 1800,
            "label": [0] * 60 + [1] * 60,
            "pred": [0] * 54 + [1] * 54 + [0] * 12,
        }
    )
    rates, diagnostics = calibration_draws(cal, np.random.default_rng(42), 200)
    assert diagnostics[1]["n_hosts"] == 60
    assert np.allclose(rates[0, 1], [0.1, 0.8])


@pytest.mark.parametrize("prevalence", [0.0, 0.05, 0.2])
def test_mixture_simulation_unbounded(prevalence):
    rng = np.random.default_rng(42)
    fpr = np.array([0.01, 0.13, 0.12])
    tpr = np.array([0.8, 0.89, 0.89])
    hits = rng.binomial(500, fpr + prevalence * (tpr - fpr), size=(1000, 3))
    corrected = correction(hits / 500, fpr, tpr)
    assert abs(corrected.mean() - prevalence) < 0.003


def test_replay_preserves_calibration_draws():
    frame = pd.DataFrame(
        {
            "url": [f"https://host{i // 2}.org/{i}" for i in range(120)],
            "length": 1800,
            "label": [0] * 60 + [1] * 60,
            "pred": [0] * 54 + [1] * 54 + [0] * 12,
        }
    )
    groups = host_groups(frame)
    compact = frame.drop(columns="url").assign(host_group=groups)
    first, _ = calibration_draws(frame, np.random.default_rng(42), 100)
    second, _ = calibration_draws(compact, np.random.default_rng(42), 100)
    np.testing.assert_array_equal(first, second)


def test_historical_does_not_calibrate_on_2021_or_extra_domain_rows():
    public = pd.DataFrame(
        {
            "id": range(100),
            "url": range(100),
            "length": 1600,
            "lang": "en",
            "label": [0] * 50 + [1] * 50,
            "pred": [0] * 50 + [1] * 50,
        }
    )
    pages = pd.DataFrame(
        {
            "id": range(15),
            "lang": "en",
            "year": np.repeat([2018, 2019, 2020, 2021, 2018], 3),
            "domain": "x",
            "annual": [True] * 12 + [False] * 3,
            "site": [False] * 12 + [True] * 3,
            "length": [700, 1600, 3500] * 5,
            "pred": [0] * 9 + [1] * 6,
        }
    )
    estimates, rates = historical(pages, public, seed=5, n_boot=100)
    assert list(estimates.year) == [2021]
    assert list(estimates.corrected_share) == [1.0]
    assert list(rates.n_control) == [3, 3, 3]
    assert list(rates.fpr) == [0.0, 0.0, 0.0]
