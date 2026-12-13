import csv
import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import predict
from src.features import make_catboost, make_tfidf, style_features
from src.models import predict_from_features, required_models
from src.models.io import read_documents


def test_offline_classical_roundtrip(tmp_path, monkeypatch):
    texts = ["Привет, мир!", "A longer document.", "Testing\n### a list\n- hello."] * 4
    labels = [0, 0, 1] * 4
    matrix = style_features(texts)
    assert np.isfinite(matrix).all()
    char = make_tfidf().fit(texts, labels)
    style = make_catboost(iterations=5).fit(matrix, labels)
    feats = np.column_stack(
        [
            char.decision_function(texts),
            style.predict(matrix, prediction_type="RawFormulaVal"),
        ]
    )
    model = {
        "heads": {"style": style, "char": char},
        "columns": ["char", "style"],
        "stack": LogisticRegression().fit(feats, labels),
        "threshold": 0.0,
    }
    joblib.dump(model, tmp_path / "model.joblib")
    docs = [
        {"id": "000", "text": ""},
        {"id": "001", "text": "а" * 650000},
        {"id": "x,y", "text": texts[0]},
    ]
    source = tmp_path / "in.jsonl"
    source.write_text("".join(json.dumps(doc) + "\n" for doc in docs), encoding="utf-8")
    output = tmp_path / "pred.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict.py",
            "--input",
            str(source),
            "--output",
            str(output),
            "--weights-dir",
            str(tmp_path),
        ],
    )
    predict.main()
    rows = list(csv.DictReader(output.read_text().splitlines()))
    assert [r["id"] for r in rows] == ["000", "001", "x,y"]
    expected, binary = predict_from_features(model, [d["text"] for d in docs], {})
    np.testing.assert_allclose([float(r["score"]) for r in rows], expected)
    assert [int(r["pred"]) for r in rows] == binary.tolist()


def test_cache_order_and_threshold():
    assert required_models(["giga", "char", "eos", "pair", "style"]) == ["giga", "pair"]
    model = {"columns": ["giga"], "threshold": 0.1}
    _, preds = predict_from_features(model, ["", ""], {"giga": [0.1, -0.2]})
    assert preds.tolist() == [1, 0]
    with pytest.raises(ValueError):
        predict_from_features(model, ["", ""], {"giga": [0.3, np.nan]})


def test_duplicate_ids(tmp_path):
    path = tmp_path / "input.parquet"
    pd.DataFrame({"id": ["7", "7"], "text": ["a", "b"]}).to_parquet(path)
    with pytest.raises(ValueError, match="Duplicate"):
        read_documents(path)


@pytest.mark.parametrize(
    "rows",
    ["01,nan,0", "01,inf,1", "01,1,2", "1,1,0", "01,1,0\n01,1,0", "01,1,0\n02,1,1"],
)
def test_acceptance_rejects_bad_csv(tmp_path, rows):
    from scripts.model_acceptance import check_csv

    path = tmp_path / "pred.csv"
    path.write_text(f"id,score,pred\n{rows}\n")
    with pytest.raises(ValueError):
        check_csv(path, ["01"])


def test_acceptance_pairs_by_id(tmp_path):
    from scripts.model_acceptance import check_csv, compare

    path = tmp_path / "pred.csv"
    path.write_text("id,score,pred\n1,0.5,1\n01,-2,0\n")
    first = check_csv(path, ["01", "1"])
    second = {"01": (-1.75, 0), "1": (0.4, 0)}
    assert compare(first, second) == {"pred_changes": 1, "max_score_delta": 0.25}


def test_pair_integrity_and_ranking():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from src.models.training import paired_loss, paired_rows

    df = _paired_data()
    paired = paired_rows(df, exclude_generator="a")
    assert paired.label.tolist() == [0, 1] * 2
    assert set(paired.generator) == {"b", "human"}
    with pytest.raises(ValueError):
        paired_rows(df.iloc[1:])
    cross = df.copy()
    cross.loc[0, "split"] = "test"
    with pytest.raises(ValueError):
        paired_rows(cross)
    good = torch.tensor([[2.0, -2.0], [-2.0, 2.0]])
    assert paired_loss(good, 0.5) < paired_loss(good.flip(0), 0.5)


def _paired_data():
    return pd.DataFrame(
        [
            {
                "id": f"{i}-{y}",
                "group_id": str(i),
                "split": "train" if i < 2 else "val",
                "text": "hello world" if y else "проверка",
                "label": y,
                "generator": ("a" if i % 2 else "b") if y else "human",
            }
            for i in range(4)
            for y in (0, 1)
        ]
    )


def _tiny_models(path, giga_layers=1):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        MistralConfig,
        PreTrainedTokenizerFast,
        Qwen3Config,
        Qwen3ForCausalLM,
        XLMRobertaConfig,
        XLMRobertaModel,
    )

    from src.models.neural import GigaClassifier

    words = ["[PAD]", "[BOS]", "[EOS]", "[UNK]", "0", "1", "hello", "world", "проверка"]
    raw = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]")
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        pad_token=words[0],
        bos_token=words[1],
        eos_token=words[2],
        unk_token=words[3],
    )
    tok.chat_template = (
        "{{ messages[0]['content'] + ' ' + messages[1]['content'] + ' answer:' }}"
    )
    cfg = {
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "intermediate_size": 32,
        "num_attention_heads": 2,
        "vocab_size": len(words),
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    giga_cfg = {**cfg, "num_hidden_layers": giga_layers}
    net = GigaClassifier(
        MistralConfig(**giga_cfg, num_key_value_heads=1, id2label={0: "ai", 1: "human"})
    )
    net.save_pretrained(path / "giga")
    Qwen3ForCausalLM(
        Qwen3Config(**cfg, num_key_value_heads=1, head_dim=8)
    ).save_pretrained(path / "judge")
    XLMRobertaModel(
        XLMRobertaConfig(**cfg, max_position_embeddings=514)
    ).save_pretrained(path / "e5")
    for subdir in ["giga", "judge", "e5"]:
        tok.save_pretrained(path / subdir)


def test_tiny_neural_pipeline(tmp_path, monkeypatch):
    """Validate all checkpoint formats and commands without downloading weights."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from scripts import extract_models, train_e5
    from src.models.neural import TextScorer

    torch.manual_seed(7)
    _tiny_models(tmp_path)
    df = _paired_data()
    source = tmp_path / "pairs.parquet"
    df.to_parquet(source)
    args = [
        "--input",
        str(source),
        "--output-dir",
        str(tmp_path),
        "--device",
        "cpu",
        "--offline",
        "--batch-size",
        "4",
    ]
    monkeypatch.setattr(sys, "argv", ["train_e5.py", *args, "--epochs", "1"])
    train_e5.main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_models.py",
            *args,
            "--weights-dir",
            str(tmp_path),
            "--models",
            "e5",
            "giga",
            "judge",
            "ft",
            "pair",
        ],
    )
    extract_models.main()
    cache = {}
    for name in ("giga", "e5", "judge", "ft", "pair"):
        with np.load(tmp_path / f"{name}.npz") as f:
            assert f["id"].tolist() == df.id.tolist()
            cache.update({k: f[k] for k in f if k != "id"})
    assert cache["eos"].shape == cache["e5"].shape == (len(df), 16)
    assert all(cache[k].shape == (len(df),) for k in ("giga", "judge", "ft", "pair"))
    np.testing.assert_allclose(np.linalg.norm(cache["e5"], axis=1), 1.0, atol=1e-5)
    giga = TextScorer("giga", tmp_path, device="cpu", offline=True)
    batch = giga.tokenize(df.text.tolist())
    with torch.no_grad():
        h = giga.net.model(**batch).last_hidden_state
        eos = h[torch.arange(len(df)), batch.attention_mask.sum(1) - 1]
        head = giga.net.classification_head
        logits = head.out_proj(torch.tanh(head.dense(eos)))
    np.testing.assert_allclose(cache["giga"], logits[:, 0] - logits[:, 1], atol=1e-5)
    np.testing.assert_allclose(cache["eos"], eos, atol=1e-5)
    model = {"columns": ["giga"], "threshold": 0.0}
    online = predict.predict(model, df.text.tolist(), tmp_path, device="cpu")
    cached = predict_from_features(model, df.text.tolist(), cache)
    np.testing.assert_allclose(online[0], cached[0], atol=1e-5)
    np.testing.assert_array_equal(online[1], cached[1])


def test_conditional_token_statistics():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from src.models.surprise import token_stats

    p = np.array([0.5, 0.3, 0.2])
    logp = np.log(p)
    observed = logp[1]
    mu = p @ logp
    var = p @ (logp - mu) ** 2
    result = token_stats(torch.tensor([logp.tolist()]), torch.tensor([1]))
    expected = [
        -observed,
        -mu,
        np.log(2),
        (observed - mu) / np.sqrt(var),
        logp[0] - observed,
        0.5,
        observed - mu,
        2,
        0.5,
        var,
    ]
    np.testing.assert_allclose(result[0], expected, atol=1e-6)


def test_window_heads_share_one_checkpoint_and_match_cache(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from scripts import extract_windows
    from src.models import PREDICT_BATCH_SIZE, neural
    from src.models.windows import LAST_KEYS, giga_features

    torch.manual_seed(7)
    _tiny_models(tmp_path, giga_layers=25)
    texts = [
        "",
        " a\n",
        " world   ",
        "hello world",
        "проверка 0 1\n",
        "hello " + " " * 12000 + "world   ",
    ]
    ids = [f"i{i}" for i in range(len(texts))]
    source = tmp_path / "input.parquet"
    pd.DataFrame({"id": ids, "text": texts}).to_parquet(source)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_windows.py",
            "--input",
            str(source),
            "--output-dir",
            str(tmp_path),
            "--weights-dir",
            str(tmp_path),
            "--device",
            "cpu",
        ],
    )
    extract_windows.main()
    model = neural.TextScorer("giga", tmp_path, device="cpu", offline=True)
    cols = ["eos", "clean", "tail", "content", "middle"]
    assert required_models(cols) == ["giga"]
    raw = model.score(texts, PREDICT_BATCH_SIZE)
    clean = model.score([t.rstrip() for t in texts], PREDICT_BATCH_SIZE)
    cache = {"eos": raw["eos"], "clean": clean["eos"]}
    with np.load(tmp_path / "last.npz") as data:
        assert data["id"].tolist() == ids
        for col, key in LAST_KEYS.items():
            assert data[key].dtype == np.float16
            cache[col] = data[key].astype(np.float32)
    got = giga_features(model, texts, PREDICT_BATCH_SIZE, cols)
    assert model.tok.truncation_side == "right"
    assert not model.net.model.layers[23]._forward_hooks
    for col in cols:
        assert got[col].dtype == np.float32
        np.testing.assert_array_equal(got[col], cache[col])
    np.testing.assert_array_equal(got["content"][0], 0.0)
    with torch.inference_mode():
        inputs = model.tokenize([t.strip()[-12000:] for t in texts])
        states = model.net.model(**inputs, output_hidden_states=True).hidden_states[24]
        stop = inputs.attention_mask.sum(1) - 1
        middle = states[torch.arange(len(texts)), stop]
        np.testing.assert_array_equal(
            middle.numpy().astype(np.float16), cache["middle"]
        )
        for i in range(1, len(texts)):
            content = states[i, 1 : stop[i]].mean(0)
            np.testing.assert_allclose(
                content.numpy().astype(np.float16), cache["content"][i], atol=1e-6
            )
    y = np.arange(len(texts)) % 2
    heads = {k: LogisticRegression().fit(cache[k], y) for k in cols}
    matrix = np.column_stack([heads[k].decision_function(cache[k]) for k in cols])
    bundle = {
        "heads": heads,
        "columns": cols,
        "threshold": 0.0,
        "stack": LogisticRegression().fit(matrix, y),
    }
    loaded = []

    def reuse_checkpoint(name, *args, **kwargs):
        loaded.append(name)
        return model

    monkeypatch.setattr(neural, "TextScorer", reuse_checkpoint)
    expected = predict_from_features(bundle, texts, cache)
    output = predict.predict(bundle, texts, tmp_path, device="cpu")
    assert loaded == ["giga"]
    np.testing.assert_array_equal(output[0], expected[0])
    np.testing.assert_array_equal(output[1], expected[1])


def test_surprise_invariance_and_chunking(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from scripts import extract_surprise as cli
    from src.models.neural import TextScorer
    from src.models.surprise import FEATURE_NAMES, extract_surprise

    torch.manual_seed(7)
    _tiny_models(tmp_path)
    model = TextScorer("judge", tmp_path, device="cpu", offline=True)
    doc = "hello world проверка hello world проверка"
    texts = [
        doc + " 0",
        " \n" + doc + " 0\r\n",
        doc + " 1",
        "",
        "a",
        "hello world",
        "hello " * 2048,
    ]
    result = extract_surprise(
        texts, tmp_path, batch_size=6, scorer=model, chunk_size=128
    )
    assert result.shape == (len(texts), len(set(FEATURE_NAMES)))
    np.testing.assert_array_equal(result[3:6], 0.0)
    np.testing.assert_allclose(result[0], result[1], atol=1e-6)
    np.testing.assert_allclose(result[0], result[2], atol=1e-6)
    # Five scored tokens: world, проверка, hello, world, проверка.
    for key, n in [("repeat_64", 3), ("repeat_bigram_64", 2), ("repeat_trigram_64", 1)]:
        assert result[0, FEATURE_NAMES.index(key)] == pytest.approx(n / 5)
    source = tmp_path / "surprise_input.parquet"
    ids = [f"00{i}" for i in range(len(texts))]
    pd.DataFrame({"id": ids, "text": texts}).to_parquet(source)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_surprise.py",
            "--input",
            str(source),
            "--output-dir",
            str(tmp_path),
            "--weights-dir",
            str(tmp_path),
            "--device",
            "cpu",
            "--chunk-size",
            "256",
            "--offline",
        ],
    )
    cli.main()
    with np.load(tmp_path / "surprise.npz") as f:
        assert f["id"].tolist() == ids and f["names"].tolist() == FEATURE_NAMES
        np.testing.assert_allclose(f["surprise"], result, atol=1e-4)
