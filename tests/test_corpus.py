"""Small deterministic fixtures for corpus collection, generation, and validation."""

from __future__ import annotations

import io
import json
from itertools import product

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.generate_corpus import (
    arguments,
    load_jobs,
    request_hash,
    resume_file,
    sampling,
    token_ids,
)
from src.data.assemble import (
    accepted,
    attack_requests,
    common_format,
    fingerprint,
    generated,
    paired_text,
    retry_job,
    to_records,
    validate,
)
from src.data.prepare import (
    Duplicates,
    canon,
    digest,
    dump_lines,
    group_for,
    language_ok,
    make_passage,
)
from src.data.sources import Block
from src.data.trace import TraceIndex
from src.generation.prompts import MODES, job_for


def row(k=1, lang="en", model="qwen", mode="rewrite"):
    text = " ".join(f"passage{k}item{i}" for i in range(40))
    return {
        "id": digest(f"{k}:llm"),
        "group_id": digest(str(k)),
        "source_id": str(k),
        "url": f"https://{k}.example.com/",
        "domain": "example.com",
        "split": "test",
        "lang": lang,
        "mode": mode,
        "model": model,
        "human": text,
        "context": text,
        "target": len(text),
        "code": "",
    }


def result(r, text=None, job=None):
    return {
        "id": r["id"],
        "model": r["model"],
        "text": text
        if text is not None
        else " ".join(f"distinct{r['source_id']}word{i}" for i in range(40)),
        "reason": "stop",
        "n_tokens": 42,
        "request_hash": request_hash(job or job_for(r)),
    }


def test_partial_parquet_data_access():
    buf = io.BytesIO()
    pq.write_table(pa.table({"text": ["x", "y", "z"]}), buf, row_group_size=1)
    data = buf.getvalue()
    meta = pq.read_metadata(io.BytesIO(data))
    col = meta.row_group(1).column(0)
    start = col.dictionary_page_offset
    size = col.total_compressed_size
    sparse = Block(data[start : start + size], start, len(data))
    assert pq.ParquetFile(sparse, metadata=meta).read_row_group(1).to_pylist() == [
        {"text": "y"}
    ]
    sparse.seek(0)
    with pytest.raises(OSError):
        sparse.read(2)


def test_preparation():
    assert canon("https://www.example.org/x/?ref=a") == canon("http://example.org/x")
    assert group_for("https://one.example.co.uk/a") == group_for(
        "http://two.example.co.uk/b"
    )
    assert language_ok("слово " * 40, "ru")
    s = " ".join(f"word{n}." for n in range(500))
    tail, prefix = make_passage(s, "continue", 800)
    assert not tail.startswith(prefix)
    assert s.startswith(prefix + " " + tail)
    abstract, doc = make_passage(s, "summary", 800)
    assert len(abstract) < len(doc)
    human, topic = make_passage(s, "topic", 900)
    assert 20 <= len(topic) < len(human)
    index = Duplicates()
    assert index.add(s)
    assert not index.add(s.upper())
    assert not index.add(s + " one extra line")
    assert index.add(" ".join(f"token{n}" for n in range(200)))


def test_corpus_resumption(tmp_path):
    jobs = [job_for(row(k)) for k in range(8)]
    path = tmp_path / "jobs.jsonl"
    out = tmp_path / "pred.jsonl"
    dump_lines(path, jobs)
    args = arguments(["--model", "qwen", "--jobs", str(path), "--output", str(out)])
    assert len(load_jobs(args)) == 8
    dump_lines(out, [result(row(0))])
    with out.open("ab") as stream:
        stream.write(b'{"id"')
    resume_file(out)
    assert len(load_jobs(args)) == 7
    assert json.loads(out.read_text())["id"] == jobs[0]["id"]
    args.shards = 2
    pieces = []
    for args.shard in (0, 1):
        pieces.extend(j["id"] for j in load_jobs(args))
    assert sorted(pieces) == sorted(j["id"] for j in jobs[1:])
    jobs[0]["prompt"] += " modified"
    args.shard, args.shards = 0, 1
    dump_lines(path, jobs)
    with pytest.raises(ValueError, match="changed prompt"):
        load_jobs(args)


def test_templates_and_length_cap():
    class Tokenizer:
        def apply_chat_template(self, messages, **opts):
            assert opts.get("enable_thinking") is False
            assert messages[0]["role"] == "user"
            return {"input_ids": [[1, 2]]}

    request = job_for(row())
    assert token_ids(Tokenizer(), request) == [1, 2]
    assert sampling(request, 3900, 4096)["max_tokens"] <= 196
    with pytest.raises(ValueError):
        sampling(request, 4050, 4096)
    assert fingerprint(request) == request_hash(request)


def test_matching_and_validation():
    r = row()
    pred = result(r)
    first, second = paired_text(r, pred["text"])
    assert abs(len(first) - len(second)) < 30
    assert common_format("## Heading\n- **item**") == "Heading item"
    assert generated("<think>test</think>Here is a rewrite:\nToday.") == "Today."
    copy = result(r, r["human"])
    index = {copy["request_hash"]: copy}
    assert accepted([r], index)[2] == {"copy": 1}
    retry = result(r, job=retry_job(r, 1))
    index[retry["request_hash"]] = retry
    valid, failed, counts = accepted([r], index, max_retry=1)
    assert not failed and counts == {"pass_1": 1}
    df = pd.DataFrame(to_records(valid))
    validate(df)
    with pytest.raises(ValueError):
        validate(df.iloc[:1])
    with pytest.raises(ValueError):
        validate(df.assign(split=["train", "test"]))
    assert accepted([r], {})[2] == {"missing": 1}


def test_controls_and_attack_links():
    rows = [
        row(i, lang, model, mode)
        for i, (lang, model, mode) in enumerate(
            product(["ru", "en"], ["qwen", "nemo"], MODES)
        )
    ]
    valid = [(r, result(r)["text"], result(r), 0) for r in rows]
    linked = attack_requests(valid, "phi", count=16)
    assert len(linked) == 32
    assert {r["parent_id"] for r in linked} == {r["id"] for r in to_records(valid)}
    assert all(r["model"] == "phi" and r["split"] == "test" for r in linked)
    r = row(mode="code")
    r["code"] = "print(42)"
    a, b = paired_text(r, result(r)["text"])
    assert a.endswith(r["code"]) and b.endswith(r["code"])


def test_trace_near_duplicates():
    index = TraceIndex()
    t = " ".join(f"word{i}" for i in range(60))
    index.add("public", "1", 0, t)
    assert next(index.matches(t.upper()))[1] == "exact"
    assert next(index.matches(t + " extra text"))[1] == "jaccard"
    assert next(index.matches(t + " " + t.replace("word", "item")))[1] == "contained"
    assert not list(index.matches("something different"))


def test_controls_can_be_recomputed_from_the_distributed_pairs():
    from src.data.quality import compare_versions

    examples = []
    for i, split in enumerate(["train", "train", "test", "test"]):
        r = row(i)
        r["split"], r["domain"] = split, f"{i}.example.org"
        r["human"] += "\n* A list item about health."
        examples.append((r, result(r)["text"], result(r), 0))
    df = pd.DataFrame(to_records(examples))
    validate(df)
    metrics = compare_versions(df)
    assert metrics["before"]["format"]["roc_auc"] == 1.0
    assert metrics["after"]["format"]["roc_auc"] == 0.5
    assert metrics["after"]["language"]["roc_auc"] == 0.5
    assert metrics["absolute_length_gap_quantiles"]["max"] < 24
