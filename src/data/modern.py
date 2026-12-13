"""Export a matched test set for two generations of Qwen on the same held-out pages."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import pandas as pd

from src.common_crawl.extract import load_lid
from src.data.assemble import (
    accepted,
    common_format,
    fingerprint,
    load,
    paired_text,
    store,
)
from src.data.large import MODEL as BASELINE
from src.data.prepare import digest, shingles
from src.data.sources import ROOT
from src.data.trace import CACHE, CHECKSUMS, TraceIndex
from src.generation.prompts import job_for

MODERN = "Qwen/Qwen3.6-35B-A3B"
GENERATORS = ("human", BASELINE, MODERN)


def read_predictions(path, expected):
    answers = list(load(path))
    results = {r["request_hash"]: r for r in answers}
    if set(results) != expected or len(answers) != len(expected):
        raise ValueError(f"{path}: missing, duplicate or unexpected requests")
    return results


def common_window(row, baseline, modern):
    """Stop all three passages at the same offset inside a word."""
    texts = list(map(common_format, (row["human"], baseline, modern)))
    fraction = 0.92 + int(row["id"][:4], 16) % 70 / 1000
    limit = int(min(map(len, texts)) * fraction)
    for n in range(limit, 139, -1):
        if all(t[n - 1].isalnum() and t[n].isalnum() for t in texts):
            return [t[:n] for t in texts]
    return []


def near_copy(texts):
    for a, b in combinations(map(shingles, texts), 2):
        if not a or not b or len(a & b) >= 0.8 * len(a | b):
            return True
    return False


def make_triples(sources, baseline, modern, reference, lid):
    reference = reference.set_index(["group_id", "generator"], verify_integrity=True)
    eligible = set(reference.index.get_level_values("group_id"))
    previous, _, _ = accepted(sources, baseline)
    current, failed, _ = accepted(sources, modern)
    old = {r["group_id"]: (text, pred) for r, text, pred, _ in previous}
    new = {r["group_id"]: (text, pred) for r, text, pred, _ in current}
    reasons = {r["group_id"]: why for r, why in failed}
    if not eligible <= old.keys() or len(eligible) * 2 != len(reference):
        raise ValueError("The original Qwen3-32B export does not match these requests")
    counts = Counter()
    seen = set()
    rows = []
    for r in sources:
        group = r["group_id"]
        if group not in eligible:
            counts["excluded_baseline"] += 1
            continue
        a, pa = old[group]
        if paired_text(r, a) != tuple(
            reference.at[(group, key), "text"] for key in ("human", BASELINE)
        ):
            raise ValueError(f"{group}: incorrect reference pair")
        if group not in new:
            counts["modern_" + reasons[group]] += 1
            continue
        b, pb = new[group]
        texts = common_window(r, a, b)
        if not texts:
            counts["short_window"] += 1
            continue
        if near_copy(texts) or seen.intersection(texts):
            counts["copy"] += 1
            continue
        labels, scores = lid.predict(texts, k=1)
        if any(label[0] != "__label__" + r["lang"] for label in labels):
            counts["language"] += 1
            continue
        seen.update(texts)
        info = {
            key: r[key]
            for key in (
                "group_id",
                "source_id",
                "url",
                "domain",
                "lang",
                "split",
                "mode",
                "date",
                "dump",
            )
        }
        for name, text, score, pred in zip(
            GENERATORS, texts, scores, ({}, pa, pb), strict=True
        ):
            rows.append(
                dict(
                    info,
                    id=digest(f"modern:{group}:{name}"),
                    text=text,
                    length=len(text),
                    label=int(name != "human"),
                    generator=name,
                    language_score=float(score[0]),
                    request_hash=pred.get("request_hash", ""),
                    finish_reason=pred.get("reason", ""),
                    n_tokens=pred.get("n_tokens", 0),
                )
            )
        counts["matched"] += 1
    return pd.DataFrame(rows), counts


def validate(df):
    if df.empty or df.id.duplicated().any() or df.text.duplicated().any():
        raise ValueError("Empty test set or repeated identifiers or texts")
    if set(df.split) != {"test"} or not df.label.eq(df.generator.ne("human")).all():
        raise ValueError("Invalid split or labels")
    groups = df.groupby("group_id")
    if not (groups.generator.agg(tuple) == GENERATORS).all():
        raise ValueError("Expected one human, Qwen3-32B and Qwen3.6 per source")
    if not df.text.str.len().eq(df.length).all() or groups.length.nunique().max() != 1:
        raise ValueError("Inconsistent lengths within a triple")


def check_trace(df):
    """Audit the exported triples against the exact cached LLMTrace release."""
    idx = TraceIndex()
    for r in df.itertuples():
        idx.add(r.generator, r.id, r.label, r.text)
    matches = set()
    total = 0
    for split, expected in CHECKSUMS.items():
        sha = hashlib.sha256()
        with (CACHE / f"{split}.jsonl").open("rb") as stream:
            for line in stream:
                total += 1
                sha.update(line)
                for key, kind, _, _ in idx.matches(json.loads(line)["text"]):
                    matches.add((key, kind))
        if sha.hexdigest() != expected:
            raise ValueError(f"Unexpected LLMTrace checksum for {split}")
        print(f"Checked {split}, cumulative matches: {len(matches)}", flush=True)
    print(f"{len(df)} documents, {total} references, {len(matches)} matches")
    for key, kind in sorted(matches):
        print(*key, kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", type=Path, default=ROOT / "modern/qwen36.jsonl"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Run without saving")
    mode.add_argument(
        "--trace",
        action="store_true",
        help="Audit saved triples against local LLMTrace",
    )
    args = parser.parse_args()
    path = Path("dataset/modern.parquet")
    if args.trace:
        df = pd.read_parquet(path)
        validate(df)
        check_trace(df)
        return
    sources = list(load(ROOT / "large_sources.jsonl"))
    jobs = list(load(ROOT / "large.jsonl"))
    expected = {fingerprint(j) for j in jobs}
    if not (len(sources) == len(jobs) == len(expected) == 400) or expected != {
        fingerprint(job_for(r)) for r in sources
    }:
        raise ValueError("Expected the same 400 held-out generation requests")
    baseline = read_predictions(ROOT / "large/qwen32.jsonl", expected)
    modern = read_predictions(args.predictions, expected)
    reference = pd.read_parquet("dataset/qwen32.parquet")
    df, counts = make_triples(sources, baseline, modern, reference, load_lid())
    print(dict(counts))
    validate(df)
    print(df.groupby(["lang", "mode", "generator"]).size().unstack())
    if not args.check:
        store(df, path)
        store(df[["id", "text"]], Path("data/input/modern.parquet"))
        print(path, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
