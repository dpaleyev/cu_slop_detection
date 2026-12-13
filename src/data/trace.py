"""Audit exact and near overlap of text passages with the released LLMTrace classification data."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from src.data.prepare import digest, shingles
from src.data.sources import ROOT

REV = "252e21e3dca713bc82bc3c1ef73bf533d7c9fc7e"
LENGTHS = {"train": 1396700710, "test": 318217022, "valid": 291660250}
CHECKSUMS = {
    "test": "6d4431a85a70916ba7af5c19f062eed6c277183d7b4bb5c6cea42f520e717f48",
    "valid": "6de4113cfa8b86b758689f933552b5739a43cfe76fd979c415838fda16114323",
    "train": "7574ae2bc67a9acb5039dcc3fb5898e837a0961dbaca6fd8f9129306d2c3edbc",
}
BASE = "https://huggingface.co/datasets/iitolstykh/LLMTrace_classification/resolve"
CACHE = ROOT / "trace"


def fetch(split):
    path = CACHE / f"{split}.jsonl"
    if path.exists() and path.stat().st_size == LENGTHS[split]:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".partial")
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "4",
            "--retry-all-errors",
            "--connect-timeout",
            "20",
            "--max-time",
            "2100",
            "--continue-at",
            "-",
            "--output",
            str(part),
            f"{BASE}/{REV}/{split}.jsonl",
        ],
        check=True,
    )
    if part.stat().st_size != LENGTHS[split]:
        raise OSError(f"Unexpected file size {split}")
    part.replace(path)
    print(split, "source ready", flush=True)


def fetch_all():
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, LENGTHS))


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


class TraceIndex:
    """A fixed prefix of each candidate provides complete recall at 80% coverage."""

    def __init__(self):
        self.exact = defaultdict(list)
        self.postings = defaultdict(list)
        self.features, self.keys = [], []

    def add(self, name, key, label, text):
        text = normalize(text)
        i = len(self.keys)
        self.keys.append((name, key, int(label)))
        self.exact[hashlib.sha256(text.encode()).digest()].append(i)
        grams = shingles(text)
        self.features.append(grams)
        # Missing all these shingles rules out >=.80 coverage of the target.
        for g in sorted(grams)[: len(grams) // 5 + 1]:
            self.postings[g].append(i)

    def matches(self, text):
        text = normalize(text)
        ids = self.exact.get(hashlib.sha256(text.encode()).digest(), ())
        for i in ids:
            yield self.keys[i], "exact", 1.0, 1.0
        grams = shingles(text)
        if not grams:
            return
        candidates = {i for g in grams for i in self.postings.get(g, ())}
        for i in candidates:
            if i in ids:
                continue
            xs = self.features[i]
            if len(xs) < 20 or 5 * len(grams) < 4 * len(xs):
                continue
            overlap = len(xs.intersection(grams))
            if 5 * overlap < 4 * len(xs):
                continue
            jac = overlap / (len(xs) + len(grams) - overlap)
            yield (
                self.keys[i],
                "jaccard" if jac >= 0.8 else "contained",
                jac,
                overlap / len(xs),
            )


def build_index(final):
    idx = TraceIndex()

    def read(name, path):
        df = pd.read_parquet(path, columns=["id", "label", "text"])
        for row in df.itertuples(index=False):
            idx.add(name, row.id, row.label, row.text)

    read("public", "data/public/public.parquet")
    if final:
        read("pairs", "dataset/pairs.parquet")
        read("robust", "dataset/robustness.parquet")
    else:
        with (ROOT / "originals.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                idx.add("human", digest(r["source_id"] + ":human"), 0, r["human"])
    return idx


def verify(final):
    idx = build_index(final)
    print("Checking", len(idx.keys), "documents", flush=True)
    stats = {
        "revision": REV,
        "targets": dict(Counter(k[0] for k in idx.keys)),
        "splits": {},
    }
    matches = []
    for split, expected in CHECKSUMS.items():
        cnt = Counter()
        hashed = hashlib.sha256()
        with (CACHE / f"{split}.jsonl").open("rb") as f:
            for i, line in enumerate(f, 1):
                hashed.update(line)
                record = json.loads(line)
                cnt[record["label"]] += 1
                for (target, key, label), kind, jac, cov in idx.matches(record["text"]):
                    matches.append(
                        {
                            "target": target,
                            "id": key,
                            "label": label,
                            "reference_split": split,
                            "reference_label": record["label"],
                            "reference_topic": record["topic_id"],
                            "reference_line": i,
                            "kind": kind,
                            "jaccard": jac,
                            "coverage": cov,
                        }
                    )
                if i % 50000 == 0:
                    print(split, i, len(matches), flush=True)
        if hashed.hexdigest() != expected:
            raise ValueError(f"Unexpected LLMTrace checksum for {split}")
        stats["splits"][split] = {"counts": dict(cnt), "sha256": expected}
        print(split, cnt, flush=True)
    fields = [
        "target",
        "id",
        "label",
        "reference_split",
        "reference_label",
        "reference_topic",
        "reference_line",
        "kind",
        "jaccard",
        "coverage",
    ]
    out = pd.DataFrame(matches, columns=fields)
    stats["matches"] = (
        out.groupby(["target", "kind"]).id.nunique().unstack().fillna(0).to_dict()
    )
    stem = Path("dataset") / ("trace" if final else "trace_sources")
    stem.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".json").write_text(
        json.dumps(stats, indent=2, sort_keys=True) + "\n"
    )
    print(stats["matches"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--final",
        action="store_true",
        help="Use exported processed passages instead of source windows",
    )
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    if not a.offline:
        fetch_all()
    verify(a.final)
