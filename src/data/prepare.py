"""Select matched human passages before any language model is run."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow.parquet as pq
import tldextract
from xxhash import xxh64_intdigest

from src.data.sources import ROOT, SEED, SITES
from src.generation.prompts import MODELS, MODES, OOD, job_for

EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
PII = re.compile(r"[\w.-]+@[\w.-]+\.\w{2,}|(?<!\d)(?:\+?\d[- ()]?){10,15}(?!\d)")
CODE = re.compile(
    r"(?m)^\s*(?:#(?:include|define|!/)|(?:var|int|import|public|private|function|console\.|def|class|select|if|for|return|include|void)\b|[\w.$:/<>]+\s*=(?!=)|\w+\(.*\)[;{]|[\w.]+.*[;{}]\s*$)",
    re.IGNORECASE,
)
SENT_END = re.compile(r"(?<=[.!?…])\s+|\n+")
TARGETS = (620, 1040, 1430, 1790, 2200)
SPLIT_COUNTS = {"train": 210, "val": 45, "test": 45}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def clean(text):
    text = (
        unicodedata.normalize("NFKC", text).replace("\u200b", "").replace("\ufeff", "")
    )
    return "\n".join(
        " ".join(t.split()) for t in text.splitlines() if t.strip()
    ).strip()


def language_ok(text, lang):
    ru = len(re.findall("[а-яёА-ЯЁ]", text))
    en = len(re.findall("[a-zA-Z]", text))
    return (ru if lang == "ru" else en) > max(45, 0.60 * (ru + en))


def canon(url):
    u = urlsplit(url)
    return (u.hostname or "").lower().removeprefix("www.") + u.path.rstrip("/")


def group_for(url):
    domain = (
        EXTRACT(url).top_domain_under_public_suffix
        or urlsplit(url).hostname
        or canon(url)
    )
    h = int(digest(domain + str(SEED))[:8], 16) % 100
    return domain, "train" if h < 70 else "val" if h < 85 else "test"


def shingles(text):
    words = re.findall(r"\w+", text.casefold())
    return {
        xxh64_intdigest(" ".join(words[i : i + 5]).encode())
        for i in range(len(words) - 4)
    }


class Duplicates:
    """Exact Jaccard check on 5-word shingles after deterministic prefix filtering."""

    def __init__(self, threshold=0.8):
        self.threshold = threshold
        self.docs = []
        self.postings = defaultdict(list)

    def add(self, text):
        s = shingles(text)
        if not s:
            return False
        pref = sorted(s)[: len(s) - math.ceil(self.threshold * len(s)) + 1]
        candidates = {i for h in pref for i in self.postings.get(h, ())}
        for i in candidates:
            t = self.docs[i]
            if min(len(s), len(t)) < self.threshold * max(len(s), len(t)):
                continue
            if len(s.intersection(t)) * (1 + self.threshold) >= self.threshold * (
                len(s) + len(t)
            ):
                return False
        for h in pref:
            self.postings[h].append(len(self.docs))
        self.docs.append(s)
        return True


def cut(text, n):
    if len(text) <= n:
        return text.strip()
    ends = [
        m.start() for m in SENT_END.finditer(text[: n + 1]) if m.start() >= 0.76 * n
    ]
    return text[: ends[-1]].strip() if ends else text[:n].rsplit(" ", 1)[0].strip()


def make_passage(text, mode, target):
    if mode == "continue":
        prefix = cut(text, 300)
        tail = text[len(prefix) :].strip()
        human = cut(tail, target)
        context = prefix
    elif mode == "summary":
        context = cut(text, min(3200, int(target * 1.9)))
        human = cut(text, min(target, int(len(context) * 0.68)))
    elif mode == "topic":
        human = cut(text, target)
        context = re.split(r"\n|(?<=[.!?])\s+", text, maxsplit=1)[0]
        if len(context) < 20:
            context = " ".join(text.split()[:14])
        context = cut(context, 145)
    else:
        human = cut(text, target)
        context = human
    return human, context


def stream_rows(key):
    source_dir = ROOT / "sources" / key
    info = json.loads((source_dir / "manifest.json").read_text())
    for item in info["groups"]:
        for row in pq.read_table(item["path"]).to_pylist():
            row["row_group"] = item["group"]
            yield row


def valid_source(text, lang):
    return (
        language_ok(text, lang)
        and not PII.search(text)
        and len(re.findall(r"https?://|www\.", text)) <= 2
        and sum(c.isalpha() for c in text) >= len(text) * 0.56
        and max(map(len, text.split()), default=0) < 120
    )


def records(public_path, per_cell=300, per_ood=60):
    matches = Duplicates()
    urls, titles = set(), set()
    for r in pq.read_table(public_path, columns=["url", "text"]).to_pylist():
        urls.add(canon(r["url"]))
        matches.add(r["text"])
    rng = random.Random(SEED)
    for lang in ("ru", "en"):
        quotas = {s: [] for s in SPLIT_COUNTS}
        nval = round(per_cell * 0.15)
        for split, n in [("train", per_cell - 2 * nval), ("val", nval), ("test", nval)]:
            for model in MODELS:
                for mode in MODES:
                    for j in range(n):
                        quotas[split].append((model, mode, TARGETS[j % len(TARGETS)]))
            rng.shuffle(quotas[split])
        rows = list(stream_rows(lang))
        rng.shuffle(rows)
        counts = Counter()
        for row in rows:
            if not any(quotas.values()):
                break
            if row["date"][:4] >= "2022" or row["language_score"] < 0.8:
                continue
            url = row["url"]
            try:
                domain, split = group_for(url)
                key = canon(url)
            except ValueError:
                continue
            if not quotas[split] or key in urls or counts[domain] >= 3:
                continue
            text = clean(row["text"])[:3900]
            title = " ".join(re.findall(r"\w+", text.casefold())[:8])
            if len(text) < 500 or title in titles or not valid_source(text, lang):
                continue
            for index in range(len(quotas[split]) - 1, -1, -1):
                model, mode, target = quotas[split][index]
                needed = target + (
                    300
                    if mode == "continue"
                    else int(0.45 * target)
                    if mode == "summary"
                    else 0
                )
                if len(text) >= needed * 0.91:
                    break
            else:
                continue
            human, context = make_passage(text, mode, target)
            if len(human) < 360 or len(context) < 12 or not language_ok(human, lang):
                continue
            if not matches.add(human):
                continue
            urls.add(key)
            titles.add(title)
            counts[domain] += 1
            quotas[split].pop(index)
            source_id = row["id"]
            yield {
                "id": digest(source_id + ":llm"),
                "group_id": digest(source_id),
                "source_id": source_id,
                "url": url,
                "domain": domain,
                "lang": lang,
                "split": split,
                "model": model,
                "mode": mode,
                "human": human,
                "context": context,
                "target": len(human),
                "dump": row["dump"],
                "date": row["date"],
                "row_group": row["row_group"],
                "code": "",
            }
        if any(quotas.values()):
            raise ValueError(
                f"Increase --groups for {lang}; unmatched quotas: {[(k, len(v)) for k, v in quotas.items()]}"
            )
        print(
            lang,
            "web pages",
            sum(counts.values()),
            "unique domains",
            len(counts),
            flush=True,
        )
    for mode in OOD:
        for lang in ("ru", "en"):
            key = f"{mode}-{lang}"
            if mode == "science":
                rows = list(stream_rows(key))
            else:
                path = ROOT / "sources" / key / "threads.jsonl"
                rows = [json.loads(line) for line in path.open()]
            rng.shuffle(rows)
            count = 0
            for row in rows:
                code = ""
                if mode == "science":
                    source_id = f"ru_sci_bench:{lang}:{row['paper_id']}"
                    url = f"https://huggingface.co/datasets/mlsa-iai-msu-lab/ru_sci_bench#{lang}-{row['paper_id']}"
                    text = clean(row["abstract"] or "")
                    rights = {"license": "MIT"}
                else:
                    if not row.get("created") or row["created"][:4] >= "2022":
                        continue
                    source_id = f"{SITES[key]}:{row['id']}"
                    url = row["metadata"]["url"]
                    rights = row["metadata"]
                    text = row["text"]
                    if mode == "code":
                        m = CODE.search(text)
                        if not m or not 200 <= m.start() <= 1800:
                            continue
                        code = text[m.start() :].strip().split("\n\n")[0][:600].strip()
                        if (
                            len(code) < 20
                            or PII.search(code)
                            or not re.search("[={};()#]", code)
                        ):
                            continue
                        text = text[: m.start()]
                    elif CODE.search(text[:1000]):
                        continue
                    text = clean(text)
                human = cut(text, 1600)
                if (
                    len(human) < 200
                    or not valid_source(human, lang)
                    or not matches.add(human)
                ):
                    continue
                model = tuple(MODELS)[count % 3]
                yield {
                    "id": digest(source_id + ":llm"),
                    "group_id": digest(source_id),
                    "source_id": source_id,
                    "url": url,
                    "domain": key,
                    "lang": lang,
                    "split": "test",
                    "model": model,
                    "mode": mode,
                    "human": human,
                    "context": human,
                    "target": len(human),
                    "code": code,
                    "rights": rights,
                    "date": row.get("created", ""),
                    "dump": key,
                    "row_group": row.get("row_group"),
                }
                count += 1
                if count == per_ood:
                    break
            if count != per_ood:
                raise ValueError(f"{key}: {count}/{per_ood} pairs")
            print(key, count, flush=True)


def dump_lines(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    with temp.open("w", encoding="utf-8") as out:
        for item in items:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
    temp.replace(path)


def prepare(public_path, per_cell, per_ood):
    rows = list(records(public_path, per_cell, per_ood))
    random.Random(SEED).shuffle(rows)
    dump_lines(ROOT / "originals.jsonl", rows)
    dump_lines(ROOT / "jobs.jsonl", map(job_for, rows))
    print(len(rows), "requests", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--public", type=Path, default=Path("data/public/public.parquet")
    )
    parser.add_argument("--per-cell", type=int, default=300)
    parser.add_argument("--per-ood", type=int, default=60)
    args = parser.parse_args()
    prepare(args.public, args.per_cell, args.per_ood)
