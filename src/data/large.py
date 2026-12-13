"""Optional out-of-distribution test on 400 additional domains with Qwen3-32B."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

from src.data.assemble import (
    accepted,
    final_filter,
    load,
    read_outputs,
    store,
    to_records,
    validate,
)
from src.data.prepare import (
    TARGETS,
    Duplicates,
    canon,
    clean,
    digest,
    dump_lines,
    group_for,
    language_ok,
    make_passage,
    stream_rows,
    valid_source,
)
from src.data.sources import ROOT, SEED
from src.generation.prompts import MODELS, MODES, job_for

MODEL = "Qwen/Qwen3-32B"


def prepare(public_path):
    known = list(load(ROOT / "originals.jsonl"))
    seen = Duplicates()
    domains = {r["domain"] for r in known}
    urls = set()
    for r in pd.read_parquet(public_path, columns=["url", "text"]).itertuples():
        urls.add(canon(r.url))
        seen.add(r.text)
    for r in known:
        seen.add(r["human"])
    rng = random.Random(SEED + 32)
    new = []
    for lang in ("ru", "en"):
        quotas = [
            (mode, target) for mode in MODES for target in TARGETS for _ in range(10)
        ]
        rng.shuffle(quotas)
        pool = list(stream_rows(lang))
        rng.shuffle(pool)
        for row in pool:
            if not quotas:
                break
            if row["date"][:4] >= "2022" or row["language_score"] < 0.8:
                continue
            url = row["url"]
            try:
                domain, split = group_for(url)
                key = canon(url)
            except ValueError:
                continue
            if split != "test" or key in urls or domain in domains:
                continue
            text = clean(row["text"])[:3900]
            if len(text) < 500 or not valid_source(text, lang):
                continue
            for i in range(len(quotas) - 1, -1, -1):
                mode, target = quotas[i]
                extra = (
                    300
                    if mode == "continue"
                    else int(0.45 * target)
                    if mode == "summary"
                    else 0
                )
                if len(text) >= (target + extra) * 0.91:
                    break
            else:
                continue
            human, context = make_passage(text, mode, target)
            if (
                len(human) < 360
                or len(context) < 12
                or not language_ok(human, lang)
                or not seen.add(human)
            ):
                continue
            domains.add(domain)
            quotas.pop(i)
            source_id = row["id"]
            new.append(
                {
                    "id": digest(source_id + ":qwen32"),
                    "group_id": digest(source_id),
                    "source_id": source_id,
                    "url": url,
                    "domain": domain,
                    "lang": lang,
                    "split": "test",
                    "model": "qwen",
                    "mode": mode,
                    "human": human,
                    "context": context,
                    "target": len(human),
                    "dump": row["dump"],
                    "date": row["date"],
                    "row_group": row["row_group"],
                    "code": "",
                }
            )
        if quotas:
            raise RuntimeError(f"{lang} still missing {len(quotas)} tasks")
    rng.shuffle(new)
    dump_lines(ROOT / "large_sources.jsonl", new)
    dump_lines(ROOT / "large.jsonl", map(job_for, new))
    print(len(new), "additional held-out domains")


def export(folder, destination):
    raw = list(load(ROOT / "large_sources.jsonl"))
    valid, failed, counts = accepted(raw, read_outputs(folder))
    valid = final_filter(valid, failed, counts)
    print(counts)
    if any(issue == "missing" for _, issue in failed):
        raise SystemExit("Generation incomplete")
    df = pd.DataFrame(to_records(valid)).drop(columns=["attack", "parent_id"])
    df["generator"] = df.generator.replace({MODELS["qwen"]: MODEL})
    df["pair_generator"] = MODEL
    validate(df)
    if set(df.domain) & {r["domain"] for r in load(ROOT / "originals.jsonl")}:
        raise ValueError("Benchmark domain overlap")
    store(df, destination)
    print(df.groupby(["lang", "mode", "label"]).size().unstack())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prepare", "export"])
    p.add_argument("--public", type=Path, default=Path("data/public/public.parquet"))
    p.add_argument("--pred-dir", type=Path, default=ROOT / "large")
    p.add_argument("--destination", type=Path, default=Path("dataset/qwen32.parquet"))
    args = p.parse_args()
    if args.stage == "prepare":
        prepare(args.public)
    else:
        export(args.pred_dir, args.destination)
