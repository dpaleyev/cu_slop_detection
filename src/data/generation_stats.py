"""Summarise the actual attempts and post-generation exclusions without embedding source passages."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from src.data.assemble import (
    accepted,
    final_filter,
    fingerprint,
    load,
    read_outputs,
    retry_job,
)
from src.data.sources import ROOT
from src.generation.prompts import MODELS, job_for


def tally(failed):
    return dict(Counter(reason for _, reason in failed))


def summarize(rows, outputs):
    valid, failed, _ = accepted(rows, outputs)
    retried = {
        r["id"]
        for r, reason in failed
        if reason != "missing" and fingerprint(retry_job(r, 1)) in outputs
    }
    final, unresolved, counts = accepted(rows, outputs, max_retry=1)
    post = []
    final = final_filter(final, post, counts)
    predictions = [outputs[fingerprint(job_for(r))] for r in rows]
    predictions.extend(
        outputs[fingerprint(retry_job(r, 1))] for r in rows if r["id"] in retried
    )
    if len(final) + len(post) + len(unresolved) != len(rows):
        raise ValueError("Broken generation accounting")
    return {
        "requested": len(rows),
        "accepted_first": len(valid),
        "failed_first": tally(failed),
        "retried": len(retried),
        "recovered": sum(n == 1 for _, _, _, n in final)
        + sum(r["id"] in retried for r, _ in post),
        "failed_retry": tally(
            [(r, reason) for r, reason in unresolved if r["id"] in retried]
        ),
        "failed_without_retry": tally(
            [(r, reason) for r, reason in unresolved if r["id"] not in retried]
        ),
        "excluded_after_matching": tally(post),
        "retained": len(final),
        "retained_by_mode": dict(Counter(r["mode"] for r, _, _, _ in final)),
        "stop_reasons": dict(Counter(r["reason"] for r in predictions)),
        "output_tokens": sum(p["n_tokens"] for p in predictions),
        "engine_versions": sorted({p["vllm"] for p in predictions}),
    }


def main():
    rows = list(load(ROOT / "originals.jsonl")) + list(load(ROOT / "transforms.jsonl"))
    outputs = read_outputs(ROOT / "pred")
    report = {}
    for model in MODELS:
        report[model] = summarize([r for r in rows if r["model"] == model], outputs)
        print(model, report[model], flush=True)
    if (ROOT / "large").is_dir():
        report["large"] = summarize(
            list(load(ROOT / "large_sources.jsonl")), read_outputs(ROOT / "large")
        )
        print("large", report["large"], flush=True)
    report["jobs_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [ROOT / "jobs.jsonl", ROOT / "attacks.jsonl", ROOT / "large.jsonl"]
    }
    Path("dataset/generation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
