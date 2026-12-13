"""Time the final predictor in fresh processes and validate its CSV contract."""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import PREDICT_BATCH_SIZE


def offline_entrypoint():
    """Run in the prediction subprocess. The socket guard is Python-level only."""
    import resource
    import runpy
    import socket

    attempts = []

    def offline(event, args):
        if event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
            if args[0].family not in (socket.AF_INET, socket.AF_INET6):
                return
        elif event not in (
            "socket.getaddrinfo",
            "socket.gethostbyname",
            "socket.gethostbyaddr",
        ):
            return
        attempts.append(event)
        raise PermissionError(f"Network disabled during prediction: {event}")

    sys.addaudithook(offline)
    stats_path = Path(os.environ["PREDICT_STATS"])
    try:
        runpy.run_path("predict.py", run_name="__main__")
    finally:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats = {
            "network_attempts": attempts,
            "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        }
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            stats.update(
                gpu=torch.cuda.get_device_name(),
                cuda=torch.version.cuda,
                torch=torch.__version__,
                gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            )
        stats_path.write_text(json.dumps(stats))


def check_csv(path, ids):
    results = {}
    with path.open(encoding="utf-8", newline="") as src:
        rows = csv.reader(src)
        if next(rows, []) != ["id", "score", "pred"]:
            raise ValueError(f"{path}: wrong header")
        for doc, score, pred in rows:
            if (
                doc in results
                or pred not in {"0", "1"}
                or not math.isfinite(float(score))
            ):
                raise ValueError(f"{path}: invalid or duplicate prediction for {doc}")
            results[doc] = (float(score), int(pred))
    if set(results) != set(ids) or len(results) != len(ids):
        raise ValueError(f"{path}: id mismatch")
    return results


def compare(first, second):
    return {
        "pred_changes": sum(first[k][1] != second[k][1] for k in first),
        "max_score_delta": max(abs(first[k][0] - second[k][0]) for k in first),
    }


def run_case(name, source, dest, ids, args):
    stats_file = args.bench_dir / f"{name}.stats.json"
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        PREDICT_STATS=str(stats_file),
    )
    # Respect the parent's visibility mask, including numeric or UUID device selectors.
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    command = [
        sys.executable,
        "-c",
        "from scripts.model_acceptance import offline_entrypoint; offline_entrypoint()",
        "--input",
        source,
        "--output",
        dest,
        "--weights-dir",
        args.weights_dir,
        "--batch-size",
        str(args.batch_size),
        "--device",
        args.device,
    ]
    started = time.monotonic()
    subprocess.run(command, env=env, check=True)
    elapsed = time.monotonic() - started
    stats = json.loads(stats_file.read_text())
    stats.update(n=len(ids), seconds=elapsed, csv=str(dest))
    print(name, json.dumps(stats), flush=True)
    return stats, check_csv(dest, ids)


def cases(args):
    import pandas as pd

    public = pd.read_parquet(args.public_dir / "public.parquet", columns=["id", "text"])
    subset = public.sample(n=3000, replace=False, random_state=42)
    sample = args.public_dir / "sample_input.jsonl"
    with sample.open(encoding="utf-8") as src:
        sample_ids = [json.loads(row)["id"] for row in src]
    edge = pd.DataFrame(
        {
            "id": ["0001", "x,y", "рус", "emoji", "long"],
            "text": ["", "a", "Ё\n", "😊", "текст web " * 65_000],
        }
    )
    bench = args.bench_dir
    for path, data in [("public", public), ("subset", subset), ("edge", edge)]:
        data.to_json(
            bench / f"{path}.jsonl", orient="records", force_ascii=False, lines=True
        )
    yield "sample", sample, bench / "sample.csv", sample_ids
    yield "edge", bench / "edge.jsonl", bench / "edge.csv", edge.id
    for run in (1, 2):
        yield (
            f"subset_{run}",
            bench / "subset.jsonl",
            bench / f"subset_{run}.csv",
            subset.id,
        )
    yield (
        "public",
        bench / "public.jsonl",
        args.results_dir / "predictions/final.csv",
        public.id,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public-dir", type=Path, default=Path("data/public"))
    p.add_argument("--bench-dir", type=Path, default=Path("data/bench"))
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--weights-dir", type=Path, default=Path("weights"))
    p.add_argument("--batch-size", type=int, default=PREDICT_BATCH_SIZE)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    args.bench_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    report_file = args.results_dir / "acceptance.json"
    report = {
        "passed": False,
        "runs": {},
        "batch_size": args.batch_size,
        "subset_seed": 42,
        "offline": "HF offline environment and Python socket audit hook",
        "bundle_sha256": hashlib.sha256(
            (args.weights_dir / "model.joblib").read_bytes()
        ).hexdigest(),
    }
    problems = []
    try:
        for name, source, dest, ids in cases(args):
            stats, scores = run_case(name, source, dest, ids, args)
            report["runs"][name] = stats
            if stats["network_attempts"]:
                problems.append(f"Network attempted in {name}")
            if stats["peak_rss_bytes"] > 64 * 1024**3:
                problems.append(f"RAM limit exceeded in {name}")
            if stats.get("gpu_peak_reserved_bytes", 0) > 80 * 1024**3:
                problems.append(f"GPU memory limit exceeded in {name}")
            if name.startswith("subset_") and stats["seconds"] > 1800:
                problems.append(f"Time limit exceeded in {name}")
            if name == "subset_1":
                first = scores
            elif name == "subset_2":
                delta = report["repeatability"] = compare(first, scores)
                if delta["pred_changes"] or delta["max_score_delta"] > 0.001:
                    problems.append("Repeatability check failed")
            elif name == "public":
                # Different batch composition can produce different BF16 roundoff.
                report["subset_vs_full_diagnostic"] = compare(first, scores)
        if problems:
            raise ValueError(", ".join(problems))
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        report_file.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
