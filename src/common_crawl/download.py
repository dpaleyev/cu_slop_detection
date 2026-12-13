"""Reproducible, bounded WET sampling without downloading entire crawls."""

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import time
from pathlib import Path

import requests

BASE = "https://data.commoncrawl.org/"
ROOT = Path("data/cc")
CACHE = ROOT / "cache"
CONFIG = Path("configs/cc.json")


def rank(seed, item):
    return hashlib.sha256(f"{seed}:{item}".encode()).hexdigest()


def request(path, interval=None):
    """Retry transient archive errors, verifying that Range was honoured."""
    headers = {
        "User-Agent": "web-text-detection/0.1 (Common Crawl research)",
        "Accept-Encoding": "identity",
    }
    if interval:
        start, stop = interval
        headers["Range"] = f"bytes={start}-{stop - 1}"
    for attempt in range(10):
        try:
            with requests.get(
                BASE + path, headers=headers, stream=True, timeout=(15, 75)
            ) as r:
                r.raise_for_status()
                if not interval:
                    return r.content
                if r.status_code != 206:
                    raise ValueError(f"server ignored range for {path}")
                bounds, n_bytes = r.headers["Content-Range"].split("/")
                if (
                    bounds != f"bytes {start}-{stop - 1}"
                    or len(r.content) != stop - start
                ):
                    raise OSError(f"incomplete range {path}")
                return r.content, int(n_bytes)
        except (requests.RequestException, OSError) as exc:
            if attempt == 9:
                raise
            print(f"retry {attempt + 1}: {exc}", flush=True)
            time.sleep(min(2**attempt, 60))


def n_archives(crawl, cfg):
    return cfg["archives_per_year"] + cfg.get("extra_archives", {}).get(crawl, 0)


def select(crawl, cfg):
    manifest = f"crawl-data/CC-MAIN-{crawl}/wet.paths.gz"
    paths = gzip.decompress(request(manifest)).decode().splitlines()
    chosen, segments = [], set()
    for path in sorted(paths, key=lambda x: rank(cfg["seed"], x)):
        segment = path.split("/")[3]
        if segment in segments:
            continue
        segments.add(segment)
        chosen.append(path)
        if len(chosen) == n_archives(crawl, cfg):
            return chosen
    raise ValueError(f"Too few segments for {crawl}")


def intervals(total, path, seed, fraction):
    """Wrap a single random window around EOF so the end is not undersampled."""
    start = int(rank(seed, "offset/" + path), 16) % total
    stop = start + round(fraction * total)
    yield start, min(stop, total)
    if stop > total:
        yield 0, stop - total


def download(job):
    crawl, i, path, cfg = job
    stem = f"{crawl}_{i:02d}"
    out = CACHE / f"{stem}.json"
    if out.exists():
        info = json.loads(out.read_text())
        if (info["path"], info["fraction"], info["seed"]) != (
            path,
            cfg["window_fraction"],
            cfg["seed"],
        ):
            raise ValueError(f"Cache configuration mismatch in {out}")
        if all(
            (CACHE / piece["file"]).exists()
            and hashlib.sha256((CACHE / piece["file"]).read_bytes()).hexdigest()
            == piece["sha256"]
            for piece in info["pieces"]
        ):
            return info
    _, size = request(path, (0, 64))
    pieces = []
    for j, (lo, hi) in enumerate(
        intervals(size, path, cfg["seed"], cfg["window_fraction"])
    ):
        payload, _ = request(path, (lo, hi))
        name = f"{stem}_{j}.bin"
        (CACHE / name).write_bytes(payload)
        pieces.append(
            {
                "file": name,
                "start": lo,
                "stop": hi,
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    info = {
        "crawl": crawl,
        "path": path,
        "size": size,
        "seed": cfg["seed"],
        "fraction": cfg["window_fraction"],
        "pieces": pieces,
    }
    out.write_text(json.dumps(info, indent=2) + "\n")
    print(f"{stem}: {sum(p['stop'] - p['start'] for p in pieces):,} bytes", flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    CACHE.mkdir(parents=True, exist_ok=True)
    selection = CACHE / "selection.json"
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        chosen = json.loads(selection.read_text()) if selection.exists() else {}
        selection_keys = ("crawls", "seed", "archives_per_year", "extra_archives")
        if any(chosen.get("config", {}).get(k) != cfg.get(k) for k in selection_keys):
            lists = list(pool.map(lambda crawl: select(crawl, cfg), cfg["crawls"]))
            chosen = {"config": cfg, "paths": dict(zip(cfg["crawls"], lists))}
            selection.write_text(json.dumps(chosen, indent=2) + "\n")
        jobs = sorted(
            [
                (c, i, path, cfg)
                for c, paths in chosen["paths"].items()
                for i, path in enumerate(paths)
            ],
            key=lambda job: job[1],
        )
        results = list(pool.map(download, jobs))
    Path("results").mkdir(exist_ok=True)
    manifest = Path("results/cc_manifest.json")
    if manifest.exists() and json.loads(manifest.read_text()) != results:
        raise ValueError(
            f"Data have changed compared to the frozen manifest in {manifest}"
        )
    if not manifest.exists():
        manifest.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
