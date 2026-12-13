"""Fetch bounded row groups from pinned public datasets, caching each independently."""

from __future__ import annotations

import hashlib
import io
import json
import random
import struct
import subprocess
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path("data/corpus")
SEED = 81173
DATASETS = {
    "en": (
        "HuggingFaceFW/fineweb",
        "9bb295ddab0e05d785b879661af7260fed5140fc",
        "data/CC-MAIN-2021-43/000_00003.parquet",
        2148795402,
    ),
    "ru": (
        "HuggingFaceFW/fineweb-2",
        "af9c13333eb981300149d5ca60a8e9d659b276b9",
        "data/rus_Cyrl/train/000_00003.parquet",
        4838241289,
    ),
    **{
        f"science-{lang}": (
            "mlsa-iai-msu-lab/ru_sci_bench",
            "9401420f018a5cb7767c0263141ed6c8863f433b",
            f"data/{lang}-00000-of-00001.parquet",
            size,
        )
        for lang, size in [("en", 97303717), ("ru", 149013239)]
    },
}
SE_REV = "5ec3aa2e65b7c61b7c18f1ff18ccbc4d3279a23c"
SITES = {
    "qa-ru": "rus.stackexchange.com",
    "qa-en": "english.stackexchange.com",
    "code-ru": "ru.stackoverflow.com",
    "code-en": "stackoverflow.com",
    "forum-ru": "ru.meta.stackoverflow.com",
    "forum-en": "meta.stackexchange.com",
}


def get_range(url, start, end, cache, *, partial_ok=False):
    if cache.exists():
        return cache.read_bytes()
    cache.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        p = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "15",
                "--max-time",
                "100",
                "--range",
                f"{start}-{end - 1}",
                "--max-filesize",
                str(max(end - start, 65536)),
                url,
            ],
            capture_output=True,
            check=False,
        )
        if p.returncode == 0 and (
            len(p.stdout) == end - start or (partial_ok and p.stdout)
        ):
            temp = cache.with_suffix(".partial")
            temp.write_bytes(p.stdout)
            temp.replace(cache)
            return p.stdout
        time.sleep(2**attempt)
    raise RuntimeError(
        f"{url} bytes {start}:{end} returned {len(p.stdout)} {p.stderr[:220]!r}"
    )


class Block(io.RawIOBase):
    """Expose the downloaded range at original offsets used by Parquet metadata."""

    def __init__(self, data, start, size):
        self.data, self.start, self.size, self.pos = data, start, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        return self.pos

    def read(self, n=-1):
        beg = self.pos - self.start
        if n < 0:
            n = self.size - self.pos
        if beg < 0 or beg + n > len(self.data):
            raise OSError(f"read outside downloaded row group {beg=} {n=}")
        self.pos += n
        return self.data[beg : beg + n]


def parquet_source(key, count=16):
    repo, rev, path, size = DATASETS[key]
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
    cache = ROOT / "sources" / key
    footer = get_range(url, size - 8 * 1024**2, size, cache / "footer.bin")
    n = struct.unpack("<I", footer[-8:-4])[0]
    if footer[-4:] != b"PAR1" or n + 8 > len(footer):
        raise ValueError(f"Bad footer size in {key}: {n}")
    meta = pq.read_metadata(io.BytesIO(b"PAR1" + footer[-n - 8 :]))
    science = key.startswith("science-")
    candidates = []
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        if not science:
            d = group.column(meta.schema.names.index("date")).statistics
            if not d or str(d.max) >= "2022":
                continue
        candidates.append(i)
    rng = random.Random(f"{SEED}:{key}")
    rng.shuffle(candidates)
    chosen = candidates[: 1 if science else count]
    if not chosen:
        raise ValueError(f"No eligible groups for {key}")

    def fetch_group(i):
        rg = meta.row_group(i)
        spans = []
        for j in range(rg.num_columns):
            c = rg.column(j)
            offset = c.dictionary_page_offset or c.data_page_offset
            spans.append((offset, offset + c.total_compressed_size))
        a = min(x for x, _ in spans)
        b = max(y for _, y in spans)
        data = get_range(url, a, b, cache / f"{i}.bin")
        file = pq.ParquetFile(Block(data, a, size), metadata=meta)
        columns = (
            ["paper_id", "title", "abstract"]
            if science
            else ["id", "url", "text", "dump", "date", "language_score"]
        )
        rows = file.read_row_group(i, columns=columns, use_threads=False)
        out = cache / f"{i}.parquet"
        pq.write_table(rows, out, compression="zstd")
        return {
            "group": i,
            "n": len(rows),
            "sha256": hashlib.sha256(data).hexdigest(),
            "start": a,
            "end": b,
            "path": str(out),
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        groups = list(pool.map(fetch_group, chosen))
    info = {"key": key, "repo": repo, "revision": rev, "file": path, "groups": groups}
    (cache / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        f"{key}: {sum(r['n'] for r in groups):,} rows in {len(groups)} groups",
        flush=True,
    )


def exchange_source(key):
    site = SITES[key]
    url = f"https://huggingface.co/datasets/common-pile/stackexchange/resolve/{SE_REV}/{site}/documents/00000_se.jsonl.gz"
    directory = ROOT / "sources" / key
    data = get_range(url, 0, 3 * 1024**2, directory / "head.gz", partial_ok=True)
    lines = zlib.decompressobj(31).decompress(data).splitlines()[:-1]
    metadata = {
        "key": key,
        "url": url,
        "sha256": hashlib.sha256(data).hexdigest(),
        "n": len(lines),
    }
    (directory / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (directory / "threads.jsonl").open("wb") as out:
        for line in lines:
            out.write(line + b"\n")
    print(f"{key}: {len(lines)} threads", flush=True)


def fetch_all(keys, count):
    def fetch(key):
        if key in DATASETS:
            parquet_source(key, count)
        else:
            exchange_source(key)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, keys))
    frozen = Path("dataset/sources.json")
    if frozen.is_file() and count == 16:
        expected = json.loads(frozen.read_text())
        for key in keys:
            actual = json.loads((ROOT / "sources" / key / "manifest.json").read_text())
            if actual != expected[key]:
                raise ValueError(f"{key}: source byte ranges differ from {frozen}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--sources", nargs="+", default=list(DATASETS) + list(SITES))
    opts = parser.parse_args()
    fetch_all(opts.sources, opts.groups)
