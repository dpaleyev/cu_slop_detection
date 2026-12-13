"""Read complete WET gzip members, remove repetitive navigation, and detect language."""

import argparse
import hashlib
import json
import re
import unicodedata
import zlib
from collections import Counter
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import fasttext
import pandas as pd
import requests
import tldextract

from .download import CACHE, CONFIG, ROOT

MODEL = ROOT / "lid.176.bin"
MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
PARTS = ROOT / "parts"
SUFFIXES = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
SPACE = re.compile(r"\s+")


def load_lid():
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    if not MODEL.exists():
        part = MODEL.with_suffix(".partial")
        with requests.get(MODEL_URL, stream=True, timeout=(15, 120)) as r:
            r.raise_for_status()
            with part.open("wb") as stream:
                for chunk in r.iter_content(2**20):
                    stream.write(chunk)
        part.replace(MODEL)
    if (
        hashlib.sha256(MODEL.read_bytes()).hexdigest()
        != "7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e"
    ):
        raise ValueError(f"Unexpected language model checksum in {MODEL}")
    return fasttext.load_model(str(MODEL))


def wet_records(data):
    """Find a member boundary in a byte range. Ignore incomplete edge records."""
    pos, view = 0, memoryview(data)
    while True:
        start = data.find(b"\x1f\x8b\x08", pos)
        if start < 0:
            return
        z = zlib.decompressobj(31)
        chunks, pos = [], start
        try:
            while not z.eof and pos < len(data):
                block = view[pos : pos + 8192]
                chunks.append(z.decompress(block))
                pos += len(block) - len(z.unused_data)
        except zlib.error:
            # Chance occurrence of the gzip magic number in a compressed payload.
            pos = start + 1
            continue
        if not z.eof:
            return
        header, _, payload = b"".join(chunks).partition(b"\r\n\r\n")
        fields = {}
        for line in header.decode("utf-8", "replace").splitlines()[1:]:
            name, _, value = line.partition(":")
            fields[name.lower()] = value.strip()
        if fields.get("warc-type") == "conversion":
            yield (
                fields,
                payload[: int(fields["content-length"])].decode("utf-8", "replace"),
            )


def clean_text(text):
    """Keep distinct prose lines, removing terse menus and link-only lines."""
    seen, lines = set(), []
    for line in text.splitlines():
        line = SPACE.sub(" ", line).strip()
        if len(line) < 40 or line in seen or line.startswith(("http://", "https://")):
            continue
        seen.add(line)
        lines.append(line)
    return "\n".join(lines)


def digest(text):
    return hashlib.blake2b(text.encode(), digest_size=16).hexdigest()


def content_key(text):
    return digest(
        SPACE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()
    )


@lru_cache(maxsize=65536)
def registered_domain(host):
    return SUFFIXES(host).top_domain_under_public_suffix.lower()


def url_fields(url):
    try:
        split = urlsplit(str(url))
        host = (split.hostname or "").lower().removeprefix("www.")
        domain = registered_domain(host)
        key = digest(host + split.path.rstrip("/") + "?" + split.query)
        return domain, key
    except ValueError:
        return "", ""


def identify(batch, model, cfg, stats):
    labels, scores = model.predict(
        [row["text"][:1500].replace("\n", " ") for row in batch], k=1
    )
    for row, label, score in zip(batch, labels, scores):
        language = label[0].removeprefix("__label__")
        if language not in {"ru", "en"} or score[0] < cfg["language_confidence"]:
            continue
        domain, url_key = url_fields(row.pop("url"))
        if not domain:
            continue
        stats[language] += 1
        text = row["text"]
        row.update(
            domain=domain,
            url_hash=url_key,
            text_hash=content_key(text),
            length=len(text),
            lang=language,
        )
        yield row


def extract(info, cfg, model):
    stats = Counter()
    batch, rows = [], []
    for piece in info["pieces"]:
        data = (CACHE / piece["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != piece["sha256"]:
            raise ValueError(f"WET checksum mismatch for {piece['file']}")
        for fields, raw in wet_records(data):
            stats["conversion"] += 1
            text = clean_text(raw)
            if len(text) < cfg["min_chars"]:
                continue
            stats["prose"] += 1
            year = int(fields["warc-date"][:4])
            if year != int(info["crawl"][:4]):
                raise ValueError(f"Unexpected date for {info['path']}")
            batch.append(
                {
                    "id": "cc_" + digest(fields["warc-record-id"]),
                    "text": text,
                    "year": year,
                    "url": fields.get("warc-target-uri", ""),
                }
            )
            if len(batch) == 128:
                rows.extend(identify(batch, model, cfg, stats))
                batch.clear()
    if batch:
        rows.extend(identify(batch, model, cfg, stats))
    if not rows:
        raise ValueError(f"No valid documents in {info['path']}")
    return pd.DataFrame(rows), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    model = load_lid()
    PARTS.mkdir(parents=True, exist_ok=True)
    for source in sorted(CACHE.glob("20*.json")):
        dest, statfile = PARTS / f"{source.stem}.parquet", PARTS / source.name
        if dest.exists() and statfile.exists() and not args.refresh:
            continue
        df, stats = extract(json.loads(source.read_text()), cfg, model)
        df.to_parquet(dest, compression="zstd", index=False)
        statfile.write_text(json.dumps(stats) + "\n")
        print(source.stem, dict(stats), flush=True)


if __name__ == "__main__":
    main()
