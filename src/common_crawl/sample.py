"""Draw two non-interchangeable samples: all domains and domain-specific pages."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .download import CONFIG, ROOT, n_archives, rank
from .extract import MODEL, PARTS, clean_text, content_key, url_fields

META = ["id", "lang", "length", "year", "domain", "url_hash", "text_hash"]


def exclude_sources(df, reference):
    keys = {content_key(text) for text in reference.text}
    keys.update(content_key(clean_text(text)) for text in reference.text)
    urls = {url_fields(url)[1] for url in reference.url}
    return df.loc[~df.url_hash.isin(urls) & ~df.text_hash.isin(keys)].copy()


def deduplicate(df):
    return (
        df.sort_values("id")
        .drop_duplicates(["year", "url_hash"])
        .drop_duplicates(["year", "text_hash"])
    )


def draw(df, cfg):
    """Select the top domains before scoring. Each view is a sample on its own."""
    counts = df.groupby(["lang", "domain"]).size().rename("n_pool").reset_index()
    ranked = counts.sort_values(
        ["lang", "n_pool", "domain"], ascending=[True, False, True]
    )
    top = ranked.groupby("lang").head(cfg["domains_per_lang"])
    selected = df.assign(order=df.id.map(lambda v: rank(cfg["seed"], v))).sort_values(
        "order"
    )
    random = selected.groupby(["year", "lang"]).head(cfg["docs_per_year_lang"])
    eligible = selected.merge(
        top[["lang", "domain"]], on=["lang", "domain"], how="inner"
    )
    by_site = eligible.groupby(["year", "lang", "domain"]).head(cfg["docs_per_domain"])
    selected["annual"] = selected.id.isin(random.id)
    selected["site"] = selected.id.isin(by_site.id)
    chosen = selected.loc[selected.annual | selected.site].drop(columns="order")
    return chosen, top


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument(
        "--public", type=Path, default=Path("data/public/public.parquet")
    )
    parser.add_argument("--pairs", type=Path, default=Path("dataset/pairs.parquet"))
    parser.add_argument(
        "--defer-pairs",
        action="store_true",
        help="Preliminary draw before training corpus exists",
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    stems = [f"{c}_{i:02d}" for c in cfg["crawls"] for i in range(n_archives(c, cfg))]
    parts = [PARTS / f"{stem}.parquet" for stem in stems]
    logs = [
        dict(archive=stem, **json.loads((PARTS / f"{stem}.json").read_text()))
        for stem in stems
    ]
    frame = pd.concat(
        [pd.read_parquet(p, columns=META).assign(archive=p.stem) for p in parts],
        ignore_index=True,
    )
    stats = {
        "eligible": len(frame),
        "lid_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
    }
    for key, path in [("public", args.public), ("pairs", args.pairs)]:
        if key == "pairs" and args.defer_pairs:
            continue
        reference = pd.read_parquet(path, columns=["text", "url"])
        n = len(frame)
        frame = exclude_sources(frame, reference)
        stats[f"excluded_{key}"] = n - len(frame)
    frame = deduplicate(frame)
    stats["after_dedup"] = len(frame)
    selected, top = draw(frame, cfg)
    if selected.id.duplicated().any():
        raise ValueError("Nonunique WARC record identifier")
    ids = set(selected.id)
    texts = []
    for part in parts:
        d = pd.read_parquet(part, columns=["id", "text"])
        texts.append(d.loc[d.id.isin(ids)])
    out = selected.merge(pd.concat(texts), on="id", how="left", validate="one_to_one")
    assert out.text.notna().all()
    out.to_parquet(ROOT / "documents.parquet", compression="zstd", index=False)
    dest = Path("results")
    dest.mkdir(exist_ok=True)
    top.to_csv(dest / "cc_domains.csv", index=False)
    pd.DataFrame(logs).to_csv(dest / "cc_archives.csv", index=False)
    counts = frame.groupby(["year", "lang"]).size().rename("n_pool").to_frame()
    counts["n_annual"] = out[out.annual].groupby(["year", "lang"]).size()
    counts["n_domain"] = out[out.site].groupby(["year", "lang"]).size()
    counts["n_unique"] = out.groupby(["year", "lang"]).size()
    counts.fillna(0).astype(int).to_csv(dest / "cc_counts.csv")
    stats.update(
        documents=len(out), annual=int(out.annual.sum()), site=int(out.site.sum())
    )
    stats["id_digest"] = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    (dest / "cc_sample.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)
    print(counts)


if __name__ == "__main__":
    main()
