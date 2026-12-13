"""Estimate WET prevalence using a frozen classifier and independent calibration."""

import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from .download import CONFIG, ROOT

BIN_FLOORS = np.array([200, 1000, 3000])
BIN_NAMES = ["200-999", "1000-2999", "3000+"]
FIELDS = [
    "year",
    "lang",
    "domain",
    "n_docs",
    "raw_share",
    "corrected_share",
    "ci_low",
    "ci_high",
]


def load_predictions(frame, path):
    preds = pd.read_csv(path, dtype={"id": str}, usecols=["id", "score", "pred"])
    if (
        preds.id.duplicated().any()
        or frame.id.duplicated().any()
        or set(frame.id) != set(preds.id)
    ):
        raise ValueError(
            f"{path}: expected one row for each document, with no extra ids"
        )
    if not np.isfinite(preds.score).all() or not preds.pred.isin([0, 1]).all():
        raise ValueError(f"{path}: expected finite scores and binary predictions")
    return frame.merge(preds, on="id", validate="one_to_one")


def length_bins(lengths):
    return np.searchsorted(BIN_FLOORS[1:], lengths, side="right")


def export_calibration(public):
    """Keep calibration strata and scores without the source IDs or row order."""
    eligible = public.lang.isin(["en", "ru"]) & (public.length >= BIN_FLOORS[0])
    fields = ["label", "lang", "length", "score", "pred", "host_group"]
    table = public.loc[eligible, fields].copy()
    table["length"] = BIN_FLOORS[length_bins(table.length)]
    table = table.sort_values(
        ["lang", "host_group", "length", "label", "score"], ignore_index=True
    )
    table.insert(0, "id", np.arange(1, len(table) + 1))
    return table


def correction(q, fpr, tpr):
    """Unbounded adjusted classify-and-count. Clip only after aggregation."""
    if np.any(np.asarray(tpr) <= np.asarray(fpr)):
        raise ValueError("TPR must exceed FPR for prevalence to be identifiable")
    return (q - fpr) / (tpr - fpr)


def host_groups(cal):
    if not cal.url.is_unique:
        raise ValueError("Calibration requires one independent observation per URL")
    hosts = [
        (urlsplit(str(u)).hostname or str(u)).lower().removeprefix("www.")
        for u in cal.url
    ]
    return pd.factorize(np.array(hosts), sort=True)[0]


def calibration_draws(cal, rng, n_boot):
    """Draw entire OOF hostname groups. Reuse the same draws across years."""
    if cal.empty or set(cal.label.unique()) != {0, 1}:
        raise ValueError("Both classes are required to estimate TPR and FPR")
    length = length_bins(cal.length)
    labels = cal.label.to_numpy()
    preds = cal.pred.to_numpy()
    groups_index = (
        cal.host_group.to_numpy() if "host_group" in cal else host_groups(cal)
    )
    codes, groups = pd.factorize(groups_index, sort=True)
    # Row zero contains the original data. Other rows resample held-out hosts.
    m = len(groups)
    idx = np.vstack([np.arange(m), rng.integers(m, size=(n_boot, m))])

    def rate(mask):
        per_host = np.bincount(codes, weights=mask, minlength=m)
        hits = np.bincount(codes, weights=mask * preds, minlength=m)
        count = per_host[idx].sum(axis=1)
        pos = hits[idx].sum(axis=1)
        return np.divide(pos, count, out=np.full(n_boot + 1, np.nan), where=count > 0)

    pooled = np.stack([rate(labels == k) for k in (0, 1)], axis=1)
    if pooled[0, 1] <= pooled[0, 0]:
        raise ValueError("Classifier does not separate calibration classes")
    rates, diagnostics = [], []
    for i, name in enumerate(BIN_NAMES):
        neg, pos = (length == i) & (labels == 0), (length == i) & (labels == 1)
        pair = np.stack([rate(neg), rate(pos)], axis=1)
        use_pool = min(neg.sum(), pos.sum()) < 20 or pair[0, 1] - pair[0, 0] < 0.1
        if use_pool:
            pair = pooled.copy()
        bad = ~(pair[:, 1] > pair[:, 0])
        pair[bad] = pooled[bad]
        diagnostics.append(
            {
                "length_bin": name,
                "n_hosts": m,
                "n_human": neg.sum(),
                "n_llm": pos.sum(),
                "fpr": pair[0, 0],
                "tpr": pair[0, 1],
                "pooled": use_pool,
                "boot_pooled": bad.sum(),
            }
        )
        rates.append(pair)
    rates = np.stack(rates, axis=1)
    if not np.all(rates[:, :, 1] > rates[:, :, 0]):
        raise ValueError("Unstable calibration: cannot correct bootstrap draws")
    return rates, diagnostics


def wilson(q, n):
    z = 1.959963984540054
    middle = q + z * z / (2 * n)
    radius = z * np.sqrt(q * (1 - q) / n + (z / (2 * n)) ** 2)
    return np.array([middle - radius, middle + radius]) / (1 + z * z / n)


def estimate_cell(df, rates, rng, cluster):
    """Jointly resample target clusters and calibration data, keeping bin weights."""
    codes = pd.factorize(df[cluster], sort=True)[0]
    groups = int(codes.max() + 1)
    stats = np.zeros((groups, len(BIN_NAMES), 2), dtype=np.int64)
    where = (codes, length_bins(df.length))
    np.add.at(stats[:, :, 0], where, 1)
    np.add.at(stats[:, :, 1], where, df.pred.to_numpy())
    # Batched summation caps memory for large year/language samples.
    boot = np.empty((len(rates), len(BIN_NAMES), 2))
    boot[0] = stats.sum(axis=0)
    for start in range(1, len(rates), 64):
        n = min(len(rates) - start, 64)
        pick = rng.integers(groups, size=(n, groups))
        boot[start : start + n] = stats[pick].sum(axis=1)
    count, positives = boot[:, :, 0], boot[:, :, 1]
    fpr, tpr = rates[:, :, 0], rates[:, :, 1]
    adjust = (positives - count * fpr) / (tpr - fpr)
    estimates = adjust.sum(axis=1) / count.sum(axis=1)
    q = float(df.pred.mean())
    lo, hi = np.quantile(estimates[1:], [0.025, 0.975])
    # For tiny or unanimous cells, empirical resampling alone can give [0,0].
    sparse = len(df) < 30 or q in (0.0, 1.0)
    if sparse:
        weighted_rates = np.average(rates[0], axis=0, weights=count[0])
        wlo, whi = correction(wilson(q, len(df)), *weighted_rates)
        lo, hi = min(lo, wlo), max(hi, whi)
    value = estimates[0]
    return {
        "n_docs": len(df),
        "raw_share": q,
        "corrected_share": np.clip(value, 0.0, 1.0),
        "ci_low": np.clip(min(lo, value), 0.0, 1.0),
        "ci_high": np.clip(max(hi, value), 0.0, 1.0),
        "unbounded": value,
        "unbounded_ci_low": lo,
        "unbounded_ci_high": hi,
        "n_clusters": groups,
        "wilson_guard": sparse,
    }


def summarize(pages, calibration, seed, n_boot, min_chars=200):
    rng = np.random.default_rng(seed)
    cells, diagnostics = [], []
    calibration = calibration[calibration.length >= min_chars]
    for lang, block in pages.sort_values("id").groupby("lang"):
        public = calibration[calibration.lang == lang].sort_values("id")
        rates, trace = calibration_draws(public, rng, n_boot)
        diagnostics.extend(dict(lang=lang, **row) for row in trace)
        for year, df in block[block.annual].groupby("year"):
            cell = estimate_cell(df, rates, rng, cluster="domain")
            cells.append(dict(year=year, lang=lang, domain="__all__", **cell))
        for (year, domain), df in block[block.site].groupby(["year", "domain"]):
            cell = estimate_cell(df, rates, rng, cluster="id")
            cells.append(dict(year=year, lang=lang, domain=domain, **cell))
    full = pd.DataFrame(cells).sort_values(["year", "lang", "domain"])
    return full, pd.DataFrame(diagnostics)


def historical_fpr(control, length, rng, n_boot):
    """Resample the same domains jointly across control years and length strata."""
    codes, names = pd.factorize(control.domain, sort=True)
    stats = np.zeros((len(names), 3, 2), dtype=np.int64)
    np.add.at(stats[:, :, 0], (codes, length), 1)
    np.add.at(stats[:, :, 1], (codes, length), control.pred.to_numpy())
    draws = np.empty((n_boot + 1, 3, 2), dtype=float)
    draws[0] = stats.sum(axis=0)
    for start in range(1, n_boot + 1, 64):
        n = min(n_boot + 1 - start, 64)
        pick = rng.integers(len(names), size=(n, len(names)))
        draws[start : start + n] = stats[pick].sum(axis=1)
    if np.any(draws[:, :, 0] == 0):
        raise ValueError("Historical control has an empty length group")
    return draws[:, :, 1] / draws[:, :, 0], draws[0].astype(int)


def historical(pages, calibration, seed, n_boot, min_chars=200):
    """Use 2018–2020 only as negative controls. Leave 2021 out for a sanity check."""
    rng = np.random.default_rng(seed)
    cells, diagnostics = [], []
    calibration = calibration[calibration.length >= min_chars]
    for lang, block in pages[pages.annual].sort_values("id").groupby("lang"):
        public = calibration[calibration.lang == lang].sort_values("id")
        rates, _ = calibration_draws(public, rng, n_boot)
        control = block[block.year.between(2018, 2020)]
        fpr, totals = historical_fpr(control, length_bins(control.length), rng, n_boot)
        rates[:, :, 0] = fpr
        if not (rates[:, :, 1] > fpr).all():
            raise ValueError("Historical FPR is too high for the correction")
        for i, name in enumerate(BIN_NAMES):
            lo, hi = np.quantile(fpr[1:, i], [0.025, 0.975])
            diagnostics.append(
                {
                    "lang": lang,
                    "length_bin": name,
                    "n_control": totals[i, 0],
                    "n_positive": totals[i, 1],
                    "fpr": fpr[0, i],
                    "fpr_low": lo,
                    "fpr_high": hi,
                    "tpr_public": rates[0, i, 1],
                }
            )
        for year, df in block[block.year >= 2021].groupby("year"):
            cell = estimate_cell(df, rates, rng, cluster="domain")
            cells.append({"year": year, "lang": lang, **cell})
    return pd.DataFrame(cells).sort_values(["year", "lang"]), pd.DataFrame(diagnostics)


def plot(annual, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    ink, teal, orange, grid = "#192C3A", "#087F78", "#C45630", "#DCE4E8"
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(510 / 72, 216 / 72))
    fig.subplots_adjust(left=0.085, right=0.982, top=0.79, bottom=0.175, wspace=0.16)
    maximum = max(annual.ci_high.max(), annual.raw_share.max()) * 100
    for ax, (lang, title) in zip(axes, [("en", "Английский"), ("ru", "Русский")]):
        s = annual[annual.lang == lang].sort_values("year")
        years = s.year.to_numpy()
        ax.fill_between(
            years,
            s.ci_low.to_numpy() * 100,
            s.ci_high.to_numpy() * 100,
            color=teal,
            alpha=0.19,
            edgecolor="none",
            label="95% интервал",
        )
        ax.plot(
            years,
            s.raw_share * 100,
            ls="--",
            marker="o",
            ms=3,
            lw=1.2,
            color=orange,
            label="Доля срабатываний",
        )
        ax.plot(
            years,
            s.corrected_share * 100,
            marker="o",
            ms=3.7,
            lw=1.55,
            color=teal,
            label="С поправкой на ошибки",
        )
        ax.set_title(
            title, fontsize=10, fontweight="bold", color=ink, loc="left", pad=6
        )
        ax.set_xticks(years[::2])
        ax.set_xlabel("Год обхода", fontsize=8.5, color=ink)
        ax.set_xlim(years.min() - 0.35, years.max() + 0.35)
        ax.set_ylim(-0.045 * maximum, 1.055 * maximum)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(axis="both", colors=ink, length=0, labelsize=8, pad=4)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid, linewidth=0.55)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color(ink)
        ax.spines[["bottom", "left"]].set_linewidth(0.65)
    axes[0].set_ylabel("Доля документов, %", fontsize=9, color=ink)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles[1:] + handles[:1],
        labels[1:] + labels[:1],
        frameon=False,
        loc="upper center",
        ncol=3,
        fontsize=8.6,
        labelcolor=ink,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--documents", type=Path, default=ROOT / "documents.parquet")
    parser.add_argument("--predictions", type=Path, default=ROOT / "predictions.csv")
    parser.add_argument(
        "--public", type=Path, default=Path("data/public/public.parquet")
    )
    parser.add_argument("--calibration", type=Path, default=ROOT / "calibration.csv")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument(
        "--figure", type=Path, default=Path("report/figures/cc_share.png")
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--replay", type=Path, help="Read compact prediction tables from this directory"
    )
    mode.add_argument(
        "--export-inputs",
        action="store_true",
        help="Save exact CPU replay inputs, without text or URLs",
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.replay:
        pages = pd.read_parquet(args.replay / "cc_pages.parquet")
        public = pd.read_parquet(args.replay / "cc_public.parquet")
    else:
        pages = pd.read_parquet(
            args.documents,
            columns=["id", "year", "lang", "domain", "length", "annual", "site"],
        )
        public = pd.read_parquet(
            args.public, columns=["id", "label", "lang", "length", "url"]
        )
        pages = load_predictions(pages, args.predictions)
        public = load_predictions(public, args.calibration)
        public["host_group"] = host_groups(public)
        public = public.drop(columns="url")
    if any((frame.pred != (frame.score >= 0)).any() for frame in [pages, public]):
        raise ValueError("The study uses a fixed threshold of zero for both sets")
    params = (cfg["seed"], cfg["bootstrap"], cfg["min_chars"])
    full, trace = summarize(pages, public, *params)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.export_inputs:
        pages.to_parquet(args.out / "cc_pages.parquet", compression="zstd", index=False)
        export_calibration(public).to_parquet(
            args.out / "cc_public.parquet", compression="zstd", index=False
        )
    annual = full[full.domain == "__all__"].drop(columns="domain")
    sites = full.loc[full.domain != "__all__", FIELDS]
    full.to_csv(args.out / "cc_diagnostics.csv", index=False, float_format="%.8f")
    annual.to_csv(args.out / "cc_annual.csv", index=False, float_format="%.8f")
    sites.to_csv(args.out / "cc_share.csv", index=False, float_format="%.8f")
    trace.to_csv(args.out / "cc_calibration.csv", index=False, float_format="%.8f")
    # These alternative thresholds were specified before scoring the WET sample.
    # No threshold is selected from the observed time series.
    variants = [annual.assign(logit=0.0)]
    for threshold in cfg["sensitivity_logits"]:
        p = pages.assign(pred=(pages.score >= threshold).astype(int))
        c = public.assign(pred=(public.score >= threshold).astype(int))
        alt, _ = summarize(p, c, *params)
        variants.append(
            alt[alt.domain == "__all__"].drop(columns="domain").assign(logit=threshold)
        )
    pd.concat(variants).to_csv(
        args.out / "cc_sensitivity.csv", index=False, float_format="%.8f"
    )
    alternative, controls = historical(pages, public, *params)
    alternative.to_csv(args.out / "cc_historical.csv", index=False, float_format="%.8f")
    controls.to_csv(
        args.out / "cc_historical_rates.csv", index=False, float_format="%.8f"
    )
    plot(annual, args.figure)
    print(annual.to_string(index=False))


if __name__ == "__main__":
    main()
