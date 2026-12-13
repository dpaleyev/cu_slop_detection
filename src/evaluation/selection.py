"""Model selection uses validation predictions only, never scores on the paired test."""

import numpy as np
import pandas as pd


def choose(summary, logo, configs):
    # A generator seen only at test time is the focus of the second closed metric.
    stats = summary.set_index("method")
    transfer = logo.groupby("method").tpr_at_fpr_1pct.mean()
    rank = pd.DataFrame(index=stats.index)
    rank["rubric"] = (
        20 * ((stats.pr_auc - 0.82) / 0.15).clip(0, 1)
        + 10 * ((transfer - 0.31) / 0.59).clip(0, 1)
        + 5 * ((stats.f1 - 0.74) / 0.19).clip(0, 1)
    )
    if not np.isfinite(rank.rubric).all():
        raise ValueError("Incomplete rank table")
    # Prefer the lower latency option when the estimated rubric scores are equal.
    source = {"eos": "giga", "tail": "last", "content": "last", "middle": "last"}
    rank["passes"] = [
        len({source.get(c, c) for c in configs[name]} - {"style", "char"})
        for name in rank.index
    ]
    rank["ap"] = stats.pr_auc
    rank["transfer"] = transfer
    good = rank[rank.rubric >= rank.rubric.max() - 1e-8]
    return good.sort_values(
        ["passes", "rubric", "transfer", "ap"], ascending=[True, False, False, False]
    ).index[0]
