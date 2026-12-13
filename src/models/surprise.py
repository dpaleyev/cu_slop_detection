"""Conditional token statistics from a single teacher-forced Qwen pass."""

import time

import numpy as np
import torch
import torch.nn.functional as F

from .neural import CHAR_LIMIT, TextScorer

CHANNELS = ("nll", "entropy", "logrank", "z", "regret", "higher_mass", "residual")
SUMMARIES = (
    "mean",
    "sd",
    "q10",
    "q50",
    "q90",
    "q99",
    "bottom10",
    "top10",
    "slope",
    "lag1_corr",
    "mean_abs_step",
)
RATES = (
    "rank_1",
    "rank_le3",
    "rank_le10",
    "rank_gt50",
    "rank_gt1000",
    "mass_gt90",
    "mass_gt99",
    "nll_gt8",
    "nll_gt12",
    "z_lt_minus2",
    "z_lt_minus4",
    "top1_gap",
    "repeat_16",
    "repeat_64",
    "repeat_bigram_64",
    "repeat_trigram_64",
)
CONDITIONS = ("low_entropy", "mid_entropy", "high_entropy", "seen_64", "new_64")
CONDITIONAL_STATS = ("residual", "z", "nll", "logrank", "top1_gap", "mass_gt90")
FEATURE_NAMES = (
    [f"{c}_{s}" for s in SUMMARIES for c in CHANNELS]
    + list(RATES)
    + ["nll_over_entropy", "mean_standardized_residual", "mean_logrank_ratio"]
    + [f"{cond}_{s}" for cond in CONDITIONS for s in CONDITIONAL_STATS]
)


def token_stats(logits, targets):
    """Reduce a chunk over the vocabulary while keeping the observed token's rank."""
    lp = F.log_softmax(logits, dim=-1, dtype=torch.float32)
    observed = lp.gather(1, targets[:, None]).squeeze(1)
    best = lp.amax(1)
    p = lp.exp()
    expected = (p * lp).sum(1)
    variance = (p * lp.square()).sum(1) - expected.square()
    higher = lp > observed[:, None]
    rank = 1 + higher.sum(1, dtype=torch.int32)
    mass = (p * higher).sum(1)
    residual = observed - expected
    z = residual / variance.clamp_min(1e-4).sqrt()
    return torch.stack(
        [
            -observed,
            -expected,
            rank.float().log(),
            z,
            best - observed,
            mass,
            residual,
            rank.float(),
            best.exp(),
            variance.clamp_min(0.0),
        ],
        dim=1,
    )


def _repetition(ids):
    # At t compare the next token and its context to the preceding 64 positions.
    # The first column is context-only and the final token is never a target.
    windows = F.pad(ids[:, :-1], (64, 0), value=-1).unfold(1, 65, 1)
    matches = windows[:, :, :-1] == windows[:, :, -1:]
    bi = matches[:, 1:] & matches[:, :-1]
    tri = F.pad(bi[:, 1:] & matches[:, :-2], (0, 0, 1, 0), value=False)
    return (matches[:, 1:, -16:].any(2), matches[:, 1:].any(2), bi.any(2), tri.any(2))


def summarize(stats, ids, mask):
    """Aggregate variable-length token series on device, without count or stop-token features."""
    x = stats[:, :, : len(CHANNELS)]
    n = mask.sum(1, keepdim=True).clamp_min(1)
    valid = mask.unsqueeze(2)
    mean = (x * valid).sum(1) / n
    centered = (x - mean[:, None]) * valid
    variance = centered.square().sum(1) / n
    results = [mean, variance.sqrt()]

    ordered = x.masked_fill(~valid, torch.inf).sort(dim=1).values
    ordered = ordered.masked_fill(~valid, 0.0)
    for q in (0.1, 0.5, 0.9, 0.99):
        index = ((n - 1) * q).round().long()
        results.append(
            ordered.gather(1, index[:, :, None].expand(-1, -1, x.size(2))).squeeze(1)
        )
    pos = torch.arange(x.size(1), device=x.device)[None, :]
    k = (n + 9) // 10
    results.extend(
        [
            (ordered * (pos < k).unsqueeze(2)).sum(1) / k,
            (ordered * (pos >= n - k).unsqueeze(2)).sum(1) / k,
        ]
    )
    # Linear change over relative document position and local burstiness.
    phase = (pos / (n - 1).clamp_min(1) - 0.5) * mask
    results.extend(
        [
            (centered * phase[:, :, None]).sum(1)
            / phase.square().sum(1, keepdim=True).clamp_min(1e-6),
            (centered[:, :-1] * centered[:, 1:]).sum(1)
            / (variance * n).clamp_min(1e-6),
            (x.diff(dim=1).abs() * valid[:, 1:]).sum(1) / (n - 1).clamp_min(1),
        ]
    )

    nll, entropy, logr, z, _, mass, residual, rank, top_prob, var = stats.unbind(2)
    rep16, rep64, bigram, trigram = _repetition(ids)
    top1_gap = (rank == 1).float() - top_prob
    rates = torch.stack(
        [
            rank == 1,
            rank <= 3,
            rank <= 10,
            rank > 50,
            rank > 1000,
            mass > 0.9,
            mass > 0.99,
            nll > 8,
            nll > 12,
            z < -2,
            z < -4,
            top1_gap,
            rep16,
            rep64,
            bigram,
            trigram,
        ],
        dim=2,
    )
    results.append((rates * valid).sum(1) / n)
    rms_var = ((var * mask).sum(1, keepdim=True) / n).clamp_min(1e-4).sqrt()
    results.extend(
        [
            mean[:, :1] / mean[:, 1:2].clamp_min(0.01),
            mean[:, 6:7] / rms_var,
            mean[:, 2:3] / mean[:, :1].clamp_min(0.01),
        ]
    )
    conditional = torch.stack([residual, z, nll, logr, top1_gap, mass > 0.9], dim=2)
    for condition in (
        entropy < 1,
        (entropy >= 1) & (entropy < 4),
        entropy >= 4,
        rep64,
        ~rep64,
    ):
        selected = mask & condition
        results.append(
            (conditional * selected.unsqueeze(2)).sum(1)
            / selected.sum(1, keepdim=True).clamp_min(1)
        )
    return torch.cat(results, dim=1)


@torch.inference_mode()
def _batch(scorer, documents, chunk_size):
    # Plain text, with no chat delimiters, assistant answer, BOS or EOS.
    rows = scorer.tok(
        documents, add_special_tokens=False, truncation=True, max_length=1024
    )["input_ids"]
    width = max(map(len, rows))
    if width < 3:
        return np.zeros((len(rows), len(FEATURE_NAMES)), dtype=np.float32)
    ids = torch.full((len(rows), width), scorer.tok.pad_token_id, dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = torch.as_tensor(row, dtype=torch.long)
    lengths = torch.tensor([len(row) for row in rows])
    mask = torch.arange(width - 2)[None, :] < lengths[:, None] - 2
    selected = mask.flatten().nonzero().flatten().to(scorer.device)
    ids = ids.to(scorer.device)
    # All padding is on the right, so a causal model cannot attend to it at valid positions.
    net = scorer.net
    hidden = net.model(input_ids=ids[:, :-2], use_cache=False).last_hidden_state
    states = hidden.flatten(0, 1).index_select(0, selected)
    targets = ids[:, 1:-1].flatten().index_select(0, selected)
    stats = states.new_zeros((mask.numel(), 10), dtype=torch.float32)
    for i in range(0, len(selected), chunk_size):
        chunk = slice(i, i + chunk_size)
        values = token_stats(net.lm_head(states[chunk]), targets[chunk])
        stats.index_copy_(0, selected[chunk], values)
    return (
        summarize(stats.view(*mask.shape, -1), ids, mask.to(scorer.device))
        .cpu()
        .numpy()
    )


def extract_surprise(
    texts,
    weights_dir,
    batch_size=16,
    device="auto",
    *,
    offline=True,
    chunk_size=1024,
    scorer=None,
):
    """Return one row per input text. Pass a loaded judge to reuse its Qwen checkpoint."""
    if batch_size < 1 or chunk_size < 1:
        raise ValueError("Batch and chunk sizes must be positive")
    if scorer is None:
        scorer = TextScorer("judge", weights_dir, device, offline=offline)
    if scorer.name != "judge":
        raise ValueError("Expected the Qwen judge model")
    documents = [s.strip()[:CHAR_LIMIT].rstrip() for s in texts]
    order = sorted(range(len(documents)), key=lambda i: len(documents[i]))
    result = np.empty((len(order), len(FEATURE_NAMES)), dtype=np.float32)
    started = time.monotonic()
    for offset in range(0, len(order), batch_size):
        indices = order[offset : offset + batch_size]
        result[indices] = _batch(scorer, [documents[i] for i in indices], chunk_size)
        done = offset + len(indices)
        if done == len(order) or offset // batch_size % 50 == 0:
            rate = done / (time.monotonic() - started)
            print(f"surprise: {done}/{len(order)} ({rate:.1f} docs/s)", flush=True)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite conditional statistics")
    return result
