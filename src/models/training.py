"""Controlled comparison of ordinary and within-source ranking losses."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_curve
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

from .neural import e5_text, select_device
from .weights import resolve


def paired_rows(data, exclude_generator=None):
    """Keep [human, LLM] together in the same split, batch and LOGO fold."""
    df = data[data.split.isin(["train", "val"])].copy()
    if exclude_generator is not None:
        groups = df.loc[df.generator == exclude_generator, "group_id"]
        if groups.empty:
            raise ValueError(f"No train/val examples for {exclude_generator}")
        df = df[~df.group_id.isin(groups)]
    if df.group_id.isna().any() or data.groupby("group_id").split.nunique().max() > 1:
        raise ValueError("Missing or overlapping groups")
    if not df.label.isin([0, 1]).all() or df.duplicated(["group_id", "label"]).any():
        raise ValueError("Each group must have one human and one generated document")
    if not df.groupby("group_id").size().eq(2).all() or set(df.split) != {
        "train",
        "val",
    }:
        raise ValueError("Training needs complete pairs in both train and val")
    return df.sort_values(["group_id", "label"]).reset_index(drop=True)


def paired_loss(logits, rank_weight):
    """Even rows are human, odd rows are rewrites or generations of the same source."""
    target = torch.arange(logits.shape[0], device=logits.device) % 2
    ce = F.cross_entropy(logits, target)
    if not rank_weight:
        return ce
    score = logits[:, 1] - logits[:, 0]
    return ce + rank_weight * F.softplus(score[::2] - score[1::2]).mean()


def encode(tok, texts):
    return tok(
        [e5_text(t) for t in texts], max_length=512, truncation=True, padding=False
    )


def batches(encoded, tok, pairs, batch_size, device):
    for start in range(0, len(pairs), batch_size // 2):
        indices = pairs[start : start + batch_size // 2].flatten()
        features = {k: [values[i] for i in indices] for k, values in encoded.items()}
        yield tok.pad(
            features, return_tensors="pt", padding=True, pad_to_multiple_of=8
        ).to(device)


@torch.no_grad()
def validate(net, encoded, tok, pairs, batch_size, device):
    net.eval()
    scores = []
    for batch in batches(encoded, tok, pairs, batch_size, device):
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            logits = net(**batch).logits.float()
        scores.extend((logits[:, 1] - logits[:, 0]).cpu().tolist())
    y = np.arange(len(scores)) % 2
    fpr, tpr, _ = roc_curve(y, scores)
    return {
        "val_ap": float(average_precision_score(y, scores)),
        "val_tpr_1pct": float(tpr[fpr <= 0.01].max()),
    }


def train(args):
    if args.batch_size < 2 or args.batch_size % 2:
        raise ValueError("--batch-size must be an even number of documents")
    if args.epochs < 1:
        raise ValueError("--epochs must be positive")
    device = select_device(args.device)
    path = resolve("e5", args.weights_dir or args.output_dir, offline=args.offline)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    df = paired_rows(pd.read_parquet(args.input), args.exclude_generator)
    encoded = encode(tok, df.text)
    train_idx = np.flatnonzero(df.split == "train").reshape(-1, 2)
    val_idx = np.flatnonzero(df.split == "val").reshape(-1, 2)
    print(
        f"Training on {len(train_idx)} pairs, validating on {len(val_idx)}", flush=True
    )
    for name in args.models:
        set_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        net = AutoModelForSequenceClassification.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            num_labels=2,
            attn_implementation="sdpa",
            id2label={0: "human", 1: "ai"},
            label2id={"human": 0, "ai": 1},
        ).to(device)
        opt = torch.optim.AdamW(
            net.parameters(), lr=args.lr, weight_decay=0.01, fused=device.type == "cuda"
        )
        num_steps = int(np.ceil(train_idx.size / args.batch_size)) * args.epochs
        sched = get_linear_schedule_with_warmup(opt, int(num_steps * 0.06), num_steps)
        best, history = -np.inf, []
        dest = Path(args.output_dir) / name
        rank_weight = args.rank_weight if name == "pair" else 0.0
        for epoch in range(1, args.epochs + 1):
            net.train()
            started = time.monotonic()
            total = torch.zeros((), device=device)
            order = rng.permutation(train_idx)
            for step, batch in enumerate(
                batches(encoded, tok, order, args.batch_size, device), 1
            ):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    loss = paired_loss(net(**batch).logits.float(), rank_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                total += loss.detach() * len(batch.input_ids)
                if step % 50 == 0:
                    print(
                        f"{name} epoch {epoch} step {step}/{num_steps // args.epochs} "
                        f"loss {float(loss.detach()):.4f}",
                        flush=True,
                    )
            metrics = validate(net, encoded, tok, val_idx, args.batch_size, device)
            metrics.update(
                epoch=epoch,
                train_loss=float(total / train_idx.size),
                seconds=time.monotonic() - started,
            )
            history.append(metrics)
            print(name, json.dumps(metrics), flush=True)
            if metrics["val_ap"] > best:
                best = metrics["val_ap"]
                net.save_pretrained(dest, safe_serialization=True)
                tok.save_pretrained(dest)
            record = {
                "model": name,
                "rank_weight": rank_weight,
                "lr": args.lr,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "epochs": history,
                "exclude_generator": args.exclude_generator,
                "best_epoch": max(history, key=lambda x: x["val_ap"])["epoch"],
            }
            (dest / "training.json").write_text(json.dumps(record, indent=2) + "\n")
        del net, opt, sched
        if device.type == "cuda":
            torch.cuda.empty_cache()
