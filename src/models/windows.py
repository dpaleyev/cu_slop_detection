"""GigaCheck document representations shared by prediction and cache extraction."""

import numpy as np
import torch

from .neural import CHAR_LIMIT

LAST_KEYS = {"tail": "eos", "middle": "mid", "content": "mean"}


@torch.inference_mode()
def windows(net, texts, batch_size=32, window="last", *, keys=("eos", "mid", "mean")):
    """Read a stripped window in natural order, preserving the cache's FP16 rounding."""
    if window not in ("first", "last") or batch_size < 1:
        raise ValueError("Invalid window or batch size")
    order = np.argsort([min(len(t), CHAR_LIMIT) for t in texts], kind="stable")
    size = net.net.config.hidden_size
    features = {key: np.empty((len(texts), size), np.float16) for key in keys}
    state = {}

    def capture(module, inputs, output):
        x = output[0] if isinstance(output, tuple) else output
        stop = state["mask"].sum(1) - 1
        if "mid" in features:
            state["mid"] = x[torch.arange(len(x), device=x.device), stop].float()
        if "mean" in features:
            # Ignore BOS, EOS and right-padding, including for an empty document.
            include = torch.arange(x.shape[1], device=x.device)[None, :] < stop[:, None]
            include[:, 0] = False
            state["mean"] = (x.float() * include.unsqueeze(-1)).sum(1) / include.sum(
                1, keepdim=True
            ).clamp(min=1)

    hook = None
    if "mid" in features or "mean" in features:
        hook = net.net.model.layers[23].register_forward_hook(capture)
    previous_side = net.tok.truncation_side
    try:
        net.tok.truncation_side = "left" if window == "last" else "right"
        for i in range(0, len(order), batch_size):
            ids = order[i : i + batch_size]
            batch = [texts[j].strip() for j in ids]
            if window == "last":
                batch = [t[-CHAR_LIMIT:] for t in batch]
            inputs = net.tokenize(batch).to(net.device)
            state["mask"] = inputs.attention_mask
            state["eos"] = net.net(**inputs)["eos"]
            for key, x in features.items():
                x[ids] = state[key].float().cpu().numpy()
            if i % (50 * batch_size) == 0 or i + len(ids) == len(order):
                print(f"{window}: {i + len(ids)}/{len(order)}", flush=True)
    finally:
        if hook is not None:
            hook.remove()
        net.tok.truncation_side = previous_side
    if not all(np.isfinite(v).all() for v in features.values()):
        raise ValueError("Nonfinite GigaCheck vectors")
    return features


def giga_features(scorer, texts, batch_size, columns):
    """Use a single checkpoint. Each distinct input view needs one forward pass."""
    needed = set(columns)
    result = {}
    if needed.intersection(("giga", "eos")):
        raw = scorer.score(texts, batch_size)
        result.update({k: v for k, v in raw.items() if k in needed})
    if "clean" in needed:
        result["clean"] = scorer.score([t.rstrip() for t in texts], batch_size)["eos"]
    keys = [key for name, key in LAST_KEYS.items() if name in needed]
    if keys:
        last = windows(scorer, texts, batch_size, "last", keys=keys)
        for name, key in LAST_KEYS.items():
            if name in needed:
                result[name] = last[key].astype(np.float32)
    return result
