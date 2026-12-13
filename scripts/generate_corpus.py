"""Generate one slice of paired text data with vLLM. Writes one restartable JSONL per worker."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.generation.prompts import MODELS


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument(
        "--model-path", help="Local model snapshot, defaults to pulling the repository"
    )
    p.add_argument("--jobs", type=Path, default=Path("data/corpus/jobs.jsonl"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu-memory", type=float, default=0.88)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--eager", action="store_true", help="Disable CUDA graphs and torch.compile"
    )
    p.add_argument("--attention-backend", default="TRITON_ATTN")
    p.add_argument(
        "--text-only",
        action="store_true",
        help="Disable the visual encoder on multimodal Qwen",
    )
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if not 0 <= a.shard < a.shards or min(a.max_num_seqs, a.batch_size) < 1:
        p.error("invalid --shards, --shard, --batch-size or --max-num-seqs")
    return a


def request_hash(job):
    return hashlib.sha256(
        json.dumps(job, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def completed(path):
    if not path.exists():
        return {}
    done = {}
    with path.open("rb") as f:
        for i, line in enumerate(f):
            if not line.endswith(b"\n"):
                continue
            row = json.loads(line)
            if row["id"] in done:
                raise ValueError(f"{path}:{i + 1}: duplicate output ID")
            done[row["id"]] = row["request_hash"]
    return done


def resume_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # A worker may have died in the middle of its final write.
    with path.open("ab+") as f:
        end = f.tell()
        if end:
            pos = end
            while pos:
                prev = max(0, pos - 8192)
                f.seek(prev)
                chunk = f.read(pos - prev)
                last = chunk.rfind(b"\n")
                if last >= 0:
                    f.truncate(prev + last + 1)
                    break
                pos = prev
            if not pos:
                f.truncate(0)


def load_jobs(a):
    jobs = []
    ids = set()
    done = completed(a.output)
    with a.jobs.open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            if row["model"] != a.model:
                continue
            if row["id"] in ids:
                raise ValueError(f"duplicate job {row['id']}")
            ids.add(row["id"])
            if int(row["id"], 16) % a.shards != a.shard:
                continue
            if row["id"] in done:
                if request_hash(row) != done[row["id"]]:
                    raise ValueError(
                        f"changed prompt for {row['id']}, use a separate output"
                    )
                continue
            jobs.append(row)
    if not ids:
        raise ValueError(f"No requests for {a.model} in {a.jobs}")
    return jobs[: a.limit]


def sampling(job, n_input, model_len):
    # Cap long tails per example. Russian generally takes more tokens per character.
    scale = 0.54 if job["lang"] == "ru" else 0.42
    cap = min(max(180, int(job["target"] * scale) + 80), 1450, model_len - n_input)
    if cap < 64:
        raise ValueError(f"Input too long for {job['id']}. Increase --max-model-len.")
    temp = 0.3 if job["mode"] == "edit" else 0.7
    return {
        "temperature": temp,
        "top_p": 0.9,
        "top_k": 40,
        "max_tokens": cap,
        "repetition_penalty": 1.04,
        "seed": job["seed"],
    }


def token_ids(tok, job):
    messages = [{"role": "user", "content": job["prompt"]}]
    opts = {"enable_thinking": False} if job["model"] == "qwen" else {}
    ids = tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, **opts
    )
    # Newer transformers may return BatchEncoding by default.
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return ids


def run(a):
    jobs = load_jobs(a)
    print(
        f"{a.model}: {len(jobs)} pending, shard {a.shard}/{a.shards}, destination {a.output}",
        flush=True,
    )
    if not jobs or a.dry_run:
        return
    from vllm import LLM, SamplingParams, __version__

    print(f"vLLM {__version__}, loading {a.model_path or MODELS[a.model]}", flush=True)
    started = time.monotonic()
    llm = LLM(
        model=a.model_path or MODELS[a.model],
        dtype="bfloat16",
        max_model_len=a.max_model_len,
        gpu_memory_utilization=a.gpu_memory,
        max_num_seqs=a.max_num_seqs,
        seed=81173,
        enforce_eager=a.eager,
        attention_backend=a.attention_backend,
        trust_remote_code=False,
        **(
            {
                "limit_mm_per_prompt": {"image": 0, "video": 0},
                "moe_backend": "triton",
                "gdn_prefill_backend": "triton",
            }
            if a.text_only
            else {}
        ),
    )
    tok = llm.get_tokenizer()
    resume_file(a.output)
    generated = 0
    generation_start = time.monotonic()
    print(f"Ready in {generation_start - started:.1f}s", flush=True)
    with a.output.open("a", encoding="utf-8", buffering=1) as out:
        for start in range(0, len(jobs), a.batch_size):
            batch = jobs[start : start + a.batch_size]
            prompts = [{"prompt_token_ids": token_ids(tok, j)} for j in batch]
            options = [
                sampling(j, len(p["prompt_token_ids"]), a.max_model_len)
                for j, p in zip(batch, prompts)
            ]
            results = llm.generate(
                prompts, [SamplingParams(**opts) for opts in options], use_tqdm=False
            )
            for job, result, opts in zip(batch, results, options, strict=True):
                value = result.outputs[0]
                generated += len(value.token_ids)
                payload = {
                    "id": job["id"],
                    "model": a.model,
                    "request_hash": request_hash(job),
                    "text": value.text,
                    "reason": value.finish_reason,
                    "n_tokens": len(value.token_ids),
                    "sampling": opts,
                    "vllm": __version__,
                }
                out.write(json.dumps(payload, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            now = time.monotonic()
            print(
                f"{a.model} {start + len(batch)}/{len(jobs)}  {generated} output tokens, "
                f"{generated / (now - generation_start):.0f} tok/s  elapsed {now - started:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    run(arguments())
