"""Audit generated passages, build test-only transformations and export paired data."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from src.data.controls import features
from src.data.prepare import clean, digest, dump_lines, language_ok, shingles
from src.data.sources import ROOT, SEED
from src.generation.prompts import MODELS, MODES, OOD, job_for

ATTACKS = ("paraphrase", "edit")
REFUSAL = re.compile(
    r"^(?:i (?:am sorry|cannot |can['’]t )|sorry[,!]|as an ai |я (?:не могу |не в состоянии )|извините,|к сожалению, я )",
    re.IGNORECASE,
)
INTRO = re.compile(
    r"^(?:(?:sure|certainly|of course|конечно|разумеется)[!,. :—-]+)?"
    r"(?:(?:вот |ниже |here is |here[’\x27]s |the following is )[^\n:]{0,100}:\s*)?",
    re.IGNORECASE,
)
TAGS = re.compile(
    r"</?(?:source|topic|think|output|response)>|<\|(?:endoftext|assistant|im_start|im_end|user|end)\|>",
    re.IGNORECASE,
)
BULLETS = re.compile(r"(?m)^\s*(?:#{1,6}\s+|[-*+•▪>]\s+|\d{1,2}[).]\s+)")
LINK = re.compile(r"\[([^\]]+)\]\(https?://[^)]+\)")


def load(path):
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.endswith("\n"):
                yield json.loads(line)
            else:
                raise ValueError(f"Incomplete write: {path}:{i}")


def fingerprint(job):
    return hashlib.sha256(
        json.dumps(job, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def read_outputs(folder):
    found = {}
    for path in sorted(folder.glob("*.jsonl")):
        for row in load(path):
            h = row["request_hash"]
            if h in found:
                raise ValueError(f"Duplicate result for {row['id']} in {path}")
            found[h] = row
    return found


def generated(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return INTRO.sub("", clean(TAGS.sub("", text))).strip()


def common_format(text):
    text = LINK.sub(r"\1", clean(text))
    text = BULLETS.sub("", text)
    return " ".join(text.replace("**", "").replace("__", "").replace("`", "").split())


def rejection(row, text):
    if not text:
        return "empty"
    if REFUSAL.search(text):
        return "refusal"
    if not language_ok(text, row["lang"]):
        return "language"
    if len(text) < (100 if row["mode"] in OOD + ATTACKS else 160):
        return "short"
    if row["mode"] != "edit":
        original = common_format(row["human"]).casefold()
        normalized = common_format(text).casefold()
        if original == normalized:
            return "copy"
        a, b = shingles(original), shingles(normalized)
        if a and b and len(a & b) / len(a | b) >= 0.80:
            return "near_copy"
        if len(b) < 0.6 * max(1, len(re.findall(r"\w+", normalized)) - 4):
            return "loop"
    return ""


def paired_text(row, text):
    """Use a common window for both labels, including the same untouched code."""
    human, llm = common_format(row["human"]), common_format(text)
    target = min(len(human), len(llm))
    # Both sides lose their ending, rather than only the longer, often synthetic, document.
    cap = int(target * (0.92 + (int(row["id"][:4], 16) % 70) / 1000))

    def clip(s):
        return s[:cap].rsplit(" ", 1)[0].rstrip() if " " in s[:cap] else s[:cap]

    code = "\n\n" + row["code"] if row.get("code") else ""
    return clip(human) + code, clip(llm) + code


def accepted(rows, results, max_retry=0):
    """Prefer the first acceptable attempt. Missing outputs are never treated as human."""
    valid, failed, counts = [], [], Counter()
    seen = set()
    for r in rows:
        job = job_for(r)
        for attempt in range(max_retry + 1):
            if attempt:
                job = retry_job(r, attempt)
            pred = results.get(fingerprint(job))
            if pred is None:
                if attempt == 0:
                    issue = "missing"
                break
            if pred["id"] != job["id"] or pred["model"] != r["model"]:
                raise ValueError(f"Inconsistent request hash for {job['id']}")
            text = generated(pred["text"])
            issue = rejection(r, text)
            if not issue and r["mode"] not in ATTACKS:
                a, b = paired_text(r, text)
                if a.casefold() == b.casefold() or a in seen or b in seen:
                    issue = "duplicate"
                else:
                    seen.update((a, b))
            if not issue:
                valid.append((r, text, pred, attempt))
                counts[f"pass_{attempt}"] += 1
                break
        if issue:
            counts[issue] += 1
            failed.append((r, issue))
    return valid, failed, dict(counts)


def retry_job(r, attempt):
    j = job_for(r)
    detail = (
        "Use new wording, preserving the original language, meaning and register. "
        "Return a complete passage with no notes."
        if r["lang"] == "en"
        else "Передай содержание своими словами по-русски в исходном стиле. Верни целый текст без пояснений."
    )
    if r["mode"] in ("rewrite", "forum", "qa", "science", "code", "paraphrase"):
        detail = (
            "Reconstruct the passage from its meaning. Start in a different way, "
            "use a new sentence structure throughout and change the wording in every paragraph. "
            "Do not copy the headings or the sentences. Keep proper names and technical terms."
            if r["lang"] == "en"
            else "Восстанови фрагмент по смыслу. Начни по-другому, измени синтаксис каждой фразы "
            "и подбери новые формулировки в каждом абзаце. Не копируй заголовки и предложения. "
            "Сохрани имена собственные и термины."
        )
    if r["model"] == "nemo" and r["mode"] in ("continue", "summary", "topic"):
        detail = (
            "Write at least 75 words in English, with several complete sentences and "
            "concrete details in two paragraphs. Avoid one-line replies and headlines."
            if r["lang"] == "en"
            else "Напиши по-русски не меньше 75 слов. Раскрой тему в двух абзацах. "
            "Используй несколько полных предложений с подробностями вместо одной строки или заголовка."
        )
    if r["mode"] == "edit":
        detail = (
            "Return the edited text only."
            if r["lang"] == "en"
            else "Верни только исправленный текст."
        )
    j["prompt"] = detail + "\n" + j["prompt"]
    j["seed"] = (j["seed"] + attempt * 9133) % (2**31 - 1)
    return j


def attack_requests(valid, attacker, count=400):
    strata = defaultdict(list)
    for r, text, _, _ in valid:
        if r["split"] == "test" and r["mode"] in MODES and r["model"] != attacker:
            strata[r["lang"], r["model"], r["mode"]].append((r, text))
    rng = random.Random(SEED + 15)
    cell_count = (len(MODELS) - 1) * 2 * len(MODES)
    if len(strata) != cell_count or count % cell_count:
        raise ValueError(
            f"Missing source strata or count not a multiple of {cell_count}"
        )
    per_cell = count // cell_count
    output = []
    for key, items in sorted(strata.items()):
        if len(items) < per_cell:
            raise ValueError(
                f"Not enough valid test pairs in {key}: {len(items)} < {per_cell}"
            )
        for r, text in rng.sample(items, per_cell):
            human, llm = paired_text(r, text)
            for mode, source, parent in [
                ("edit", human, digest(r["source_id"] + ":human")),
                ("paraphrase", llm, r["id"]),
            ]:
                output.append(
                    dict(
                        r,
                        id=digest(parent + ":" + mode),
                        mode=mode,
                        parent_id=parent,
                        human=source,
                        context=source,
                        target=len(source),
                        model=attacker,
                        original_model=r["model"],
                    )
                )
    rng.shuffle(output)
    return output


def to_records(valid):
    for r, text, pred, attempt in valid:
        mode = r["mode"]
        info = {
            k: r.get(k)
            for k in (
                "group_id",
                "source_id",
                "url",
                "domain",
                "lang",
                "split",
                "mode",
                "dump",
                "date",
                "row_group",
            )
        }
        info.update(
            attack="" if mode in MODES else mode,
            parent_id=r.get("parent_id", ""),
            pair_generator=MODELS[r["model"]],
            prompt_id=mode,
        )
        rights = r.get("rights", {})
        info.update(
            source_license=json.dumps(
                rights.get(
                    "all_licenses", [rights.get("license", "ODC-By-1.0 (database)")]
                ),
                ensure_ascii=False,
            ),
            source_authors=json.dumps(rights.get("authors", []), ensure_ascii=False),
        )
        if mode in ATTACKS:
            llm = common_format(text)
        else:
            human, llm = paired_text(r, text)
            yield dict(
                info,
                id=digest(r["source_id"] + ":human"),
                text=human,
                length=len(human),
                label=0,
                generator="human",
                raw_length=len(r["human"]),
                raw_controls=json.dumps(features(r["human"], r["lang"])),
                attempt=0,
                finish_reason="",
                n_tokens=0,
                request_hash="",
            )
        yield dict(
            info,
            id=r["id"],
            text=llm,
            length=len(llm),
            label=int(mode != "edit"),
            generator=MODELS[r["model"]],
            raw_length=len(text),
            raw_controls=json.dumps(features(text, r["lang"])),
            attempt=attempt,
            finish_reason=pred["reason"],
            n_tokens=pred["n_tokens"],
            request_hash=pred["request_hash"],
        )


def final_filter(valid, failed, counts):
    """Apply the independent language review and reject copies after clipping."""
    excluded = set(pd.read_csv("dataset/language_exclusions.csv").source_id)
    retained = []
    for item in valid:
        r, text, _, attempt = item
        issue = ""
        if r["source_id"] in excluded:
            issue = "source_language"
        elif r["mode"] not in ATTACKS:
            a, b = paired_text(r, text)
            # The common code block is identical by design.
            x, y = shingles(a.split("\n\n")[0]), shingles(b.split("\n\n")[0])
            if x and y and len(x & y) / len(x | y) >= 0.8:
                issue = "clipped_copy"
        if issue:
            counts[f"pass_{attempt}"] -= 1
            counts[issue] = 1 + counts.get(issue, 0)
            failed.append((r, issue))
            continue
        retained.append(item)
    return retained


def validate(df, robust=False):
    if (
        df.empty
        or df.id.duplicated().any()
        or not (df.text.str.len() == df.length).all()
    ):
        raise ValueError("Missing data, nonunique ID or wrong text length")
    if not set(df.label).issubset({0, 1}) or (df.length == 0).any():
        raise ValueError("Invalid label or empty text")
    if robust and set(df.split) != {"test"}:
        raise ValueError("Robustness data must never be used for training")
    pairs = df[~df["mode"].isin(ATTACKS)]
    for key in ("group_id", "source_id", "url", "domain"):
        if (pairs.groupby(key).split.nunique() > 1).any():
            raise ValueError(f"Leakage across splits for {key}")
    groups = pairs.groupby("group_id")
    if not (groups.size() == 2).all() or not (groups.label.sum() == 1).all():
        raise ValueError(
            "Every source needs exactly one human and one generated passage"
        )
    if pairs.text.duplicated().any():
        raise ValueError("Duplicate final passage")


def store(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)


def run(a):
    rows = list(load(ROOT / "originals.jsonl"))
    outputs = read_outputs(a.pred_dir)
    if a.stage == "attacks":
        rows = [r for r in rows if r["model"] != a.attacker]
    if a.stage == "pairs":
        rows = [r for r in rows if r["mode"] in MODES]
    if a.stage in {"all", "audit"} and (ROOT / "transforms.jsonl").exists():
        rows.extend(load(ROOT / "transforms.jsonl"))
    if a.models:
        rows = [r for r in rows if r["model"] in a.models]
    valid, failed, counts = accepted(rows, outputs, a.retry)
    if a.stage in {"pairs", "all"}:
        valid = final_filter(valid, failed, counts)
    print(json.dumps(counts, sort_keys=True), flush=True)
    for model in MODELS:
        print(
            model,
            dict(Counter(reason for r, reason in failed if r["model"] == model)),
            flush=True,
        )
    if a.retry_jobs:
        dump_lines(
            a.retry_jobs,
            [retry_job(r, a.retry + 1) for r, reason in failed if reason != "missing"],
        )
    if a.stage == "audit":
        return
    if counts.get("missing", 0):
        raise SystemExit(
            "Missing model results; resume the corresponding generator first."
        )
    if a.stage == "attacks":
        attacks = attack_requests(valid, a.attacker, a.attack_count)
        dump_lines(ROOT / "transforms.jsonl", attacks)
        dump_lines(ROOT / "attacks.jsonl", map(job_for, attacks))
        print(f"{len(attacks)} test-only prompts saved for {a.attacker}", flush=True)
        return
    if a.models:
        raise SystemExit("--models is for auditing only")
    df = pd.DataFrame(to_records(valid))
    web = df[df.attack == ""].drop(columns=["attack", "parent_id"])
    validate(web)
    if not set(web["mode"]) == set(MODES) or not set(web.generator) == set(
        MODELS.values()
    ) | {"human"}:
        raise ValueError("Incomplete training methods or generators")
    if a.stage == "all":
        robust = df[df.attack != ""]
        if a.large:
            large = pd.read_parquet(a.large)
            validate(large)
            if not set(large.domain).isdisjoint(web.domain):
                raise ValueError(
                    "Held-out large-generator domains overlap the paired corpus"
                )
            robust = pd.concat(
                [robust, large.assign(attack="large", parent_id="")], ignore_index=True
            )
        validate(robust, robust=True)
        if set(robust.attack) != set(ATTACKS + OOD) | ({"large"} if a.large else set()):
            raise ValueError("Incomplete robustness coverage")
        if not set(robust.parent_id) - {""} <= set(web.query("split=='test'").id):
            raise ValueError("Unmatched or non-test robustness parent")
        store(robust, a.destination / "robustness.parquet")
        print(robust.groupby(["attack", "lang", "label"]).size().unstack())
    store(web, a.destination / "pairs.parquet")
    print(web.groupby(["split", "lang", "label"]).size().unstack())
    dump_lines(
        ROOT / "rejected.jsonl", ({"id": r["id"], "issue": why} for r, why in failed)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["audit", "attacks", "pairs", "all"])
    p.add_argument("--attacker", choices=list(MODELS), default="phi")
    p.add_argument("--attack-count", type=int, default=400)
    p.add_argument("--pred-dir", type=Path, default=ROOT / "pred")
    p.add_argument("--destination", type=Path, default=Path("dataset"))
    p.add_argument("--large", type=Path, help="Additional Qwen3-32B test pairs")
    p.add_argument("--models", choices=list(MODELS), nargs="+")
    p.add_argument("--retry-jobs", type=Path)
    p.add_argument(
        "--retry",
        type=int,
        default=0,
        help="Number of additional attempts already generated",
    )
    run(p.parse_args())
