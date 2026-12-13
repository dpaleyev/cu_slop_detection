"""Fetch the generator snapshots used only to rebuild the paired corpus."""

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    models = json.loads(Path("configs/corpus_generators.json").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=list(models))
    p.add_argument("--root", type=Path, default=Path("data/corpus/models"))
    args = p.parse_args()
    for name in args.models:
        model = models[name]
        snapshot_download(
            repo_id=model["repo"],
            revision=model["revision"],
            local_dir=args.root / name,
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "model*.safetensors",
                "model.safetensors.index.json",
                "tokenizer*",
                "added_tokens.json",
                "*.model",
                "vocab.json",
                "merges.txt",
                "special_tokens_map.json",
                "chat_template.jinja",
                "*processor*.json",
                "tekken.json",
            ],
        )


if __name__ == "__main__":
    main()
