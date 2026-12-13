"""Revisions used for the experiments. No torch import needed to fetch weights."""

from pathlib import Path

REVISIONS = {
    "e5": ("intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a"),
    "judge": (
        "Qwen/Qwen3-4B-Instruct-2507",
        "cdbee75f17c01a7cc42f958dc650907174af0554",
    ),
    "giga": (
        "iitolstykh/GigaCheck-Classifier-Multi",
        "1b885318d0317a7c7138a52b3b53e0c747604da4",
    ),
}
FILES = [
    "config.json",
    "model*.safetensors",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "*.model",
    "merges.txt",
    "vocab.json",
    "generation_config.json",
]


def fetch(name, weights_dir):
    from huggingface_hub import snapshot_download

    repo, revision = REVISIONS[name]
    return Path(
        snapshot_download(
            repo,
            revision=revision,
            local_dir=Path(weights_dir) / name,
            allow_patterns=FILES,
        )
    )


def resolve(name, weights_dir, *, offline=False):
    path = Path(weights_dir) / name
    if path.is_dir():
        return path
    if name in REVISIONS and not offline:
        return fetch(name, weights_dir)
    raise FileNotFoundError(f"Missing local weights: {path}")
