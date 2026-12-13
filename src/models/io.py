import json
from pathlib import Path

import numpy as np


def read_documents(path):
    if str(path).lower().endswith(".parquet"):
        import pyarrow.parquet as pq

        table = pq.read_table(path, columns=["id", "text"])
        ids, texts = table["id"].to_pylist(), table["text"].to_pylist()
    else:
        ids, texts = [], []
        with Path(path).open(encoding="utf-8") as src:
            for line in src:
                row = json.loads(line)
                ids.append(row["id"])
                texts.append(row["text"])
    if not all(isinstance(value, str) for values in (ids, texts) for value in values):
        raise ValueError("Both id and text must be strings")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate input id")
    return np.asarray(ids, dtype=str), texts
