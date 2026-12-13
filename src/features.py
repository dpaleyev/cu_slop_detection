"""Fit the vocabulary inside each fold. All style statistics are per-document."""

import itertools
import re
from collections import Counter
from math import log2, sqrt

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

MAX_CHARS = 10_000
WORD = re.compile(r"[^\W\d_]+")
SENTENCE = re.compile(r"[.!?…\n]+")
LIST_MARK = re.compile(r"(?m)^[ \t]*(?:[-+*•]|\d{1,3}[.)])\s+")
MARKS = (
    ".",
    ",",
    ":",
    ";",
    "!",
    "?",
    "—",
    "–",
    "-",
    "…",
    '"',
    "«",
    "(",
    "/",
    "%",
    "\n",
    "\n\n",
    "  ",
    "*",
    "#",
    "\x60",
    "|",
    "http",
    "’",
)


def _truncate(texts):
    return [t[:MAX_CHARS] for t in texts]


def make_tfidf(C=4.0, seed=42):
    """Same char_wb features, truncation and balanced loss as the public baseline."""
    return make_pipeline(
        FunctionTransformer(_truncate),
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            max_features=300_000,
            sublinear_tf=True,
            min_df=3,
        ),
        LogisticRegression(
            C=C, class_weight="balanced", max_iter=2000, random_state=seed
        ),
    )


def make_catboost(seed=42, depth=6, iterations=300):
    from catboost import CatBoostClassifier

    return CatBoostClassifier(
        depth=depth,
        iterations=iterations,
        random_seed=seed,
        auto_class_weights="Balanced",
        verbose=False,
        allow_writing_files=False,
    )


def _moments(lengths):
    count = max(1, len(lengths))
    mean = sum(lengths) / count
    std = sqrt(sum((x - mean) ** 2 for x in lengths) / count)
    return mean, std, std / max(1, mean)


def _style(text):
    text = text[:MAX_CHARS]
    n = max(1, len(text))
    words = WORD.findall(text.lower())
    counts = Counter(words)
    nw = max(1, len(words))
    sentences = [s.strip() for s in SENTENCE.split(text) if s.strip()]
    line_lengths = [len(line) for line in text.splitlines() if line.strip()]
    starters = [s.split(None, 1)[0].lower() for s in sentences]
    return [
        *(text.count(mark) / n for mark in MARKS),
        *(
            sum(map(fn, text)) / n
            for fn in (str.isupper, str.isdigit, str.isspace, str.isalpha)
        ),
        len(LIST_MARK.findall(text)) / max(1, len(line_lengths)),
        len(set(starters)) / max(1, len(starters)),
        len(counts) / nw,
        sum(c == 1 for c in counts.values()) / nw,
        max(counts.values(), default=0) / nw,
        -sum((c / nw) * log2(c / nw) for c in counts.values()),
        len(set(itertools.pairwise(words))) / max(1, nw - 1),
        len(set(zip(words, words[1:], words[2:]))) / max(1, nw - 2),
        *_moments(list(map(len, words))),
        *_moments(list(map(len, sentences))),
        *_moments(line_lengths),
    ]


def style_features(texts):
    return np.asarray([_style(t) for t in texts], dtype=np.float32)
