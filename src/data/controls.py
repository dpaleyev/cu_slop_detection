"""Fixed, interpretable controls computed independently of the class label."""

import math
import re
from collections import Counter

# Fixed before scoring. A topic tag is a coarse lexical proxy, not a human annotation.
STEMS = {
    "health": "health|medicin|disease|patient|medical|hospital|clinic|therap|врач|здоров|лечени|больниц|пациент|заболев|медицин",
    "education": "school|universit|student|education|teach|college|course|университет|учеб|школ|студент|образован|курс|учител",
    "finance": "bank|money|credit|financ|econom|invest|loan|income|tax|банк|денег|деньг|кредит|экономик|финанс|доход|инвест|налог",
    "culture": "music|film|movie|theat|song|artist|book|музык|фильм|кино|театр|книг|песн|артист",
    "technology": "comput|software|smartphone|device|internet|server|program|технологи|компьютер|устройств|интернет|сервер|программ|смартфон",
    "travel": "travel|touris|hotel|airport|holiday|flight|beach|отел|путешеств|турист|гостиниц|аэропорт|пляж|рейс",
    "politics": "government|election|politic|president|parliament|governor|государств|президент|выбор|власт|политик|правительств",
    "sports": "game|football|sport|athlet|soccer|player|champion|игр|футбол|спорт|матч|команд|чемпион",
    "commerce": "price|order|store|deliver|product|shop|sale|buy|цен|товар|продаж|заказ|доставк|магазин|купить",
    "food": "recipe|kitchen|restaurant|cook|meal|food|cafe|рецепт|питани|кухн|блюд|приготов|кафе|ресторан",
}
TOPIC_RE = re.compile(
    r"\b(?:" + "|".join(f"(?P<{k}>{v})" for k, v in STEMS.items()) + ")", re.IGNORECASE
)
LIST_RE = re.compile(r"(?m)^\s*(?:[-*+•▪]|\d{1,2}[).])\s+")
MD_RE = re.compile(r"(?m)^\s*(?:#{1,6}|>)\s+|\*\*|`{1,3}|\[[^\]]+\]\(")


def features(text, lang):
    topics = Counter(m.lastgroup for m in TOPIC_RE.finditer(text))
    top = topics.most_common(1)
    return {
        "log_length": math.log1p(len(text)),
        "lang": lang,
        "has_newline": int("\n" in text),
        "list": int(bool(LIST_RE.search(text))),
        "markdown": int(bool(MD_RE.search(text))),
        "topic": top[0][0] if top else "other",
    }
