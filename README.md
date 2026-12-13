# Детектор сгенерированного текста

[Отчёт (PDF)](report/report.pdf) · [Метрики на public](results/metrics.csv) · [Доля генерации в Common Crawl](results/cc_share.csv) · [Датасет](#dataset)

GigaCheck читает начало и конец веб-страницы. По этим фрагментам четыре классификатора оценивают, сгенерирован ли текст, а логистическая регрессия объединяет их оценки.

На 4 113 документах public при разбиении по хостам модель получила **AP 0,9853** и **F1 0,9397**. Эту же выборку мы использовали для выбора модели и порога.

## Запуск

Команды рассчитаны на Bash в Linux x86-64. Понадобятся [uv](https://docs.astral.sh/uv/getting-started/installation/), одна NVIDIA GPU с поддержкой BF16 и около 30 ГБ на диске. Проверено на H100 80 ГБ с 64 ГБ RAM, Python 3.11 и PyTorch 2.8.0 с CUDA 12.8.

```bash
git clone https://github.com/dpaleyev/cu_slop_detection.git
cd cu_slop_detection
uv sync --frozen --extra models --python 3.11
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
```

### Веса

[Классификаторы и порог](https://drive.google.com/file/d/14bSEqlOvMekXIHHiRvvCCytTujTE-GUa/view) хранятся в `model.joblib`. Скрипт скачает [GigaCheck](https://huggingface.co/iitolstykh/GigaCheck-Classifier-Multi/tree/1b885318d0317a7c7138a52b3b53e0c747604da4) в `weights/giga/` (около 14 ГБ). После этого разметка работает без сети.

```bash
mkdir -p weights
uvx gdown --no-cookies 14bSEqlOvMekXIHHiRvvCCytTujTE-GUa -O weights/model.joblib &&
sha256sum -c configs/model.sha256 &&
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=180 python scripts/model_download.py --models giga
```

### Разметка

В `input.jsonl` на каждой строке должен быть один документ в UTF-8 с уникальным строковым `id`. Подойдёт и Parquet с теми же полями.

```json
{"id": "42", "text": "В декабре на озере появился первый лёд."}
```

```bash
python predict.py --input input.jsonl --output predictions.csv
```

На выходе получится CSV с заголовком `id,score,pred` и одной строкой на документ в исходном порядке. Чем выше `score`, тем больше текст похож на машинный. Это значение нельзя трактовать как вероятность. При `score >= -0.08804738399040302` модель ставит `pred=1`, иначе `pred=0`.

[Два прогона](report/report.pdf#page=14) одних и тех же 3 000 документов заняли 137,41 и 137,45 секунды. Оценки и метки совпали. Пиковый резерв видеопамяти составил 38,87 ГиБ, процесс занял до 5,61 ГиБ RAM.

<a id="public"></a>

## Проверка на примерах организаторов

```bash
mkdir -p data/public
uvx gdown --no-cookies 1n4SSQ0urwCAgPcroT7mgaU-LyWPRY9PH -O data/public/sample_input.jsonl
uvx gdown --no-cookies 1nviTR4MK5eZL5CbjhAd1VVQbhaeLHBWk -O data/public/public.parquet
sha256sum -c configs/official.sha256

python predict.py --input data/public/sample_input.jsonl --output sample.csv
python predict.py --input data/public/public.parquet --output predictions.csv
python evaluate.py --labels data/public/public.parquet --predictions predictions.csv --out check.json
```

Финальные классификаторы обучены на всём public, поэтому `check.json` служит только для проверки запуска. Для оценки качества смотрите строку `oof_multiview` в [таблице метрик](results/metrics.csv). При расчёте этих метрик из обучения и подбора порога исключали весь хост проверяемого документа.

<a id="dataset"></a>

## Датасет и эксперименты

[Архив](https://drive.google.com/file/d/10p_PmNm38rFewfuPpY3fHs8EUM-z_WbL/view) содержит 7 181 пару текстов на русском и английском, а также выборки для проверки устойчивости. Для разметки своего файла датасет не нужен.

```bash
mkdir -p dist
uvx gdown --no-cookies 10p_PmNm38rFewfuPpY3fHs8EUM-z_WbL -O dist/dataset.zip &&
sha256sum -c configs/dataset.sha256 &&
python -m zipfile -e dist/dataset.zip .
```

- [Карточка данных](dataset/DATA_CARD.md) и [сбор корпуса](dataset/BUILD.md)
- [Обучение и сравнение методов](docs/MODELS.md)
- [Пересчёт долей Common Crawl на CPU](docs/COMMON_CRAWL.md)
