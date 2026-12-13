# Как повторить обучение и оценку детекторов

Команды выполняются по порядку из корня проекта в Bash на Linux с NVIDIA GPU и поддержкой BF16. Для повторного эксперимента используйте чистую рабочую копию. Скрипты перезаписывают файлы в `data/input/`, `data/cache/` и обученные модели в `weights/{ft,pair}/`. Для этого этапа vLLM не нужен.

## 1. Данные и окружение

Скачайте [файлы организаторов](../README.md#public) в `data/public/`. Для оценки нужен `public.parquet`, для проверки запуска нужен `sample_input.jsonl`.

После клонирования репозитория скачайте четыре файла Parquet в `dataset/` по инструкции в разделе [загрузка датасета](../README.md#dataset). Для расчёта признаков нужны `pairs.parquet` и `robustness.parquet`. Срез `large` уже включает примеры из `qwen32.parquet`. Для сравнения двух генераторов скрипт [reproduce.sh](../scripts/reproduce.sh) отдельно читает `modern.parquet`. Подробности есть в [карточке данных](../dataset/DATA_CARD.md) и [инструкции по сборке](../dataset/BUILD.md).

```bash
uv sync --frozen --extra models --extra research --extra dev --python 3.11
source .venv/bin/activate
python - <<'PY'
import torch
print(torch.__version__, torch.version.cuda)
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
PY
sha256sum -c configs/official.sha256
python scripts/prepare_inputs.py
python scripts/prepare_inputs.py --check
```

`prepare_inputs.py` сохраняет порядок и строковые идентификаторы. На этапе извлечения признаков модели читают только `id` и `text`. Для обучения E5 сохранены также поля разбиения и разметки.

| Файл в `data/input/` | Строк | Содержимое |
|---|---:|---|
| `public.parquet` и `public.jsonl` | 4 113 | `id, text` из официальной таблицы без изменений |
| `trimmed.parquet` | 4 113 | Те же `id`, для каждого текста только `str.rstrip()` |
| `pairs.parquet` | 14 362 | `id, text, split, group_id, label, generator` |
| `robustness.parquet` | 2 556 | `id, text` всех контрольных примеров |

В официальной таблице `rstrip()` меняет 3 120 человеческих текстов и ни одного машинного. Это контроль влияния пробельных символов в конце документа. Сохраните оба варианта, включая начальные пробелы. Исходная таблица с метками нужна также для оценки.

## 2. Исходные веса

Для загрузки нужен доступ к Hugging Face. Скрипт выбирает версии из [src/models/weights.py](../src/models/weights.py) и складывает токенизаторы, конфигурации и файлы safetensors в `weights/<имя>/`.

| Имя | Репозиторий | Ревизия |
|---|---|---|
| `e5` | [intfloat/multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base) | `d128750597153bb5987e10b1c3493a34e5a4502a` |
| `giga` | [iitolstykh/GigaCheck-Classifier-Multi](https://huggingface.co/iitolstykh/GigaCheck-Classifier-Multi) | `1b885318d0317a7c7138a52b3b53e0c747604da4` |
| `judge` | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | `cdbee75f17c01a7cc42f958dc650907174af0554` |

```bash
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=150
python -u scripts/model_download.py --weights-dir weights --models e5 giga judge
```

Если загрузка прервалась, повторите команду до успешного завершения. Следующие шаги используют только локальные веса.

## 3. Обучение двух классификаторов E5

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=true
python -u scripts/train_e5.py --input data/input/pairs.parquet --output-dir weights \
  --models ft pair --epochs 2 --batch-size 32 --lr 2e-5 --seed 42 \
  --rank-weight 0.5 --device cuda --offline
```

Обе модели начинают с `e5`. В полном батче 16 пар из 5 025 обучающих пар. В каждой паре первым идёт человеческий текст. Для `ft` оптимизируется перекрёстная энтропия. Для `pair` к ней прибавляется среднее `0.5 × softplus(s_human − s_llm)`, где `s` — разность логитов классов 1 и 0. Для каждого варианта скрипт выбирает лучшую эпоху по average precision на 1 079 парах `val` и сохраняет модель, токенизатор и `training.json`. Оставшиеся 1 077 пар `test` в выборе эпохи не участвуют.

## 4. Основные кэши

```bash
python -u scripts/extract_models.py --input data/input/public.parquet \
  --output-dir data/cache/public --models e5 giga judge --batch-size 32 --device cuda --offline
python -u scripts/extract_models.py --input data/input/public.parquet \
  --output-dir data/cache/public --models ft pair --batch-size 48 --device cuda --offline
python -u scripts/extract_models.py --input data/input/trimmed.parquet \
  --output-dir data/cache/trimmed --models giga --batch-size 48 --device cuda --offline
for name in pairs robustness; do
  python -u scripts/extract_models.py --input "data/input/$name.parquet" \
    --output-dir "data/cache/$name" --models e5 ft pair giga judge \
    --batch-size 48 --device cuda --offline
done
```

Каждая модель записывает свой NPZ с массивом `id` в исходном порядке. В таблице `N` обозначает число документов конкретного набора.

| Файл | Массивы признаков | Как получены |
|---|---|---|
| `e5.npz` | `e5` (N, 768) | Среднее по токенам без заполнения, затем нормировка L2 |
| `ft.npz`, `pair.npz` | `ft`, `pair` по (N,) | Разность логитов классов 1 и 0 |
| `giga.npz` | `giga` (N,), `eos` (N, 4096) | Логит AI минус логит human и представление EOS последнего слоя |
| `judge.npz` | `judge` (N,) | Разность логитов первого ответа «1» и «0» на инструкцию `JUDGE_INSTRUCTION` |

[Токенизация](../src/models/neural.py) начинается с первых 12 000 символов. E5 получает префикс `query: ` и до 512 токенов. У GigaCheck переводы строк заменяются пробелами, к 1 022 токенам текста добавляются BOS и EOS. У Qwen лимит 1 022 токена относится только к документу, инструкция и начало ответа сохраняются. Дописывать ответ модели не нужно.

## 5. Окна GigaCheck и статистики Qwen

Эти два расчёта нужны только для `public`.

```bash
python -u scripts/extract_windows.py --input data/input/public.parquet \
  --output-dir data/cache/public --window last --batch-size 48 --device cuda
python -u scripts/extract_surprise.py --input data/input/public.parquet \
  --output-dir data/cache/public --batch-size 16 --device cuda --offline
```

- [Сравнение окон](../src/evaluation/windows.py) берёт начало документа из `data/cache/trimmed/giga.npz`, ключ `eos`. Отдельный `first.npz` не нужен. Для конца документа [код окон](../src/models/windows.py) применяет `strip()`, берёт последние 12 000 символов и до 1 022 последних токенов в прямом порядке. В `last.npz` находятся три массива FP16 размера (4 113, 4096). `eos` содержит векторы EOS последнего слоя, `mid` — EOS слоя с индексом 23, `mean` — среднее по содержимому этого слоя без BOS, EOS и заполнения.
- [Расчёт surprise](../src/models/surprise.py) повторно использует `weights/judge` для оценки вероятностей токенов самого текста. Вход — `text.strip()[:12000].rstrip()`, до 1 024 токенов без шаблона чата. Первый токен даёт контекст, последний исключён из целевых. В `surprise.npz` записаны `surprise` (4 113, 126) и `names` (126,). Параметр `--chunk-size` ограничивает число позиций, для которых одновременно вычисляются логиты всего словаря.

При нехватке видеопамяти уменьшите `--batch-size` при извлечении признаков и при необходимости `--chunk-size` для surprise. Переобучение с другим размером батча изменит число шагов оптимизатора. Даже при фиксированном seed результаты вычислений BF16 на разных GPU могут немного отличаться.

## 6. Полный прогон и проверка метрик

После разделов 1–5 выполните из корня проекта в том же окружении следующие команды. Тесты можно запустить сразу после установки зависимостей из раздела 1. Для полного прогона нужна одна GPU.

```bash
python -m pytest -q
bash scripts/reproduce.sh
```

[Скрипт](../scripts/reproduce.sh) проверяет 18 файлов NPZ, обучает классификаторы и ансамбли, выбирает пороги и проверяет перенос на другие генераторы и жанры. Он перезаписывает `weights/model.joblib` и результаты эксперимента. Если вы меняли тексты или веса, пересчитайте соответствующие признаки перед запуском. Проверка кэшей сверяет идентификаторы и размеры массивов, но при сохранении тех же `id` подмену текста не обнаружит.

Скрипт обновляет [таблицу метрик 33 вариантов на public](../results/metrics.csv). Прогнозы сохраняются в `results/predictions/`, метрики с интервалами в `results/metrics/*.json`, замеры времени и памяти в `results/acceptance.json`. [Результаты замеров](../report/report.pdf#page=14) приведены в приложении D. Для оценки Common Crawl есть [отдельная инструкция](COMMON_CRAWL.md).

Чтобы перепроверить две строки сводки официальным скриптом после полного прогона, выполните

```bash
python evaluate.py --labels data/public/public.parquet \
  --predictions results/predictions/oof_multiview.csv --out validation.json
python evaluate.py --labels data/public/public.parquet \
  --predictions results/predictions/final.csv --out check.json
```

Для оценки качества используйте `validation.json`. В `oof_multiview.csv` каждый документ оценён моделью, которая при обучении и подборе порога не видела его хост. Конфигурацию выбирали по public, поэтому это валидация. Файл `check.json` служит для проверки запуска. Прогнозы `final.csv` получены после повторного обучения на всех строках public.
