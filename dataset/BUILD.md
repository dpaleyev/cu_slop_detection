# Как повторить сбор корпуса

После клонирования репозитория скачайте четыре готовых файла Parquet в `dataset/` по инструкции в разделе [загрузка датасета](../README.md#dataset). Для проверки качества основного корпуса нужны `pairs.parquet`, `robustness.parquet` и официальный файл `data/public/public.parquet`. Выполните команды из корня проекта.

```bash
uv sync --frozen --extra research --extra dev
.venv/bin/python -m pytest -q tests/test_corpus.py
.venv/bin/python -m src.data.quality
```

Скрипт проверяет готовые пары и записывает в `dataset/quality.json` размеры выборок, результаты поиска дубликатов и метрики до и после выравнивания. Повторно генерировать тексты для этого не нужно. Независимая сверка с тремя частями [LLMTrace classification](https://huggingface.co/datasets/iitolstykh/LLMTrace_classification) требует ещё около 2 ГБ локального диска.

```bash
.venv/bin/python -m src.data.trace --final
```

## Пересборка с исходных страниц

Команды выполняются из корня на чистом рабочем каталоге. В первый раз нужны `curl` и доступ к публичным файлам Hugging Face. Загрузчик сверяет контрольные суммы с [sources.json](sources.json). Кэш исходников, промежуточные запросы и ответы записываются под `data/corpus/`.

```bash
.venv/bin/python -m src.data.sources
.venv/bin/python -m src.data.prepare
.venv/bin/python -m src.data.large prepare
.venv/bin/python -m src.data.language_audit
.venv/bin/python -m src.data.trace
```

Проверка пересечений из предыдущего блока с `--final` работает с конечными текстами. Вызов без флага проверяет 7680 исходных фрагментов до генерации и публичную выборку. Для каждого текста проверяется точное совпадение после нормализации Unicode NFKC, регистра и пробелов. Для фрагментов с минимум 20 различными пятисловными шинглами дополнительно ищется покрытие не менее 80% их шинглов одним документом. В журнале отдельно отмечаются пары с коэффициентом Жаккара от 0,8. Сравнение проводится с полем `text`, включая человеческие и машинные тексты всех трёх частей указанной версии. Оно не распространяется на прочие источники предобучения.

## Генерация на GPU

Генерация выполнена на Linux с NVIDIA B200 в отдельном окружении. Для компиляции Triton на Debian/Ubuntu нужен пакет `build-essential`. Проверенные версии — PyTorch 2.9.1+cu128, transformers 4.57.6 и vLLM 0.15.1. Если CPU и GPU находятся на разных машинах, достаточно переносить файлы заданий и результаты, сохраняя их относительные пути. На GPU требуются `scripts/generate_corpus.py`, `src/generation/prompts.py` и соответствующий локальный снимок модели. Команды ниже предполагают доступ к обоим окружениям из одного рабочего каталога.

```bash
uv venv --python 3.11 data/corpus/gpu
uv pip install --python data/corpus/gpu/bin/python --index-url https://download.pytorch.org/whl/cu128 'torch==2.9.1+cu128'
uv pip install --python data/corpus/gpu/bin/python 'vllm==0.15.1' 'transformers==4.57.6'
.venv/bin/python scripts/corpus_download.py qwen nemo phi large
```

Для каждого запуска сохраняется отдельный файл. При повторном запуске с тем же путём скрипт пропустит уже записанные ответы с совпадающими хешами запросов. При необходимости распределить запросы между процессами можно использовать `--shards N --shard I` и разные пути вывода. Переменная `GPU_PYTHON` указывает на интерпретатор с vLLM.

```bash
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
GPU_PYTHON=data/corpus/gpu/bin/python
C=data/corpus
generate_slice() {
    "$GPU_PYTHON" -u scripts/generate_corpus.py --model "$1" \
      --model-path "$C/models/$2" --jobs "$C/$3.jsonl" --output "$C/$4.jsonl" \
      --batch-size 256 --max-model-len 6144 --eager --attention-backend TRITON_ATTN
}
generate_slice qwen qwen jobs pred/qwen
generate_slice nemo nemo jobs pred/nemo
.venv/bin/python -m src.data.assemble attacks
cat "$C/jobs.jsonl" "$C/attacks.jsonl" > "$C/phi_all.jsonl"
generate_slice phi phi phi_all pred/phi
generate_slice qwen large large large/qwen32
```

Задания для изменения текстов формируются по первым успешным ответам Qwen и Nemo до учёта повторных попыток. Для Qwen3-32B используется шаблон семейства `qwen` с другим путём к весам. Вывод крупной модели хранится отдельно от первичных ответов.

```bash
for name in qwen nemo phi; do
    .venv/bin/python -m src.data.assemble audit --models "$name" --retry-jobs "$C/retry_$name.jsonl"
    if test -s "$C/retry_$name.jsonl"; then
        generate_slice "$name" "$name" "retry_$name" "pred/retry_$name"
    fi
done
```

## Сборка и проверка

```bash
.venv/bin/python -m src.data.language_audit --generated
.venv/bin/python -m src.data.large export
.venv/bin/python -m src.data.assemble all --retry 1 --large dataset/qwen32.parquet
.venv/bin/python -m src.data.generation_stats
.venv/bin/python -m src.data.quality
.venv/bin/python -m src.data.trace --offline --final
```

Экспорт проверяет уникальность идентификаторов, парность, длины, разделение исходных страниц и доменов, ссылки на родителей тестовых вариантов. Ответы с неудовлетворительным качеством исключаются с записью причины. Отсутствие результата для обязательного первичного задания останавливает сборку. Для каждой повторной попытки валидируется отпечаток задания. Скрипт `generation_stats` записывает статистику первичных и повторных запросов в `dataset/generation.json`. В команде проверки языков используется та же модель fastText, что и при разметке исторических срезов. Таблицы кандидатов на ручную проверку сохраняются в `data/corpus/language_review*.csv`. Решения проверки зафиксированы в [language_exclusions.csv](language_exclusions.csv).

## Сравнение Qwen3-32B и Qwen3.6-35B-A3B

Для этой проверки нужны исходные `data/corpus/large_sources.jsonl`, `data/corpus/large.jsonl`, `data/corpus/large/qwen32.jsonl` и `dataset/qwen32.parquet` из предыдущих шагов. Список заданий и начальные значения генератора случайных чисел общие. Различаются веса и шаблоны токенизаторов. Для Qwen3.6 используется отдельное окружение с поддержкой модели. На B200 использованы PyTorch 2.11.0, BF16 и Triton.

```bash
.venv/bin/python scripts/corpus_download.py modern --root weights
uv venv --python 3.11 modern-env
uv pip install --python modern-env/bin/python 'vllm==0.20.2' 'transformers==4.57.6'
uv pip install --python modern-env/bin/python 'nvidia-cutlass-dsl[cu13]==4.5.2'
export VLLM_USE_DEEP_GEMM=0 VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=6
modern-env/bin/python -u scripts/generate_corpus.py --model qwen \
  --model-path weights/modern --jobs data/corpus/large.jsonl \
  --output data/corpus/modern/qwen36.jsonl --batch-size 256 \
  --max-model-len 6144 --eager --text-only --attention-backend TRITON_ATTN
.venv/bin/python -m src.data.modern
.venv/bin/python -m src.data.modern --trace
```

Флаг `--text-only` отключает изображения и видео, задаёт Triton для MoE и GDN. В контрольном прогоне получено 400 ответов, 177 461 выходной токен за 188,2 с генерации. Результат может различаться на другом оборудовании. Скрипт проверяет отпечатки всех запросов и сверяет прежние пары с `qwen32.parquet`. Он сохраняет `dataset/modern.parquet` и только поля `id, text` в `data/input/modern.parquet`. Ключ `--check` позволяет пройти сборку без сохранения. Отдельный вызов с `--trace` проверяет готовый набор по локальному кэшу LLMTrace из раздела об исходных данных и сверяет SHA-256 трёх файлов с [контрольными суммами](../src/data/trace.py).

Если `dataset/modern.parquet` уже есть, вход для инференса можно восстановить без генерации.

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import pandas as pd
from src.data.assemble import store
frame = pd.read_parquet("dataset/modern.parquet", columns=["id", "text"])
store(frame, Path("data/input/modern.parquet"))
PY
```
