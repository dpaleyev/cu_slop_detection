#!/usr/bin/env bash
# Start from the distributed dataset, official public files and frozen model snapshots.
set -euo pipefail
cd "$(dirname "$0")/.."
export VECLIB_MAXIMUM_THREADS=3 OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=5
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=true
mkdir -p results/predictions
python scripts/prepare_inputs.py --check-cache public trimmed pairs robustness
python -m src.data.quality
python -m src.evaluation.fit
python -m src.evaluation.generalization
python -m src.evaluation.whitespace
python -m src.evaluation.windows
python -m src.evaluation.adapt --full
python -m src.evaluation.stress
python -m src.evaluation.baselines
python scripts/model_acceptance.py --device cuda
python - <<'PY'
import pandas as pd
p=pd.read_parquet("dataset/pairs.parquet").query("split == 'test'")
r=pd.read_parquet("dataset/robustness.parquet")
pd.concat([p,r],ignore_index=True)[["id","text"]].to_parquet("data/input/held.parquet",index=False)
PY
python predict.py --input data/input/held.parquet --output results/predictions/held.csv
python predict.py --input dataset/modern.parquet --output results/predictions/modern.csv
methods=()
while IFS=, read -r name rest; do
    if [[ "$name" != method ]]; then methods+=("oof_$name"); fi
done < results/adaptation.csv
python -m src.evaluation.measure --include "${methods[@]}" oof_stripped oof_surprise oof_char oof_style judge_zero final
python -m src.evaluation.transfer
