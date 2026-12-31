#!/bin/bash
# Run DART on one dataset and training budget. Usage: bash scripts/run_dart.sh pems k3 43 0
set -e
cd "$(dirname "$0")/.."
DATASET=${1:-pems}
BUDGET=${2:-k3}
SEED=${3:-43}
GPUID=${4:-0}
PY=${PY:-python}
$PY main.py --conf configs/${DATASET}_dart_${BUDGET}.json --gpuid ${GPUID} --seed ${SEED} --load_first_year 0
