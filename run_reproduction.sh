#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python}"

"$PYTHON" scripts/verify_package.py
"$PYTHON" scripts/train_integrated_model.py --train-variant baseline --seed 42 --tagged-output --epochs 100 --batch-size 8 --patience 20
"$PYTHON" scripts/train_integrated_model.py --train-variant coupled --seed 42 --tagged-output --epochs 100 --batch-size 8 --patience 20
"$PYTHON" scripts/evaluate_integrated_model.py --make-figures

