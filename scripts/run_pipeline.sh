#!/usr/bin/env bash
# Lightweight pipeline runner: unit tests, data prep, then dry-run training and evaluation.
# Override the interpreter with PYTHON=/path/to/python ./scripts/run_pipeline.sh
set -euo pipefail
PYTHON="${PYTHON:-python3}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "==> Unit tests"
"$PYTHON" -m unittest discover -s tests -t . -q

echo "==> Preparing splits"
"$PYTHON" -m src.data_prep --dataset user_story_dataset.json --output-dir outputs

echo "==> Dry-run training (tokenize + stats)"
"$PYTHON" -m src.train_lora --train-file outputs/train.jsonl --validation-file outputs/validation.jsonl --dry-run

echo "==> Dry-run evaluation (references scored against themselves)"
"$PYTHON" -m src.evaluate --test-file outputs/test.jsonl --dry-run

echo "Pipeline dry-run complete. For full training, remove --dry-run and ensure model and GPU availability."
