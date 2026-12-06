#!/usr/bin/env bash
# Requires the stage-5 local checkpoint; refuses to overwrite phase-6 output.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/collect_structured_data.py
python scripts/train_small.py \
  --resume-from outputs/small-training-stage5 \
  --data-dir data/processed/compact-structured-v1 \
  --replay-dir outputs/small-training-stage5 \
  --output-dir outputs/small-training-stage6 \
  --steps 3000 --learning-rate 0.0003 --eval-every 500 --eval-limit 64 --save-best
python scripts/evaluate_compact.py \
  --model outputs/small-training-stage6 \
  --data data/processed/compact-structured-v1/test.jsonl --limit 729 \
  --output outputs/small-training-stage6/full-structured-test.json
python scripts/evaluate_compact.py \
  --model outputs/small-training-stage6 \
  --data data/benchmarks/generalization-v1.jsonl --limit 48 \
  --output outputs/small-training-stage6/generalization-v1-audit.json
