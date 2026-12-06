#!/usr/bin/env bash
# Reproduce stages 4 and 5 after stages 1-3 exist. No downloads or GPU needed.
# Artifacts are deliberately local and excluded from Git.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/collect_small_data.py --version v2
python scripts/train_small.py \
  --resume-from outputs/small-training-stage3 \
  --data-dir data/processed/compact-v2 \
  --replay-dir outputs/small-training-stage3 \
  --output-dir outputs/small-training-stage4 \
  --steps 3000 --learning-rate 0.0003 --eval-every 250 --eval-limit 96
python scripts/evaluate_compact.py \
  --model outputs/small-training-stage4 \
  --data data/processed/compact-v2/test.jsonl --limit 927 \
  --output outputs/small-training-stage4/full-test-audit.json
python scripts/evaluate_compact.py \
  --model outputs/small-training-stage4 \
  --data data/processed/compact-v2/test.jsonl --limit 96 --challenge \
  --output outputs/small-training-stage4/wording-challenge.json
python scripts/collect_small_data.py --version v3
python scripts/train_small.py \
  --resume-from outputs/small-training-stage4 \
  --data-dir data/processed/compact-v3 \
  --replay-dir outputs/small-training-stage3 \
  --output-dir outputs/small-training-stage5 \
  --steps 2000 --learning-rate 0.0002 --eval-every 500 --eval-limit 96
python scripts/evaluate_compact.py \
  --model outputs/small-training-stage5 \
  --data data/processed/compact-v2/test.jsonl --limit 96 --challenge \
  --output outputs/small-training-stage5/wording-challenge.json
python scripts/evaluate_compact.py \
  --model outputs/small-training-stage5 \
  --data data/processed/compact-v2/test.jsonl --limit 927 \
  --output outputs/small-training-stage5/full-v2-test-audit.json
