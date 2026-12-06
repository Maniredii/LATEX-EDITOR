#!/usr/bin/env bash
# End-to-end pipeline: dataset -> training -> evaluation.
# Usage: bash scripts/run_pipeline.sh [--smoke-test]
set -euo pipefail
cd "$(dirname "$0")/.."

SMOKE=""
if [[ "${1:-}" == "--smoke-test" ]]; then
  SMOKE="--smoke-test"
fi

echo "== 1/3 Building dataset =="
python src/dataset/build_dataset.py --num-examples 600 --output-dir data/processed

echo "== 2/3 Validating dataset =="
python src/dataset/validate.py data/processed/train.jsonl data/processed/val.jsonl data/processed/test.jsonl

echo "== 3/3 Training =="
python src/training/train.py --config configs/training_config.yaml $SMOKE

echo "== Done =="
echo "Evaluate with:"
echo "  python src/training/evaluate.py --data data/processed/test.jsonl --adapter outputs/latex-lora"
echo "Generate with:"
echo "  python src/inference/generate.py --prompt 'Create a resume for Alice Johnson' --adapter outputs/latex-lora"
echo "Demo with:"
echo "  python src/inference/app.py --adapter outputs/latex-lora"
