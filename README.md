# LATEX-EDITOR

An AI model that generates **compilable LaTeX documents** (Overleaf-style) from
natural-language prompts — resumes, research papers, theses, reports,
presentations, letters, invoices, and more.

The project fine-tunes an open code LLM (default: `Qwen/Qwen2.5-Coder-1.5B-Instruct`)
with **supervised fine-tuning + LoRA/QLoRA** on a synthetic dataset built from
seed LaTeX templates. See [PLAN.md](PLAN.md) for the full training plan.

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Build the dataset (600 examples across 12 categories)
python src/dataset/build_dataset.py --num-examples 600 --output-dir data/processed

# 3. Validate the dataset
python src/dataset/validate.py data/processed/train.jsonl data/processed/val.jsonl data/processed/test.jsonl

# 4. Train (GPU recommended; --smoke-test runs a tiny CPU job with gpt2)
python src/training/train.py --config configs/training_config.yaml
python src/training/train.py --smoke-test

# 5. Evaluate (compile success rate + BLEU/ROUGE)
python src/training/evaluate.py --data data/processed/test.jsonl --adapter outputs/latex-lora

# 6. Generate a document from a prompt
python src/inference/generate.py --prompt "Create a resume for Alice Johnson" --adapter outputs/latex-lora --output output.tex

# 7. Or launch the Gradio demo
python src/inference/app.py --adapter outputs/latex-lora
```

Or run steps 1–4 in one go:

```bash
bash scripts/run_pipeline.sh            # full training (GPU)
bash scripts/run_pipeline.sh --smoke-test   # CPU smoke test
```

## Project layout

```
configs/            Model, training and dataset configs (YAML)
data/
  templates/        Seed LaTeX templates, one per category (12 total)
  processed/        Generated JSONL dataset (train/val/test)
src/
  dataset/          build_dataset.py (template -> prompt/LaTeX pairs),
                    validate.py (structural LaTeX validation)
  training/         train.py (SFT + LoRA), evaluate.py (compile rate, BLEU)
  inference/        generate.py (CLI), app.py (Gradio demo)
  utils/            latex_utils.py (validation, sanitization, compilation)
scripts/            run_pipeline.sh
tests/              pytest unit tests
outputs/            Trained adapters (git-ignored)
```

## Dataset format

Each line of `data/processed/*.jsonl`:

```json
{"prompt": "Create a resume for ...", "latex_code": "\\documentclass{...}...",
 "category": "resume", "complexity": "medium", "packages": ["geometry"],
 "compiles": true}
```

Categories: `resume`, `research_paper`, `thesis`, `report`, `presentation`,
`cover_letter`, `formal_letter`, `assignment`, `article`, `book`, `poster`,
`invoice`.

## Configuration

- `configs/model_config.yaml` — base model (default Qwen2.5-Coder-1.5B), 4-bit QLoRA
- `configs/training_config.yaml` — LoRA rank, learning rate, epochs, batch size, smoke-test overrides
- `configs/dataset_config.yaml` — number of examples, categories, split ratios

## Notes

- Real compilation checks (`--compile` / compile success rate) require a TeX
  installation (`pdflatex`, `xelatex`, or `lualatex`). Without one, the pipeline
  falls back to structural validation (balanced braces/environments/math,
  required document commands).
- Training on a GPU (e.g. Colab T4) is recommended; the `--smoke-test` mode
  verifies the full pipeline on CPU with `gpt2`.

## Tests

```bash
pip install pytest pyyaml
pytest tests/ -v
```
