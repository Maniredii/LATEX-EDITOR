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

# 7. Or launch the browser-local workspace
python src/inference/app.py --adapter outputs/latex-lora
```

After installing dependencies, run dataset building, validation and training together:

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
  inference/        generate.py (CLI), app.py (browser-local workspace)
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

## GPU training notebook

Open [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) in Google
Colab and select a GPU runtime. The notebook checks out the implementation
branch, builds approximately 5,000 template-based examples, trains a QLoRA
adapter, evaluates it, and lets you download it. Training automatically falls
back from BF16 to FP16 on GPUs such as the T4.

## Verification status and limitations

- 15 unit tests pass. The larger generated dataset contains 4,992 structurally
  valid examples (the builder allocates equal counts across 12 categories).
- CPU smoke training completed with a tiny randomly initialized local model.
  This checks plumbing, not document-generation quality.
- Reference-only evaluation scores are sanity checks, **not trained-model
  accuracy**. Template variants are not a diverse, independently held-out
  benchmark; review and diversify the data before production training.
- The workspace serves successfully, but generating documents requires
  model weights. No production adapter is included.
- Full Qwen GPU training and PDF compilation have not been verified here:
  this sandbox has no GPU or TeX engine and cannot access HuggingFace.

## Small offline CPU training

```bash
python scripts/train_small.py --steps 200
```

No model download is required. This trains a 290,112-parameter GPT-2 from
scratch on 112 short synthetic articles, with 16 held-out template combinations.
Weights, tokenizer, data, a generated sample and `results.json` are saved to
`outputs/small-training/` (ignored by Git).

A local 200-step run reduced held-out response loss from 6.0729 to 0.1648.
The sample had valid LaTeX structure but did **not** follow the requested topic,
author or section. This demonstrates format learning, not reliable instruction
following. These template-only validation results are not a production benchmark.

### Continue training a saved tiny model

```bash
python scripts/train_small.py --resume-from outputs/small-training \
  --output-dir outputs/small-training-stage2 --steps 1000 --learning-rate 0.0005
```

Continuation reuses saved weights, tokenizer and data, with a fresh optimizer.
The script evaluates all 16 held-out prompts before and after training and
records exact-match, per-field accuracy and structural validity. The measured
second-stage run improved exact match from 0/16 to 16/16 on this narrow task;
see [the results and limitations](docs/small-training-results.md).

### Collect more synthetic data and train

```bash
python scripts/collect_small_data.py
python scripts/train_small.py --resume-from outputs/small-training-stage2 \
  --data-dir data/processed/compact-v1 \
  --output-dir outputs/small-training-stage3 --steps 2000 --learning-rate 0.0005
```

This assembles 1,152 original synthetic pairs for compact articles, reports and
books, grouped by target to prevent train/validation/test duplication. The
measured run achieved 98/117 exact-match test outputs; all test outputs passed
structural checks. See [data provenance, results and limitations](docs/compact-training-results.md).

### Expanded training and prompt generalization

After stages 1–3, reproduce the next two CPU cycles with fresh output paths:

```bash
bash scripts/run_more_training.sh
```

This assembles 9,216 v2 pairs and 18,432 v3 pairs, then trains for 3,000 + 2,000
additional steps with 25% previous-training-data replay. Generation audits
cover the full 927-prompt v2 test and a 96-prompt unseen-wording probe. The saved
stage-5 checkpoint reached 927/927 on the former and 89/96 on the latter;
these adaptively inspected synthetic sets are not an independent production
benchmark. See [expanded results and evaluation boundaries](docs/expanded-training-results.md).

## Fresh generalization check and trained-model demo

The new, separately assembled 48-example probe exposed the current model's
limits: **0/48 exact matches** and **26/48 structurally valid outputs** on unseen
vocabulary, math, tables and two-section requests. It has not been used for
training. See [the baseline and limitations](docs/fresh-benchmark-results.md).
These results qualify—not replace—the high scores on familiar templates.

```bash
# Uses the saved stage-5 checkpoint when available
OMP_NUM_THREADS=2 python src/inference/app.py

# Reproduce the fresh audit
python scripts/evaluate_compact.py --model outputs/small-training-stage5 \
  --data data/benchmarks/generalization-v1.jsonl --limit 48 \
  --output outputs/small-training-stage5/fresh-benchmark-v1.json
```

The demo includes supported-task examples and downloadable `.tex` files, caches
one model between requests, and bounds generation to its context window.
PDF compilation is disabled unless explicitly enabled with `--enable-compilation`.
Only enable it for trusted input in an isolated environment: disabling shell
escape does not make TeX a sandbox. A CPU-only GitHub Actions workflow now runs
unit tests and checks frozen benchmark reproducibility without model downloads.

### Folio workspace UI

The demo now uses a responsive two-panel workspace with local-only styling:

- Guided article/report/book briefs with editable prompts and three working starters.
- Native editable source, a read-only highlighted tab, and browser-local copy/download controls.
- A document outline (explicitly not a rendered PDF), line/character statistics,
  and contextual generation/error states.
- Source downloads always contain the current text. **Check structure** explicitly
  asks the server to validate it. **Clear draft** can be undone until the next edit.
- Accessible field labels, visible focus indicators, mobile stacking and an
  experimental-model notice. No remote fonts or external design assets.

Run `python src/inference/app.py` and open the live preview. These are interface
improvements only; the model's limitations and opt-in PDF policy are unchanged.

### Editor reliability fixes and phase 6

The main source editor now uses a native text area; **Highlighted source** is a
read-only companion tab. Failed generation preserves existing work. Editing,
importing, copying, downloading and local autosave no longer use server callbacks.
You can edit while generating; a late response offers a separate draft rather
than overwriting your changes. **Import .tex** reads UTF-8 files up to 128 KiB
locally, and import errors do not erase the draft.

Another 3,000 CPU steps trained on 6,912 new structured synthetic pairs, with
25% previous-training-data replay and validation-only best-checkpoint selection.
Full new-test exact match was **528/729 (72.4%)**; table cells remain unreliable.
The older generalization probe still scored **0/48 exact matches**—well-formed
output is not the same as correct content. See [phase-6 results and limitations](docs/phase6-results.md).

```bash
# Requires the saved stage-5 checkpoint; use fresh output directories
bash scripts/run_phase6.sh
# Prefers the stage-6 checkpoint once it exists
python src/inference/app.py
```

Optional browser regression (requires a separately installed Playwright and its
Chromium browser; the UI itself does not depend on Node or Playwright):

```bash
npm install --prefix /tmp/folio-browser playwright
/tmp/folio-browser/node_modules/.bin/playwright install chromium
NODE_PATH=/tmp/folio-browser/node_modules node scripts/check_editor.cjs
```

The browser script defaults to `http://127.0.0.1:7860/` on the same machine as
the running app; set `FOLIO_URL` for another deployment. This is test tooling,
not a browser-facing service URL in the app.

### Fix for “connection to the server was lost” while typing

**Hard-refresh once after this update** to remove the old Gradio runtime from an
already-open tab. The default app now uses static HTML/JavaScript plus ordinary
FastAPI HTTP endpoints—not Gradio event streams. The command stays the same:

```bash
python src/inference/app.py
```

Typing, deleting, guided fields, outlining, import, copy, `.tex` export and
local draft recovery make **zero API requests**. Once loaded, the editor keeps
working during a network outage. Drafts are stored in this browser's local
storage for the current origin; they are not uploaded or used for training.
For sensitive documents, remember that another user of the same browser profile
may be able to recover the local draft. Clearing the source also saves its empty
state; browser storage can be removed through browser site settings.

Only explicit Generate, Check structure and optional Compile PDF actions use
the backend. Failure preserves the draft and provides a retryable message.
This shared fix applies to every local model or adapter; **model retraining is
not needed for connectivity**. Generation still requires working model weights
and suitable hardware. The old research UI is opt-in via `--legacy-gradio`.
See [connectivity diagnosis and verification](docs/editor-connectivity.md).

Tests now include `python -m pytest tests/ -q`, browser-local helper tests with
`node --test tests/*.test.cjs`, and the optional browser regression
above, including API-blocked and fully offline editing.

### Live document preview

Open **Preview** beside **LaTeX source**. The browser view updates from the current
source (including imports and generated drafts) without API calls. It supports
titles/authors, headings, paragraphs, basic formatting, lists, simple `tabular`
tables and KaTeX math. KaTeX and its fonts are bundled locally—no CDN is used.
Unsupported/incomplete constructs show warnings or escaped source instead of
executing commands or loading external files. Input size, nesting, and math
expansion are bounded to keep editing responsive.

**Browser view is an approximation, not a compiled PDF.** It does not implement
arbitrary packages/macros, exact fonts, references or page layout. Math/font
assets must have loaded before relying on them offline.

For an actual PDF snapshot on a trusted-input, isolated TeX-equipped machine:

```bash
python src/inference/app.py --enable-compilation
```

Choose **Preview → Compile PDF**. The UI can display and download the returned
PDF; editing invalidates it and returns to browser view. Late compilation
responses are discarded if the source changed. This environment has no TeX
engine: browser rendering was verified, while the PDF UI/transport lifecycle
was tested with a mocked PDF response, not a real compile.

Tests: `node --test tests/*.test.cjs`. With the optional Playwright setup above,
run `node scripts/check_preview.cjs` for offline preview, math, resource-safety,
mobile sizing and mocked PDF lifecycle checks.
