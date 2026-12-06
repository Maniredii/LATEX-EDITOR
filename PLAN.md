# LaTeX Generator AI — Training Plan (Overleaf-style)

> **Goal:** Train an AI model that takes a natural-language prompt and generates
> **compilable, Overleaf-style LaTeX code** (`.tex`) — resumes, papers, reports,
> theses, presentations, letters, etc.

---

## 1. Problem Definition

**Input:** `"Create a 2-page resume for a Data Analyst named Priya Sharma with Python, SQL, Tableau skills and 2 projects."`

**Output:** A complete `.tex` file that compiles on Overleaf with `pdflatex` without errors:

```latex
\documentclass[11pt,a4paper]{article}
\usepackage[margin=1in]{geometry}
\usepackage{hyperref}
\usepackage{enumitem}
...
\begin{document}
...
\end{document}
```

**Success criteria:**
- ≥ 90% of generated files compile with `pdflatex` (no errors)
- ≥ 80% human rating ≥ 4/5 for structure & formatting
- Correct use of `\documentclass`, packages, sections, tables, equations, bibliography

---

## 2. Approach: Fine-tune, Don't Train From Scratch

Training an LLM from scratch needs 1000s of GPUs and months. The practical path:

| Approach | Cost | Quality | When to use |
|---|---|---|---|
| **A. Fine-tune open code LLM (RECOMMENDED)** | 1 GPU, few hours | High | This project |
| B. Train small LM from scratch (GPT-2 size) | 1 GPU, days | Low-medium | Learning / research only |
| C. Use GPT-4 API to generate data + distill | API cost | High | Data generation step |

**We use A + C:** Use a strong teacher (GPT-4 / Claude / local Qwen) to *generate* training data, then fine-tune a smaller open model to imitate it.

### Recommended Base Models

| Model | Size | VRAM (QLoRA) | Best for | HuggingFace ID |
|---|---|---|---|---|
| **Qwen2.5-Coder-1.5B-Instruct** ⭐ | 1.5B | ~4 GB | Beginners, Colab free tier | `Qwen/Qwen2.5-Coder-1.5B-Instruct` |
| Qwen2.5-Coder-3B-Instruct | 3B | ~8 GB | Better quality | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| Qwen2.5-Coder-7B-Instruct | 7B | ~16 GB | Production | `Qwen/Qwen2.5-Coder-7B-Instruct` |
| StarCoder2-3B | 3B | ~8 GB | Code-heavy LaTeX | `bigcode/starcoder2-3b` |
| TinyLlama-1.1B (CPU demo) | 1.1B | CPU OK | Sandbox smoke test | `TinyLlama/TinyLlama-1.1B-Chat-v0.4` |
| GPT-2 (124M) | 124M | CPU OK | Pipeline debugging | `gpt2` |

**Default for this repo:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` with QLoRA.
**Sandbox smoke test:** `gpt2` / `distilgpt2` on CPU for 20 steps to prove the pipeline works.

---

## 3. Dataset Plan

### 3.1 Categories (12 types, Overleaf gallery style)

1. Resume / CV
2. Research Paper (IEEE / ACM / Springer style)
3. Thesis / Dissertation
4. Technical Report
5. Presentation (Beamer)
6. Cover Letter
7. Formal Letter
8. Assignment / Homework
9. Article / Blog Post
10. Book / Notes
11. Poster
12. Invoice / Receipt

### 3.2 Data Sources

| Source | How to get | License / Notes |
|---|---|---|
| Overleaf Gallery templates | Manually download public templates | Check each template license |
| arXiv LaTeX sources | `arxiv.org` e-print source `.tar.gz` | For research use; respect arXiv terms |
| GitHub `.tex` files | `gh search` / GitHub code search | Filter by license (MIT/Apache/CC) |
| **Synthetic (this repo)** | `src/dataset/build_dataset.py` — template + LLM generation | Fully owned, no license issues ✅ |
| Teacher LLM generation | Prompt GPT-4/Claude/Qwen with few-shot examples | Best quality; costs API credits |

### 3.3 Dataset Size Targets

| Phase | Examples | Purpose |
|---|---|---|
| MVP (this repo) | 500–1,000 synthetic | Prove pipeline, first fine-tune |
| V1 | 5,000–10,000 | Usable model |
| V2 | 20,000–50,000 | Production quality |

### 3.4 Example Format (JSONL)

```json
{
  "prompt": "Create a resume for a Software Engineer named Arjun Patel...",
  "latex_code": "\\documentclass[11pt]{article}\n...",
  "category": "resume",
  "complexity": "medium",
  "packages": ["geometry", "hyperref", "enumitem"],
  "compiles": true
}
```

### 3.5 Quality Filters

- ✅ Must contain `\documentclass` and `\begin{document}` / `\end{document}`
- ✅ Balanced braces `{}` and environments `\begin{...}` / `\end{...}`
- ✅ No undefined commands (checked by validator)
- ✅ Length: 200 – 8,000 characters (token length < 2048)
- ✅ Deduplicate by hash
- ✅ Split: 80% train / 10% val / 10% test (stratified by category)

---

## 4. Training Plan

### 4.1 Method: Supervised Fine-Tuning (SFT) + LoRA / QLoRA

- **Full fine-tuning** updates all weights — expensive, needs big GPU.
- **LoRA** freezes base model, trains small adapter matrices — 10x cheaper, almost same quality. ✅
- **QLoRA** = LoRA + 4-bit quantization — fits 7B model on 16GB GPU. ✅

**Chat format used for training:**

```
<|im_start|>user
Create a resume for ...<|im_end|>
<|im_start|>assistant
\documentclass[11pt]{article}
...
<|im_end|>
```

### 4.2 Hyperparameters (defaults in `configs/training_config.yaml`)

| Param | Value | Why |
|---|---|---|
| Base model | Qwen2.5-Coder-1.5B-Instruct | Best quality/size for LaTeX |
| LoRA rank `r` | 16 | Good balance |
| LoRA alpha | 32 | Scaling |
| Learning rate | 2e-4 | Standard for LoRA |
| Epochs | 3 | More = overfit risk |
| Batch size | 4 (× grad accum 4 = effective 16) | Fits in VRAM |
| Max sequence length | 2048 tokens | Covers most .tex files |
| Optimizer | AdamW | Standard |
| Scheduler | Cosine | Smooth decay |
| Precision | bf16 (or fp16) | Faster |
| Loss masking | Train only on assistant response | Model learns to generate, not to read prompt |

### 4.3 Hardware Options

| Hardware | Model you can train | Time for 1k examples × 3 epochs |
|---|---|---|
| **Google Colab Free (T4 16GB)** | Qwen 1.5B QLoRA ✅ | ~1–2 hours |
| Kaggle (2× T4) | Qwen 3B QLoRA | ~2–3 hours |
| Local RTX 3060 (12GB) | Qwen 1.5B QLoRA | ~2 hours |
| Local RTX 4090 (24GB) | Qwen 7B QLoRA | ~3 hours |
| CPU only (this sandbox) | GPT-2 smoke test only | ~10 min for 20 steps |

> **No GPU?** Use Colab: upload this repo, run `scripts/run_training_colab.ipynb` steps, or `pip install -r requirements.txt && python src/training/train.py --config configs/training_config.yaml`

---

## 5. Evaluation Plan

| Metric | How to measure | Target |
|---|---|---|
| **Compile Success Rate** ⭐ | Run `pdflatex -interaction=nonstopmode` on output | ≥ 90% |
| Perplexity (val loss) | `src/training/evaluate.py` | Lower is better; track curve |
| BLEU / ROUGE vs reference | `sacrebleu` / `rouge-score` | ≥ 0.3 (LaTeX is strict) |
| Syntax validity | `src/dataset/validate.py` (braces, envs) | 100% |
| Human rating | 1–5 scale on 50 samples | ≥ 4.0 avg |
| Package correctness | Check `\usepackage` are valid CTAN packages | ≥ 95% |

**Evaluation script:** `python src/training/evaluate.py --model outputs/latex-lora --data data/processed/test.jsonl`

---

## 6. Deployment Plan

1. **Merge LoRA adapter** into base model → save full model to `outputs/latex-model/`
2. **Push to HuggingFace Hub** (optional): `huggingface-cli upload`
3. **Serve:**
   - Gradio demo: `python src/inference/app.py` → live preview at `http://localhost:7860`
   - FastAPI: `uvicorn src.inference.api:app`
   - Or export to GGUF for Ollama / llama.cpp (CPU inference)
4. **Overleaf integration (future):** "Copy LaTeX" button + "Compile" check via `pdflatex` in Docker

---

## 7. Execution Roadmap (What This Repo Does)

```
Week 1 — Data
  [x] Build synthetic dataset generator (src/dataset/build_dataset.py)
  [x] Generate 500+ examples across 12 categories
  [x] LaTeX validator + compile checker
  [ ] (Optional) Add real Overleaf/arXiv .tex files to data/raw/
  [ ] (Optional) Generate 5k more with GPT-4 API (scripts/generate_with_llm.py)

Week 2 — Training
  [x] Training script with LoRA/QLoRA (src/training/train.py)
  [x] Configs (configs/*.yaml)
  [x] Smoke test on CPU with GPT-2 (20 steps)
  [ ] Full training on Colab/GPU with Qwen2.5-Coder-1.5B (3 epochs)

Week 3 — Evaluation
  [x] Evaluate script (compile rate + perplexity)
  [ ] Run eval, inspect failures, fix top error patterns
  [ ] Human rating on 50 samples

Week 4 — Deployment
  [x] Gradio app (src/inference/app.py)
  [x] Inference script (src/inference/generate.py)
  [ ] Merge adapter, push to HuggingFace, deploy demo
```

---

## 8. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Generated LaTeX doesn't compile | Validator + compile-check filter in training data; constrained decoding in future |
| Model hallucinates packages/commands | Train on real CTAN packages only; validator rejects unknown commands |
| Overfitting to templates | Augment with varied prompts, names, topics; 12 categories |
| Not enough data | Synthetic generation + teacher LLM distillation |
| GPU not available | QLoRA fits Colab free tier; CPU smoke test proves pipeline |

---

## 9. Repo Structure

```
LATEX-EDITOR/
├── PLAN.md                      ← you are here
├── README.md                    ← quick start
├── requirements.txt
├── configs/
│   ├── model_config.yaml
│   ├── training_config.yaml
│   └── dataset_config.yaml
├── data/
│   ├── templates/               ← seed .tex templates (12 categories)
│   └── processed/               ← generated train/val/test.jsonl
├── src/
│   ├── dataset/
│   │   ├── build_dataset.py     ← generate synthetic dataset
│   │   └── validate.py          ← LaTeX syntax validator
│   ├── training/
│   │   ├── train.py             ← SFT + LoRA training
│   │   └── evaluate.py          ← compile rate + metrics
│   ├── inference/
│   │   ├── generate.py          ← CLI generation
│   │   └── app.py               ← Gradio web demo
│   └── utils/
│       └── latex_utils.py       ← shared helpers
├── scripts/
│   ├── run_training.sh
│   └── run_inference.sh
└── tests/
    └── test_validator.py
```

---

## 10. Quick Start

```bash
# 1. Install deps (GPU machine / Colab)
pip install -r requirements.txt

# 2. Build dataset (no GPU needed, ~1 min)
python src/dataset/build_dataset.py --num-examples 600 --output data/processed/

# 3. Train (GPU recommended; CPU smoke test with --smoke-test)
python src/training/train.py --config configs/training_config.yaml
# CPU smoke test (proves pipeline, ~10 min):
python src/training/train.py --smoke-test

# 4. Evaluate
python src/training/evaluate.py --data data/processed/test.jsonl

# 5. Generate LaTeX from a prompt
python src/inference/generate.py --prompt "Create a resume for a Data Analyst named Priya Sharma" --output output.tex

# 6. Launch web demo
python src/inference/app.py
```

---

*Last updated: 2026-12-06 · Branch: `arena/ffaa109e-latex-editor`*
