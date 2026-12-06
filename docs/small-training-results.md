# Small CPU training: second stage

Continued the original 290,112-parameter GPT-2 checkpoint for **1,000 additional
steps** (1,200 total). The tokenizer and the 112/16 train/validation split were
loaded from stage 1; optimizer state was restarted with AdamW at learning rate
0.0005. Seed: 42. Full-parameter CPU training, not Qwen or LoRA.

## Measured results

| Metric | Before continuation | After continuation |
| --- | ---: | ---: |
| Held-out response loss | 0.164754 | 0.000388 |
| Greedy exact-match documents | 0/16 | 16/16 |
| Matching titles | 1/16 | 16/16 |
| Matching authors | 1/16 | 16/16 |
| Matching sections | 11/16 | 16/16 |
| Structurally valid documents | 16/16 | 16/16 |

Training took approximately 30.1 seconds, excluding generation evaluation and
model saving. Evaluation used greedy decoding with at most 150 new tokens.
Exact match compares stripped generated and reference LaTeX strings.

## Reproduce

```bash
python scripts/train_small.py --steps 200
python scripts/train_small.py \
  --resume-from outputs/small-training \
  --output-dir outputs/small-training-stage2 \
  --steps 1000 --learning-rate 0.0005
```

Use fresh output directories; the script refuses to overwrite saved models.
Each stage saves model weights, tokenizer, training/validation JSONL, sample
LaTeX, and `results.json`. The second-stage report includes generated output
for every held-out prompt before and after training. Artifacts remain under
Git-ignored `outputs/`; reproduce them using the commands above.

## Example after continuation

Prompt: Write a short LaTeX article about Algebra by Emma with an Introduction section.

```latex
\documentclass{article}
\title{Algebra}
\author{Emma}
\begin{document}
\maketitle
\section{Introduction}
This article introduces Algebra.
\end{document}
```

## Limitations

This dataset contains one short article template, eight known topics, eight
known names, and two section headings. Validation holds out combinations,
not new wording, templates, topics, or authors. We used this validation set
to guide the training continuation; there is no independent test benchmark.
100% exact match here is **not** a claim of general-purpose instruction
following. PDF compilation remains unverified (no TeX engine installed).
