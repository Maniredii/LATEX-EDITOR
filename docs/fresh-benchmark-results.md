# Fresh benchmark baseline and working trained-model demo

## Frozen evaluation data

`data/benchmarks/generalization-v1.jsonl` contains 48 original synthetic pairs,
12 in each bucket. This is an evaluation-only file, never supplied as training
data. It was assembled **after stage 5 was frozen**, with no additional model
training during this update. The manifest and dataset are checked into Git;
regenerate deterministically with `python scripts/build_fresh_benchmark.py`.

Checkpoint: `outputs/small-training-stage5/model.safetensors`
SHA-256: `944e3396caac0d42b093343b180f613a66a1501a5178a1e3bfc8deda875fc104`

## Measured baseline

| Bucket | Exact match | Structurally valid |
| --- | ---: | ---: |
| Unseen topic/author vocabulary | 0/12 | 12/12 |
| Display math | 0/12 | 6/12 |
| Two-column table | 0/12 | 4/12 |
| Two sections | 0/12 | 4/12 |
| **Total** | **0/48** | **26/48 (54.2%)** |

Greedy decoding, at most 150 generated tokens bounded by the model's
256-token context. Every reference passes structural validation. Real TeX
compilation is unverified. Exact match rejects even semantically equivalent
LaTeX; however, header and layout errors also demonstrate genuine failures.
The structure buckets use familiar names/topics, whereas the vocabulary bucket
keeps the familiar paragraph template. Structure probes change both output
requirements and prompt phrasing, so they do not isolate syntax ability alone.

The earlier 927/927 template result does not carry over to genuinely new
requests. The current model is a narrow template learner, **not a general
LaTeX generator**. This baseline must remain visible in future comparisons.
Now that its outputs have been inspected, it is a frozen development probe,
not a forever-untouched test set. Future training must use separate data; a new
final benchmark will be needed for unbiased evaluation after iterative tuning.

## Reproduce the audit

```bash
python scripts/evaluate_compact.py \
  --model outputs/small-training-stage5 \
  --data data/benchmarks/generalization-v1.jsonl --limit 48 \
  --output outputs/small-training-stage5/fresh-benchmark-v1.json
```

The result file contains every prompt, reference and generated output, plus
per-bucket and overall exact/field/layout/structural metrics. The layout audit
now distinguishes paragraph, bullets, table, display math and multiple
sections; it no longer treats all non-bullet structures as the same layout.

## Working local demo

```bash
OMP_NUM_THREADS=2 python src/inference/app.py
```

The app automatically selects stage 5 if present. Otherwise it falls back to
the pretrained Qwen model name (which needs downloaded weights). Tiny-model
examples and a capability warning are shown for small GPT-2 checkpoints. Two
real model-backed API requests and the generated `.tex` download were verified.
The demo serves on port 7860 at `0.0.0.0` and uses relative API requests through
Gradio. One CPU model is cached between requests and generation is serialized.
Long prompts fail with an actionable context-length error rather than crashing
inside positional embeddings. LoRA loading explicitly loads its declared base
and attaches the adapter once, avoiding duplicate adapters. Normal evaluation
uses the same generation implementation.

PDF compilation is **off by default**. For trusted input only, use
`--enable-compilation`. Compilation now uses the available selected TeX engine
once, returns PDF bytes before its temporary directory is removed, and saves
a unique output per request instead of overwriting `preview.pdf`. Shell escape
is disabled, but this does **not** sandbox TeX or make arbitrary generated
LaTeX safe to execute. Actual PDF behavior is covered by mocked tests only;
there is still no TeX installation in this environment.
