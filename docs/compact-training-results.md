# Compact synthetic dataset and stage-3 training

## Data provenance and split

Original synthetic documents assembled by `scripts/collect_small_data.py`.
No external corpus was downloaded or scraped. There are three compact document
classes (article, report, book), eight new topics, eight new author names, two
section headings and three prompt phrasings per document. The body remains
one fixed sentence, so this is still a deliberately narrow task.

- Training: 918 prompts / 306 unique target documents
- Validation: 117 prompts / 39 unique target documents
- Test: 117 prompts / 39 unique target documents

Splits are category-stratified and target-disjoint. All paraphrases of a target
stay together. Every document passes structural validation; actual TeX
compilation has not been checked. The generated manifest records seed 73,
provenance, counts and file SHA-256 hashes. Splits share vocabulary and prompt
patterns; they test unseen combinations, not unseen language or templates.

## Training

Continued stage-2 weights and tokenizer for 2,000 more steps (3,200 total).
290,112 parameters, CPU, batch size 8, seed 42, response-only loss, fresh AdamW
optimizer with learning rate 0.0005. All examples fit the existing 256-token
context; none were truncated. Training and periodic validation took
109.0 seconds, excluding generation evaluation and saving.

| Metric | Result |
| --- | ---: |
| Validation response loss before | 6.3252 |
| Validation response loss after | 0.008353 |
| Validation exact match | 111/117 (94.9%) |
| Final test exact match | 98/117 (83.8%) |
| Final test structural validity | 117/117 (100%) |
| Test title accuracy | 117/117 |
| Test author accuracy | 98/117 |
| Test section accuracy | 117/117 |

The fixed 2,000-step run evaluated the test split only after training.
Exact match uses stripped greedy-generated source versus reference, with a
150-token generation cap. Paraphrases are correlated, so 117 prompts represent
only 39 independent target combinations. Errors concern author selection.
No claim is made about preserving stage-2 performance on the older vocabulary;
catastrophic forgetting was not evaluated. These are not general-purpose
LaTeX-generation or PDF-compilation scores.

## Reproduce

First reproduce stages 1 and 2 using `docs/small-training-results.md`, then:

```bash
python scripts/collect_small_data.py
python scripts/train_small.py \
  --resume-from outputs/small-training-stage2 \
  --data-dir data/processed/compact-v1 \
  --output-dir outputs/small-training-stage3 \
  --steps 2000 --learning-rate 0.0005
```

Use fresh output directories. Dataset files and manifests live under ignored
`data/processed/compact-v1/`. Trained weights, tokenizer, copies of all three
splits, sample LaTeX and complete generation results live under ignored
`outputs/small-training-stage3/`. Code and this report are version controlled.
