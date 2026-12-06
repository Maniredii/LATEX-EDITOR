# Editor repair and phase-6 CPU training

## Editor regressions and fixes

Reproduced on the previous UI: entering a draft and generating with an empty
brief replaced the draft with an empty source. Error and context-overflow paths
were destructive as well. Generation also left the editor available for changes
that its later response would overwrite.

The editable source is now a native multiline text area, not CodeMirror.
Syntax highlighting remains available in a separate **read-only** tab. Editing,
selection, paste and mobile input no longer depend on rich-editor focus behavior.
Generation/export lock the editor and other conflicting controls until complete.
Failures use Gradio's skip update to preserve the draft and existing files.

A separate first-paste regression was found during verification: the installed
Gradio Textbox `input` event did not fire for paste/cut alone. Dirty tracking now
uses **change**, including paste and imports, and compares against per-session
last-exported text. Successful model/export/clear updates carry the matching
state so their new downloads are not immediately invalidated. Typing or pasting
a changed source clears stale downloads; re-check exports the current text.

**Import .tex** accepts UTF-8 files up to 128 KiB. Unsupported extensions,
oversized files and decoding errors preserve the existing draft. These changes
do not enable automatic PDF compilation or make TeX safe for untrusted input.

Browser checks verified first-edit clipboard paste, typing, exact source export,
failed-generation preservation, rich-source mirroring, import, mobile editing,
and lock/unlock behavior. The optional regression is `scripts/check_editor.cjs`.

## Training data

`python scripts/collect_structured_data.py` assembles **6,912 original synthetic
pairs**, with target-disjoint, class/layout-stratified splits and paraphrases
kept together:

| Split | Prompts | Unique targets |
| --- | ---: | ---: |
| Train | 5,508 | 1,836 |
| Validation | 675 | 225 |
| Test | 729 | 243 |

Targets cover article/report/book classes, 16 topic strings, 16 author names,
four simple display-math expressions, two-column tables, and Overview/Summary
sections. There are three prompt phrasings per target. The vocabulary overlaps
across splits; this tests combinations, not new-language understanding. Table
values and formulas are correlated with topics, making shortcuts possible.

No frozen benchmark target or prompt was added to training. The collector and
unit tests check target overlap explicitly. This is original synthetic data,
not a scraped or independently authored real-world corpus. Its task design was
informed by the previously inspected benchmark, so subsequent benchmark scores
are adaptive development measurements, not an unbiased final test.

## Run and selection

Continued stage 5 for **3,000 steps** (11,200 cumulative steps), same
290,112-parameter GPT-2 and saved tokenizer. CPU, full-parameter training,
seed 42, learning rate 0.0003, fresh AdamW, batch size 8 with six new examples
plus two stage-5 training replay examples. Prior validation examples were only
used for retention, not replay. All new records fit the existing 256-token
context (maximum combined length 242); response length at most 112 tokens.

The lowest periodic validation-loss checkpoint was selected with `--save-best`;
the selected checkpoint was step **3,000**, not chosen by test accuracy. Weights
and tokenizer are saved both under `outputs/small-training-stage6/best/` and at
the stage root. Training plus validation/selection took about **339.2 seconds**,
excluding generation audits. No GPU, pretrained weights or TeX compiler was used.

## Measured results

| Metric | Result |
| --- | ---: |
| Full validation loss, before | 4.213595 |
| Full validation loss, after | 0.011754 |
| Initial 64-prompt validation exact match | 0/64 |
| Final 64-prompt validation exact match | 49/64 |
| Initial 64-prompt test exact match | Not evaluated |
| Final 64-prompt test exact match | 42/64 |
| Prior-task retention sample exact match | 64/64 |
| **Full structured test exact match** | **528/729 (72.4%)** |
| Full structured test structural validity | 729/729 |
| Display-math exact match | 243/243 |
| Two-section exact match | 243/243 |
| Table exact match | 42/243 (17.3%) |

All full-test outputs had matching document class, title, author and section
headers. Table values remain unreliable; e.g. a requested `7 & 8` became
`3 & 8`. High header/layout accuracy does not imply content correctness.
The math task covers only four simple expressions, not arbitrary formulas.

The existing 48-example generalization probe still scored **0/48 exact matches**.
Structural validity improved from 26/48 for stage 5 to **48/48**. Unseen names,
vocabulary and requested math/table contents still fail, despite outputs now
looking well formed. The app must not describe this model as a general LaTeX
assistant. PDF compilation remains unverified.

## Reproduce

After reproducing stage 5, use fresh output directories:

```bash
bash scripts/run_phase6.sh
```

The script collects data, runs training with validation-only checkpoint
selection, then audits the entire structured test and the existing probe.
All examples, weights, samples and detailed generated-output results stay under
Git-ignored `data/processed/compact-structured-v1/` and
`outputs/small-training-stage6/`. The UI prefers stage 6 when available, falling
back to stage 5 or the pretrained model name if no local checkpoint exists.
