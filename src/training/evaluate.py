"""Evaluate generated LaTeX: compile success rate + text similarity.

For each record in a test JSONL, the model generates LaTeX from the prompt.
We then measure:
  * structural validity rate (src.utils.latex_utils.validate_latex)
  * real compile success rate (if a TeX engine is installed)
  * BLEU / ROUGE-L against the reference LaTeX (if sacrebleu/rouge-score
    are installed)

Usage:
    python src/training/evaluate.py --data data/processed/test.jsonl
    python src/training/evaluate.py --data data/processed/test.jsonl \
        --model Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter outputs/latex-lora
    python src/training/evaluate.py --data data/processed/test.jsonl \
        --reference-only   # score the reference code itself (sanity check)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.latex_utils import (  # noqa: E402
    find_tex_engine,
    sanitize_latex,
    try_compile,
    validate_latex,
)
from src.training.train import SYSTEM_PROMPT  # noqa: E402


def load_jsonl(path: str) -> list[dict]:
    records = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def generate_all(records, model_name, adapter, max_new_tokens, limit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(adapter or model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        adapter or model_name, torch_dtype=torch.float32
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    outputs = []
    for rec in records[:limit]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": rec["prompt"]},
        ]
        if tokenizer.chat_template:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            text = f"Prompt: {rec['prompt']}\nLaTeX:\n"
        inputs = tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            gen = model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                do_sample=False, pad_token_id=tokenizer.pad_token_id,
            )
        out = tokenizer.decode(gen[0][inputs["input_ids"].shape[1]:],
                               skip_special_tokens=True)
        outputs.append(sanitize_latex(out))
    return outputs


def bleu_score(refs: list[str], hyps: list[str]) -> float | None:
    try:
        import sacrebleu
    except ImportError:
        return None
    return sacrebleu.corpus_bleu(hyps, [refs]).score


def rouge_l_score(refs: list[str], hyps: list[str]) -> float | None:
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return None
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [scorer.score(r, h)["rougeL"].fmeasure for r, h in zip(refs, hyps)]
    return sum(scores) / len(scores) if scores else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed/test.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", default=None,
                        help="path to a LoRA adapter (optional)")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--reference-only", action="store_true",
                        help="evaluate the reference LaTeX instead of generating")
    args = parser.parse_args()

    records = load_jsonl(args.data)
    refs = [r["latex_code"] for r in records]

    if args.reference_only:
        hyps = refs
        print("evaluating reference LaTeX (sanity check)")
    else:
        hyps = generate_all(records, args.model, args.adapter,
                            args.max_new_tokens, args.limit)
        refs = refs[:len(hyps)]

    n = len(hyps)
    valid = sum(1 for h in hyps if validate_latex(h)[0])
    print(f"structural validity: {valid}/{n} = {valid / n:.1%}")

    engine = find_tex_engine()
    if engine:
        compiled = 0
        for h in hyps:
            ok, _ = try_compile(h)
            compiled += int(ok)
        print(f"compile success ({engine}): {compiled}/{n} = {compiled / n:.1%}")
    else:
        print("compile check skipped: no TeX engine installed "
              "(install texlive to enable)")

    bleu = bleu_score(refs, hyps)
    if bleu is not None:
        print(f"BLEU: {bleu:.2f}")
    rouge = rouge_l_score(refs, hyps)
    if rouge is not None:
        print(f"ROUGE-L: {rouge:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
