"""Generate LaTeX from a natural-language prompt (CLI).

Usage:
    python src/inference/generate.py --prompt "Create a resume for Alice Johnson" \
        --output output.tex
    python src/inference/generate.py --prompt "..." --adapter outputs/latex-lora
    python src/inference/generate.py --prompt "..." --compile  # also build PDF
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.latex_utils import sanitize_latex, try_compile, validate_latex  # noqa: E402
from src.training.train import SYSTEM_PROMPT  # noqa: E402


def generate_latex(prompt: str, model_name: str, adapter: str | None,
                   max_new_tokens: int = 1024) -> str:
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

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    if tokenizer.chat_template:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        text = f"Prompt: {prompt}\nLaTeX:\n"
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        gen = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=False, pad_token_id=tokenizer.pad_token_id,
        )
    raw = tokenizer.decode(gen[0][inputs["input_ids"].shape[1]:],
                           skip_special_tokens=True)
    return sanitize_latex(raw)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--output", default="output.tex")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--compile", action="store_true",
                        help="also compile to PDF with a local TeX engine")
    args = parser.parse_args()

    code = generate_latex(args.prompt, args.model, args.adapter,
                          args.max_new_tokens)
    Path(args.output).write_text(code, encoding="utf-8")
    print(f"wrote {args.output} ({len(code)} chars)")

    ok, errors = validate_latex(code)
    print(f"structural validity: {'OK' if ok else 'FAIL: ' + '; '.join(errors)}")

    if args.compile:
        compiled, log = try_compile(code)
        print(f"compile: {'OK' if compiled else 'FAILED'}")
        if not compiled:
            print(log[-2000:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
