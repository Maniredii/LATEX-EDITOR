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
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.latex_utils import sanitize_latex, try_compile, validate_latex  # noqa: E402
from src.training.train import SYSTEM_PROMPT  # noqa: E402


@lru_cache(maxsize=1)
def load_generator(model_name: str, adapter: str | None = None):
    """Cache one CPU generator and attach an optional adapter exactly once."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_name = model_name
    if adapter:
        from peft import PeftConfig

        base_name = PeftConfig.from_pretrained(adapter).base_model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(adapter or base_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Loading the adapter directory as the base can auto-attach its adapter in
    # Transformers. Always load its declared base first to avoid double LoRA.
    model = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=torch.float32)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tokenizer, model


def generation_budget(prompt_tokens: int, context_length: int, requested: int) -> int:
    if requested < 1:
        raise ValueError('max_new_tokens must be positive')
    remaining = context_length - prompt_tokens
    if remaining <= 0:
        raise ValueError(f'Prompt uses {prompt_tokens} tokens; model context is {context_length}. Shorten the prompt.')
    return min(requested, remaining)


def generate_latex(prompt: str, model_name: str, adapter: str | None,
                   max_new_tokens: int = 1024) -> str:
    import torch

    if not prompt.strip():
        raise ValueError('Please enter a prompt')
    if max_new_tokens < 1:
        raise ValueError('max_new_tokens must be positive')
    tokenizer, model = load_generator(model_name, adapter)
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
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    context_length = getattr(model.config, 'max_position_embeddings', None) or getattr(model.config, 'n_positions', None)
    if context_length is None:
        raise ValueError('Model does not declare a context length')
    budget = generation_budget(inputs['input_ids'].shape[1], context_length, max_new_tokens)
    with torch.no_grad():
        gen = model.generate(
            **inputs, max_new_tokens=budget,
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
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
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
