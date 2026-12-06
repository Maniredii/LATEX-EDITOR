"""Offline generation audit on fixed saved records, optionally unseen wording.

Example: python scripts/evaluate_compact.py --model outputs/small-training-stage4
  --data data/processed/compact-v2/test.jsonl --output outputs/stage4-audit.json
Use --challenge to replace prompts with a new, untrained field order/wording.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.latex_utils import validate_latex


def summarize(samples):
    if not samples:
        raise ValueError('No samples to summarize')
    return {'count': len(samples), **{
        key: sum(sample[key] for sample in samples) / len(samples)
        for key in ('exact_match', 'structurally_valid', 'class_match', 'title_match',
                    'author_match', 'section_match', 'layout_match')
    }}


def output_layout(code):
    if r'\begin{tabular}' in code:
        return 'table'
    if r'\begin{itemize}' in code:
        return 'bullets'
    if r'\[' in code:
        return 'display_math'
    if len(re.findall(r'\\section\{', code)) > 1:
        return 'two_sections'
    return 'paragraph'


def challenge_prompt(record):
    code = record['latex_code']
    def field(name):
        return re.search(r'\\' + name + r'\{([^}]*)\}', code).group(1)
    category = re.search(r'\\documentclass(?:\[[^]]*\])?\{([^}]*)\}', code).group(1)
    layout = 'bullets' if '\\begin{itemize}' in code else 'paragraph'
    return (f"Author: {field('author')}. Section heading: {field('section')}. "
            f"Document title: {field('title')}. Produce an 11pt LaTeX {category} "
            f"with a {layout} body.")


def main():
    import torch
    from transformers import GPT2LMHeadModel, PreTrainedTokenizerFast

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--limit', type=int, default=96)
    parser.add_argument('--challenge', action='store_true')
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit must be positive')
    torch.set_num_threads(2)
    tok = PreTrainedTokenizerFast.from_pretrained(args.model, local_files_only=True)
    model = GPT2LMHeadModel.from_pretrained(args.model, local_files_only=True).eval()
    records = [json.loads(line) for line in Path(args.data).read_text().splitlines()][:args.limit]
    samples = []
    for record in records:
        prompt = challenge_prompt(record) if args.challenge else record['prompt']
        inputs = tok(f'Prompt: {prompt}\nLaTeX:\n', return_tensors='pt', add_special_tokens=False)
        budget = min(150, model.config.n_positions - inputs['input_ids'].shape[1])
        if budget <= 0:
            raise ValueError('Prompt exceeds context')
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=budget, do_sample=False)
        text = tok.decode(ids[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        ref = record['latex_code']
        sample = {'bucket': record.get('bucket', 'default'), 'prompt': prompt, 'output': text, 'reference': ref,
                  'exact_match': text.strip() == ref.strip(),
                  'structurally_valid': validate_latex(text)[0],
                  'layout_match': output_layout(text) == output_layout(ref)}
        for name, pattern in [('class', r'\\documentclass(?:\[[^]]*\])?\{([^}]*)\}')]+[
            (name, r'\\' + name + r'\{([^}]*)\}') for name in ('title', 'author', 'section')
        ]:
            sample[name+'_match'] = re.findall(pattern, text) == re.findall(pattern, ref)
        samples.append(sample)
    report = {'model': args.model, 'data': args.data, 'challenge': args.challenge,
              'summary': summarize(samples),
              'by_bucket': {bucket: summarize([s for s in samples if s['bucket'] == bucket])
                            for bucket in sorted({s['bucket'] for s in samples})},
              'samples': samples,
              'limitations': 'Synthetic compact templates; challenge changes wording only, not expected documents.'}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'summary': report['summary'], 'by_bucket': report['by_bucket']}, indent=2))


if __name__ == '__main__':
    main()
