"""Original synthetic phase-6 data for math, tables and two-section documents.

No frozen benchmark examples are used. Target-disjoint splits group paraphrases.
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.latex_utils import validate_latex


def collect(seed=106):
    topics = ['Ecology', 'Physics', 'Algebra', 'Optics', 'Botany', 'Mechanics', 'Genetics', 'Geology',
              'Sociology', 'Economics', 'Hydrology', 'Meteorology', 'Zoology', 'Anthropology', 'Logic', 'Cartography']
    names = ['Priya', 'Emma', 'Bob', 'Alice', 'Carol', 'David', 'Iris', 'Noah',
             'Nina', 'Ravi', 'Leah', 'Milo', 'Tara', 'Sana', 'Theo', 'Anya']
    formulas = ['a+b=c', 'x^2+y^2=z^2', 'F=ma', 'p+q=r']
    splits = {'train': [], 'val': [], 'test': []}
    rng = random.Random(seed)
    for category in ['article', 'report', 'book']:
        for layout in ['display_math', 'table', 'two_sections']:
            groups = []
            for i, topic in enumerate(topics):
                for name in names:
                    if layout == 'display_math':
                        body = '\\[' + formulas[i % len(formulas)] + '\\]'
                        request = f'display math {formulas[i % len(formulas)]} using backslash brackets'
                    elif layout == 'table':
                        left, right = i % 7 + 3, i % 7 + 4
                        body = '\\begin{tabular}{cc}\nX & Y \\\\\n' + f'{left} & {right}\n' + '\\end{tabular}'
                        request = f'a cc tabular with headers X and Y and one data row {left} and {right}'
                    else:
                        body = f'An overview of {topic}.\n\\section{{Summary}}\nMore about {topic}.'
                        request = f'text: An overview of {topic}. Then section Summary with text: More about {topic}.'
                    code = (f'\\documentclass[11pt]{{{category}}}\n\\title{{{topic}}}\n\\author{{{name}}}\n'
                            f'\\begin{{document}}\n\\maketitle\n\\section{{Overview}}\n{body}\n\\end{{document}}')
                    assert validate_latex(code)[0]
                    prompts = [
                        f'Create an 11pt LaTeX {category} titled {topic} by {name}. Use maketitle and section Overview. The body is {request}.',
                        f'Write a LaTeX {category}: title {topic}, author {name}, 11pt, section Overview. Body: {request}.',
                        f'Author {name}; title {topic}. Make an 11pt LaTeX {category} with section Overview and {request}.',
                    ]
                    groups.append([{'prompt': p, 'latex_code': code, 'category': category, 'bucket': layout,
                                    'source': 'original synthetic phase-6 structured templates',
                                    'target_sha256': hashlib.sha256(code.encode()).hexdigest()} for p in prompts])
            rng.shuffle(groups)
            for split, chosen in [('train', groups[:204]), ('val', groups[204:229]), ('test', groups[229:])]:
                splits[split].extend(record for group in chosen for record in group)
    for rows in splits.values():
        rng.shuffle(rows)
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='data/processed/compact-structured-v1')
    args = parser.parse_args()
    splits = collect()
    root = Path(__file__).resolve().parents[1]
    benchmark_targets = {json.loads(line)['latex_code'] for line in
                         (root / 'data/benchmarks/generalization-v1.jsonl').read_text().splitlines()}
    if any(r['latex_code'] in benchmark_targets for rows in splits.values() for r in rows):
        raise ValueError('Refusing overlap with the frozen evaluation benchmark')
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'seed': 106, 'source': 'Original synthetic examples; no scraped data.',
                'split_policy': 'Target-disjoint, stratified by class/layout, paraphrases grouped.',
                'benchmark_target_overlap': 0, 'splits': {}}
    for split, rows in splits.items():
        content = ''.join(json.dumps(r) + '\n' for r in rows)
        (out / f'{split}.jsonl').write_text(content)
        manifest['splits'][split] = {'examples': len(rows), 'unique_targets': len({r['latex_code'] for r in rows}),
                                    'buckets': dict(Counter(r['bucket'] for r in rows)),
                                    'sha256': hashlib.sha256(content.encode()).hexdigest()}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
