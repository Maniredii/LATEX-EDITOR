"""Assemble original synthetic LaTeX pairs; no external documents are scraped."""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.latex_utils import validate_latex


def collect(seed=73):
    topics = ['Ecology', 'Optics', 'Botany', 'Mechanics', 'Genetics', 'Acoustics', 'Geology', 'Chemistry']
    names = ['Iris', 'Jules', 'Kiran', 'Lena', 'Maya', 'Noah', 'Omar', 'Priya']
    groups = []
    for category in ['article', 'report', 'book']:
        for topic in topics:
            for name in names:
                for section in ['Overview', 'Introduction']:
                    code = (f'\\documentclass{{{category}}}\n\\title{{{topic}}}\n'
                            f'\\author{{{name}}}\n\\begin{{document}}\n\\maketitle\n'
                            f'\\section{{{section}}}\nThis document introduces {topic}.\n\\end{{document}}')
                    assert validate_latex(code)[0]
                    prompts = [
                        f'Write a short LaTeX {category} about {topic} by {name} with an {section} section.',
                        f'Create a LaTeX {category}: title {topic}, author {name}, section {section}.',
                        f'Typeset {topic} as a LaTeX {category} written by {name}. Include {section}.',
                    ]
                    groups.append([{'prompt': p, 'latex_code': code, 'category': category,
                                    'source': 'original synthetic compact templates v1',
                                    'target_sha256': hashlib.sha256(code.encode()).hexdigest()}
                                   for p in prompts])
    # Split target groups within each category to ensure category coverage.
    rng = random.Random(seed)
    splits = {'train': [], 'val': [], 'test': []}
    for category in ['article', 'report', 'book']:
        subset = [g for g in groups if g[0]['category'] == category]
        rng.shuffle(subset)
        for split, selected in [('train', subset[:102]), ('val', subset[102:115]), ('test', subset[115:])]:
            splits[split].extend(r for group in selected for r in group)
    for rows in splits.values():
        rng.shuffle(rows)
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='data/processed/compact-v1')
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits = collect()
    manifest = {'provenance': 'Original programmatically generated data, not external collection.',
                'seed': 73, 'split_policy': 'Target-disjoint, category-stratified; paraphrases grouped.',
                'limitations': 'Three compact templates; shared vocabulary and phrasings across splits. No TeX compilation.',
                'splits': {}}
    for split, rows in splits.items():
        content = ''.join(json.dumps(r) + '\n' for r in rows)
        (out / f'{split}.jsonl').write_text(content)
        manifest['splits'][split] = {'examples': len(rows),
                                    'unique_targets': len({r['latex_code'] for r in rows}),
                                    'categories': dict(Counter(r['category'] for r in rows)),
                                    'file_sha256': hashlib.sha256(content.encode()).hexdigest()}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
