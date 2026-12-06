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


def collect(seed=73, version="v1"):
    topics = ['Ecology', 'Optics', 'Botany', 'Mechanics', 'Genetics', 'Acoustics', 'Geology', 'Chemistry']
    names = ['Iris', 'Jules', 'Kiran', 'Lena', 'Maya', 'Noah', 'Omar', 'Priya']
    if version != 'v1':
        topics += ['Algebra', 'Geometry', 'Robotics', 'Physics', 'Biology', 'Computing', 'Astronomy', 'Statistics']
        names += ['Alice', 'Bob', 'Carol', 'David', 'Emma', 'Farah', 'Grace', 'Henry']
    groups = []
    for category in ['article', 'report', 'book']:
        for topic in topics:
            for name in names:
                for section in ['Overview', 'Introduction']:
                    layouts = ['paragraph', 'bullets'] if version != 'v1' else ['paragraph']
                    for layout in layouts:
                        option = '[11pt]' if version != 'v1' else ''
                        body = f'This document introduces {topic}.'
                        if version != 'v1':
                            body = (f'An overview of {topic}.' if layout == 'paragraph' else
                                    f'\\begin{{itemize}}\n\\item Key ideas in {topic}.\n\\end{{itemize}}')
                        code = (f'\\documentclass{option}{{{category}}}\n\\title{{{topic}}}\n'
                                f'\\author{{{name}}}\n\\begin{{document}}\n\\maketitle\n'
                                f'\\section{{{section}}}\n{body}\n\\end{{document}}')
                        assert validate_latex(code)[0]
                        prompts = [
                            f'Write a short LaTeX {category} about {topic} by {name} with an {section} section.',
                            f'Create a LaTeX {category}: title {topic}, author {name}, section {section}.',
                            f'Typeset {topic} as a LaTeX {category} written by {name}. Include {section}.',
                        ]
                        if version != 'v1':
                            prompts = [p + f' Use 11pt and a {layout} body.' for p in prompts]
                        if version == 'v3':
                            prompts += [
                                f'For {name}, prepare an 11pt LaTeX {category} titled {topic}; add {section} and use {layout}.',
                                f'The author is {name}; the title is {topic}; the section is {section}. Use a LaTeX {category}, 11pt, {layout} body.',
                                f'{section} should appear in a {layout} body. Make an 11pt LaTeX {category}, by {name}, titled {topic}.',
                            ]
                        groups.append([{'prompt': p, 'latex_code': code, 'category': category,
                                        'source': f'original synthetic compact templates {version}',
                                        'target_sha256': hashlib.sha256(code.encode()).hexdigest()}
                                       for p in prompts])
    # Split target groups within each category to ensure category coverage.
    rng = random.Random(seed)
    splits = {'train': [], 'val': [], 'test': []}
    for category in ['article', 'report', 'book']:
        subset = [g for g in groups if g[0]['category'] == category]
        rng.shuffle(subset)
        train_end = 102 if version == 'v1' else int(len(subset) * 0.8)
        val_end = 115 if version == 'v1' else train_end + int(len(subset) * 0.1)
        for split, selected in [('train', subset[:train_end]), ('val', subset[train_end:val_end]), ('test', subset[val_end:])]:
            splits[split].extend(r for group in selected for r in group)
    for rows in splits.values():
        rng.shuffle(rows)
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir')
    parser.add_argument('--version', choices=['v1', 'v2', 'v3'], default='v1')
    args = parser.parse_args()
    out = Path(args.output_dir or f'data/processed/compact-{args.version}')
    out.mkdir(parents=True, exist_ok=True)
    splits = collect(version=args.version)
    manifest = {'provenance': 'Original programmatically generated data, not external collection.',
                'seed': 73, 'version': args.version, 'split_policy': 'Target-disjoint, category-stratified; paraphrases grouped.',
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
