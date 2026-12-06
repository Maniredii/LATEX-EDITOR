"""Freeze an original synthetic generalization probe; never use it for training.

The four buckets separate unseen vocabulary from unfamiliar output structures.
Exact match is strict: some equivalent LaTeX renderings will not match.
"""
import hashlib
import json
from pathlib import Path


def build():
    records = []
    known_topics = ['Ecology', 'Algebra', 'Physics', 'Optics']
    known_names = ['Priya', 'Emma', 'Bob']
    new_topics = ['Topology', 'Virology', 'Oceanography', 'Thermodynamics']
    new_names = ['Zara', 'Felix', 'Uma']
    for bucket in ['unseen_vocabulary', 'display_math', 'table', 'two_sections']:
        topics = new_topics if bucket == 'unseen_vocabulary' else known_topics
        names = new_names if bucket == 'unseen_vocabulary' else known_names
        for topic in topics:
            for name in names:
                if bucket == 'unseen_vocabulary':
                    prompt = f'Create a LaTeX article: title {topic}, author {name}, section Overview. Use 11pt and a paragraph body.'
                    body = f'An overview of {topic}.'
                else:
                    prompt = f'Create an 11pt LaTeX article titled {topic} by {name}. Use maketitle and section Overview. '
                    if bucket == 'display_math':
                        body = r'\[E=mc^2\]'
                        prompt += 'The only body is display math E=mc^2, using backslash brackets.'
                    elif bucket == 'table':
                        body = '\\begin{tabular}{cc}\nA & B \\\\\n1 & 2\n\\end{tabular}'
                        prompt += 'The only body is a cc tabular: first row A and B, second row 1 and 2.'
                    else:
                        body = f'An overview of {topic}.\n\\section{{Details}}\nFurther details.'
                        prompt += f'Body: An overview of {topic}. Then section Details with text: Further details.'
                code = (f'\\documentclass[11pt]{{article}}\n\\title{{{topic}}}\n\\author{{{name}}}\n'
                        f'\\begin{{document}}\n\\maketitle\n\\section{{Overview}}\n{body}\n\\end{{document}}')
                records.append({'id': f'{bucket}-{topic}-{name}', 'bucket': bucket,
                                'prompt': prompt, 'latex_code': code,
                                'source': 'original synthetic generalization probe v1; evaluation only'})
    return records


def main():
    root = Path(__file__).resolve().parents[1] / 'data' / 'benchmarks'
    root.mkdir(parents=True, exist_ok=True)
    content = ''.join(json.dumps(r) + '\n' for r in build())
    manifest = {'version': 1, 'examples': len(build()), 'sha256': hashlib.sha256(content.encode()).hexdigest(),
                'provenance': 'Original programmatic examples. No external sources or personal data.',
                'policy': 'Evaluation only. Do not train on these prompts or targets.',
                'buckets': ['unseen_vocabulary', 'display_math', 'table', 'two_sections'],
                'limitations': 'Small synthetic probe. Exact match is stricter than rendering equivalence. No TeX compilation.'}
    (root / 'generalization-v1.jsonl').write_text(content)
    (root / 'generalization-v1.manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
