import hashlib
import json
from collections import Counter
from pathlib import Path

from scripts.build_fresh_benchmark import build
from scripts.collect_small_data import collect
from scripts.evaluate_compact import output_layout
from src.utils.latex_utils import validate_latex


def test_frozen_benchmark_integrity():
    root = Path(__file__).resolve().parents[1] / 'data/benchmarks'
    content = (root / 'generalization-v1.jsonl').read_bytes()
    manifest = json.loads((root / 'generalization-v1.manifest.json').read_text())
    assert hashlib.sha256(content).hexdigest() == manifest['sha256']
    assert [json.loads(line) for line in content.splitlines()] == build()
    assert set(Counter(r['bucket'] for r in build()).values()) == {12}
    assert len({r['id'] for r in build()}) == 48


def test_benchmark_valid_and_not_in_training_targets():
    targets = {r['latex_code'] for r in build()}
    for version in ['v1', 'v2', 'v3']:
        assert not targets & {r['latex_code'] for rows in collect(version=version).values() for r in rows}
    assert all(validate_latex(r['latex_code'])[0] for r in build())


def test_layout_audit_distinguishes_new_structures():
    expected = {'unseen_vocabulary': 'paragraph', 'display_math': 'display_math',
                'table': 'table', 'two_sections': 'two_sections'}
    assert all(output_layout(r['latex_code']) == expected[r['bucket']] for r in build())
