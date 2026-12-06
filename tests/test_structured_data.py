import json
from collections import Counter
from pathlib import Path

from scripts.collect_structured_data import collect
from src.utils.latex_utils import validate_latex


def test_structured_data_determinism_and_counts():
    splits = collect()
    assert splits == collect()
    assert {s: len(rows) for s, rows in splits.items()} == {'train': 5508, 'val': 675, 'test': 729}
    for rows in splits.values():
        assert set(Counter(r['target_sha256'] for r in rows).values()) == {3}
        assert set(r['bucket'] for r in rows) == {'display_math', 'table', 'two_sections'}
        assert all(validate_latex(r['latex_code'])[0] for r in rows)


def test_structured_targets_disjoint_from_splits_and_frozen_benchmark():
    splits = collect()
    groups = [{r['latex_code'] for r in rows} for rows in splits.values()]
    assert all(not (groups[i] & groups[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
    root = Path(__file__).resolve().parents[1]
    benchmark = [json.loads(line) for line in (root / 'data/benchmarks/generalization-v1.jsonl').read_text().splitlines()]
    assert not set.union(*groups) & {r['latex_code'] for r in benchmark}
    assert not {r['prompt'] for r in splits['train']} & {r['prompt'] for r in benchmark}
