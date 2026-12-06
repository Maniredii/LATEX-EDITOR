"""Integrity checks for the small, original synthetic dataset."""
from scripts.collect_small_data import collect
from src.utils.latex_utils import validate_latex


def test_compact_dataset_determinism_and_counts():
    splits = collect()
    assert splits == collect()
    assert {k: len(v) for k, v in splits.items()} == {'train': 918, 'val': 117, 'test': 117}


def test_no_target_or_prompt_leakage():
    splits = collect()
    for field in ('prompt', 'latex_code'):
        groups = [{r[field] for r in rows} for rows in splits.values()]
        assert all(not (groups[i] & groups[j]) for i, j in ((0, 1), (0, 2), (1, 2)))


def test_all_compact_documents_structurally_valid():
    assert all(validate_latex(r['latex_code'])[0] for rows in collect().values() for r in rows)


def test_paraphrases_stay_together_and_categories_covered():
    from collections import Counter
    for rows in collect().values():
        assert set(r['category'] for r in rows) == {'article', 'report', 'book'}
        assert set(Counter(r['target_sha256'] for r in rows).values()) == {3}
