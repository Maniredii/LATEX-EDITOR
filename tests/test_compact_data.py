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


def test_v2_expansion_disjointness_and_layouts():
    splits = collect(version='v2')
    assert {k: len(v) for k, v in splits.items()} == {'train': 7371, 'val': 918, 'test': 927}
    groups = [{r['latex_code'] for r in rows} for rows in splits.values()]
    assert all(not (groups[i] & groups[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
    v1_targets = {r['latex_code'] for rows in collect().values() for r in rows}
    assert not set.union(*groups) & v1_targets
    assert all(validate_latex(r['latex_code'])[0] for rows in splits.values() for r in rows)
    assert any('\\begin{itemize}' in r['latex_code'] for r in splits['train'])
    assert splits == collect(version='v2')


def test_challenge_preserves_requested_fields():
    from scripts.evaluate_compact import challenge_prompt
    record = collect(version='v2')['test'][0]
    prompt = challenge_prompt(record)
    import re
    for field in ('title', 'author', 'section'):
        value = re.search(r'\\' + field + r'\{([^}]*)\}', record['latex_code']).group(1)
        assert value in prompt
    assert prompt != record['prompt']


def test_audit_summary_uses_all_samples():
    from scripts.evaluate_compact import summarize
    fields = ('exact_match', 'structurally_valid', 'class_match', 'title_match',
              'author_match', 'section_match', 'layout_match')
    result = summarize([{key: flag for key in fields} for flag in (True, False)])
    assert result['count'] == 2
    assert result['exact_match'] == 0.5


def test_v3_adds_wording_without_moving_targets():
    from scripts.evaluate_compact import challenge_prompt
    v2, v3 = collect(version='v2'), collect(version='v3')
    assert {k: len(v) for k, v in v3.items()} == {'train': 14742, 'val': 1836, 'test': 1854}
    for split in v2:
        assert {r['latex_code'] for r in v2[split]} == {r['latex_code'] for r in v3[split]}
        assert {r['prompt'] for r in v2[split]} < {r['prompt'] for r in v3[split]}
    prompts = {r['prompt'] for r in v3['train']}
    assert all(challenge_prompt(r) not in prompts for r in v2['test'])
