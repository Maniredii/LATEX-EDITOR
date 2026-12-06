"""Tests for dataset generation and validation."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset.build_dataset import build_records, split_records  # noqa: E402
from src.dataset.validate import validate_file  # noqa: E402
from src.utils.latex_utils import validate_latex  # noqa: E402

CATEGORIES = ["resume", "research_paper", "cover_letter", "invoice"]


def test_build_records_all_valid():
    records = build_records(CATEGORIES, num_examples=40, seed=7)
    assert len(records) > 0
    for rec in records:
        ok, errors = validate_latex(rec["latex_code"])
        assert ok, f"{rec['category']}: {errors}"
        assert rec["compiles"] is True
        assert rec["prompt"]
        assert rec["category"] in CATEGORIES
        assert rec["complexity"] in ("simple", "medium", "complex")
        assert isinstance(rec["packages"], list)


def test_build_records_deterministic():
    a = build_records(CATEGORIES, num_examples=20, seed=123)
    b = build_records(CATEGORIES, num_examples=20, seed=123)
    assert [r["latex_code"] for r in a] == [r["latex_code"] for r in b]


def test_split_ratios():
    records = [{"i": i} for i in range(100)]
    train, val, test = split_records(records, 0.8, 0.1, seed=1)
    assert len(train) == 80
    assert len(val) == 10
    assert len(test) == 10
    assert len({r["i"] for r in train + val + test}) == 100


def test_validate_file_roundtrip(tmp_path):
    records = build_records(CATEGORIES, num_examples=20, seed=3)
    path = tmp_path / "data.jsonl"
    with path.open("w") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    summary = validate_file(path)
    assert summary["invalid"] == 0
    assert summary["valid"] == summary["total"]


def test_validate_file_detects_bad_record(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({
        "prompt": "x", "latex_code": "not latex at all",
        "category": "resume", "complexity": "simple", "packages": [],
        "compiles": True,
    }) + "\n")
    summary = validate_file(path)
    assert summary["invalid"] == 1
