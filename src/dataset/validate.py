"""Validate a generated LaTeX dataset (JSONL).

Checks every record for:
  * required fields (prompt, latex_code, category, complexity, packages)
  * structural LaTeX validity (see src.utils.latex_utils.validate_latex)
  * consistency between the `compiles` flag and structural validity

Usage:
    python -m src.dataset.validate data/processed/train.jsonl
    python src/dataset/validate.py data/processed/*.jsonl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.latex_utils import validate_latex  # noqa: E402

REQUIRED_FIELDS = ("prompt", "latex_code", "category", "complexity", "packages")


def validate_file(path: str | Path) -> dict:
    """Validate one JSONL file and return a summary dict."""
    path = Path(path)
    total = 0
    valid = 0
    invalid = 0
    errors: list[str] = []

    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                invalid += 1
                errors.append(f"line {lineno}: invalid JSON ({exc})")
                continue

            missing = [f for f in REQUIRED_FIELDS if f not in record]
            if missing:
                invalid += 1
                errors.append(f"line {lineno}: missing fields {missing}")
                continue

            ok, latex_errors = validate_latex(record["latex_code"])
            if not ok:
                invalid += 1
                errors.append(
                    f"line {lineno}: invalid LaTeX: {'; '.join(latex_errors)}"
                )
                continue

            # If the record claims it compiles, it must at least be
            # structurally valid (already checked above).
            if record.get("compiles") is False:
                invalid += 1
                errors.append(
                    f"line {lineno}: marked compiles=False but is structurally valid"
                )
                continue

            valid += 1

    return {
        "file": str(path),
        "total": total,
        "valid": valid,
        "invalid": invalid,
        "errors": errors,
    }


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python src/dataset/validate.py <file.jsonl> [...]")
        return 2

    overall_ok = True
    for arg in sys.argv[1:]:
        for path in sorted(Path(".").glob(arg)) if "*" in arg else [Path(arg)]:
            summary = validate_file(path)
            status = "OK" if summary["invalid"] == 0 else "FAIL"
            print(
                f"{status}  {summary['file']}: "
                f"{summary['valid']}/{summary['total']} valid"
            )
            for err in summary["errors"][:20]:
                print(f"    - {err}")
            if summary["invalid"]:
                overall_ok = False

    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
