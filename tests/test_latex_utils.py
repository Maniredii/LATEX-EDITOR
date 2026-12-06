"""Unit tests for src.utils.latex_utils."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.latex_utils import (  # noqa: E402
    extract_documentclass,
    extract_packages,
    sanitize_latex,
    validate_latex,
)

VALID_DOC = r"""
\documentclass{article}
\usepackage{amsmath}
\begin{document}
Hello $x^2$ world.
\begin{itemize}
\item one
\end{itemize}
\end{document}
"""


def test_valid_document():
    ok, errors = validate_latex(VALID_DOC)
    assert ok, errors


def test_missing_documentclass():
    ok, errors = validate_latex(r"\begin{document} hi \end{document}")
    assert not ok
    assert any("documentclass" in e for e in errors)


def test_unbalanced_braces():
    ok, errors = validate_latex(
        r"\documentclass{article}\begin{document} {oops \end{document}")
    assert not ok
    assert any("braces" in e for e in errors)


def test_unbalanced_environment():
    ok, errors = validate_latex(
        r"\documentclass{article}\begin{document}\begin{itemize}\end{document}")
    assert not ok
    assert any("begin{itemize}" in e for e in errors)


def test_mismatched_environment():
    ok, errors = validate_latex(
        r"\documentclass{article}\begin{document}\begin{itemize}\end{enumerate}\end{document}")
    assert not ok


def test_unbalanced_math():
    ok, errors = validate_latex(
        r"\documentclass{article}\begin{document}$x + 1\end{document}")
    assert not ok
    assert any("math" in e for e in errors)


def test_empty_document():
    ok, _ = validate_latex("")
    assert not ok


def test_extract_packages():
    pkgs = extract_packages(
        r"\usepackage{amsmath}\usepackage[margin=1in]{geometry}\usepackage{amsmath}")
    assert pkgs == ["amsmath", "geometry"]


def test_extract_documentclass():
    assert extract_documentclass(VALID_DOC) == "article"
    assert extract_documentclass("no class here") is None


def test_sanitize_strips_fences_and_prose():
    raw = "Here is your document:\n```latex\n" + VALID_DOC + "\n```\nHope that helps!"
    cleaned = sanitize_latex(raw)
    assert cleaned.startswith(r"\documentclass")
    assert cleaned.rstrip().endswith(r"\end{document}")
    ok, errors = validate_latex(cleaned)
    assert ok, errors


def test_compile_pdf_returns_bytes_and_uses_selected_engine(monkeypatch):
    from types import SimpleNamespace
    from src.utils import latex_utils
    def run(command, **kwargs):
        assert command[0] == 'xelatex'
        assert '-no-shell-escape' in command
        Path(kwargs['cwd'], 'document.pdf').write_bytes(b'%PDF-test')
        return SimpleNamespace(returncode=0, stdout='ok', stderr='')
    monkeypatch.setattr(latex_utils.subprocess, 'run', run)
    assert latex_utils.compile_pdf(VALID_DOC, engine='xelatex') == (b'%PDF-test', 'ok')


def test_compile_handles_unavailable_engine_and_timeout(monkeypatch):
    from src.utils import latex_utils
    def unavailable(*args, **kwargs):
        raise FileNotFoundError('missing binary')
    monkeypatch.setattr(latex_utils.subprocess, 'run', unavailable)
    success, log = latex_utils.try_compile(VALID_DOC, engine='missing')
    assert not success and 'could not run' in log
    def timeout(*args, **kwargs):
        raise latex_utils.subprocess.TimeoutExpired('tex', 1)
    monkeypatch.setattr(latex_utils.subprocess, 'run', timeout)
    assert latex_utils.compile_pdf(VALID_DOC, engine='tex')[0] is None
