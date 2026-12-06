"""Utilities for working with LaTeX code.

Provides structural validation, sanitization, package extraction and
(optional) real compilation checks via a local TeX installation.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Structural validation
# ---------------------------------------------------------------------------

# Environments that are allowed to be unbalanced in some edge cases are not
# listed here — every \begin{...} must have a matching \end{...}.
_ENV_RE = re.compile(r"\\(begin|end)\{([^}]+)\}")
_PACKAGE_RE = re.compile(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}")
_DOCUMENTCLASS_RE = re.compile(r"\\documentclass(?:\[[^\]]*\])?\{([^}]+)\}")


def validate_latex(code: str) -> tuple[bool, list[str]]:
    """Check that a LaTeX document is structurally well-formed.

    Returns ``(is_valid, errors)`` where ``errors`` is a list of human
    readable problems (empty when the document is valid).
    """
    errors: list[str] = []

    if not code or not code.strip():
        return False, ["empty document"]

    if not _DOCUMENTCLASS_RE.search(code):
        errors.append("missing \\documentclass")

    if r"\begin{document}" not in code:
        errors.append("missing \\begin{document}")
    if r"\end{document}" not in code:
        errors.append("missing \\end{document}")

    # Balanced braces (ignoring escaped braces \{ \}).
    stripped = re.sub(r"\\[{}]", "", code)
    if stripped.count("{") != stripped.count("}"):
        errors.append(
            f"unbalanced braces: {stripped.count('{')} '{{' vs "
            f"{stripped.count('}')} '}}'"
        )

    # Balanced environments (stack-based, so nesting order is checked too).
    stack: list[str] = []
    for match in _ENV_RE.finditer(code):
        kind, env = match.group(1), match.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack:
                errors.append(f"\\end{{{env}}} without matching \\begin")
            elif stack[-1] != env:
                errors.append(
                    f"\\end{{{env}}} does not match open \\begin{{{stack[-1]}}}"
                )
                # Recover: pop until we find the matching begin, if any.
                if env in stack:
                    while stack and stack[-1] != env:
                        stack.pop()
                    stack.pop()
            else:
                stack.pop()
    for env in stack:
        errors.append(f"\\begin{{{env}}} without matching \\end")

    # Balanced inline math delimiters ($...$). $$...$$ counts as two pairs.
    dollars = len(re.findall(r"(?<!\\)\$", code))
    if dollars % 2 != 0:
        errors.append("unbalanced $ math delimiters")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------


def extract_packages(code: str) -> list[str]:
    """Return the list of packages loaded via \\usepackage{...}."""
    packages: list[str] = []
    for match in _PACKAGE_RE.finditer(code):
        for pkg in match.group(1).split(","):
            pkg = pkg.strip()
            if pkg and pkg not in packages:
                packages.append(pkg)
    return packages


def extract_documentclass(code: str) -> str | None:
    """Return the document class name, or None if not found."""
    match = _DOCUMENTCLASS_RE.search(code)
    return match.group(1).strip() if match else None


# ---------------------------------------------------------------------------
# Sanitization
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(
    r"```(?:latex|tex)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE
)


def sanitize_latex(text: str) -> str:
    """Clean raw model output into a bare LaTeX document.

    - Extracts the document from markdown code fences if present.
    - Trims surrounding prose before \\documentclass / after \\end{document}.
    """
    if not text:
        return ""

    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1)

    start = text.find(r"\documentclass")
    if start != -1:
        text = text[start:]

    end_marker = r"\end{document}"
    end = text.rfind(end_marker)
    if end != -1:
        text = text[: end + len(end_marker)]

    return text.strip() + "\n"


# ---------------------------------------------------------------------------
# Optional real compilation
# ---------------------------------------------------------------------------


def find_tex_engine() -> str | None:
    """Return the first available TeX engine (pdflatex/xelatex/lualatex)."""
    for engine in ("pdflatex", "xelatex", "lualatex"):
        if shutil.which(engine):
            return engine
    return None


def compile_pdf(
    code: str, timeout: int = 60, engine: str | None = None
) -> tuple[bytes | None, str]:
    """Compile once and return PDF bytes plus the log.

    Shell escape is disabled, but TeX is NOT a security sandbox. Only compile
    trusted input on an isolated machine. The demo disables this by default.
    """
    engine = engine or find_tex_engine()
    if engine is None:
        return None, "no TeX engine available (install texlive)"
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "document.tex").write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [engine, "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error",
                 "document.tex"],
                cwd=tmp, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return None, f"{engine} timed out after {timeout}s"
        except OSError as exc:
            return None, f"could not run {engine}: {exc}"
        log_path = Path(tmp, "document.log")
        log = (log_path.read_text(encoding="utf-8", errors="ignore")
               if log_path.exists() else proc.stdout + proc.stderr)
        pdf_path = Path(tmp, "document.pdf")
        if proc.returncode == 0 and pdf_path.exists():
            return pdf_path.read_bytes(), log
        return None, log


def try_compile(
    code: str, timeout: int = 60, engine: str | None = None
) -> tuple[bool, str]:
    """Return compilation success and log. Compile only trusted LaTeX."""
    pdf, log = compile_pdf(code, timeout=timeout, engine=engine)
    return pdf is not None, log
