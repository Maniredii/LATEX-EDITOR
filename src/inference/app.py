"""Gradio demo: natural-language prompt -> LaTeX -> PDF preview.

Usage:
    python src/inference/app.py [--model ...] [--adapter outputs/latex-lora] \
        [--port 7860]

The PDF preview requires a local TeX engine (pdflatex/xelatex/lualatex).
Without one, the app still shows the generated LaTeX source and its
structural validation result.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.latex_utils import find_tex_engine, try_compile, validate_latex  # noqa: E402

EXAMPLES = [
    "Create a professional resume for Alice Johnson, a Software Engineer at TechCorp",
    "Write a research paper titled 'Advances in Machine Learning' about machine learning",
    "Create a Beamer presentation about distributed systems",
    "Write a cover letter from Bob Smith applying to DataWorks",
    "Create a LaTeX invoice from TechCorp to Acme Corporation",
]


def build_app(model_name: str, adapter: str | None):
    import gradio as gr

    from src.inference.generate import generate_latex

    def run(prompt: str):
        if not prompt.strip():
            return "", "Please enter a prompt.", None
        try:
            code = generate_latex(prompt, model_name, adapter)
        except Exception as exc:  # model not downloaded / OOM / etc.
            return "", f"Generation failed: {exc}", None

        ok, errors = validate_latex(code)
        status = "✅ Structurally valid" if ok else "⚠️ " + "; ".join(errors)

        pdf_path = None
        if find_tex_engine():
            compiled, _log = try_compile(code)
            status += " | ✅ Compiles to PDF" if compiled else " | ❌ Compile failed"
            if compiled:
                # try_compile uses a temp dir; recompile into a stable path
                import subprocess
                import tempfile

                with tempfile.TemporaryDirectory() as tmp:
                    Path(tmp, "doc.tex").write_text(code)
                    subprocess.run(
                        ["pdflatex", "-interaction=nonstopmode", "doc.tex"],
                        cwd=tmp, capture_output=True, timeout=60,
                    )
                    pdf_path = "preview.pdf"
                    Path(pdf_path).write_bytes(Path(tmp, "doc.pdf").read_bytes())
        return code, status, pdf_path

    with gr.Blocks(title="LaTeX Editor — AI Document Generator") as demo:
        gr.Markdown("# 📄 LaTeX Editor\nGenerate compilable LaTeX documents "
                    "from natural-language prompts.")
        with gr.Row():
            prompt_box = gr.Textbox(
                label="Describe your document", lines=3,
                placeholder="e.g. Create a resume for Alice Johnson...",
            )
            generate_btn = gr.Button("Generate LaTeX", variant="primary")
        gr.Examples(examples=[[e] for e in EXAMPLES], inputs=prompt_box)
        with gr.Row():
            code_box = gr.Code(label="LaTeX source", language="latex", lines=25)
            status_box = gr.Textbox(label="Validation")
        pdf_box = gr.File(label="PDF preview (if TeX installed)", type="filepath")
        generate_btn.click(run, inputs=prompt_box,
                           outputs=[code_box, status_box, pdf_box])
    return demo


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()

    demo = build_app(args.model, args.adapter)
    demo.launch(server_name=args.host, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
