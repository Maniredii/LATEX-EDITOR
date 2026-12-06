"""Local Gradio demo for a saved checkpoint or pretrained model.

    python src/inference/app.py
    python src/inference/app.py --model outputs/small-training-stage5

Defaults to the stage-5 local checkpoint when available, otherwise Qwen.
PDF compilation is opt-in: --enable-compilation. TeX is not a security sandbox;
only enable it for trusted input in an isolated environment.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.latex_utils import compile_pdf, validate_latex

COMPACT_EXAMPLES = [
    'Create a LaTeX report: title Ecology, author Priya, section Overview. Use 11pt and a bullets body.',
    'Write a short LaTeX article about Physics by Emma with an Introduction section. Use 11pt and a paragraph body.',
    'Typeset Algebra as a LaTeX book written by Bob. Include Overview. Use 11pt and a bullets body.',
]
GENERAL_EXAMPLES = [
    'Create a professional resume for Alice Johnson, a Software Engineer at TechCorp',
    'Create a Beamer presentation about distributed systems',
]


def default_model():
    checkpoint = ROOT / 'outputs' / 'small-training-stage5'
    return str(checkpoint) if (checkpoint / 'config.json').exists() else 'Qwen/Qwen2.5-Coder-1.5B-Instruct'


def is_compact_model(model_name):
    config = Path(model_name) / 'config.json'
    if not config.exists():
        return False
    try:
        cfg = json.loads(config.read_text())
        return cfg.get('model_type') == 'gpt2' and cfg.get('n_embd', 10000) <= 128
    except (ValueError, OSError):
        return False


def build_app(model_name: str, adapter: str | None, enable_compilation=False):
    import gradio as gr
    from src.inference.generate import generate_latex

    compact = is_compact_model(model_name)

    def run(prompt):
        if not prompt.strip():
            return '', 'Please enter a prompt.', None, None
        try:
            code = generate_latex(prompt, model_name, adapter)
        except Exception as exc:
            return '', f'Generation failed: {exc}', None, None
        ok, errors = validate_latex(code)
        status = ('Structurally valid (not a compilation check).' if ok else
                  'Structural errors: ' + '; '.join(errors))
        # Unique files per request; Gradio copies returned files to its cache.
        with tempfile.NamedTemporaryFile(suffix='.tex', prefix='latex-', delete=False, mode='w') as source:
            source.write(code)
            source_path = source.name
        pdf_path = None
        if enable_compilation:
            pdf, log = compile_pdf(code)
            if pdf is not None:
                with tempfile.NamedTemporaryFile(suffix='.pdf', prefix='latex-', delete=False) as file:
                    file.write(pdf)
                    pdf_path = file.name
                status += ' PDF compilation succeeded.'
            else:
                status += ' PDF compilation failed: ' + log[-500:]
        else:
            status += ' PDF compilation is disabled.'
        return code, status, source_path, pdf_path

    with gr.Blocks(title='LaTeX Editor', delete_cache=(3600, 3600)) as demo:
        gr.Markdown('# LaTeX Editor\nGenerate source from a document description.')
        gr.Markdown(f'**Model:** `{model_name}`')
        if compact:
            gr.Markdown('**Experimental tiny CPU model.** Supports short article/report/book templates, '
                        'known names and topics, and paragraph/bullet bodies. It is **not** a general '
                        'LaTeX assistant: fresh vocabulary, math, tables and longer structures failed '
                        'the new benchmark. Start with the examples below.')
        else:
            gr.Markdown('Generation quality depends on the loaded model; output requires review.')
        prompt_box = gr.Textbox(label='Describe your document', lines=3)
        gr.Examples(examples=[[text] for text in (COMPACT_EXAMPLES if compact else GENERAL_EXAMPLES)], inputs=prompt_box)
        generate_btn = gr.Button('Generate LaTeX', variant='primary')
        code_box = gr.Code(label='LaTeX source', language='latex', lines=18)
        status_box = gr.Textbox(label='Validation status')
        with gr.Row():
            source_box = gr.File(label='Download LaTeX source')
            pdf_box = gr.File(label='PDF (trusted-input compilation only)')
        generate_btn.click(run, inputs=prompt_box,
                           outputs=[code_box, status_box, source_box, pdf_box],
                           api_name='generate', concurrency_limit=1)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=default_model())
    parser.add_argument('--adapter', default=None)
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--enable-compilation', action='store_true')
    args = parser.parse_args()
    build_app(args.model, args.adapter, args.enable_compilation).queue().launch(
        server_name=args.host, server_port=args.port,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
