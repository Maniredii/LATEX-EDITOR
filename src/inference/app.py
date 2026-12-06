"""A browser-local LaTeX workspace with plain HTTP model requests.

    python src/inference/app.py
    python src/inference/app.py --model outputs/small-training-stage5

Defaults to the latest available stage-6/stage-5 checkpoint. PDF compilation is opt-in:
--enable-compilation. TeX is NOT a sandbox; compile only trusted input.
"""
from __future__ import annotations

import argparse
import html
import inspect
import json
import re
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.utils.latex_utils import compile_pdf, extract_documentclass, validate_latex

COMPACT_EXAMPLES = [
    'Create a LaTeX report: title Ecology, author Priya, section Overview. Use 11pt and a bullets body.',
    'Write a short LaTeX article about Physics by Emma with an Introduction section. Use 11pt and a paragraph body.',
    'Typeset Algebra as a LaTeX book written by Bob. Include Overview. Use 11pt and a bullets body.',
]
GENERAL_EXAMPLES = [
    'Create a professional resume for Alice Johnson, a Software Engineer at TechCorp',
    'Create a Beamer presentation about distributed systems',
]
INITIAL_SOURCE = ('% Your document starts here.\n'
                  '% Complete a brief, then choose Generate document.\n'
                  '% You can edit and re-check the source afterwards.\n')
PRESETS = {
    'Research note': ('Article', 'Physics', 'Emma', 'Introduction', 'Paragraph'),
    'Project report': ('Report', 'Ecology', 'Priya', 'Overview', 'Bullets'),
    'Book outline': ('Book', 'Algebra', 'Bob', 'Overview', 'Bullets'),
}


def default_model():
    for stage in (6, 5):
        checkpoint = ROOT / 'outputs' / f'small-training-stage{stage}'
        if (checkpoint / 'config.json').exists():
            return str(checkpoint)
    return 'Qwen/Qwen2.5-Coder-1.5B-Instruct'


def is_compact_model(model_name):
    config = Path(model_name) / 'config.json'
    if not config.exists():
        return False
    try:
        cfg = json.loads(config.read_text())
        return cfg.get('model_type') == 'gpt2' and cfg.get('n_embd', 10000) <= 128
    except (ValueError, OSError):
        return False


def make_prompt(kind, title, author, section, body):
    """Keep the guided path in the tiny model's supported prompt vocabulary."""
    return (f'Create a LaTeX {kind.lower()}: title {title.strip()}, author {author.strip()}, '
            f'section {section}. Use 11pt and a {body.lower()} body.')


def status_card(title, detail, error=False):
    return (f'<div class="status-card{" error" if error else ""}" role="status" aria-live="polite">'
            f'<span class="status-icon" aria-hidden="true">{"!" if error else "✓"}</span>'
            f'<div><strong>{html.escape(title)}</strong><p>{html.escape(detail)}</p></div></div>')


INITIAL_STATUS = status_card('Ready when you are', 'Your draft and download will appear here. No PDF is rendered automatically.')
EDITED_STATUS = status_card('Unsaved source changes', 'Re-check & export to validate your edits and refresh the downloads.', True)


def document_details(code):
    """Return escaped display-only metadata. The outline is never a PDF preview."""
    if not code or not extract_documentclass(code):
        return ('<div class="stats-line">No document yet · UTF-8 · .tex</div>',
                '<div class="outline-empty"><b>A little structure, a lot of possibility.</b>'
                'Generate a draft to see its title, author and sections here.<br>'
                'This is an outline, not a rendered PDF.</div>')
    def values(command):
        return re.findall(r'\\' + command + r'\{([^}]*)\}', code)
    title = values('title')
    author = values('author')
    sections = values('section')
    stats = (f'<div class="stats-line">{len(code.splitlines())} lines &nbsp;·&nbsp; '
             f'{len(code):,} characters &nbsp;·&nbsp; '
             f'{html.escape(extract_documentclass(code) or "document")} &nbsp;·&nbsp; UTF-8</div>')
    outline = ('<div class="outline-sheet"><h3>' + html.escape(title[0] if title else 'Untitled document') +
               '</h3><div class="outline-author">' + html.escape(author[0] if author else 'No author specified') + '</div>' +
               ''.join(f'<div class="outline-section">{i}. &nbsp;{html.escape(section)}</div>'
                       for i, section in enumerate(sections, 1)) +
               '<div class="outline-tag">DOCUMENT OUTLINE ONLY · NOT A RENDERED PDF</div></div>')
    return stats, outline


def review_document(code, enable_compilation=False, elapsed=None):
    if not code.strip():
        return status_card('Nothing to export yet', 'Generate a document or paste LaTeX into the source editor.', True), None, None
    ok, errors = validate_latex(code)
    title = 'Structure checks passed' if ok else 'Your source needs a closer look'
    detail = ('Document markers, braces and environments look balanced. This does not verify requested content.'
              if ok else '; '.join(errors))
    if elapsed is not None:
        detail += f' Generated in {elapsed:.2f}s.'
    with tempfile.NamedTemporaryFile(suffix='.tex', prefix='document-', delete=False, mode='w', encoding='utf-8') as source:
        source.write(code)
        source_path = source.name
    pdf_path = None
    if enable_compilation:
        pdf, log = compile_pdf(code)
        if pdf is not None:
            with tempfile.NamedTemporaryFile(suffix='.pdf', prefix='document-', delete=False) as file:
                file.write(pdf)
                pdf_path = file.name
            detail += ' PDF compilation succeeded.'
        else:
            detail += ' PDF compilation failed: ' + log[-400:]
            ok = False
    else:
        detail += ' PDF compilation is off.'
    return status_card(title, detail, not ok), source_path, pdf_path


def generate_draft(prompt, generator, enable_compilation=False):
    """None source signals a non-destructive failure to the UI adapter."""
    if not prompt.strip():
        return None, status_card('A brief is missing', 'Describe your document or choose a starter. Your existing draft is unchanged.', True), None, None
    start = time.monotonic()
    try:
        code = generator(prompt)
        status, source, pdf = review_document(code, enable_compilation, time.monotonic() - start)
        return code, status, source, pdf
    except Exception as exc:
        return None, status_card('We couldn’t create this draft', str(exc) + ' Your existing draft is unchanged.', True), None, None


def read_source_file(file_path):
    """Import UTF-8 .tex only, without silently accepting oversized/binary files."""
    path = Path(file_path)
    if path.suffix.lower() != '.tex':
        raise ValueError('Choose a .tex source file.')
    if path.stat().st_size > 128 * 1024:
        raise ValueError('Source files must be smaller than 128 KiB.')
    return path.read_text(encoding='utf-8')


def workspace_appearance():
    import gradio as gr
    theme = gr.themes.Base(primary_hue='emerald', neutral_hue='stone',
                           font=['Arial', 'sans-serif'], font_mono=['ui-monospace', 'Consolas', 'monospace']).set(
        body_background_fill='#f6f7f3', body_background_fill_dark='#f6f7f3',
        block_background_fill='#ffffff', block_background_fill_dark='#ffffff',
        input_background_fill='#fcfcfa', input_background_fill_dark='#fcfcfa',
        body_text_color='#253e35', body_text_color_dark='#253e35',
        input_border_color='#dfe5d9', input_border_color_dark='#dfe5d9',
        block_border_color='#dfe5d9', block_border_color_dark='#dfe5d9',
        background_fill_primary='#ffffff', background_fill_primary_dark='#ffffff',
        background_fill_secondary='#f7f9f3', background_fill_secondary_dark='#f7f9f3',
        button_secondary_background_fill='#f9faf6', button_secondary_background_fill_dark='#f9faf6',
        button_secondary_text_color='#4b6041', button_secondary_text_color_dark='#4b6041',
    )
    return {'theme': theme, 'css': (Path(__file__).parent / 'assets/workspace.css').read_text()}


def build_app(model_name: str, adapter: str | None, enable_compilation=False):
    import gradio as gr
    from src.inference.generate import generate_latex

    compact = is_compact_model(model_name)

    def run(prompt, progress=gr.Progress()):
        progress(0.1, desc='Writing your draft…')
        def generate(text):
            code = generate_latex(text, model_name, adapter)
            progress(0.85, desc='Checking the source…')
            return code
        code, status, source, pdf = generate_draft(prompt, generate, enable_compilation)
        if code is None:
            return gr.skip(), status, gr.skip(), gr.skip(), gr.skip()
        return code, status, source, pdf, code

    # Gradio 6 moved appearance arguments from Blocks to launch.
    appearance = workspace_appearance()
    block_options = {} if 'css' in inspect.signature(gr.Blocks.launch).parameters else appearance
    defaults = PRESETS['Project report']
    initial_prompt = make_prompt(*defaults)
    with gr.Blocks(title='Folio · LaTeX workspace', delete_cache=(3600, 3600), **block_options) as demo:
        exported_source = gr.State(INITIAL_SOURCE)
        gr.HTML('<header id="masthead"><div class="brand"><span class="brand-mark" aria-hidden="true">f</span>'
                '<div><div class="brand-name">folio<span style="color:#8b9a7b">.</span></div>'
                '<div class="brand-caption">THE LATEX WORKSPACE</div></div></div>'
                '<div class="header-right"><span>A little less syntax. A little more substance.</span>'
                f'<div class="engine-pill"><i class="engine-dot"></i>{"CPU · experimental" if compact else "Model-backed workspace"}</div></div></header>')
        gr.HTML('<section id="intro"><div><div class="eyebrow">YOUR IDEAS, WELL COMPOSED</div>'
                '<h1>From a thought to<br><em>a typeset page.</em></h1>'
                '<p>Start with a brief. Shape the source. Make it your own.</p></div>'
                '<div class="intro-note">A focused space for your next document.<br>Source first. Always yours to edit.</div></section>')
        with gr.Row(elem_id='workspace'):
            with gr.Column(scale=4, min_width=300, elem_id='brief-panel'):
                gr.HTML('<div class="panel-heading"><span class="step-number">01</span><div class="heading-text">'
                        '<h2>Set the direction</h2><p>A few details for your first draft.</p></div></div>')
                kind = gr.Radio(['Article', 'Report', 'Book'], value=defaults[0], show_label=False,
                                label='Document type', elem_id='document-type')
                with gr.Row(elem_classes='field-pair'):
                    title = gr.Textbox(value=defaults[1], label='Document title', placeholder='e.g. Ecology', min_width=130)
                    author = gr.Textbox(value=defaults[2], label='Author', placeholder='e.g. Priya', min_width=110)
                with gr.Row(elem_classes='field-pair'):
                    section = gr.Dropdown(['Overview', 'Introduction'], value=defaults[3], label='First section', min_width=130)
                    body = gr.Dropdown(['Paragraph', 'Bullets'], value=defaults[4], label='Body style', min_width=110)
                prompt_box = gr.Textbox(value=initial_prompt, label='Your brief · editable', lines=4,
                                       placeholder='Describe the document you have in mind…', elem_id='prompt-input')
                generate_btn = gr.Button('Generate document  ↗', variant='primary', elem_id='generate-btn')
                gr.HTML('<div class="microcopy">Creates editable LaTeX, not a finished PDF.<br>Review generated content before using it.</div>')
                gr.HTML('<div class="eyebrow" style="margin:5px 0 -7px">OR START WITH A LITTLE INSPIRATION</div>')
                preset_buttons = []
                with gr.Row(elem_classes='preset-row'):
                    for name in PRESETS:
                        preset_buttons.append((gr.Button(name, size='sm', min_width=70), name))
                if compact:
                    with gr.Accordion('A note on this model', open=False, elem_id='technical-details'):
                        gr.Markdown(f'**Checkpoint:** `{html.escape(Path(model_name).name)}`. '
                                    'This **290k-parameter experiment** learned compact article, report and book templates. '
                                    'Try known topics such as Ecology, Physics or Algebra and names such as Priya, Emma or Bob. '
                                    '**New vocabulary, math, tables and longer documents are unreliable**: '
                                    'the fresh benchmark scored 0/48 exact matches. Structure checks do not establish correctness.')
                else:
                    with gr.Accordion('Model details', open=False, elem_id='technical-details'):
                        gr.Markdown(f'Loaded model: `{html.escape(model_name)}`. Quality depends on its training; always review output.')
            with gr.Column(scale=7, min_width=350, elem_id='editor-panel'):
                gr.HTML('<div class="panel-heading"><span class="step-number">02</span><div class="heading-text">'
                        '<h2>Your document, taking shape</h2><p>Editable source. Nothing hidden behind the page.</p></div></div>')
                with gr.Tabs(elem_id='output-tabs'):
                    with gr.Tab('LaTeX source'):
                        gr.HTML('<div class="editor-hint">Plain-text editor · paste, type or import your source below</div>')
                        code_box = gr.Textbox(value=INITIAL_SOURCE, lines=17, max_lines=25,
                                              label='Editable LaTeX source', show_label=False, interactive=True,
                                              elem_id='source-editor', autoscroll=False)
                    with gr.Tab('Highlighted source'):
                        highlighted = gr.Code(value=INITIAL_SOURCE, language='latex', lines=17,
                                              label='Read-only highlighted source', interactive=False,
                                              elem_id='highlighted-source')
                    with gr.Tab('Document outline'):
                        outline = gr.HTML(document_details('')[1])
                with gr.Row(elem_classes='editor-bottom'):
                    stats = gr.HTML(document_details('')[0], elem_id='document-stats')
                    clear_btn = gr.Button('Clear draft', size='sm', elem_id='clear-btn')
                    review_btn = gr.Button('Re-check & export', size='sm', elem_id='review-btn')
                source_upload = gr.UploadButton('Import .tex', file_types=['.tex'], file_count='single',
                                                type='filepath', elem_id='import-source')
                status_box = gr.HTML(INITIAL_STATUS, elem_id='validation-status')
                with gr.Row(elem_id='downloads'):
                    source_box = gr.File(label='LaTeX source · .tex', interactive=False, height=76)
                    pdf_box = gr.File(label='Compiled document · .pdf', interactive=False, height=76, visible=enable_compilation)
                gr.HTML('<div class="microcopy">' + ('PDF compilation enabled. Only use trusted input.' if enable_compilation else
                        'PDF compilation is off. Download your source to open in Overleaf or a local TeX editor.') + '</div>')
        gr.HTML('<aside id="capabilities"><strong>Small model. Clear boundaries.</strong><p>' +
                ('Built for short, familiar templates—not general-purpose LaTeX. Custom requests may look valid and still be wrong.' if compact else
                 'AI-generated documents can contain errors. Check both the source and the resulting PDF before sharing.') + '</p></aside>')
        gr.HTML('<div id="page-footer"><span>FOLIO / An experimental LaTeX workspace</span>'
                '<span>Made for drafting. Designed for your finishing touches.</span></div>')
        guided = [kind, title, author, section, body]
        for component in guided:
            component.input(make_prompt, inputs=guided, outputs=prompt_box, queue=False)
        for button, name in preset_buttons:
            def choose_preset(selected=name):
                values = PRESETS[selected]
                return (*values, make_prompt(*values))
            button.click(choose_preset, outputs=guided + [prompt_box], queue=False)
        # A native textarea is the source of truth. CodeMirror is read-only,
        # so its focus/selection behavior cannot block editing on mobile/iframes.
        locked = [code_box, prompt_box, generate_btn, clear_btn, review_btn, source_upload] + guided + [b for b, _ in preset_buttons]
        def lock():
            return [gr.update(interactive=False) for _ in locked]
        def unlock():
            return [gr.update(interactive=True) for _ in locked]
        outputs = [code_box, status_box, source_box, pdf_box, exported_source]
        generation = generate_btn.click(lock, outputs=locked, queue=False, show_progress='hidden')
        generation.then(run, inputs=prompt_box, outputs=outputs, api_name='generate',
                        concurrency_limit=1, show_progress='minimal').then(unlock, outputs=locked, queue=False)
        clear_btn.click(lambda: (INITIAL_SOURCE, INITIAL_STATUS, None, None, INITIAL_SOURCE),
                        outputs=outputs, queue=False, api_name='clear_draft')
        def update_details(code, exported):
            stats_html, outline_html = document_details(code)
            # Textbox.input only fires for keypresses in some Gradio versions:
            # use change so paste, cut, browser undo and imports are covered.
            # Model/clear updates carry their matching exported-source state,
            # so they do not immediately invalidate their own fresh download.
            validation = (gr.skip(), gr.skip(), gr.skip()) if code == exported else (EDITED_STATUS, None, None)
            return stats_html, outline_html, code, *validation
        code_box.change(update_details, inputs=[code_box, exported_source],
                        outputs=[stats, outline, highlighted, status_box, source_box, pdf_box],
                        queue=False, trigger_mode='always_last')
        review = review_btn.click(lock, outputs=locked, queue=False, show_progress='hidden')
        def review_current(code):
            try:
                return (*review_document(code, enable_compilation), code)
            except Exception as exc:
                return status_card('Export failed', str(exc), True), None, None, None
        review.then(review_current, inputs=code_box, outputs=[status_box, source_box, pdf_box, exported_source],
                    api_name='review', show_progress='minimal').then(unlock, outputs=locked, queue=False)
        def import_source(file_path):
            try:
                code = read_source_file(file_path)
                return code, EDITED_STATUS, None, None, None
            except (OSError, UnicodeError, ValueError) as exc:
                return gr.skip(), status_card('Import failed', str(exc) + ' Your existing draft is unchanged.', True), gr.skip(), gr.skip(), gr.skip()
        source_upload.upload(import_source, inputs=source_upload, outputs=outputs,
                             api_name='import_source', concurrency_limit=1)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=default_model())
    parser.add_argument('--adapter', default=None)
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--enable-compilation', action='store_true')
    parser.add_argument('--legacy-gradio', action='store_true', help='Use the old connection-dependent research UI')
    args = parser.parse_args()
    if not args.legacy_gradio:
        import uvicorn
        from src.inference.web import create_app
        uvicorn.run(create_app(args.model, args.adapter, args.enable_compilation), host=args.host, port=args.port)
        return 0
    import gradio as gr
    launch_options = workspace_appearance() if 'css' in inspect.signature(gr.Blocks.launch).parameters else {}
    build_app(args.model, args.adapter, args.enable_compilation).queue().launch(
        server_name=args.host, server_port=args.port, **launch_options,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
