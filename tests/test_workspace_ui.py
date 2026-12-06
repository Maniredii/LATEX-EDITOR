"""UI presenter tests run without Gradio, model weights, or a browser."""
from pathlib import Path

from src.inference.app import document_details, make_prompt, review_document, status_card

DOC = ('\\documentclass{article}\n\\title{Ecology}\n\\author{Priya}\n'
       '\\begin{document}\n\\section{Overview}\nHello.\n\\end{document}')


def test_guided_prompt_matches_trained_format():
    assert make_prompt('Report', ' Ecology ', ' Priya ', 'Overview', 'Bullets') == (
        'Create a LaTeX report: title Ecology, author Priya, section Overview. Use 11pt and a bullets body.')


def test_outline_is_escaped_and_explicitly_not_a_pdf():
    stats, outline = document_details(DOC.replace('Ecology', '<img src=x onerror=alert(1)>'))
    assert '<img' not in outline
    assert '&lt;img' in outline
    assert 'NOT A RENDERED PDF' in outline
    assert 'Overview' in outline and 'Priya' in outline
    assert 'article' in stats and 'characters' in stats


def test_empty_state_does_not_imply_a_document_exists():
    stats, outline = document_details('')
    assert 'No document yet' in stats
    assert 'Generate a draft' in outline
    status, source, pdf = review_document('   ')
    assert 'Nothing to export' in status and source is None and pdf is None


def test_review_exports_exact_edited_source_without_compiling(monkeypatch):
    from src.inference import app
    def must_not_compile(*args, **kwargs):
        raise AssertionError('PDF compilation must remain opt-in')
    monkeypatch.setattr(app, 'compile_pdf', must_not_compile)
    edited = DOC + '\n% An edit'
    status, source, pdf = review_document(edited)
    try:
        assert 'Structure checks passed' in status
        assert 'does not verify requested content' in status
        assert Path(source).read_text() == edited
        assert pdf is None
    finally:
        Path(source).unlink()


def test_status_escapes_model_errors():
    rendered = status_card('<script>title</script>', '<img src=x onerror=alert(1)>', True)
    assert '<script>' not in rendered and '<img' not in rendered
    assert 'role="status"' in rendered
    assert '&lt;script&gt;' in rendered


def test_pdf_failure_is_reported_without_a_stale_download(monkeypatch):
    from src.inference import app
    monkeypatch.setattr(app, 'compile_pdf', lambda _: (None, '<failed>'))
    status, source, pdf = review_document(DOC, enable_compilation=True)
    try:
        assert 'PDF compilation failed' in status
        assert '&lt;failed&gt;' in status
        assert pdf is None
    finally:
        Path(source).unlink()


def test_failed_generation_signals_preserve_existing_draft():
    from src.inference.app import generate_draft
    def fail(_):
        raise ValueError('model context exceeded')
    code, status, source, pdf = generate_draft('Write something', fail)
    assert code is None and source is None and pdf is None
    assert 'existing draft is unchanged' in status
    assert 'model context exceeded' in status


def test_empty_generation_does_not_call_model_or_erase_source():
    from src.inference.app import generate_draft
    def must_not_run(_):
        raise AssertionError('Empty briefs should not invoke a model')
    code, status, source, pdf = generate_draft('   ', must_not_run)
    assert code is None and source is None and pdf is None
    assert 'A brief is missing' in status


def test_import_preserves_unicode_and_checks_extension_and_size(tmp_path):
    import pytest
    from src.inference.app import read_source_file
    file = tmp_path / 'source.tex'
    file.write_text(DOC + '\n% café', encoding='utf-8')
    assert read_source_file(file).endswith('% café')
    file.write_text('x' * (128 * 1024 + 1))
    with pytest.raises(ValueError, match='128 KiB'):
        read_source_file(file)
    with pytest.raises(ValueError, match='.tex'):
        read_source_file(tmp_path / 'source.exe')
