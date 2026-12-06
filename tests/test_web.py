"""HTTP workspace tests; no Gradio, model downloads or torch required."""
import threading
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from src.inference.web import create_app

DOC = r'\documentclass{article}\begin{document}Hello\end{document}'


def test_local_ui_assets_and_metadata_without_model_loading():
    model = Mock(return_value=DOC)
    with TestClient(create_app('missing-local-model', generator=model)) as client:
        response = client.get('/')
        assert response.status_code == 200
        assert 'assets/editor.js' in response.text
        assert 'no-store' in response.headers['cache-control']
        assert client.get('/assets/editor.js').status_code == 200
        assert client.get('/api/info').json()['editing'] == 'browser-local'
        assert client.get('/api/info').json()['transport'] == 'http'
        assert client.get('/api/health').json() == {'ok': True, 'busy': False}
        assert client.get('/config').status_code == 404  # no Gradio streaming runtime
    model.assert_not_called()


@pytest.mark.parametrize('name', ['outputs/small-training-stage5', 'outputs/small-training-stage6', 'Qwen/Qwen2.5-Coder-1.5B-Instruct'])
def test_model_generation_and_structural_validation_are_explicit_requests(name):
    model = Mock(return_value=DOC)
    with TestClient(create_app(name, 'test-adapter', generator=model)) as client:
        response = client.post('/api/generate', json={'prompt': 'Make an article'})
        assert response.status_code == 200
        assert response.json()['code'] == DOC
        assert response.json()['valid']
        model.assert_called_once_with('Make an article', name, 'test-adapter')
        assert client.post('/api/validate', json={'code': DOC}).json()['valid']
        assert not client.post('/api/validate', json={'code': 'broken'}).json()['valid']


def test_invalid_requests_do_not_call_model_and_failures_are_json():
    model = Mock(side_effect=ValueError('Shorten the prompt'))
    with TestClient(create_app('test-model', generator=model)) as client:
        for prompt in ('', '   ', 'x' * 16001):
            assert client.post('/api/generate', json={'prompt': prompt}).status_code == 422
        model.assert_not_called()
        response = client.post('/api/generate', json={'prompt': 'too long in tokens'})
        assert response.status_code == 422
        assert response.json()['detail'] == 'Shorten the prompt'
        model.side_effect = RuntimeError('/private/path/model failure')
        response = client.post('/api/generate', json={'prompt': 'a valid brief'})
        assert response.status_code == 503
        assert '/private/path' not in response.text
        assert client.get('/api/health').json()['ok']


def test_generation_does_not_block_health_and_rejects_parallel_model_requests():
    entered, release = threading.Event(), threading.Event()
    def blocking_model(*args):
        entered.set()
        assert release.wait(5)
        return DOC
    with TestClient(create_app('test-model', generator=blocking_model)) as client:
        results = []
        worker = threading.Thread(target=lambda: results.append(client.post('/api/generate', json={'prompt': 'one'})))
        worker.start()
        try:
            assert entered.wait(3)
            assert client.get('/api/health').json()['busy']
            assert client.post('/api/generate', json={'prompt': 'two'}).status_code == 409
        finally:
            release.set()
            worker.join(timeout=5)
        assert not worker.is_alive()
        assert results[0].status_code == 200


def test_compilation_stays_opt_in(monkeypatch):
    from src.inference import web
    compile_mock = Mock(return_value=(b'%PDF-test', 'ok'))
    monkeypatch.setattr(web, 'compile_pdf', compile_mock)
    with TestClient(create_app('test-model')) as client:
        assert client.post('/api/compile', json={'code': DOC}).status_code == 403
    compile_mock.assert_not_called()
    with TestClient(create_app('test-model', enable_compilation=True)) as client:
        response = client.post('/api/compile', json={'code': DOC})
        assert response.status_code == 200
        assert response.content == b'%PDF-test'
        assert response.headers['content-type'] == 'application/pdf'


def test_empty_model_response_cannot_replace_the_draft():
    with TestClient(create_app('test-model', generator=lambda *args: '')) as client:
        response = client.post('/api/generate', json={'prompt': 'Make something'})
        assert response.status_code == 503
        assert 'unchanged' in response.json()['detail']
