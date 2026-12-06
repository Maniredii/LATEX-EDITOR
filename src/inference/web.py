"""Plain HTTP backend: browser editing never requires a stream or Python callback."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from src.inference.generate import generate_latex
from src.utils.latex_utils import compile_pdf, validate_latex

ASSETS = Path(__file__).parent / 'assets'


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=16000)


class SourceRequest(BaseModel):
    code: str = Field(max_length=131072)


def create_app(model_name: str, adapter: str | None = None, enable_compilation=False, generator=None):
    app = FastAPI(title='Folio LaTeX workspace')
    generate = generator or generate_latex
    model_lock = asyncio.Lock()
    try:
        config = json.loads((Path(model_name) / 'config.json').read_text())
    except (OSError, ValueError):
        config = {}
    compact = config.get('model_type') == 'gpt2' and config.get('n_embd', 10000) <= 128

    @app.middleware('http')
    async def freshness(request, call_next):
        response = await call_next(request)
        # Refreshing after an upgrade must not resurrect an old event-stream UI.
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response

    @app.get('/')
    async def index():
        return FileResponse(ASSETS / 'workspace.html')

    @app.get('/api/health')
    async def health():
        return {'ok': True, 'busy': model_lock.locked()}

    @app.get('/api/info')
    async def info():
        return {'model': Path(model_name).name, 'compact': compact,
                'compilation_enabled': enable_compilation,
                'editing': 'browser-local', 'transport': 'http'}

    @app.post('/api/generate')
    async def generate_document(body: GenerateRequest):
        if not body.prompt.strip():
            raise HTTPException(422, 'Enter a document brief. Your existing draft is unchanged.')
        if model_lock.locked():
            raise HTTPException(409, 'The model is processing another request. Try again shortly.')
        async with model_lock:
            start = time.monotonic()
            try:
                code = await run_in_threadpool(generate, body.prompt, model_name, adapter)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            except Exception as exc:
                # Do not expose filesystem paths or internal model stack traces.
                raise HTTPException(503, 'Model generation is unavailable. Check the server model/dependencies; your browser draft is safe.') from exc
            if not isinstance(code, str) or not code.strip():
                raise HTTPException(503, 'The model returned no source. Your local draft is unchanged.')
            valid, errors = validate_latex(code)
            return {'code': code, 'valid': valid, 'errors': errors,
                    'elapsed': round(time.monotonic() - start, 3)}

    @app.post('/api/validate')
    async def validate_document(body: SourceRequest):
        valid, errors = validate_latex(body.code)
        return {'valid': valid, 'errors': errors}

    @app.post('/api/compile')
    async def compile_document(body: SourceRequest):
        if not enable_compilation:
            raise HTTPException(403, 'PDF compilation is disabled. Export the .tex source instead.')
        pdf, _log = await run_in_threadpool(compile_pdf, body.code)
        if pdf is None:
            raise HTTPException(422, 'PDF compilation failed or no TeX engine is installed. The source is unchanged.')
        return Response(pdf, media_type='application/pdf',
                        headers={'Content-Disposition': 'attachment; filename="document.pdf"'})

    app.mount('/assets', StaticFiles(directory=ASSETS), name='assets')
    return app
