# Editing must not depend on a model-server connection

## What was observed

The user repeatedly saw a server-lost/reconnecting message while typing or
deleting. The Python process was still running and the inspected log showed no
server crash. The previous default UI nevertheless sent Python callbacks for
source changes and guided-field input, via Gradio's connection/session runtime.
Local browser tests alone could not establish exactly which remote-network or
session condition caused the user's disconnect. Retraining or swapping model
weights would not fix that dependency.

## Architectural fix

The default `python src/inference/app.py` now serves static, locally styled
HTML/JavaScript with FastAPI and Uvicorn. It does not load the Gradio frontend,
create EventSource/WebSocket connections, or poll while the user types.

These operations are entirely browser-local:

- Typing, deleting, pasting, guided prompt updates and template starters.
- Character/line counts, the read-only highlighted tab and document outline.
- UTF-8 `.tex` import (128 KiB limit), clipboard copy and current-text export.
- Local draft save/recovery, clear/undo-clear, and tab navigation.

A single initial `/api/info` request identifies the model. Only explicit user
actions call `/api/generate`, `/api/validate` or opt-in `/api/compile`. Generation
runs in a worker thread, keeping health requests responsive, with a one-model
request lock and a readable busy response instead of queue streaming.

Late model results are revision-checked. If the source or brief changed during
a request, the result is offered separately; it cannot silently replace edits.
Network/timeout/model failures preserve source. `.tex` downloads are generated
from the current textarea, not a previous server-created file, so they cannot
be stale. There is no automatic reconnect overlay or page reload.

This applies to all model names and adapter paths through the same existing
`generate_latex` loader. No checkpoint weights were changed or retrained by this
fix. Actual model quality and hardware/download requirements remain unchanged.
Model-route plumbing is tested with stage-5/stage-6/Qwen names using mocks; real
model-backed browser generation was checked with the local stage-6 checkpoint.

## Recovery and limits

Hard-refresh an old open tab once after deploying this change; that tab still
has the previous Gradio JavaScript in memory until refreshed. The legacy research
UI remains available only via `--legacy-gradio` and still depends on its session
connection. The normal editor does not.

The already-loaded page remains editable offline. Initial page loading or
reloading while the whole server is unavailable still needs a connection; this
is not an installed/offline-cached PWA. Local drafts survive a normal refresh
when storage is available, on the same browser and origin. Private-mode/quota
restrictions can disable storage; the UI then recommends downloading a copy.
Local storage is not encrypted, synchronized across devices, or automatically
used for training. Shared browser profiles may expose saved drafts. Source is
only sent to validation/compilation on explicit clicks; generation sends the
brief, not the draft source.

## Verification actually run

- 52 Python tests pass, including HTTP bounds/errors, opt-in compilation, health
  responsiveness during generation and parallel-model-request rejection.
- Six dependency-free JavaScript tests pass for local prompt/metadata logic,
  escaping, schema-checked recovery and concurrent-edit protection.
- The Playwright browser regression blocks every API endpoint and confirms
  first clipboard paste, typing/deleting, guided fields, import, copy and export
  still work and send zero API calls.
- It then takes the whole browser network offline and verifies editing and
  exact-source downloads; a refresh with APIs blocked restores local source.
- It verifies failed Generate/Check requests preserve the draft, then restores
  connectivity and runs real stage-6 generation, metadata views, mobile sizing,
  and a delayed-response test that keeps concurrent edits. EventSource and
  WebSocket constructors are disabled during this test. No browser errors occur.

Run the optional regression using the Playwright setup in README and
`node scripts/check_editor.cjs`. Pure tests require no model downloads:

```bash
python -m pytest tests/ -q
node --test tests/editor-client.test.cjs
```

The default server binds `0.0.0.0` and all frontend API URLs are relative to the
served origin, including proxied live previews. It adds no iframe-embedding
block. PDF compilation stays opt-in and is not sandboxed for untrusted TeX.
