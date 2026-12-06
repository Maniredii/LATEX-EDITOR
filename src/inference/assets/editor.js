/* Browser-local editor. No EventSource, WebSocket, polling, or input RPCs. */
(function () {
  'use strict';
  const STORAGE_KEY = 'folio.local-draft.v1';
  const INITIAL_SOURCE = '% Your document starts here.\n% Complete a brief, then choose Generate document.\n% You can edit and check the source afterwards.\n';
  const PRESETS = {
    'Research note': ['Article', 'Physics', 'Emma', 'Introduction', 'Paragraph'],
    'Project report': ['Report', 'Ecology', 'Priya', 'Overview', 'Bullets'],
    'Book outline': ['Book', 'Algebra', 'Bob', 'Overview', 'Bullets']
  };
  function makePrompt(kind, title, author, section, body) {
    return `Create a LaTeX ${kind.toLowerCase()}: title ${title.trim()}, author ${author.trim()}, section ${section}. Use 11pt and a ${body.toLowerCase()} body.`;
  }
  function escapeHTML(text) {
    return String(text).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  }
  function fields(code, command) {
    return Array.from(code.matchAll(new RegExp('\\\\' + command + '\\{([^}]*)\\}', 'g')), m => m[1]);
  }
  function documentInfo(code) {
    const kind = code.match(/\\documentclass(?:\[[^\]]*\])?\{([^}]+)\}/);
    return {kind: kind ? kind[1] : null, title: fields(code, 'title')[0] || 'Untitled document',
      author: fields(code, 'author')[0] || 'No author specified', sections: fields(code, 'section'),
      lines: code ? code.split(/\r?\n/).length : 0, characters: code.length};
  }
  function validSavedDraft(value) {
    return Boolean(value && value.version === 1 && typeof value.code === 'string' &&
      value.code.length <= 131072 && typeof value.prompt === 'string' && value.prompt.length <= 16000 &&
      Array.isArray(value.fields) && value.fields.length === 5 &&
      value.fields.every(v => typeof v === 'string' && v.length <= 1000) &&
      ['Article', 'Report', 'Book'].includes(value.fields[0]) &&
      ['Overview', 'Introduction'].includes(value.fields[3]) &&
      ['Paragraph', 'Bullets'].includes(value.fields[4]));
  }
  function validGeneratedDraft(value) {
    return Boolean(value && typeof value.code === 'string' && value.code.trim() && value.code.length <= 131072 &&
      typeof value.valid === 'boolean' && Array.isArray(value.errors) && value.errors.every(e => typeof e === 'string') &&
      typeof value.elapsed === 'number' && Number.isFinite(value.elapsed) && value.elapsed >= 0);
  }
  function canApplyGenerated(capturedRevision, currentRevision) {
    return capturedRevision === currentRevision;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = {makePrompt, escapeHTML, documentInfo, validSavedDraft, validGeneratedDraft, canApplyGenerated};
  }
  if (typeof document === 'undefined') return;

  const byId = id => document.getElementById(id);
  const editor = byId('source-editor');
  const prompt = byId('prompt-input');
  const generateButton = byId('generate-btn');
  let revision = 0;
  let pendingDraft = null;
  let clearBackup = null;
  let saveTimer;
  let compilationEnabled = false;
  let previewTimer;
  let previewWarnings = [];
  let compiledPDF = null;
  let compiledSource = null;
  let pdfBusy = false;

  function previewMode(pdf) {
    const usePDF = Boolean(pdf && compiledPDF);
    byId('browser-preview').hidden = usePDF;
    byId('pdf-preview').hidden = !usePDF;
    byId('browser-preview-mode').setAttribute('aria-pressed', String(!usePDF));
    byId('pdf-preview-mode').setAttribute('aria-pressed', String(usePDF));
    byId('preview-warnings').hidden = usePDF || previewWarnings.length === 0;
    byId('preview-disclaimer').textContent = usePDF ?
      'Actual compiled PDF · a snapshot of the current source, not an automatic correctness check.' :
      'Live browser approximation · not a compiled PDF. Fonts, layout and pagination may differ.';
  }
  function invalidatePDF() {
    if (!compiledPDF) return;
    byId('pdf-preview-object').removeAttribute('data');
    URL.revokeObjectURL(compiledPDF.url);
    compiledPDF = null; compiledSource = null;
    byId('pdf-preview-mode').disabled = true;
    byId('download-pdf').textContent = 'Compile PDF ↓';
    byId('preview-compile-hint').textContent = 'Source changed. Compile again for an up-to-date PDF.';
    previewMode(false);
  }
  function renderPreview() {
    clearTimeout(previewTimer);
    const paper = byId('preview-paper');
    if (!window.FolioPreview) {
      paper.textContent = editor.value;
      previewWarnings = ['Browser preview renderer is unavailable; showing escaped source.'];
    } else {
      try {
        const rendered = window.FolioPreview.renderLatex(editor.value, window.katex);
        paper.innerHTML = rendered.html;
        previewWarnings = rendered.warnings;
      } catch (_) {
        paper.textContent = editor.value;
        previewWarnings = ['This source could not be previewed. Editing and downloads still work.'];
      }
    }
    const warnings = byId('preview-warnings');
    warnings.replaceChildren();
    if (previewWarnings.length) {
      const list = document.createElement('ul');
      previewWarnings.forEach(message => { const item = document.createElement('li'); item.textContent = message; list.appendChild(item); });
      warnings.appendChild(list);
    }
    warnings.hidden = !byId('pdf-preview').hidden || previewWarnings.length === 0;
  }

  function formValues() {
    return [document.querySelector('input[name=kind]:checked').value, byId('document-title').value,
      byId('document-author').value, byId('section').value, byId('body-style').value];
  }
  function setForm(values) {
    document.querySelectorAll('input[name=kind]').forEach(input => { input.checked = input.value === values[0]; });
    ['document-title', 'document-author', 'section', 'body-style'].forEach((id, i) => { byId(id).value = values[i + 1]; });
  }
  function status(title, detail, error = false) {
    const container = byId('validation-status');
    container.classList.toggle('error', error);
    container.querySelector('strong').textContent = title;
    container.querySelector('p').textContent = detail;
    container.querySelector('.status-icon').textContent = error ? '!' : '✓';
  }
  function connection(online) {
    const badge = byId('connection-status');
    badge.textContent = online ? 'Model server reachable · local editing' : 'Server unavailable · editing still works';
    badge.classList.toggle('offline', !online);
  }
  function persist() {
    clearTimeout(saveTimer);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({version: 1, code: editor.value, prompt: prompt.value, fields: formValues()}));
      byId('save-status').textContent = 'Saved in this browser';
    } catch (_) {
      byId('save-status').textContent = 'Autosave unavailable · download to keep a copy';
    }
  }
  function scheduleSave() {
    byId('save-status').textContent = 'Saving locally…';
    clearTimeout(saveTimer);
    saveTimer = setTimeout(persist, 150);
  }
  function updateViews() {
    const code = editor.value;
    const info = documentInfo(code);
    if (compiledSource !== null && compiledSource !== code) invalidatePDF();
    clearTimeout(previewTimer);
    previewTimer = setTimeout(renderPreview, 150);
    byId('download-source').disabled = !code.trim();
    byId('document-stats').textContent = `${info.lines} lines · ${info.characters.toLocaleString()} characters · ${info.kind || 'source'} · UTF-8`;
    byId('highlighted-source').innerHTML = escapeHTML(code).replace(/\\[A-Za-z@]+\*?/g, command => `<span class="command">${command}</span>`);
    const outline = byId('document-outline');
    outline.replaceChildren();
    function add(tag, text, className) {
      const element = document.createElement(tag);
      element.textContent = text;
      if (className) element.className = className;
      outline.appendChild(element);
    }
    if (info.kind) {
      add('h3', info.title);
      add('div', info.author, 'outline-author');
      info.sections.forEach((section, i) => add('div', `${i + 1}. ${section}`, 'outline-section'));
    } else {
      add('h3', 'A little structure, a lot of possibility.');
      add('p', 'Generate a draft or import your source to see its title, author and sections here.');
    }
    add('p', 'DOCUMENT OUTLINE ONLY · NOT A RENDERED PDF', 'outline-note');
  }
  function sourceChanged() {
    revision += 1;
    clearBackup = null;
    byId('clear-btn').textContent = 'Clear draft';
    updateViews();
    scheduleSave();
    status('Draft edited locally', 'No server request was made. Downloads always contain the current source; content still needs review.');
  }
  function briefChanged() {
    revision += 1;
    prompt.value = makePrompt(...formValues());
    scheduleSave();
  }
  function download(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  async function request(url, body, timeout = 120000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeout);
    try {
      const response = await fetch(url, {method: body === undefined ? 'GET' : 'POST',
        headers: body === undefined ? {} : {'Content-Type': 'application/json'},
        body: body === undefined ? undefined : JSON.stringify(body), signal: controller.signal});
      if (!response.ok) {
        let detail = `Server returned HTTP ${response.status}. Your local draft is safe.`;
        try {
          const data = await response.json();
          if (typeof data.detail === 'string') detail = data.detail;
          else if (Array.isArray(data.detail)) detail = data.detail.map(item => item.msg).join('; ');
        } catch (_) { /* Preserve a readable message for non-JSON proxy errors. */ }
        const error = new Error(detail);
        error.serverReachable = true;
        throw error;
      }
      connection(true);
      return response;
    } catch (error) {
      if (!error.serverReachable) {
        connection(false);
        throw new Error(error.name === 'AbortError' ? 'The server request timed out. Your local draft is unchanged.' :
          'Could not reach the model server. Keep editing or download your source, then retry when the server is available.');
      }
      throw error;
    } finally { clearTimeout(timer); }
  }
  function applyDraft(result) {
    editor.value = result.code;
    revision += 1;
    pendingDraft = null;
    clearBackup = null;
    byId('clear-btn').textContent = 'Clear draft';
    byId('pending-draft').hidden = true;
    updateViews();
    persist();
    status(result.valid ? 'Structure checks passed' : 'Draft generated · review the source',
      `${result.valid ? 'The source is structurally balanced, not necessarily correct.' : result.errors.join('; ')} Generated in ${result.elapsed.toFixed(2)}s.`, !result.valid);
  }
  async function generate() {
    if (!prompt.value.trim()) {
      status('A brief is missing', 'Describe your document or choose a starter. Your existing draft is unchanged.', true);
      return;
    }
    const captured = revision;
    generateButton.disabled = true;
    generateButton.textContent = 'Writing your draft…';
    status('Generating a draft', 'You can keep editing. A response will not overwrite changes made while the model works.');
    try {
      const result = await (await request('api/generate', {prompt: prompt.value})).json();
      if (!validGeneratedDraft(result)) throw new Error('The server returned an incomplete draft. Please retry.');
      if (canApplyGenerated(captured, revision)) applyDraft(result);
      else {
        pendingDraft = result;
        byId('pending-draft').hidden = false;
        status('Your edits were kept', 'A generated draft is available below. Choose whether to use it or keep your current source.');
      }
    } catch (error) { status('We couldn’t create this draft', error.message + ' Your existing draft is unchanged.', true); }
    finally { generateButton.disabled = false; generateButton.textContent = 'Generate document ↗'; }
  }

  editor.value = INITIAL_SOURCE;
  setForm(PRESETS['Project report']);
  prompt.value = makePrompt(...formValues());
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));
    if (validSavedDraft(saved)) {
      editor.value = saved.code;
      setForm(saved.fields);
      prompt.value = saved.prompt;
      status('Local draft restored', 'Your saved source is ready to edit. No content was sent to the server.');
    }
  } catch (_) { /* Storage may be unavailable, invalid, or from another version. */ }
  updateViews();
  editor.addEventListener('input', sourceChanged);
  [byId('document-title'), byId('document-author')].forEach(input => input.addEventListener('input', briefChanged));
  document.querySelectorAll('input[name=kind], #section, #body-style').forEach(input => input.addEventListener('change', briefChanged));
  prompt.addEventListener('input', () => { revision += 1; scheduleSave(); });
  document.querySelectorAll('[data-preset]').forEach(button => button.addEventListener('click', () => {
    setForm(PRESETS[button.dataset.preset]); briefChanged();
  }));
  generateButton.addEventListener('click', generate);
  byId('use-generated-btn').addEventListener('click', () => { if (pendingDraft) applyDraft(pendingDraft); });
  byId('dismiss-generated-btn').addEventListener('click', () => { pendingDraft = null; byId('pending-draft').hidden = true; });
  byId('download-source').addEventListener('click', () => download(new Blob([editor.value], {type: 'text/plain;charset=utf-8'}), 'document.tex'));
  byId('clear-btn').addEventListener('click', () => {
    if (clearBackup !== null) {
      editor.value = clearBackup; clearBackup = null; byId('clear-btn').textContent = 'Clear draft';
    } else {
      clearBackup = editor.value; editor.value = ''; byId('clear-btn').textContent = 'Undo clear';
    }
    revision += 1; updateViews(); persist(); status('Local draft updated', 'No server request was made.');
  });
  byId('copy-btn').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(editor.value);
      status('Source copied', 'The clipboard contains the current editable source.');
    } catch (_) { editor.focus(); editor.select(); status('Copy is unavailable', 'Your source is selected. Use your browser’s Copy command.', true); }
  });
  byId('import-source').addEventListener('click', () => byId('source-file').click());
  byId('source-file').addEventListener('change', async event => {
    const file = event.target.files[0];
    if (!file) return;
    const captured = revision;
    try {
      if (!file.name.toLowerCase().endsWith('.tex')) throw new Error('Choose a .tex source file.');
      if (file.size > 131072) throw new Error('Source files must be no larger than 128 KiB.');
      const code = new TextDecoder('utf-8', {fatal: true}).decode(await file.arrayBuffer());
      if (code.includes('\u0000')) throw new Error('The file appears to contain binary data.');
      if (captured !== revision) throw new Error('Your draft changed during import. Import again if you want to replace it.');
      editor.value = code; sourceChanged(); persist();
      status('Source imported locally', 'The UTF-8 file is ready to edit. Nothing was uploaded to the server.');
    } catch (error) { status('Import failed', error.message + ' Your existing draft is unchanged.', true); }
    finally { event.target.value = ''; }
  });
  byId('review-btn').addEventListener('click', async () => {
    const captured = revision;
    try {
      const result = await (await request('api/validate', {code: editor.value}, 15000)).json();
      if (captured !== revision) return;
      status(result.valid ? 'Structure checks passed' : 'Your source needs a closer look',
        result.valid ? 'Balanced document structure only. Check all content and compile separately.' : result.errors.join('; '), !result.valid);
    } catch (error) { if (captured === revision) status('Structure check unavailable', error.message, true); }
  });
  async function compilePreview(downloadAfter) {
    if (!compilationEnabled || pdfBusy) return;
    if (downloadAfter && compiledPDF && compiledSource === editor.value) {
      download(compiledPDF.blob, 'document.pdf'); return;
    }
    const capturedSource = editor.value;
    pdfBusy = true;
    byId('compile-preview').disabled = true;
    byId('compile-preview').textContent = 'Compiling…';
    byId('download-pdf').disabled = true;
    try {
      const response = await request('api/compile', {code: capturedSource});
      if (!(response.headers.get('Content-Type') || '').includes('application/pdf')) throw new Error('The compiler did not return a PDF.');
      const blob = await response.blob();
      if (capturedSource !== editor.value) {
        status('Source changed during compilation', 'The old PDF was not displayed or downloaded. Compile the current source again.', true);
        return;
      }
      invalidatePDF();
      compiledPDF = {blob, url: URL.createObjectURL(blob)};
      compiledSource = capturedSource;
      byId('pdf-preview-object').data = compiledPDF.url;
      byId('pdf-preview-mode').disabled = false;
      byId('download-pdf').textContent = 'Download PDF ↓';
      byId('preview-compile-hint').textContent = 'PDF compiled from the current source. Editing invalidates this snapshot.';
      previewMode(true);
      selectTab(byId('preview-tab'));
      if (downloadAfter) download(blob, 'document.pdf');
      status('PDF compiled', 'Showing the actual compiler output. Check the resulting document before using it.');
    } catch (error) { status('PDF compilation failed', error.message, true); }
    finally {
      pdfBusy = false;
      byId('compile-preview').disabled = false;
      byId('compile-preview').textContent = 'Compile PDF';
      byId('download-pdf').disabled = false;
    }
  }
  byId('download-pdf').addEventListener('click', () => compilePreview(true));
  byId('compile-preview').addEventListener('click', () => compilePreview(false));
  byId('browser-preview-mode').addEventListener('click', () => previewMode(false));
  byId('pdf-preview-mode').addEventListener('click', () => previewMode(true));
  const tabs = Array.from(document.querySelectorAll('[role=tab]'));
  function selectTab(tab) {
    if (tab.id === 'preview-tab') renderPreview();
    tabs.forEach(button => {
      const selected = button === tab;
      button.setAttribute('aria-selected', String(selected)); button.tabIndex = selected ? 0 : -1;
      byId(button.getAttribute('aria-controls')).hidden = !selected;
    });
  }
  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => selectTab(tab));
    tab.addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      const next = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 :
        (index + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
      selectTab(tabs[next]); tabs[next].focus();
    });
  });
  window.addEventListener('pagehide', persist);
  window.addEventListener('offline', () => connection(false));
  request('api/info', undefined, 5000).then(response => response.json()).then(info => {
    compilationEnabled = info.compilation_enabled;
    byId('download-pdf').hidden = !compilationEnabled;
    byId('compile-preview').hidden = !compilationEnabled;
    if (compilationEnabled) byId('pdf-note').textContent = 'Trusted-input PDF compilation enabled. TeX is not a security sandbox.';
    byId('model-note').textContent = `Checkpoint: ${info.model}. ` + (info.compact ?
      'Experimental tiny CPU model. Familiar templates may work; new vocabulary, table values and arbitrary math remain unreliable. The existing generalization probe scored 0/48 exact matches.' :
      'Generation quality depends on the loaded model. Check the source and PDF before using them.');
    if (info.compact) byId('capability-note').textContent = 'Built for small, familiar templates—not general-purpose LaTeX. Valid-looking documents may contain incorrect content.';
  }).catch(() => { /* One failed check must never interrupt local typing. */ });
})();
