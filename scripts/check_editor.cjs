// Optional browser regression. Install Playwright separately (see README).
const fs = require('fs');
const path = require('path');
const assert = require('node:assert/strict');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

(async () => {
  const browser = await chromium.launch({
    headless: true,
    ...(process.env.CHROMIUM_PATH ? {executablePath: process.env.CHROMIUM_PATH} : {}),
    args: JSON.parse(process.env.CHROMIUM_ARGS || '[]')
  });
  try {
    const context = await browser.newContext({
      viewport: {width: 1365, height: 1000}, acceptDownloads: true,
      permissions: ['clipboard-read', 'clipboard-write']
    });
    const page = await context.newPage();
    const errors = [];
    const requests = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => { if (request.url().includes('/api/')) requests.push(request.url()); });
    await page.addInitScript(() => {
      window.EventSource = function () { throw new Error('Editing must not open an event stream'); };
      window.WebSocket = function () { throw new Error('Editing must not open a WebSocket'); };
    });
    await page.goto(process.env.FOLIO_URL || 'http://127.0.0.1:7860/', {waitUntil: 'domcontentloaded'});
    await page.getByText('Model server reachable · local editing', {exact: true}).waitFor();
    const editor = page.locator('#source-editor');
    const doc = '\\documentclass{article}\n\\title{My draft}\n\\author{Priya}\n\\begin{document}\n\\section{Overview}\nKeep these edits.\n\\end{document}';

    // Editing must not depend on reachable API endpoints, even on the first paste.
    await page.route('**/api/**', route => route.abort());
    requests.length = 0;
    await page.evaluate(text => navigator.clipboard.writeText(text), doc);
    await editor.click();
    await page.keyboard.press('ControlOrMeta+A');
    await page.keyboard.press('ControlOrMeta+V');
    await page.getByText('Draft edited locally', {exact: true}).waitFor();
    await editor.pressSequentially('\n% typed locally', {delay: 5});
    await editor.press('Backspace');
    await page.locator('#document-title').fill('Physics');
    await page.locator('#document-author').fill('Emma');
    assert.match(await page.locator('#prompt-input').inputValue(), /title Physics, author Emma/);
    await page.locator('#document-title').fill('');
    await page.locator('#document-author').fill('');
    await page.locator('#prompt-input').fill('');
    await page.locator('#prompt-input').fill('A custom brief edited entirely offline');
    await editor.fill('');
    assert.equal(await editor.inputValue(), '');
    await editor.fill(doc);
    const imported = doc.replace('My draft', 'Imported file');
    await page.locator('#source-file').setInputFiles({
      name: 'imported.tex', mimeType: 'text/plain', buffer: Buffer.from(imported)
    });
    await page.getByText('Source imported locally', {exact: true}).waitFor();
    assert.equal(await editor.inputValue(), imported);
    assert.equal(requests.length, 0, 'Typing, deleting, guided fields and import must send zero API requests');

    let download = page.waitForEvent('download');
    await page.locator('#download-source').click();
    let file = await download;
    assert.equal(fs.readFileSync(await file.path(), 'utf8'), imported);
    assert.equal(requests.length, 0, 'Downloading source must be browser-local');
    await page.locator('#copy-btn').click();
    assert.equal(await page.evaluate(() => navigator.clipboard.readText()), imported);

    // Explicit server failures must preserve source, not trigger a reconnect loop.
    await page.locator('#review-btn').click();
    await page.getByText('Structure check unavailable', {exact: true}).waitFor();
    await page.locator('#generate-btn').click();
    await page.getByText('We couldn’t create this draft', {exact: true}).waitFor();
    assert.equal(await editor.inputValue(), imported);
    await page.reload({waitUntil: 'domcontentloaded'});
    await page.getByText('Local draft restored', {exact: true}).waitFor();
    assert.equal(await editor.inputValue(), imported);

    // A total network outage also leaves the already-loaded editor usable.
    await context.setOffline(true);
    await editor.fill(imported + '\n% Offline edit');
    download = page.waitForEvent('download');
    await page.locator('#download-source').click();
    file = await download;
    assert.match(fs.readFileSync(await file.path(), 'utf8'), /Offline edit/);
    await page.setViewportSize({width: 390, height: 844});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    await editor.fill(imported + '\n% Mobile offline edit');
    assert.match(await editor.inputValue(), /Mobile offline edit/);
    await context.setOffline(false);
    await page.unroute('**/api/**');

    // Verify a real saved-model request through plain HTTP after reconnection.
    await page.getByRole('button', {name: 'Project report', exact: true}).click();
    await page.locator('#generate-btn').click();
    await page.getByText('Structure checks passed', {exact: true}).waitFor({timeout: 90000});
    assert.match(await editor.inputValue(), /\\title\{Ecology\}/);
    await page.locator('#outline-tab').click();
    await page.getByRole('heading', {name: 'Ecology', exact: true}).waitFor();
    await page.locator('#highlight-tab').click();
    assert.match(await page.locator('#highlighted-source').innerText(), /Ecology/);
    await page.locator('#source-tab').click();

    // An in-flight generation must not replace text entered after it started.
    let release;
    let entered;
    const gate = new Promise(resolve => { release = resolve; });
    const started = new Promise(resolve => { entered = resolve; });
    await page.route('**/api/generate', async route => {
      entered();
      await gate;
      await route.fulfill({json: {code: doc, valid: true, errors: [], elapsed: 0.1}});
    });
    await page.locator('#generate-btn').click();
    await started;
    await editor.fill('My concurrent local edits');
    release();
    await page.getByText('Your edits were kept', {exact: true}).waitFor();
    assert.equal(await editor.inputValue(), 'My concurrent local edits');
    await page.locator('#use-generated-btn').click();
    assert.equal(await editor.inputValue(), doc);

    fs.mkdirSync(path.resolve(__dirname, '../outputs/ui-review'), {recursive: true});
    await page.screenshot({path: path.resolve(__dirname, '../outputs/ui-review/local-editor-mobile.png'), fullPage: true});
    assert.deepEqual(errors, []);
    console.log('PASS: zero input/import/export API requests, clipboard paste, delete, offline editing/download, local recovery, API failure preservation, real generation, concurrent-edit protection, mobile sizing. No stream or browser errors.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exit(1); });
