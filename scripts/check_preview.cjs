// Optional browser regression. Uses the same Playwright setup as check_editor.cjs.
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
const sample = '\\documentclass{article}\n\\title{Preview sample}\n\\author{Priya}\n\\date{}\n\\begin{document}\n\\maketitle\n\\section{Overview}\nHello \\textbf{bold} and $x^2$.\n\\[\\frac{1}{2}\\]\n\\begin{itemize}\n\\item First\n\\item Second\n\\end{itemize}\n\\section{Data}\n\\begin{tabular}{cc}\nA & B \\\\\n7 & 8\n\\end{tabular}\n\\end{document}';
function samplePDF() {
  const stream = 'BT /F1 12 Tf 25 100 Td (Preview test) Tj ET';
  const objects = ['<< /Type /Catalog /Pages 2 0 R >>', '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 150] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>',
    `<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`, '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>'];
  let pdf = '%PDF-1.4\n';
  const offsets = [0];
  objects.forEach((object, index) => { offsets.push(Buffer.byteLength(pdf)); pdf += `${index + 1} 0 obj\n${object}\nendobj\n`; });
  const xref = Buffer.byteLength(pdf);
  pdf += `xref\n0 6\n0000000000 65535 f \n` + offsets.slice(1).map(offset => String(offset).padStart(10, '0') + ' 00000 n \n').join('');
  pdf += `trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF`;
  return Buffer.from(pdf);
}
(async () => {
  const browser = await chromium.launch({headless:true,
    ...(process.env.CHROMIUM_PATH ? {executablePath:process.env.CHROMIUM_PATH} : {}),
    args:JSON.parse(process.env.CHROMIUM_ARGS || '[]')});
  try {
    const context = await browser.newContext({viewport:{width:1400,height:1050}, acceptDownloads:true});
    const page = await context.newPage();
    const errors = [], api = [], external = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => {
      if (request.url().includes('/api/')) api.push(request.url());
      if (request.url().includes('attacker.invalid')) external.push(request.url());
    });
    const url = process.env.FOLIO_URL || 'http://127.0.0.1:7860/';
    await page.goto(url, {waitUntil:'domcontentloaded'});
    await page.getByText('Model server reachable · local editing', {exact:true}).waitFor();
    await page.locator('#source-editor').fill(sample);
    await page.locator('#preview-tab').click();
    await page.locator('#preview-paper h1').getByText('Preview sample', {exact:true}).waitFor();
    assert.equal(await page.locator('#preview-paper strong').innerText(), 'bold');
    assert.equal(await page.locator('#preview-paper li').count(), 2);
    assert.equal(await page.locator('#preview-paper td').count(), 4);
    assert.equal(await page.locator('#preview-paper .katex').count(), 2);
    await page.evaluate(() => document.fonts.ready);
    assert.match(await page.locator('#preview-disclaimer').innerText(), /not a compiled PDF/);
    assert.equal(await page.locator('#compile-preview').isVisible(), false);
    api.length = 0;
    await page.route('**/api/**', route => route.abort());
    await context.setOffline(true);
    await page.locator('#source-tab').click();
    await page.locator('#source-editor').fill(sample.replace('Preview sample', 'Offline preview'));
    await page.locator('#preview-tab').click();
    await page.locator('#preview-paper h1').getByText('Offline preview', {exact:true}).waitFor();
    assert.equal(api.length, 0, 'Browser preview must not call an API');
    await page.locator('#source-tab').click();
    await page.locator('#source-editor').fill('\\begin{document}<img src="https://attacker.invalid/leak" onerror="alert(1)">\\input{secret}\\end{document}');
    await page.locator('#preview-tab').click();
    await page.locator('#preview-warnings').getByText('External files and images are not loaded in browser preview.', {exact:true}).waitFor();
    assert.equal(await page.locator('#preview-paper img, #preview-paper script, #preview-paper iframe').count(), 0);
    assert.equal(external.length, 0);
    await page.locator('#source-tab').click();
    await page.locator('#source-editor').fill(sample);
    await page.locator('#preview-tab').click();
    await page.locator('#preview-paper h1').getByText('Preview sample', {exact:true}).waitFor();
    fs.mkdirSync(path.resolve(__dirname, '../outputs/ui-review'), {recursive:true});
    await page.screenshot({path:path.resolve(__dirname, '../outputs/ui-review/document-preview-desktop.png'), fullPage:true});
    await page.setViewportSize({width:390,height:844});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    assert.equal(await page.locator('#preview-paper .katex').count(), 2);
    await context.setOffline(false);

    // Mocked PDF transport/UI test only: no claim that a real TeX compiler ran.
    const pdfPage = await context.newPage();
    pdfPage.on('pageerror', error => errors.push(error.message));
    await pdfPage.route('**/api/info', route => route.fulfill({json:{model:'test',compact:true,compilation_enabled:true}}));
    let count = 0;
    await pdfPage.route('**/api/compile', route => { count++; return route.fulfill({contentType:'application/pdf',body:samplePDF()}); });
    await pdfPage.goto(url, {waitUntil:'domcontentloaded'});
    await pdfPage.locator('#source-editor').fill(sample);
    await pdfPage.locator('#preview-tab').click();
    await pdfPage.locator('#compile-preview').waitFor();
    await pdfPage.locator('#compile-preview').click();
    await pdfPage.getByText('PDF compiled', {exact:true}).waitFor();
    assert.match(await pdfPage.locator('#pdf-preview-object').getAttribute('data'), /^blob:/);
    assert.equal(await pdfPage.locator('#pdf-preview-mode').getAttribute('aria-pressed'), 'true');
    const download = pdfPage.waitForEvent('download');
    await pdfPage.locator('#download-pdf').click();
    assert.match(fs.readFileSync(await (await download).path(), 'utf8'), /^%PDF/);
    assert.equal(count, 1, 'Downloading an unchanged compiled PDF should reuse its snapshot');
    await pdfPage.locator('#source-tab').click();
    await pdfPage.locator('#source-editor').fill(sample + '\n% Edited');
    assert.equal(await pdfPage.locator('#pdf-preview-object').getAttribute('data'), null);
    assert.equal(await pdfPage.locator('#pdf-preview-mode').isDisabled(), true);
    await pdfPage.locator('#preview-tab').click();
    let release, started;
    const gate = new Promise(resolve => { release = resolve; });
    const entered = new Promise(resolve => { started = resolve; });
    await pdfPage.route('**/api/compile', async route => { started(); await gate; await route.fulfill({contentType:'application/pdf',body:samplePDF()}); });
    await pdfPage.locator('#compile-preview').click();
    await entered;
    await pdfPage.locator('#source-tab').click();
    await pdfPage.locator('#source-editor').fill(sample + '\n% Changed during compile');
    release();
    await pdfPage.getByText('Source changed during compilation', {exact:true}).waitFor();
    assert.equal(await pdfPage.locator('#pdf-preview-object').getAttribute('data'), null);
    assert.deepEqual(errors, []);
    console.log('PASS: titles, formatting, lists, tables, real KaTeX math, offline live updates, no API preview traffic, escaped resources, mobile layout, mocked PDF display/download/cache/invalidation and late-response protection.');
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exit(1); });
