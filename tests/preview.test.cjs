const {test} = require('node:test');
const assert = require('node:assert/strict');
const {renderLatex, uncomment, group} = require('../src/inference/assets/preview.js');
const doc = body => '\\documentclass{article}\n\\title{An \\textbf{example}}\n\\author{Priya}\n\\begin{document}\n' + body + '\n\\end{document}';

test('preview renders title, nested formatting, paragraphs and numbered headings', () => {
  const result = renderLatex(doc('\\maketitle\\section{Overview}Hello \\textbf{bold \\emph{text}}.\n\nAnother paragraph.'));
  assert.match(result.html, /<h1>An <strong>example<\/strong><\/h1>/);
  assert.match(result.html, /<h2>1 Overview<\/h2>/);
  assert.match(result.html, /<strong>bold <em>text<\/em><\/strong>/);
  assert.match(result.html, /<p>Another paragraph\.<\/p>/);
  assert.deepEqual(result.warnings, []);
});
test('lists preserve nesting and ordered-list semantics', () => {
  const result = renderLatex(doc('\\begin{itemize}\\item First\\begin{enumerate}\\item Nested\\end{enumerate}\\item Second\\end{itemize}'));
  assert.match(result.html, /<ul><li><p>First<\/p><ol><li><p>Nested/);
  assert.match(result.html, /Second/);
  assert.deepEqual(result.warnings, []);
});
test('simple tables render cell values and escaped ampersands safely', () => {
  const result = renderLatex(doc('\\begin{tabular}{cr}A \\& B & Count \\\\ 7 & 8\\end{tabular}'));
  assert.equal((result.html.match(/<tr>/g) || []).length, 2);
  assert.match(result.html, /A &amp; B/);
  assert.match(result.html, /align-r">8<\/td>/);
});
test('math uses a bounded, untrusted renderer and respects display mode', () => {
  const calls = [];
  const engine = {renderToString: (formula, options) => { calls.push({formula, options}); return '<span>math</span>'; }};
  renderLatex(doc('$a+b$ and \\[\\frac{1}{2}\\]'), engine);
  assert.deepEqual(calls.map(c => c.formula), ['a+b', '\\frac{1}{2}']);
  assert.deepEqual(calls.map(c => c.options.displayMode), [false, true]);
  assert.ok(calls.every(c => c.options.trust === false && c.options.maxExpand === 100));
});
test('aligned inside math delimiters is not mistaken for a block environment', () => {
  let received;
  renderLatex(doc('\\[\\begin{aligned}x&=1\\end{aligned}\\]'), {
    renderToString: formula => { received = formula; return 'math'; }
  });
  assert.equal(received, '\\begin{aligned}x&=1\\end{aligned}');
});
test('raw HTML, URLs and file commands never become active resources', () => {
  const result = renderLatex(doc('<img src=x onerror=alert(1)> \\input{secret} \\href{javascript:alert(1)}{Click}'));
  assert.ok(!result.html.includes('<img'));
  assert.ok(!result.html.includes('<script'));
  assert.ok(!result.html.includes('href='));
  assert.match(result.html, /&lt;img/);
  assert.ok(result.warnings.some(w => w.includes('External files')));
});
test('comments and escaped percent signs follow basic LaTeX conventions', () => {
  assert.equal(uncomment('A % hidden\nB \\% kept'), 'A \nB \\% kept');
  assert.deepEqual(group('{a{b}c}', 0), {text:'a{b}c', end:7});
  assert.equal(group('{unfinished', 0), null);
});
test('incomplete and unsupported source warns instead of breaking editing', () => {
  const result = renderLatex('\\begin{document}\\unknown{value}\\begin{itemize}\\item Partial');
  assert.match(result.html, /Partial/);
  assert.ok(result.warnings.length >= 2);
  assert.ok(renderLatex(doc('$unfinished')).warnings.length);
  assert.match(renderLatex('').html, /Your page starts here/);
});
test('math errors fall back to escaped source', () => {
  const result = renderLatex(doc('$bad$'), {renderToString: () => { throw Error('bad math'); }});
  assert.match(result.html, /preview-math-source/);
  assert.ok(result.warnings.some(w => w.includes('math')));
});
test('large input and deeply nested groups are bounded', () => {
  const large = renderLatex('x'.repeat(50000));
  assert.ok(large.warnings.some(w => w.includes('40,000')));
  const nested = renderLatex(doc('{'.repeat(1000) + 'x' + '}'.repeat(1000)));
  assert.ok(nested.warnings.some(w => w.includes('nested')));
});
