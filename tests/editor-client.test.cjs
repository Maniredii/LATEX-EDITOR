const {test} = require('node:test');
const assert = require('node:assert/strict');
const {makePrompt, escapeHTML, documentInfo, validSavedDraft, validGeneratedDraft, canApplyGenerated} = require('../src/inference/assets/editor.js');

test('guided prompts are computed without a server', () => {
  assert.equal(makePrompt('Report', ' Ecology ', ' Priya ', 'Overview', 'Bullets'),
    'Create a LaTeX report: title Ecology, author Priya, section Overview. Use 11pt and a bullets body.');
});
test('source metadata is available locally, including deleting everything', () => {
  const info = documentInfo('\\documentclass[11pt]{article}\n\\title{Ecology}\n\\author{Priya}\n\\section{Overview}');
  assert.equal(info.kind, 'article');
  assert.equal(info.title, 'Ecology');
  assert.equal(info.author, 'Priya');
  assert.deepEqual(info.sections, ['Overview']);
  assert.equal(documentInfo('').lines, 0);
  assert.equal(documentInfo('').kind, null);
});
test('highlighted source never inserts raw HTML', () => {
  assert.equal(escapeHTML('<img src=x onerror="bad()">&'), '&lt;img src=x onerror=&quot;bad()&quot;&gt;&amp;');
});
test('local draft recovery validates schema, preserving an intentionally empty draft', () => {
  const saved = {version:1, code:'', prompt:'', fields:['Report','Ecology','Priya','Overview','Bullets']};
  assert.equal(validSavedDraft(saved), true);
  assert.equal(validSavedDraft({...saved, fields:['Nope']}), false);
  assert.equal(validSavedDraft({...saved, code:'x'.repeat(131073)}), false);
  assert.equal(validSavedDraft(null), false);
});
test('late generation cannot overwrite edits made after the request', () => {
  assert.equal(canApplyGenerated(7, 7), true);
  assert.equal(canApplyGenerated(7, 8), false);
});

test('malformed or empty model responses cannot be applied over a local draft', () => {
  assert.equal(validGeneratedDraft({code:'hello', valid:false, errors:['missing document'], elapsed:0.2}), true);
  assert.equal(validGeneratedDraft({code:'', valid:true, errors:[], elapsed:0.2}), false);
  assert.equal(validGeneratedDraft({code:'hello', valid:true, errors:[], elapsed:'unknown'}), false);
  assert.equal(validGeneratedDraft(null), false);
});
