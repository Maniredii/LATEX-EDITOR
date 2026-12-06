/* A bounded, deliberately limited LaTeX-to-HTML approximation. Never executes TeX. */
(function (root) {
  'use strict';
  const escape = text => String(text).replace(/[&<>"']/g, c => ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[c]));
  function uncomment(source) {
    let result = '', escaped = false;
    for (let i = 0; i < source.length; i++) {
      const c = source[i];
      if (c === '%' && !escaped) { while (i < source.length && source[i] !== '\n') i++; result += '\n'; }
      else result += c;
      escaped = c === '\\' ? !escaped : false;
    }
    return result;
  }
  function group(source, start) {
    let i = start;
    while (/\s/.test(source[i] || '') && i < source.length) i++;
    if (source[i] !== '{') return null;
    const begin = ++i;
    let depth = 1;
    for (; i < source.length; i++) {
      if (source[i] === '\\') { i++; continue; }
      if (source[i] === '{') depth++;
      if (source[i] === '}' && --depth === 0) return {text: source.slice(begin, i), end: i + 1};
    }
    return null;
  }
  function metadata(source, command) {
    const match = new RegExp('\\\\' + command + '(?![A-Za-z])').exec(source);
    return match ? group(source, match.index + match[0].length) : null;
  }
  function renderLatex(source, mathEngine) {
    const warnings = new Set();
    const warn = text => { if (warnings.size < 20) warnings.add(text); };
    if (source.length > 40000) { source = source.slice(0, 40000); warn('Preview limited to the first 40,000 characters. Your source is unchanged.'); }
    source = uncomment(source);
    let mathCount = 0;
    const counters = [0, 0, 0];
    const title = metadata(source, 'title');
    const author = metadata(source, 'author');
    const date = metadata(source, 'date');
    const begin = source.indexOf('\\begin{document}');
    let body = begin >= 0 ? source.slice(begin + 16) : source;
    const end = body.lastIndexOf('\\end{document}');
    if (end >= 0) body = body.slice(0, end);
    if (begin < 0 && source.trim()) warn('No document environment found; showing a source fragment.');
    if (begin >= 0 && end < 0) warn('The document is incomplete; previewing the available source.');
    function math(formula, display) {
      if (formula.length > 2048 || ++mathCount > 60) {
        warn('Math preview limits reached; remaining expressions are shown as source.');
        return '<code class="preview-math-source">' + escape(formula) + '</code>';
      }
      if (mathEngine && typeof mathEngine.renderToString === 'function') {
        try {
          return mathEngine.renderToString(formula, {displayMode: display, throwOnError: true,
            trust: false, strict: 'ignore', maxExpand: 100, maxSize: 10, output: 'htmlAndMathml'});
        } catch (_) { warn('Some math is incomplete or unsupported; showing its source.'); }
      } else warn('Math renderer unavailable; formulas are shown as source.');
      return '<code class="preview-math-source">' + escape(formula) + '</code>';
    }
    function inline(text, depth = 0) {
      if (depth > 10) { warn('Deeply nested formatting is shown as source.'); return escape(text); }
      let out = '';
      for (let i = 0; i < text.length;) {
        if (text[i] === '$' || text.startsWith('\\(', i) || text.startsWith('\\[', i)) {
          const open = text[i] === '$' ? (text[i + 1] === '$' ? '$$' : '$') : text.slice(i, i + 2);
          const close = open === '\\(' ? '\\)' : open === '\\[' ? '\\]' : open;
          let stop = text.indexOf(close, i + open.length);
          while (stop > 0 && text[stop - 1] === '\\' && close[0] !== '\\') stop = text.indexOf(close, stop + close.length);
          if (stop >= 0) {
            out += math(text.slice(i + open.length, stop), open === '$$' || open === '\\[');
            i = stop + close.length; continue;
          }
          warn('An unfinished math expression is shown as source.');
          out += escape(open); i += open.length; continue;
        }
        if (text[i] === '{') {
          const arg = group(text, i);
          if (arg) { out += inline(arg.text, depth + 1); i = arg.end; continue; }
        }
        if (text[i] !== '\\') { out += escape(text[i] === '\n' ? ' ' : text[i]); i++; continue; }
        const command = /^\\([A-Za-z]+\*?|[^\n])/.exec(text.slice(i));
        if (!command) { out += '\\'; i++; continue; }
        const name = command[1];
        i += command[0].length;
        if (['%', '&', '_', '#', '$', '{', '}'].includes(name)) { out += escape(name); continue; }
        if (name === '\\' || name === 'newline') { out += '<br>'; continue; }
        if (name === 'LaTeX' || name === 'TeX') { out += name; continue; }
        if (name === 'today') { out += escape(new Date().toLocaleDateString(undefined, {year:'numeric', month:'long', day:'numeric'})); continue; }
        const tags = {textbf:'strong', emph:'em', textit:'em', texttt:'code', textrm:'span', underline:'u', textsc:'small'};
        const arg = group(text, i);
        if (tags[name] && arg) { out += '<' + tags[name] + '>' + inline(arg.text, depth + 1) + '</' + tags[name] + '>'; i = arg.end; continue; }
        if (name === 'href' && arg) {
          const label = group(text, arg.end);
          out += label ? inline(label.text, depth + 1) : '[link omitted]';
          i = label ? label.end : arg.end; warn('Links are displayed as text; no external content is loaded.'); continue;
        }
        if (name === 'url' && arg) { out += escape(arg.text); i = arg.end; continue; }
        if (['input', 'include', 'includegraphics'].includes(name)) {
          // Optional graphics arguments are intentionally not interpreted.
          out += '<span class="preview-unsupported">[external content omitted]</span>';
          if (arg) i = arg.end;
          warn('External files and images are not loaded in browser preview.'); continue;
        }
        if (name === 'label' && arg) { i = arg.end; continue; }
        if (['ref', 'cite', 'footnote'].includes(name) && arg) {
          out += '[' + inline(arg.text, depth + 1) + ']'; i = arg.end;
          warn('References, citations and footnotes are approximate.'); continue;
        }
        if (['quad', 'qquad', ',', ';', ' '].includes(name)) { out += '&ensp;'; continue; }
        warn('Unsupported command: \\' + name);
        out += '<code class="preview-unsupported">' + escape('\\' + name) + '</code>';
      }
      return out;
    }
    function environment(text, start, name) {
      const expression = new RegExp('\\\\(begin|end)\\{' + name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\}', 'g');
      expression.lastIndex = start;
      let nesting = 1, match;
      while ((match = expression.exec(text))) {
        nesting += match[1] === 'begin' ? 1 : -1;
        if (!nesting) return {text: text.slice(start, match.index), end: expression.lastIndex};
      }
      warn('An environment is incomplete: ' + name);
      return {text: text.slice(start), end: text.length};
    }
    function list(content, name, depth) {
      const marker = /\\(?:begin|end)\{([^}]+)\}|\\item(?:\[([^\]]*)\])?/g;
      const items = [];
      let nested = 0, start = -1, label = '', match;
      while ((match = marker.exec(content))) {
        if (match[0].startsWith('\\begin')) nested++;
        else if (match[0].startsWith('\\end')) nested--;
        else if (!nested) {
          if (start >= 0) items.push({text: content.slice(start, match.index), label});
          start = marker.lastIndex; label = match[2] || '';
        }
      }
      if (start >= 0) items.push({text: content.slice(start), label});
      if (items.length > 60) warn('Only the first 60 list items are previewed.');
      const tag = name === 'enumerate' ? 'ol' : 'ul';
      return '<' + tag + '>' + items.slice(0, 60).map(item => '<li>' +
        (item.label ? '<strong>' + inline(item.label) + '</strong> ' : '') + blocks(item.text, depth + 1) + '</li>').join('') + '</' + tag + '>';
    }
    function splitTable(text, rows) {
      const result = [];
      let braceDepth = 0, current = '';
      for (let i = 0; i < text.length; i++) {
        if (text[i] === '\\') {
          if (rows && text[i + 1] === '\\' && !braceDepth) { result.push(current); current = ''; i++; continue; }
          current += text[i]; if (i + 1 < text.length) current += text[++i];
        } else if (!rows && text[i] === '&' && !braceDepth) { result.push(current); current = ''; }
        else { if (text[i] === '{') braceDepth++; if (text[i] === '}') braceDepth--; current += text[i]; }
      }
      result.push(current);
      return result;
    }
    function table(content) {
      const spec = group(content, 0);
      if (!spec) { warn('Table column specification is missing.'); return '<pre>' + escape(content) + '</pre>'; }
      if (!/^[lcr|\s]*$/.test(spec.text)) warn('Advanced table column widths and commands are approximate.');
      const aligns = spec.text.match(/[lcr]/g) || [];
      const rows = splitTable(content.slice(spec.end).replace(/\\(?:hline|toprule|midrule|bottomrule)\b/g, ''), true).filter(row => row.trim());
      if (rows.length > 40) warn('Only the first 40 table rows are previewed.');
      return '<div class="preview-table-wrap"><table><tbody>' + rows.slice(0, 40).map(row => '<tr>' +
        splitTable(row, false).slice(0, 12).map((cell, i) => '<td class="align-' + (aligns[i] || 'l') + '">' + inline(cell.trim()) + '</td>').join('') +
        '</tr>').join('') + '</tbody></table></div>';
    }
    function blocks(text, depth = 0) {
      if (depth > 8) { warn('Deeply nested blocks are shown as source.'); return '<pre>' + escape(text) + '</pre>'; }
      let out = '', paragraph = '';
      function flush() { if (paragraph.trim()) out += '<p>' + inline(paragraph.trim()) + '</p>'; paragraph = ''; }
      for (let i = 0; i < text.length;) {
        const rest = text.slice(i);
        // Keep math opaque to block parsing (e.g. an aligned environment inside \[...\]).
        if (rest.startsWith('$') || rest.startsWith('\\(') || rest.startsWith('\\[')) {
          const open = rest[0] === '$' ? (rest[1] === '$' ? '$$' : '$') : rest.slice(0, 2);
          const close = open === '\\(' ? '\\)' : open === '\\[' ? '\\]' : open;
          const stop = text.indexOf(close, i + open.length);
          if (stop >= 0) { paragraph += text.slice(i, stop + close.length); i = stop + close.length; continue; }
        }
        const heading = /^\\(chapter|section|subsection|subsubsection)(\*)?/.exec(rest);
        const env = /^\\begin\{([^}]+)\}/.exec(rest);
        if (heading) {
          const arg = group(text, i + heading[0].length);
          if (arg) {
            flush(); const level = heading[1] === 'subsection' ? 1 : heading[1] === 'subsubsection' ? 2 : 0;
            let number = '';
            if (!heading[2]) { counters[level]++; for (let n = level + 1; n < 3; n++) counters[n] = 0; number = counters.slice(0, level + 1).join('.') + ' '; }
            out += '<h' + (level + 2) + '>' + number + inline(arg.text) + '</h' + (level + 2) + '>';
            i = arg.end; continue;
          }
        }
        if (env) {
          flush(); const name = env[1]; const found = environment(text, i + env[0].length, name);
          if (['itemize', 'enumerate', 'description'].includes(name)) out += list(found.text, name, depth);
          else if (name === 'tabular') out += table(found.text);
          else if (['equation', 'equation*', 'displaymath', 'align', 'align*'].includes(name)) out += math(name.startsWith('align') ? '\\begin{aligned}' + found.text + '\\end{aligned}' : found.text, true);
          else if (['center', 'quote', 'abstract'].includes(name)) out += '<div class="preview-' + name + '">' + (name === 'abstract' ? '<h2>Abstract</h2>' : '') + blocks(found.text, depth + 1) + '</div>';
          else { warn('Unsupported environment shown as source: ' + name); out += '<pre class="preview-unsupported">' + escape(text.slice(i, found.end)) + '</pre>'; }
          i = found.end; continue;
        }
        if (/^\\maketitle\b/.test(rest)) {
          flush(); out += '<header class="preview-title"><h1>' + inline(title ? title.text : 'Untitled document') + '</h1>' +
            (author ? '<div>' + inline(author.text) + '</div>' : '') + (date && date.text ? '<div>' + inline(date.text) + '</div>' : '') + '</header>';
          i += 10; continue;
        }
        const pageBreak = /^\\(?:newpage|clearpage|pagebreak)\b/.exec(rest);
        if (pageBreak) { flush(); out += '<hr class="preview-page-break">'; warn('Page breaks are markers, not exact pagination.'); i += pageBreak[0].length; continue; }
        const blank = /^\n\s*\n/.exec(rest);
        if (blank) { flush(); i += blank[0].length; continue; }
        paragraph += text[i++];
      }
      flush(); return out;
    }
    const html = body.trim() ? blocks(body) : '<div class="preview-empty"><h2>Your page starts here.</h2><p>Write, import or generate LaTeX to see a visual approximation.</p></div>';
    return {html, warnings: Array.from(warnings)};
  }
  const api = {renderLatex, uncomment, group};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.FolioPreview = api;
})(typeof window !== 'undefined' ? window : globalThis);
