/* Phase 1 dashboard – Gate A, thesis export, pipeline code editor. */
'use strict';

/* ================================================================== GATE A */
VIEWS.gatea = async (v) => {
  const g = await api('gatea');
  const st = g.summary.state;
  const head = {
    open: banner('warn', `<b>Gate A is open.</b> ${g.summary.n_ok} of ${g.summary.n} items are met. Close the open items, run S9, then freeze the plan with S10.`),
    ready: banner('info', '<b>Ready to freeze.</b> Every item is met. Running S10 writes the timestamped analysis plan v2 with the hashes of the config and of every pipeline script.'),
    frozen: banner('good', `<b>Frozen</b> on ${when(g.integrity && g.integrity.frozen_utc)}. The config and the pipeline code still match the record.`),
    modified: banner('bad', '<b>Changed after Gate A.</b> The config or pipeline code no longer matches the frozen record. Either restore the files, or write a dated amendment explaining the change, as Assignment 8 requires.'),
  }[st];
  const fix = { download_date: '#/data', tool_versions: '#/data', c: '#/screening', g: '#/screening', visual: '#/screening', counts: '#/data', s9: '#/pipeline', r3: '#/screening', role: '#/data' };
  v.innerHTML = `<div class="page-head"><div class="grow"><h1>Gate A</h1><div class="muted">Assignment 8, S10: everything Phase 2 must keep fixed is decided and recorded before any lag condition touches the data.</div></div>
      <button class="btn ${st === 'ready' ? 'primary' : ''}" id="freeze">${ICON.lock} ${g.record ? 'Re-run S10' : 'Freeze plan (run S10)'}</button></div>
    ${head}
    <div class="grid g2">
      <div class="card"><h2>Checklist</h2>${g.checks.map((c) => `<div class="row" style="padding:8px 0;border-bottom:1px solid var(--border);flex-wrap:nowrap">
        <span style="color:var(${c.ok ? '--good' : '--warn'});width:20px;display:inline-flex">${c.ok ? ICON.check : ICON.alert}</span>
        <div style="flex:1"><div>${esc(c.label)}</div><div class="small faint">${esc(c.detail ?? '')}</div></div>${c.ok ? '' : `<a class="small" href="${fix[c.id] || '#/'}">fix →</a>`}</div>`).join('')}</div>
      <div class="card"><h2>Integrity of the frozen record</h2>${g.integrity ? `<dl class="kv">
        <dt>Frozen</dt><dd>${when(g.integrity.frozen_utc)}</dd>
        <dt>Config</dt><dd>${g.integrity.config_changed ? '<span class="pill bad">changed since</span>' : '<span class="pill good">unchanged</span>'}</dd>
        <dt>Pipeline code</dt><dd>${g.integrity.code_changed.length ? `<span class="pill bad">changed</span> ${g.integrity.code_changed.map((x) => `<code>${esc(x)}</code>`).join(', ')}` : '<span class="pill good">unchanged</span>'}</dd>
        ${g.integrity.code_added.length ? `<dt>New files</dt><dd>${g.integrity.code_added.map((x) => `<code>${esc(x)}</code>`).join(', ')}</dd>` : ''}</dl>
        <h3 style="margin-top:14px">Deviations recorded</h3>${g.integrity.deviations.length ? `<ul class="small">${g.integrity.deviations.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>` : '<p class="small faint">None.</p>'}`
    : '<p class="faint">No Gate A record yet.</p>'}</div>
    </div>
    ${g.record_md ? `<div class="card" style="margin-top:16px"><div class="card-head"><h2>Analysis plan v2</h2><div class="spacer"></div><span class="faint small">upload this file to OSF if you pre-register</span></div>${md(g.record_md)}</div>` : ''}
    <div id="gaJob" style="margin-top:16px"></div>`;
  $('#freeze').onclick = async () => {
    if (!confirm(`${g.record ? 'This overwrites the existing Gate A record with a new timestamp.' : 'This freezes c, g, the lag window, the tuning budget and the other Phase 2 settings.'} Continue?`)) return;
    try { const j = await startJob([{ step: 's10' }], 'Gate A (S10)'); pollJob(); jobPanel($('#gaJob'), j.id, () => route()); } catch (e) { toast(e.message, true); }
  };
};

/* ================================================================== EXPORT */
VIEWS.export = async (v) => {
  const ov = await api('overview');
  v.innerHTML = `<div class="page-head"><div class="grow"><h1>Export for the thesis</h1><div class="muted">Figures as PNG (300 dpi) and SVG, tables as CSV, LaTeX (booktabs), Markdown and one Word file, plus the Phase 1 report and the Gate A record, in one folder and one .zip.</div></div>
      <button class="btn primary" id="build">${ICON.download} Build export</button></div>
    ${ov.role !== 'confirmatory' ? banner('bad', `<b>${esc(ov.dataset)} is not the confirmatory corpus.</b> The export is labelled accordingly; do not put these numbers in the thesis.`) : ''}
    <div class="card"><h3>What is included</h3><ul class="small muted">
      <li>Phase 1 descriptives (mean ± SD of MCC, balanced accuracy, F1, AUC; degenerate runs) and the MCC-per-run figure</li>
      <li>Pooled confusion matrices; per-clip out-of-sample predictions (CSV)</li>
      <li>Subgroup breakdown by speaker race × sex (table + figure)</li>
      <li>Screening: threshold grid, tracking-quality histograms, exclusions by class; split balance; corpus technical properties (S2)</li>
      <li>Sensitivity statement, Phase 1 report and the Gate A analysis plan if they exist</li></ul></div>
    <div id="out" style="margin-top:16px"></div>`;
  $('#build').onclick = async () => {
    $('#out').innerHTML = '<div class="row muted"><span class="spin"></span> Building…</div>';
    try {
      const r = await api('export', { method: 'POST' });
      const figs = r.files.filter((f) => f.endsWith('.png'));
      const others = r.files.filter((f) => !f.endsWith('.png') && !f.endsWith('.svg'));
      $('#out').innerHTML = `${r.notes.map((n) => banner('warn', esc(n))).join('')}
        <div class="card"><div class="card-head"><h2>Export ready</h2><div class="spacer"></div><a class="btn primary" href="${fileUrl(r.zip, true)}">${ICON.download} Download .zip</a></div>
        <p class="small faint">Folder: <code>${esc(r.folder)}</code></p>
        <div class="grid g2" style="margin-top:12px">${figs.map((f) => `<figure style="margin:0"><a href="${fileUrl(f)}" target="_blank"><img src="${fileUrl(f)}" style="width:100%;border:1px solid var(--border);border-radius:10px;background:#fff"></a>
          <figcaption class="small" style="margin-top:4px">${esc(f.split(/[\\/]/).pop())} · <a href="${fileUrl(f.replace(/\.png$/, '.svg'), true)}">SVG</a></figcaption></figure>`).join('')}</div>
        <h3 style="margin-top:16px">Tables and documents</h3><div class="chips">${others.map((f) => `<a class="chip" href="${fileUrl(f, true)}">${esc(f.split(/[\\/]/).pop())}</a>`).join('')}</div></div>`;
    } catch (e) { $('#out').innerHTML = banner('bad', esc(e.message)); }
  };
};

/* ================================================================== CODE */
VIEWS.code = async (v, p) => {
  const [tree, ga] = await Promise.all([api('code/tree', { noCfg: true }), api('gatea')]);
  const cur = p.file || S.codeFile || 'phase1/s6_screening.py';
  S.codeFile = cur;
  const groups = {};
  tree.forEach((f) => { const g = f.path.includes('/') ? f.path.split('/')[0] : 'root'; (groups[g] = groups[g] || []).push(f); });
  v.innerHTML = `<div class="page-head"><div class="grow"><h1>Pipeline code</h1><div class="muted">View and edit the pipeline scripts and configs. Every save shows the diff first, checks the syntax, keeps a backup, and is logged; you can restore any earlier version.</div></div></div>
    ${ga.summary.state === 'frozen' || ga.summary.state === 'modified' ? banner('bad', '<b>Gate A is frozen.</b> Saving a change to <code>phase1/*.py</code> or the config breaks the frozen record (the hashes no longer match). Only change code after Gate A with a dated amendment.') : banner('info', 'Changes take effect on the next run. Change protocol choices <b>before</b> S8 (see section 7 of the run guide), and keep a note of every change for your Methods section.')}
    <div class="code-layout"><div class="card file-list" style="padding:10px">${Object.entries(groups).map(([g, fs]) => `<div class="grp">${esc(g)}</div>${fs.map((f) => `<a href="#/code?file=${encodeURIComponent(f.path)}" class="${f.path === cur ? 'on' : ''}">${esc(f.path.split('/').pop())}</a>`).join('')}`).join('')}</div>
      <div class="card"><div class="card-head"><h3 class="mono">${esc(cur)}</h3><span id="dirty"></span><div class="spacer"></div>
        <button class="btn sm" id="hist">History</button><button class="btn sm" id="revert">Revert</button><button class="btn primary sm" id="save">Review &amp; save</button></div>
        <div id="ed"></div><div id="edErr" style="margin-top:8px"></div></div></div>`;
  const f = await api(`code/file?path=${encodeURIComponent(cur)}`, { noCfg: true });
  const mode = cur.endsWith('.py') ? 'python' : cur.endsWith('.yaml') ? 'yaml' : cur.endsWith('.md') ? 'markdown' : null;
  const ed = CodeMirror($('#ed'), { value: f.content, mode, lineNumbers: true, indentUnit: 4, tabSize: 4, indentWithTabs: false, lineWrapping: false,
    extraKeys: { Tab: (cm) => cm.replaceSelection(' '.repeat(cm.getOption('indentUnit'))), 'Cmd-S': () => $('#save').click(), 'Ctrl-S': () => $('#save').click() } });
  let saved = f.content;
  ed.on('change', () => { $('#dirty').innerHTML = ed.getValue() !== saved ? '<span class="pill warn">unsaved</span>' : ''; });
  S.onLeave = () => { if (ed.getValue() !== saved) toast('Unsaved changes were discarded', true); };
  $('#revert').onclick = () => { ed.setValue(saved); };
  $('#save').onclick = async () => {
    const content = ed.getValue();
    if (content === saved) return toast('No changes');
    const d = await api('code/diff', { method: 'POST', body: { path: cur, content }, noCfg: true });
    const diffHtml = esc(d.diff).split('\n').map((l) => (l.startsWith('+') && !l.startsWith('+++') ? `<span class="a">${l}</span>` : l.startsWith('-') && !l.startsWith('---') ? `<span class="d">${l}</span>` : l.startsWith('@@') ? `<span class="h">${l}</span>` : l)).join('\n');
    modal(`<h2>Save ${esc(cur)}?</h2>${d.error ? banner('bad', esc(d.error)) : ''}${ga.summary.state === 'frozen' && /^(phase1\/|configs\/)/.test(cur) ? banner('bad', 'This changes a file covered by the frozen Gate A record.') : ''}
      <div class="diff">${diffHtml}</div><div class="row end" style="margin-top:14px"><button class="btn" data-x>Cancel</button><button class="btn primary" data-ok ${d.error ? 'disabled' : ''}>Save (backup kept)</button></div>`, (m, close) => {
      $('[data-x]', m).onclick = close;
      $('[data-ok]', m).onclick = async () => {
        try { const r = await api('code/save', { method: 'POST', body: { path: cur, content } }); saved = content; $('#dirty').innerHTML = ''; close(); toast(`Saved. Backup: ${r.backup}`); if (r.integrity && !r.integrity.intact) toast('Gate A record no longer matches the code/config.', true); } catch (e) { toast(e.message, true); }
      };
    });
  };
  $('#hist').onclick = async () => {
    const h = await api(`code/history?path=${encodeURIComponent(cur)}`, { noCfg: true });
    modal(`<h2>History of ${esc(cur)}</h2>${h.length ? table([{ label: 'Saved', render: (r) => when(r.time) }, { label: 'Backup of the previous version', render: (r) => `<code>${esc(r.backup)}</code>` }, { label: '', render: () => '<button class="btn sm">Restore this</button>' }], h) : '<p class="faint">No saves from the dashboard yet.</p>'}
      <div class="row end" style="margin-top:12px"><button class="btn" data-x>Close</button></div>`, (m, close) => {
      $('[data-x]', m).onclick = close;
      $$('tbody tr', m).forEach((tr, i) => { const b = tr.querySelector('button'); if (b) b.onclick = async () => { if (!confirm('Replace the current file with this backup? (The current version is backed up too.)')) return; await api('code/restore', { method: 'POST', body: { path: cur, backup: h[i].backup }, noCfg: true }); close(); toast('Restored'); route(); }; });
    });
  };
};
