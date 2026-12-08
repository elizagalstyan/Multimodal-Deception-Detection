/* Phase 1 dashboard – core, navigation, overview, data, pipeline, run history. */
'use strict';

const S = { cfg: null, configs: [], charts: [], timers: [], job: null, cache: {} };
const COND = {
  au_only: { label: 'AU-only', color: 'var(--c-au)' },
  audio_only: { label: 'Audio-only', color: 'var(--c-audio)' },
  late_fusion: { label: 'Late fusion', color: 'var(--c-late)' },
  early_zero: { label: 'Zero-lag early fusion', color: 'var(--c-early)' },
};
const CONDS = Object.keys(COND);

/* ------------------------------------------------------------------ icons */
const I = (d) => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${d}</svg>`;
const ICON = {
  home: I('<path d="M3 11l9-7 9 7"/><path d="M5 10v10h14V10"/>'),
  data: I('<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>'),
  play: I('<polygon points="6 4 20 12 6 20 6 4"/>'),
  history: I('<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/><path d="M12 7v5l3 2"/>'),
  filter: I('<path d="M3 5h18l-7 8v6l-4 2v-8z"/>'),
  chart: I('<path d="M4 20V10"/><path d="M10 20V4"/><path d="M16 20v-7"/><path d="M22 20H2"/>'),
  users: I('<circle cx="9" cy="8" r="3.5"/><path d="M2 20c0-3.5 3-6 7-6s7 2.5 7 6"/><circle cx="17.5" cy="9" r="2.5"/><path d="M17 14c2.8.2 5 2.2 5 5"/>'),
  scale: I('<path d="M12 3v18"/><path d="M5 7h14"/><path d="M5 7l-3 7a3 3 0 0 0 6 0z"/><path d="M19 7l-3 7a3 3 0 0 0 6 0z"/>'),
  face: I('<circle cx="12" cy="12" r="9"/><path d="M8.5 15c1 1.3 2.2 2 3.5 2s2.5-.7 3.5-2"/><path d="M8 9.5h.01M16 9.5h.01" stroke-width="2.6"/>'),
  text: I('<path d="M4 6h16M4 12h16M4 18h10"/>'),
  target: I('<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>'),
  lock: I('<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>'),
  download: I('<path d="M12 4v12"/><path d="M6 11l6 6 6-6"/><path d="M4 20h16"/>'),
  code: I('<path d="M8 6l-6 6 6 6"/><path d="M16 6l6 6-6 6"/>'),
  upload: I('<path d="M12 20V8"/><path d="M6 13l6-6 6 6"/><path d="M4 4h16"/>'),
  check: I('<path d="M5 12l5 5 9-10"/>'),
  x: I('<path d="M6 6l12 12M18 6L6 18"/>'),
  alert: I('<path d="M12 3l10 18H2z"/><path d="M12 10v5"/><path d="M12 18h.01"/>'),
  info: I('<circle cx="12" cy="12" r="9"/><path d="M12 11v6"/><path d="M12 7.5h.01"/>'),
  pause: I('<path d="M8 5v14M16 5v14"/>'),
  camera: I('<path d="M4 7h4l2-3h4l2 3h4v13H4z"/><circle cx="12" cy="13" r="4"/>'),
};

const NAV = [
  ['Workflow', [['overview', 'Overview', 'home'], ['data', 'Data', 'data'], ['pipeline', 'Run pipeline', 'play'], ['runs', 'Run history', 'history']]],
  ['Analysis', [['screening', 'Screening (S6)', 'filter'], ['results', 'Results', 'chart'], ['fairness', 'Subgroups', 'scale'], ['speakers', 'Speakers', 'users']]],
  ['Explore', [['viewer', 'AU frame viewer', 'face'], ['transcripts', 'Transcripts', 'text'], ['predict', 'Predict a video', 'target']]],
  ['Thesis', [['gatea', 'Gate A', 'lock'], ['export', 'Export', 'download'], ['code', 'Pipeline code', 'code']]],
];

/* ------------------------------------------------------------------ helpers */
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? '–' : Number(v).toFixed(d));
const pm = (m, s, d = 3) => (m === null || m === undefined ? '–' : `${fmt(m, d)}${s === null || s === undefined ? '' : ' ± ' + fmt(s, d)}`);
const pct = (v, d = 0) => (v === null || v === undefined ? '–' : `${(v * 100).toFixed(d)}%`);
const cssVar = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const colorOf = (c) => cssVar({ au_only: '--c-au', audio_only: '--c-audio', late_fusion: '--c-late', early_zero: '--c-early' }[c] || '--accent');
const labelPill = (lab) => (lab === null || lab === undefined ? '<span class="pill">unknown</span>'
  : (lab === 1 || lab === 'lie') ? '<span class="pill lie">deceptive</span>' : '<span class="pill truth">truthful</span>');
const when = (iso) => (iso ? new Date(iso).toLocaleString() : '–');
const dur = (a, b) => { if (!a || !b) return '–'; const s = (new Date(b) - new Date(a)) / 1000; return s < 90 ? `${s.toFixed(0)} s` : s < 5400 ? `${(s / 60).toFixed(1)} min` : `${(s / 3600).toFixed(1)} h`; };

async function api(path, opts = {}) {
  const sep = path.includes('?') ? '&' : '?';
  const url = `/api/${path}${S.cfg && !opts.noCfg ? `${sep}cfg=${encodeURIComponent(S.cfg)}` : ''}`;
  const init = { method: opts.method || 'GET', headers: {} };
  if (opts.body !== undefined) {
    if (opts.body instanceof FormData) init.body = opts.body;
    else { init.body = JSON.stringify(opts.body); init.headers['Content-Type'] = 'application/json'; }
  }
  const r = await fetch(url, init);
  const ct = r.headers.get('content-type') || '';
  const data = ct.includes('json') ? await r.json() : await r.text();
  if (!r.ok) throw new Error((data && data.error) || `${r.status} ${r.statusText}`);
  return data;
}
const fileUrl = (p, dl = false) => `/api/file?path=${encodeURIComponent(p)}${dl ? '&download=true' : ''}`;

function toast(msg, bad = false) {
  const t = document.createElement('div');
  t.className = 'toast' + (bad ? ' bad' : '');
  t.textContent = msg;
  $('#toasts').appendChild(t);
  setTimeout(() => t.remove(), bad ? 7000 : 3500);
}
function modal(html, onMount) {
  const back = document.createElement('div');
  back.className = 'modal-back';
  back.innerHTML = `<div class="modal">${html}</div>`;
  back.addEventListener('click', (e) => { if (e.target === back) back.remove(); });
  document.body.appendChild(back);
  const close = () => back.remove();
  if (onMount) onMount(back, close);
  return close;
}
function banner(kind, html, icon) {
  return `<div class="banner ${kind}">${ICON[icon || (kind === 'good' ? 'check' : kind === 'info' ? 'info' : 'alert')]}<div>${html}</div></div>`;
}
function empty(html, icon = 'info') { return `<div class="empty">${ICON[icon]}<div>${html}</div></div>`; }
function chart(canvas, config) {
  const c = new Chart(canvas, config);
  S.charts.push(c);
  return c;
}
function chartDefaults() {
  Chart.defaults.font.family = cssVar('--sans') || 'system-ui';
  Chart.defaults.font.size = 11.5;
  Chart.defaults.color = cssVar('--text-2');
  Chart.defaults.borderColor = cssVar('--border');
  Chart.defaults.plugins.legend.labels.boxWidth = 10;
  Chart.defaults.plugins.legend.labels.boxHeight = 10;
  Chart.defaults.plugins.tooltip.backgroundColor = cssVar('--text');
  Chart.defaults.plugins.tooltip.titleColor = cssVar('--bg');
  Chart.defaults.plugins.tooltip.bodyColor = cssVar('--bg');
  Chart.defaults.animation = { duration: 250 };
  Chart.defaults.maintainAspectRatio = false;
}
function md(src) {
  if (!src) return '';
  const lines = src.split('\n');
  let out = '', inTable = false, inList = false;
  const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/`(.+?)`/g, '<code>$1</code>').replace(/\*(.+?)\*/g, '<i>$1</i>');
  for (const l of lines) {
    if (/^\|/.test(l)) {
      if (/^\|[-| ]+\|$/.test(l)) continue;
      const cells = l.split('|').slice(1, -1).map((c) => inline(c.trim()));
      if (!inTable) { out += '<div class="table-wrap"><table><thead><tr>' + cells.map((c) => `<th>${c}</th>`).join('') + '</tr></thead><tbody>'; inTable = true; } else out += '<tr>' + cells.map((c) => `<td>${c}</td>`).join('') + '</tr>';
      continue;
    }
    if (inTable) { out += '</tbody></table></div>'; inTable = false; }
    if (/^- /.test(l)) { if (!inList) { out += '<ul>'; inList = true; } out += `<li>${inline(l.slice(2))}</li>`; continue; }
    if (inList) { out += '</ul>'; inList = false; }
    if (/^### /.test(l)) out += `<h3>${inline(l.slice(4))}</h3>`;
    else if (/^## /.test(l)) out += `<h2>${inline(l.slice(3))}</h2>`;
    else if (/^# /.test(l)) out += `<h1>${inline(l.slice(2))}</h1>`;
    else if (l.trim()) out += `<p>${inline(l)}</p>`;
  }
  if (inTable) out += '</tbody></table></div>';
  if (inList) out += '</ul>';
  return `<div class="md">${out}</div>`;
}
function table(cols, rows, opts = {}) {
  if (!rows.length) return `<p class="faint small">${opts.empty || 'Nothing to show.'}</p>`;
  const head = cols.map((c) => `<th class="${c.num ? 'num' : ''}">${esc(c.label)}</th>`).join('');
  const body = rows.map((r, i) => `<tr class="${opts.onRow ? 'clickable' : ''}" data-i="${i}">` + cols.map((c) => {
    const v = c.render ? c.render(r) : esc(r[c.key]);
    return `<td class="${c.num ? 'num' : ''}">${v ?? ''}</td>`;
  }).join('') + '</tr>').join('');
  return `<div class="table-wrap" ${opts.maxh ? `style="max-height:${opts.maxh}px"` : ''}><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}
function bindRows(root, rows, fn) {
  $$('tbody tr', root).forEach((tr) => tr.addEventListener('click', () => fn(rows[+tr.dataset.i])));
}
function probCell(p, label) {
  if (p === null || p === undefined) return '–';
  const col = p >= 0.5 ? cssVar('--lie') : cssVar('--truth');
  return `<span class="prob"><span class="prob-bar"><i style="width:${(p * 100).toFixed(1)}%;background:${col}"></i></span>${fmt(p, 2)}</span>`;
}

/* ------------------------------------------------------------------ routing */
const VIEWS = {};
function nav() {
  const cur = (location.hash.slice(2) || 'overview').split('?')[0];
  $('#nav').innerHTML = NAV.map(([g, items]) => `<div class="nav-group">${g}</div>` +
    items.map(([id, label, icon]) => `<a href="#/${id}" class="${cur === id ? 'active' : ''}">${ICON[icon]}${label}</a>`).join('')).join('');
}
function params() {
  const q = location.hash.split('?')[1] || '';
  return Object.fromEntries(new URLSearchParams(q));
}
async function route() {
  S.charts.forEach((c) => c.destroy());
  S.charts = [];
  S.timers.forEach((t) => clearInterval(t));
  S.timers = [];
  if (S.onLeave) { try { S.onLeave(); } catch (e) { /* ignore */ } S.onLeave = null; }
  nav();
  const id = (location.hash.slice(2) || 'overview').split('?')[0];
  const v = $('#view');
  v.innerHTML = '<div class="row muted"><span class="spin"></span> Loading…</div>';
  try {
    await (VIEWS[id] || VIEWS.overview)(v, params());
  } catch (e) {
    console.error(e);
    v.innerHTML = banner('bad', `<b>Could not load this section.</b> ${esc(e.message)}`);
  }
  window.scrollTo(0, 0);
}

/* ------------------------------------------------------------------ top bar & job polling */
async function loadConfigs() {
  S.configs = await api('configs', { noCfg: true });
  let saved = null;
  try { saved = localStorage.getItem('p1-cfg'); } catch (e) { /* ignore */ }
  S.cfg = (S.configs.find((c) => c.file === saved) || S.configs.find((c) => c.file === 'mu3d.yaml') || S.configs[0]).file;
  const sel = $('#cfgSel');
  sel.innerHTML = S.configs.map((c) => `<option value="${esc(c.file)}">${esc(c.dataset || c.file)} · ${esc(c.file)}</option>`).join('');
  sel.value = S.cfg;
  sel.onchange = () => { S.cfg = sel.value; try { localStorage.setItem('p1-cfg', S.cfg); } catch (e) { /* ignore */ } rolePill(); route(); };
  rolePill();
}
function rolePill() {
  const c = S.configs.find((x) => x.file === S.cfg) || {};
  const kind = c.role === 'confirmatory' ? 'good' : c.dataset === 'SYNTH' ? 'bad' : 'warn';
  const txt = c.dataset === 'SYNTH' ? 'synthetic test data – numbers mean nothing' : c.role === 'pilot' ? 'pilot subset – checks only, not thesis results' : `${c.role || ''}${c.classification === false ? ' · S1–S6 only' : ''}`;
  $('#rolePill').innerHTML = `<span class="pill ${kind}">${esc(txt)}</span>`;
}
async function pollJob() {
  try {
    const list = await api('jobs', { noCfg: true });
    const a = list.find((j) => j.status === 'running');
    S.job = a || null;
    const pill = $('#jobPill');
    if (a) {
      const st = a.steps[a.current] || {};
      pill.style.display = '';
      pill.className = 'pill info';
      pill.innerHTML = `<span class="spin"></span> ${esc(st.label || a.label)}${a.progress && a.progress.total ? ` · ${a.progress.done}/${a.progress.total}` : ''}`;
    } else pill.style.display = 'none';
  } catch (e) { /* server down */ }
}
function themeToggle() {
  $('#themeBtn').onclick = () => {
    const dark = document.documentElement.dataset.theme ? document.documentElement.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    document.documentElement.dataset.theme = dark ? 'light' : 'dark';
    try { localStorage.setItem('p1-theme', document.documentElement.dataset.theme); } catch (e) { /* ignore */ }
    chartDefaults();
    route();
  };
}

/* ------------------------------------------------------------------ job runner widget (shared) */
function startJob(steps, label, kind = 'pipeline') {
  return api('jobs', { method: 'POST', body: { steps, label, kind } });
}
function jobPanel(container, jid, onDone) {
  let offset = 0, done = false;
  container.innerHTML = `<div class="card"><div class="card-head"><h3 id="jpTitle">Run</h3><div class="spacer"></div><span id="jpStatus"></span>
    <button class="btn sm danger" id="jpCancel">Cancel</button></div>
    <div class="progress" id="jpProg"><i style="width:0%"></i></div>
    <ul class="job-steps" id="jpSteps" style="margin-top:12px"></ul><div class="log" id="jpLog"></div></div>`;
  const logEl = $('#jpLog', container);
  $('#jpCancel', container).onclick = async () => { await api(`jobs/${jid}/cancel`, { method: 'POST', noCfg: true }); toast('Cancel requested'); };
  const tick = async () => {
    if (done) return;
    let r;
    try { r = await api(`jobs/${jid}?offset=${offset}`, { noCfg: true }); } catch (e) { return; }
    const j = r.job;
    offset = r.offset;
    if (r.log) {
      const atBottom = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 40;
      logEl.insertAdjacentHTML('beforeend', esc(r.log).replace(/^(=====.*)$/gm, '<span class="h">$1</span>')
        .replace(/^(.*(WARNING|PROTOCOL DEVIATION).*)$/gm, '<span class="w">$1</span>')
        .replace(/^(.*(ERROR|STOPPED|Traceback).*)$/gm, '<span class="e">$1</span>'));
      if (atBottom) logEl.scrollTop = logEl.scrollHeight;
    }
    $('#jpTitle', container).textContent = j.label;
    const sIcon = (s) => s === 'ok' ? `<span style="color:var(--good)">${ICON.check}</span>` : s === 'running' ? '<span class="spin"></span>'
      : s === 'failed' ? `<span style="color:var(--bad)">${ICON.x}</span>` : `<span class="faint">○</span>`;
    $('#jpSteps', container).innerHTML = j.steps.map((s) => `<li><span style="width:16px;display:inline-flex">${sIcon(s.status)}</span>${esc(s.label)}
      <span class="faint small">${s.status === 'running' && j.progress && j.progress.done ? (j.progress.total ? `${j.progress.done} / ${j.progress.total}` : `${j.progress.done} ${j.progress.unit || ''}`) : s.status !== 'pending' ? s.status : ''}</span></li>`).join('');
    const nDone = j.steps.filter((s) => s.status === 'ok').length;
    const cur = j.progress && j.progress.total ? j.progress.done / j.progress.total : 0;
    const prog = $('#jpProg', container);
    prog.firstElementChild.style.width = `${Math.min(100, ((nDone + (j.status === 'running' ? cur : 0)) / j.steps.length) * 100)}%`;
    prog.classList.toggle('indet', j.status === 'running' && !(j.progress && j.progress.total));
    const st = { ok: 'good', failed: 'bad', cancelled: 'warn', interrupted: 'warn', running: 'info' }[j.status] || '';
    $('#jpStatus', container).innerHTML = `<span class="pill ${st}">${esc(j.status)}</span>`;
    $('#jpCancel', container).style.display = j.status === 'running' ? '' : 'none';
    if (j.status !== 'running') {
      done = true;
      prog.classList.remove('indet');
      pollJob();
      if (onDone) onDone(j);
    }
  };
  tick();
  const t = setInterval(tick, 1200);
  S.timers.push(t);
}

/* ================================================================== OVERVIEW */
VIEWS.overview = async (v) => {
  const [o, env] = await Promise.all([api('overview'), api('env')]);
  const st = o.steps;
  const stepDefs = [['s1', 'S1', 'Manifest'], ['s2', 'S2', 'Metadata'], ['s3', 'S3', 'Audio (WAV)'], ['s4', 'S4', 'OpenFace AUs'], ['s5', 'S5', 'eGeMAPS'],
    ['s6_describe', 'S6', 'Screening: describe'], ['s6_apply', 'S6', 'Screening: apply'], ['s6b', 'S6b', 'Features'], ['s7', 'S7', 'Splits'], ['s8', 'S8', 'Tuning'],
    ['s9', 'S9', 'Train + evaluate'], ['s10', 'S10', 'Gate A']];
  const s1 = o.s1 || {}, s6 = o.s6 || {};
  const ga = o.gate_a || {};
  const gaPill = { open: 'warn', ready: 'info', frozen: 'good', modified: 'bad' }[ga.state] || '';
  const envRow = (ok, label, detail) => `<li class="row" style="padding:5px 0"><span style="width:18px;display:inline-flex;color:var(${ok === true ? '--good' : ok === false ? '--bad' : '--text-3'})">${ok === true ? ICON.check : ok === false ? ICON.x : '•'}</span><span>${label}</span><span class="faint small">${esc(detail || '')}</span></li>`;
  const of = env.openface_mode;
  const ofLine = of === 'docker' ? envRow(env.docker && env.docker_running, 'Docker', env.docker ? (env.docker_running ? (env.docker_image_present ? 'running · OpenFace image present' : 'running · image will download on first S4 run') : 'installed but not running – start Docker Desktop') : 'not installed')
    : of === 'local' ? envRow(env.openface_binary_exists, 'OpenFace binary', env.openface_binary)
      : envRow(env.precomputed_dir_exists, 'Precomputed OpenFace CSVs', env.precomputed_dir_exists ? 'folder found' : 'folder missing');
  v.innerHTML = `
    <div class="page-head"><div class="grow"><h1>${esc(o.dataset)} · Phase 1</h1>
      <div class="muted">Config <code>${esc(o.config)}</code> · outputs in <code>${esc(o.out_root)}</code></div></div>
      <a class="btn primary" href="#/pipeline">${ICON.play} Run pipeline</a></div>
    ${o.dataset === 'SYNTH' ? banner('bad', '<b>Synthetic smoke-test corpus.</b> These numbers come from test patterns and random AU series with an artificial label signal. They only show that the pipeline works and must never be reported.') : ''}
    <div class="grid g4">
      <div class="card stat"><div class="label">Clips in manifest</div><div class="value">${s1.n_clips ?? '–'}</div><div class="sub">${s1.n_speakers ?? '–'} speakers · ${s1.n_lie ?? '–'} lies / ${s1.n_truth ?? '–'} truths</div></div>
      <div class="card stat"><div class="label">Retained after screening</div><div class="value">${s6.n_retained ?? '–'}</div><div class="sub">${s6.n_excluded !== undefined ? `${s6.n_excluded} excluded · c = ${s6.c}, g = ${s6.g}` : 'S6 apply not run yet'}</div></div>
      <div class="card stat"><div class="label">Total duration</div><div class="value">${o.s2 && o.s2.total_hours !== undefined ? fmt(o.s2.total_hours, 2) + ' h' : '–'}</div><div class="sub">${o.s2 ? `${Object.keys(o.s2.fps_values || {}).map((f) => `${(+f).toFixed(0)} fps`).join(', ')} · ${Object.keys(o.s2.resolutions || {}).join(', ')}${o.s2.n_flag_fps ? ` · ${o.s2.n_flag_fps} to resample` : ''}` : 'S2 not run yet'}</div></div>
      <div class="card stat"><div class="label">Gate A</div><div class="value" style="font-size:20px;margin-top:6px"><span class="pill ${gaPill}" style="font-size:14px">${esc(ga.state || '–')}</span></div><div class="sub">${ga.n_ok ?? 0} of ${ga.n ?? 0} checks met · <a href="#/gatea">details</a></div></div>
    </div>
    <div class="grid g-side" style="margin-top:16px">
      <div class="stack">
        <div class="card"><div class="card-head"><h2>Protocol steps</h2><div class="spacer"></div><span class="faint small">green = output exists</span></div>
          <div class="stepper">${stepDefs.map(([k, n, name]) => `<div class="step ${st[k] && st[k].done ? 'done' : ''}"><div class="k">${n}${st[k] && st[k].done ? ' ✓' : ''}</div><div class="n">${name}</div>
            <div class="faint small">${st[k] && st[k].ok !== undefined ? `${st[k].ok} ok${st[k].failed ? ` · <span style="color:var(--bad)">${st[k].failed} failed</span>` : ''}` : st[k] && st[k].mtime ? new Date(st[k].mtime * 1000).toLocaleDateString() : 'not run'}</div></div>`).join('')}</div></div>
        <div class="card"><div class="card-head"><h2>Phase 1 result</h2><div class="spacer"></div><a href="#/results" class="small">Open results →</a></div>
          ${o.descriptives.length ? table([
    { label: 'Condition', render: (r) => `<span class="cond-swatch" style="background:${colorOf(r.condition)}"></span>${COND[r.condition].label}` },
    { label: 'MCC', num: 1, render: (r) => pm(r.mcc_mean, r.mcc_sd) }, { label: 'Balanced acc.', num: 1, render: (r) => pm(r.balanced_accuracy_mean, r.balanced_accuracy_sd) },
    { label: 'F1 (lie)', num: 1, render: (r) => pm(r.f1_mean, r.f1_sd) }, { label: 'AUC', num: 1, render: (r) => pm(r.auc_mean, r.auc_sd) }], o.descriptives)
    : empty('No results yet. Run the models (S7–S9) from <a href="#/pipeline">Run pipeline</a>.', 'chart')}
        </div>
      </div>
      <div class="stack">
        <div class="card"><h2>This computer</h2><ul style="list-style:none;padding:0;margin:0">
          ${envRow(true, 'Python', env.python)}${envRow(env.ffmpeg && env.ffprobe, 'ffmpeg + ffprobe', env.ffmpeg ? 'found' : 'not found – install ffmpeg')}
          ${envRow(!!env.opensmile, 'openSMILE', env.opensmile || 'pip install opensmile')}${envRow(!!env.torch, 'PyTorch', env.torch || 'pip install torch')}
          ${envRow(null, 'OpenFace mode', of)}${ofLine}
          ${envRow(!!env.faster_whisper, 'Whisper (transcripts)', env.faster_whisper || 'optional: pip install faster-whisper')}
          ${envRow(!!env.cv2, 'OpenCV (frame viewer)', env.cv2 || 'pip install opencv-python-headless')}
        </ul><p class="faint small" style="margin-top:8px">${esc(env.platform)} · ${esc(env.machine)}</p></div>
        <div class="card"><h2>Last run</h2>${o.last_run ? `<div class="row"><b>${esc(o.last_run.label)}</b><span class="pill ${o.last_run.status === 'ok' ? 'good' : o.last_run.status === 'running' ? 'info' : 'bad'}">${o.last_run.status}</span></div>
          <div class="faint small">${when(o.last_run.created)} · ${esc(o.last_run.config)}</div><a class="small" href="#/runs?id=${o.last_run.id}">Open log →</a>` : '<p class="faint">No runs yet.</p>'}</div>
      </div>
    </div>`;
};

/* ================================================================== DATA */
VIEWS.data = async (v) => {
  const d = await api('data');
  const exp = d.expected || {}, c = d.counts || {};
  const chk = (k, label) => {
    if (c[k] === undefined) return `<div class="card stat"><div class="label">${label}</div><div class="value">–</div></div>`;
    const ok = exp[k] === undefined || exp[k] === c[k];
    return `<div class="card stat"><div class="label">${label}</div><div class="value">${c[k]}</div><div class="sub">${exp[k] !== undefined ? `<span class="pill ${ok ? 'good' : 'warn'}">${ok ? 'matches' : 'expected'} ${exp[k]}</span>` : ''}</div></div>`;
  };
  const s = d.settings;
  v.innerHTML = `
    <div class="page-head"><div class="grow"><h1>Data</h1><div class="muted">Where the videos are, whether their names parse into speaker, race, sex and veracity, and how OpenFace runs on this computer.</div></div></div>
    ${banner('info', 'The videos stay on this computer. The dashboard only runs at <code>127.0.0.1</code>, and nothing is uploaded anywhere. "Upload" below copies files into the corpus folder on this same machine.')}
    <div class="grid g2">
      <div class="card"><h2>Corpus folder</h2>
        <label class="field">Folder that contains the video files (<code>dataset.root</code>)
          <input type="text" id="root" value="${esc(d.root)}"></label>
        <div class="row"><button class="btn primary" id="saveRoot">Save folder</button>
          <span class="pill ${d.root_exists ? 'good' : 'bad'}">${d.root_exists ? `${d.files.length} video files found` : 'folder does not exist yet'}</span></div>
        <p class="faint small" style="margin-top:10px">Tip: with hundreds of MU3D files it is faster to unzip them into a folder and paste its path here than to drag them in.</p>
        <div class="drop" id="drop" style="margin-top:12px">${ICON.upload}<div><b>Drop video files here</b> or click to choose</div><div class="small faint">${esc(d.extensions.join(', '))} · copied into the folder above</div><input type="file" id="fileIn" multiple accept="${esc(d.extensions.join(','))}" hidden></div>
        <div id="upProg" style="margin-top:10px"></div>
      </div>
      <div class="card"><h2>Settings for this corpus</h2>
        <div class="grid g2">
          <label class="field">Download date<input type="date" id="dl" value="${esc(s.download_date || '')}"></label>
          <label class="field">OpenFace mode<select id="ofm">${['docker', 'local', 'precomputed'].map((m) => `<option ${s.openface_mode === m ? 'selected' : ''}>${m}</option>`).join('')}</select></label>
        </div>
        <div id="ofOpts"></div>
        <div class="grid g2">
          <label class="field">OpenFace version (record)<input type="text" id="tvOf" value="${esc((s.tool_versions || {}).openface || '')}"></label>
          <label class="field">openSMILE version (record)<input type="text" id="tvOs" value="${esc((s.tool_versions || {}).opensmile_python || '')}"></label>
        </div>
        <div class="row"><button class="btn primary" id="saveSet">Save settings</button><span class="faint small">Each save backs up the config first.</span></div>
        <p class="faint small" style="margin-top:10px">macOS: use <b>docker</b> (Docker Desktop must be running). Windows: use <b>local</b> with the path to <code>FeatureExtraction.exe</code> from the OpenFace 2.2.0 Windows release.</p>
      </div>
    </div>
    <div class="grid g4" style="margin-top:16px">${chk('n_clips', 'Clips')}${chk('n_speakers', 'Speakers')}${chk('n_lie', 'Deceptive clips')}${chk('n_truth', 'Truthful clips')}</div>
    <div class="grid g2" style="margin-top:16px">
      <div class="card"><h2>By speaker group</h2>${table([{ label: 'Race', key: 'race' }, { label: 'Sex', key: 'sex' }, { label: 'Speakers', key: 'speakers', num: 1 }, { label: 'Clips', key: 'clips', num: 1 }, { label: 'Lies', key: 'lies', num: 1 }], c.by_group || [], { empty: 'No parsed files yet.' })}</div>
      <div class="card"><h2>File-name parsing</h2><p class="small muted">Pattern: <code>${esc(d.pattern || 'not a filename_regex adapter')}</code></p>
        ${d.unmatched.length ? banner('warn', `<b>${d.unmatched.length} files do not match the pattern</b> and would be skipped by S1, e.g. ${d.unmatched.slice(0, 5).map(esc).join(', ')}. Check the MU3D codebook and edit the pattern in <a href="#/code?file=configs/${esc(S.cfg)}">the config</a>.`) : d.files.length ? banner('good', 'Every file name parses into speaker, race, sex, valence and veracity.') : ''}
        <p class="small faint">MU3D names look like <code>BF001_1PT</code>: race (B/W), sex (F/M), target number, video number, valence (P/N), veracity (T = truth, L = lie).</p></div>
    </div>
    <div class="card" style="margin-top:16px"><div class="card-head"><h2>Files</h2><div class="spacer"></div><input type="text" id="fq" placeholder="Filter…"></div><div id="ftab"></div></div>`;
  const ofOpts = () => {
    const m = $('#ofm').value;
    $('#ofOpts').innerHTML = m === 'docker' ? `<div class="grid g2"><label class="field">Docker image<input type="text" id="ofImg" value="${esc(s.docker_image || '')}"></label>
      <label class="field">Docker platform<input type="text" id="ofPlat" value="${esc(s.docker_platform || '')}" placeholder="linux/amd64"></label></div>`
      : m === 'local' ? `<label class="field">Path to FeatureExtraction(.exe)<input type="text" id="ofBin" value="${esc(s.openface_binary || '')}"></label>`
        : `<label class="field">Folder of precomputed &lt;clip_id&gt;.csv files<input type="text" id="ofPre" value="${esc(s.precomputed_dir || '')}"></label>`;
  };
  ofOpts();
  $('#ofm').onchange = ofOpts;
  const renderFiles = () => {
    const q = $('#fq').value.toLowerCase();
    const rows = d.files.filter((f) => !q || f.name.toLowerCase().includes(q));
    $('#ftab').innerHTML = table([{ label: 'File', key: 'name' }, { label: 'Speaker', key: 'speaker_id' }, { label: 'Race', key: 'race' }, { label: 'Sex', key: 'sex' },
      { label: 'Valence', key: 'valence' }, { label: 'Veracity', render: (r) => (r.parsed ? labelPill(r.label) : '<span class="pill warn">not parsed</span>') }, { label: 'MB', key: 'size_mb', num: 1 }], rows, { empty: 'No video files in this folder yet.' });
  };
  renderFiles();
  $('#fq').oninput = renderFiles;
  $('#saveRoot').onclick = async () => {
    try { await api('config/set', { method: 'POST', body: { 'dataset.root': $('#root').value.trim() } }); toast('Folder saved'); route(); } catch (e) { toast(e.message, true); }
  };
  $('#saveSet').onclick = async () => {
    const body = { 'dataset.download_date': $('#dl').value || null, 'openface.mode': $('#ofm').value,
      'tool_versions.openface': $('#tvOf').value, 'tool_versions.opensmile_python': $('#tvOs').value };
    if ($('#ofImg')) body['openface.docker_image'] = $('#ofImg').value;
    if ($('#ofPlat')) body['openface.docker_platform'] = $('#ofPlat').value || null;
    if ($('#ofBin')) body['openface.binary'] = $('#ofBin').value;
    if ($('#ofPre')) body['openface.precomputed_dir'] = $('#ofPre').value || null;
    try { await api('config/set', { method: 'POST', body }); toast('Settings saved'); route(); } catch (e) { toast(e.message, true); }
  };
  const drop = $('#drop'), fin = $('#fileIn');
  drop.onclick = () => fin.click();
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add('over'); };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove('over'); upload([...e.dataTransfer.files]); };
  fin.onchange = () => upload([...fin.files]);
  function upload(files) {
    if (!files.length) return;
    const fd = new FormData();
    files.forEach((f) => fd.append('files', f));
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `/api/data/upload?cfg=${encodeURIComponent(S.cfg)}`);
    $('#upProg').innerHTML = '<div class="progress"><i style="width:0%"></i></div><div class="small faint" id="upTxt"></div>';
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) { $('#upProg i').style.width = `${(e.loaded / e.total) * 100}%`; $('#upTxt').textContent = `${(e.loaded / 1e6).toFixed(0)} / ${(e.total / 1e6).toFixed(0)} MB`; } };
    xhr.onload = () => { if (xhr.status < 300) { toast(`${files.length} file(s) copied`); route(); } else toast(`Upload failed: ${xhr.responseText}`, true); };
    xhr.send(fd);
  }
};

/* ================================================================== PIPELINE */
const STAGES = [
  { id: 's1', step: 's1', label: 'S1 · Manifest + checksums', need: [] },
  { id: 's2', step: 's2', label: 'S2 · File metadata (ffprobe)', need: [] },
  { id: 's3', step: 's3', label: 'S3 · Audio to WAV', need: ['acoustic'] },
  { id: 's4', step: 's4', label: 'S4 · OpenFace action units', need: ['au'] },
  { id: 's5', step: 's5', label: 'S5 · eGeMAPS acoustic features', need: ['acoustic'] },
  { id: 's6d', step: 's6', args: { mode: 'describe' }, label: 'S6 · Screening: describe (label-blind)', need: ['au'] },
  { id: 's6a', step: 's6', args: { mode: 'apply' }, label: 'S6 · Screening: apply rules', need: ['au', 'acoustic'] },
  { id: 's6v', step: 's6', args: { mode: 'visual' }, label: 'S6 · Visual-check sample', need: ['au', 'acoustic'] },
  { id: 's6b', step: 's6b', label: 'S6b · Assemble features', need: ['au', 'acoustic'] },
  { id: 's7', step: 's7', label: 'S7 · Speaker-grouped 5×2 splits', need: [], model: 1 },
  { id: 's8', step: 's8', label: 'S8 · Hyperparameter tuning (longest)', need: [], model: 1, cond: 1 },
  { id: 's9', step: 's9', label: 'S9 · Train + test, Phase 1 report', need: [], model: 1, cond: 1 },
  { id: 's10', step: 's10', label: 'S10 · Gate A record (freeze)', need: [], model: 1 },
];
const PRESETS = {
  extract: ['s1', 's2', 's3', 's4', 's5'], screen: ['s6d'], apply: ['s6a', 's6v', 's6b'], models: ['s7', 's8', 's9'], all: ['s1', 's2', 's3', 's4', 's5', 's6d', 's6a', 's6v', 's6b', 's7', 's8', 's9'],
};
VIEWS.pipeline = async (v) => {
  const [o, cfgs] = await Promise.all([api('overview'), api('configs', { noCfg: true })]);
  const cinfo = cfgs.find((c) => c.file === S.cfg) || {};
  const st = S.pipe || (S.pipe = { au: true, acoustic: true, conds: [...CONDS], stages: new Set(PRESETS.extract), overwrite: false });
  const done = (k) => o.steps[k] && o.steps[k].done;
  const stageDone = { s1: done('s1'), s2: done('s2'), s3: done('s3'), s4: done('s4'), s5: done('s5'), s6d: done('s6_describe'), s6a: done('s6_apply'), s6v: done('s6_visual'), s6b: done('s6b'), s7: done('s7'), s8: done('s8'), s9: done('s9'), s10: done('s10') };
  v.innerHTML = `
    <div class="page-head"><div class="grow"><h1>Run pipeline</h1><div class="muted">Choose the pipelines, the model conditions and the steps, then run. Every run calls <code>run.py</code>, so the same commands work from a terminal.</div></div></div>
    ${cinfo.classification === false ? banner('warn', `<b>${esc(cinfo.dataset)} is a pilot corpus:</b> only S1–S6 are allowed (no classification), as Assignment 8 requires.`) : ''}
    ${o.s6 === null && false ? '' : ''}
    <div class="grid g2">
      <div class="pipe-card ${st.au ? 'on' : ''}" data-p="au"><div class="tick">${st.au ? ICON.check : ''}</div><h3><span class="cond-swatch" style="background:var(--c-au)"></span>AU pipeline</h3>
        <div class="muted small">OpenFace 2.x: 17 facial action-unit intensities per frame (S4), tracking-quality screening (S6), AU-only CNN.</div></div>
      <div class="pipe-card ${st.acoustic ? 'on' : ''}" data-p="acoustic"><div class="tick">${st.acoustic ? ICON.check : ''}</div><h3><span class="cond-swatch" style="background:var(--c-audio)"></span>Acoustic pipeline</h3>
        <div class="muted small">ffmpeg WAV (S3) and openSMILE eGeMAPSv02: 25 low-level descriptors on the 30 fps grid (S5), audio-only CNN.</div></div>
    </div>
    <div class="grid g-side" style="margin-top:16px">
      <div class="stack">
        <div class="card"><div class="card-head"><h2>Steps</h2><div class="spacer"></div>
          <div class="seg" id="presets"><button data-k="extract">Extraction</button><button data-k="screen">Screening</button><button data-k="apply">Apply + assemble</button><button data-k="models">Models</button><button data-k="all">Everything</button></div></div>
          <div class="stage-list" id="stages"></div>
          <label class="check small"><input type="checkbox" id="ow" ${st.overwrite ? 'checked' : ''}> Redo clips that already have output (S3–S5). Otherwise finished clips are skipped, so an interrupted run simply continues.</label>
          <div id="warn"></div>
          <div class="row end" style="margin-top:8px"><button class="btn primary" id="runBtn">${ICON.play} Run selected steps</button></div>
        </div>
        <div id="jobArea"></div>
      </div>
      <div class="stack">
        <div class="card"><h2>Model conditions</h2><p class="small muted">Used by S8 and S9. Phase 1 in Assignment 8 runs all four; a subset is useful for quick checks, and the report says so.</p>
          <div id="condList"></div></div>
        <div class="card"><h2>Before S6 apply</h2><p class="small muted">Choose c and g label-blind in <a href="#/screening">Screening</a> after "describe". Current: c = <b>${o.s6 ? o.s6.c : '–'}</b>, g = <b>${o.s6 ? o.s6.g : '–'}</b>.</p>
          <h2 style="margin-top:14px">Time</h2><p class="small muted">S4 (OpenFace) and S8 (tuning) are the slow steps. On Apple Silicon, Docker emulates the Intel OpenFace image, which is slower. S8 can be parallelised from a terminal: <code>python run.py --config configs/${esc(S.cfg)} s8 --run 0</code> … <code>--run 9</code>.</p></div>
      </div>
    </div>`;
  const draw = () => {
    $$('.pipe-card', v).forEach((el) => { const on = st[el.dataset.p]; el.classList.toggle('on', on); el.querySelector('.tick').innerHTML = on ? ICON.check : ''; });
    $('#stages').innerHTML = STAGES.map((s) => {
      const avail = s.need.every((n) => st[n]) && !(s.model && cinfo.classification === false);
      return `<label class="check" style="${avail ? '' : 'opacity:.45'}"><input type="checkbox" data-s="${s.id}" ${st.stages.has(s.id) && avail ? 'checked' : ''} ${avail ? '' : 'disabled'}>
        <span>${s.label} ${stageDone[s.id] ? '<span class="pill good" style="font-size:11px">done</span>' : ''}</span></label>`;
    }).join('');
    $$('#stages input').forEach((i) => i.onchange = () => { i.checked ? st.stages.add(i.dataset.s) : st.stages.delete(i.dataset.s); warn(); });
    const condAvail = { au_only: st.au, audio_only: st.acoustic, late_fusion: st.au && st.acoustic, early_zero: st.au && st.acoustic };
    st.conds = st.conds.filter((c) => condAvail[c]);
    $('#condList').innerHTML = CONDS.map((c) => `<label class="check" style="${condAvail[c] ? '' : 'opacity:.45'}"><input type="checkbox" data-c="${c}" ${st.conds.includes(c) ? 'checked' : ''} ${condAvail[c] ? '' : 'disabled'}>
      <span><span class="cond-swatch" style="background:${colorOf(c)}"></span>${COND[c].label}<br><span class="faint small">${{ au_only: '17 AU series', audio_only: '25 eGeMAPS series', late_fusion: 'mean of the two unimodal probabilities (trains both)', early_zero: 'AU + acoustic side by side, no shift (Phase 2 Baseline 1)' }[c]}</span></span></label>`).join('');
    $$('#condList input').forEach((i) => i.onchange = () => { const c = i.dataset.c; st.conds = i.checked ? [...new Set([...st.conds, c])] : st.conds.filter((x) => x !== c); warn(); });
    warn();
  };
  const warn = () => {
    const w = [];
    if (!(st.au && st.acoustic) && [...st.stages].some((s) => ['s6a', 's6v', 's6b'].includes(s))) w.push('S6 apply and S6b combine both feature streams, as in the protocol.');
    if (!(st.au && st.acoustic)) w.push(`Only the ${st.au ? 'AU' : 'acoustic'} pipeline is selected. Screening (S6 apply) and feature assembly (S6b) still use both streams, so run the other extraction once, or reuse earlier outputs.`);
    if (!st.conds.length && [...st.stages].some((s) => ['s8', 's9'].includes(s))) w.push('Choose at least one model condition.');
    if (st.conds.length && st.conds.length < 4 && [...st.stages].some((s) => s === 's9')) w.push('A subset of conditions: the sensitivity statement needs both early and late fusion and is skipped otherwise.');
    if (st.stages.has('s6a') && (!o.s6 && !done('s6_describe'))) w.push('Run "describe" and choose c and g before "apply".');
    $('#warn').innerHTML = w.length ? banner('warn', w.map(esc).join('<br>')) : '';
  };
  $$('.pipe-card', v).forEach((el) => el.onclick = () => { st[el.dataset.p] = !st[el.dataset.p]; if (!st.au && !st.acoustic) st[el.dataset.p] = true; if (st.au && st.acoustic) st.conds = [...CONDS]; draw(); });
  $$('#presets button').forEach((b) => b.onclick = () => { st.stages = new Set(PRESETS[b.dataset.k]); $$('#presets button').forEach((x) => x.classList.toggle('on', x === b)); draw(); });
  $('#ow').onchange = (e) => { st.overwrite = e.target.checked; };
  draw();
  $('#runBtn').onclick = async () => {
    const chosen = STAGES.filter((s) => st.stages.has(s.id) && s.need.every((n) => st[n]) && !(s.model && cinfo.classification === false));
    if (!chosen.length) return toast('Choose at least one step', true);
    if (chosen.some((s) => s.id === 's10') && !confirm('S10 freezes the analysis plan (Gate A). After it, c, g and the Phase 2 settings must not change. Continue?')) return;
    const steps = chosen.map((s) => {
      const args = { ...(s.args || {}) };
      if (st.overwrite && ['s3', 's4', 's5'].includes(s.step)) args.overwrite = true;
      if (s.cond && st.conds.length < 4) args.conditions = st.conds.join(',');
      return { step: s.step, args };
    });
    const pipes = [st.au && 'AU', st.acoustic && 'acoustic'].filter(Boolean).join(' + ');
    try {
      const j = await startJob(steps, `${pipes} · ${chosen.map((s) => s.id.toUpperCase()).join(', ')}`);
      pollJob();
      jobPanel($('#jobArea'), j.id, (jj) => toast(`Run ${jj.status}`, jj.status !== 'ok'));
    } catch (e) { toast(e.message, true); }
  };
  if (S.job) jobPanel($('#jobArea'), S.job.id);
};

/* ================================================================== RUN HISTORY */
VIEWS.runs = async (v, p) => {
  const list = await api('jobs', { noCfg: true });
  v.innerHTML = `<div class="page-head"><div class="grow"><h1>Run history</h1><div class="muted">Every run started from the dashboard, with its log, exact commands, config hash and code fingerprint. Select two runs to compare them.</div></div>
    <button class="btn" id="cmpBtn" disabled>Compare selected</button></div>
    <div class="card">${table([
    { label: '', render: (r) => `<input type="checkbox" class="pick" data-id="${r.id}" onclick="event.stopPropagation()">` },
    { label: 'Started', render: (r) => when(r.created) }, { label: 'Run', render: (r) => esc(r.label) }, { label: 'Config', key: 'config' },
    { label: 'Status', render: (r) => `<span class="pill ${r.status === 'ok' ? 'good' : r.status === 'running' ? 'info' : r.status === 'failed' ? 'bad' : 'warn'}">${r.status}</span>` },
    { label: 'Duration', render: (r) => dur(r.created, r.finished) }, { label: 'Code', render: (r) => `<code>${esc(r.code_fingerprint)}</code>` },
    { label: 'Config SHA', render: (r) => `<code>${esc((r.config_sha256 || '').slice(0, 10))}</code>` }], list, { empty: 'No runs yet.', onRow: 1, maxh: 420 })}</div>
    <div id="detail" style="margin-top:16px"></div>`;
  bindRows(v, list, (r) => { location.hash = `#/runs?id=${r.id}`; });
  const picks = () => $$('.pick:checked').map((x) => x.dataset.id);
  $$('.pick').forEach((x) => x.onchange = () => { $('#cmpBtn').disabled = picks().length !== 2; });
  $('#cmpBtn').onclick = () => {
    const [a, b] = picks().map((id) => list.find((j) => j.id === id));
    const row = (k, f) => `<tr><td>${k}</td><td>${f(a)}</td><td>${f(b)}</td><td>${f(a) === f(b) ? '<span class="pill good">same</span>' : '<span class="pill warn">differs</span>'}</td></tr>`;
    modal(`<h2>Compare runs</h2><div class="table-wrap"><table><thead><tr><th></th><th>${esc(a.label)}</th><th>${esc(b.label)}</th><th></th></tr></thead><tbody>
      ${row('Started', (j) => when(j.created))}${row('Config', (j) => esc(j.config))}${row('Config SHA-256', (j) => `<code>${esc(j.config_sha256.slice(0, 16))}</code>`)}
      ${row('Code fingerprint', (j) => `<code>${esc(j.code_fingerprint)}</code>`)}${row('Steps', (j) => j.steps.map((s) => esc(s.label)).join('<br>'))}${row('Status', (j) => j.status)}</tbody></table></div>
      <p class="small faint" style="margin-top:10px">Different config or code fingerprints mean the two runs did not use identical settings or pipeline code.</p><div class="row end"><button class="btn" onclick="this.closest('.modal-back').remove()">Close</button></div>`);
  };
  if (p.id) {
    const j = list.find((x) => x.id === p.id);
    if (j) {
      $('#detail').innerHTML = `<div id="jp"></div><div class="card" style="margin-top:16px"><h3>Commands</h3>${j.steps.map((s) => `<pre class="mono small" style="white-space:pre-wrap;margin:0 0 6px">${esc(s.command)}</pre>`).join('')}</div>`;
      jobPanel($('#jp'), j.id);
    }
  }
};

/* ------------------------------------------------------------------ boot */
window.addEventListener('hashchange', route);
document.addEventListener('DOMContentLoaded', async function boot() {
  chartDefaults();
  themeToggle();
  try { await loadConfigs(); } catch (e) { $('#view').innerHTML = banner('bad', `Could not reach the dashboard server: ${esc(e.message)}`); return; }
  pollJob();
  setInterval(pollJob, 3000);
  route();
});
