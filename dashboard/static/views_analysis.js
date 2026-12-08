/* Phase 1 dashboard – screening, results, subgroups, speakers. */
'use strict';

/* simple histogram */
function hist(values, bins, lo, hi) {
  const w = (hi - lo) / bins, counts = new Array(bins).fill(0);
  values.forEach((v) => { if (v === null || v === undefined) return; let i = Math.floor((v - lo) / w); i = Math.max(0, Math.min(bins - 1, i)); counts[i]++; });
  return { labels: counts.map((_, i) => (lo + w * (i + 0.5)).toFixed(2)), counts };
}
/* error-bar plugin for bar charts: dataset.errors = [sd,...] */
const ErrorBars = {
  id: 'errorBars',
  afterDatasetsDraw(chart) {
    const { ctx } = chart;
    chart.data.datasets.forEach((ds, di) => {
      if (!ds.errors) return;
      const meta = chart.getDatasetMeta(di);
      if (meta.hidden) return;
      meta.data.forEach((bar, i) => {
        const sd = ds.errors[i], m = ds.data[i];
        if (sd === null || sd === undefined || m === null) return;
        const y = chart.scales.y;
        const top = y.getPixelForValue(m + sd), bot = y.getPixelForValue(m - sd);
        ctx.save(); ctx.strokeStyle = cssVar('--text-2'); ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(bar.x, top); ctx.lineTo(bar.x, bot);
        ctx.moveTo(bar.x - 4, top); ctx.lineTo(bar.x + 4, top); ctx.moveTo(bar.x - 4, bot); ctx.lineTo(bar.x + 4, bot); ctx.stroke(); ctx.restore();
      });
    });
  },
};

/* ================================================================== SCREENING */
VIEWS.screening = async (v) => {
  const d = await api('screening');
  const tt = d.threshold_table;
  const cs = [...new Set(tt.map((r) => r.c))], gs = [...new Set(tt.map((r) => r.g))];
  let selC = d.c, selG = d.g;
  const sum = d.summary;
  v.innerHTML = `
    <div class="page-head"><div class="grow"><h1>Quality screening (S6)</h1><div class="muted">Choose the OpenFace confidence threshold <b>c</b> and the interpolation gap <b>g</b> from the label-blind tracking distributions, then apply the exclusion rules.</div></div></div>
    ${!tt.length ? banner('info', 'Run <b>S4</b> and <b>S6 · describe</b> first (<a href="#/pipeline">Run pipeline</a>). This page then shows the distributions you need to choose c and g.') : banner('info', 'This step is <b>label-blind</b>: the tables and plots above the line never use the veracity labels. Write one sentence in your analysis plan explaining your choice.')}
    ${tt.length ? `<div class="grid g-side">
      <div class="card"><div class="card-head"><h2>Clips excluded by the 10% rule</h2><div class="spacer"></div><span class="faint small">click a cell to choose c and g</span></div>
        <div class="table-wrap heat" style="max-height:none"><table><thead><tr><th>c \\ g</th>${gs.map((g) => `<th class="num">g = ${g}</th>`).join('')}</tr></thead><tbody>
        ${cs.map((c) => `<tr><th>c = ${c}</th>${gs.map((g) => { const r = tt.find((x) => x.c === c && x.g === g); const a = Math.min(1, r.clips_excluded_pct / 40);
    return `<td class="cell ${c === selC && g === selG ? 'sel' : ''}" data-c="${c}" data-g="${g}" title="${r.clips_excluded_at_10pct} clips · mean remaining failed ${r.mean_remaining_failed_pct}%" style="background:color-mix(in srgb, var(--accent) ${(a * 70).toFixed(0)}%, var(--surface));color:${a > 0.55 ? '#fff' : 'var(--text)'}">${r.clips_excluded_pct}%<div class="small" style="font-weight:400;opacity:.8">${r.clips_excluded_at_10pct}</div></td>`; }).join('')}</tr>`).join('')}
        </tbody></table></div>
        <p class="small faint" style="margin-top:8px">Cell = % of clips (and count) whose remaining failed frames exceed ${pct(d.max_failed_fraction)} after gaps ≤ g frames are interpolated, with failed = success 0 or confidence &lt; c.</p></div>
      <div class="card"><h2>Your choice</h2>
        <div class="grid g2"><label class="field">c (confidence)<input type="number" step="0.01" id="cIn" value="${selC ?? ''}"></label><label class="field">g (frames)<input type="number" step="1" id="gIn" value="${selG ?? ''}"></label></div>
        <div id="choice" class="small"></div>
        <div class="row" style="margin-top:10px"><button class="btn primary" id="saveCg">Save c and g to config</button></div>
        <p class="small faint" style="margin-top:10px">A defensible rule: the c where the confidence distribution separates tracked from lost frames, and the shortest g that bridges blinks and brief occlusions without bridging real tracking losses.</p>
        <h3 style="margin-top:14px">R3 recording offset</h3><p class="small">${d.sync_method === 'syncnet' ? '<span class="pill good">SyncNet applied</span>' : '<span class="pill warn">not applied</span> logged as a protocol deviation. See the run guide for <code>tools/run_syncnet.py</code>.'}</p></div>
    </div>
    <div class="grid g3" style="margin-top:16px">
      <div class="card"><h3>Per-clip mean confidence</h3><div class="chart-box"><canvas id="hConf"></canvas></div></div>
      <div class="card"><h3>Per-clip tracking success rate</h3><div class="chart-box"><canvas id="hSucc"></canvas></div></div>
      <div class="card"><h3>Length of runs of failed frames</h3><div class="chart-box"><canvas id="hGap"></canvas></div></div>
    </div>` : ''}
    <h2 style="margin:26px 0 12px">After applying the rules <span class="faint small" style="font-weight:400">(labels used only to count)</span></h2>
    ${sum ? `<div class="grid g4">
      <div class="card stat"><div class="label">Clips</div><div class="value">${sum.n_clips}</div><div class="sub">c = ${sum.c}, g = ${sum.g}</div></div>
      <div class="card stat"><div class="label">Excluded</div><div class="value">${sum.n_excluded}</div><div class="sub">${pct(sum.n_excluded / sum.n_clips, 1)}</div></div>
      <div class="card stat"><div class="label">Retained</div><div class="value">${sum.n_retained}</div><div class="sub">${sum.n_speakers_retained} speakers</div></div>
      <div class="card stat"><div class="label">Speakers lost entirely</div><div class="value">${sum.n_speakers_lost}</div><div class="sub">${(sum.deviations || []).length} deviation(s) logged</div></div></div>
    ${(sum.deviations || []).map((x) => banner('warn', esc(x))).join('')}
    <div class="grid g2" style="margin-top:16px">
      <div class="card"><h3>Exclusions by class</h3>${table(Object.keys(d.by_class[0] || {}).map((k) => ({ label: k, key: k, num: k !== 'class' })), d.by_class)}
        <p class="small faint" style="margin-top:8px">Report whether exclusions fall unevenly on lies or truths: an imbalance could bias the comparison.</p></div>
      <div class="card"><h3>Excluded clips</h3>${table([{ label: 'Clip', key: 'clip_id' }, { label: 'Speaker', key: 'speaker_id' }, { label: 'Failed after interp.', num: 1, render: (r) => pct(r.failed_frac_after_interp, 1) }, { label: 'Rules failed', render: (r) => esc(r.reasons) }],
      d.by_clip.filter((r) => r.excluded), { empty: 'No clip was excluded.', maxh: 300, onRow: 1 })}</div></div>` : `<div class="card">${empty('Not applied yet. Save c and g, then run <b>S6 · apply</b>.', 'filter')}</div>`}
    <div class="card" style="margin-top:16px"><div class="card-head"><h2>Visual tracking check</h2><div class="spacer"></div>${d.visual.length ? '<button class="btn primary sm" id="saveVis">Save answers</button>' : ''}</div>
      ${d.visual.length ? `<p class="small muted">For each sampled clip, open it in the frame viewer and confirm that the landmarks follow the target speaker. The answers are written back to <code>visual_check_sample.csv</code>.</p>
      ${table([{ label: 'Clip', render: (r) => `<a href="#/viewer?clip=${encodeURIComponent(r.clip_id)}">${esc(r.clip_id)}</a>` }, { label: 'Speaker', key: 'speaker_id' },
      { label: 'Tracking follows target speaker?', render: (r) => { const k = Object.keys(r).find((x) => x.startsWith('tracking_follows')); return `<select data-vc="${esc(r.clip_id)}"><option></option>${['yes', 'no'].map((o) => `<option ${r[k] === o ? 'selected' : ''}>${o}</option>`).join('')}</select>`; } },
      { label: 'Notes', render: (r) => `<input type="text" data-vn="${esc(r.clip_id)}" value="${esc(r.notes)}" style="width:260px">` }], d.visual, { maxh: 520 })}` : empty('Run <b>S6 · visual</b> to draw the seeded sample of clips.', 'face')}</div>`;
  if (tt.length) {
    const showChoice = () => {
      const r = tt.find((x) => x.c === +$('#cIn').value && x.g === +$('#gIn').value);
      $('#choice').innerHTML = r ? `With c = ${r.c} and g = ${r.g}: <b>${r.clips_excluded_at_10pct}</b> clips excluded (${r.clips_excluded_pct}%), mean failed frames ${r.mean_failed_frames_pct}% before and ${r.mean_remaining_failed_pct}% after interpolation.` : '<span class="faint">This combination is not in the candidate table.</span>';
    };
    showChoice();
    $('#cIn').oninput = showChoice; $('#gIn').oninput = showChoice;
    $$('.heat td.cell').forEach((td) => td.onclick = () => { $$('.heat td.cell').forEach((x) => x.classList.remove('sel')); td.classList.add('sel'); $('#cIn').value = td.dataset.c; $('#gIn').value = td.dataset.g; showChoice(); });
    $('#saveCg').onclick = async () => {
      try { await api('config/set', { method: 'POST', body: { 'screening.confidence_threshold': +$('#cIn').value, 'screening.max_interp_gap': parseInt($('#gIn').value, 10) } }); toast('c and g saved. Now run S6 · apply.'); route(); } catch (e) { toast(e.message, true); }
    };
    const hc = hist(d.quality.map((q) => q.conf_mean), 25, 0, 1), hs = hist(d.quality.map((q) => q.success_rate), 25, 0, 1);
    const bar = (id, h, color, xl) => chart($(id), { type: 'bar', data: { labels: h.labels, datasets: [{ data: h.counts, backgroundColor: color, borderRadius: 3, barPercentage: 0.95, categoryPercentage: 1 }] },
      options: { plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: xl }, ticks: { maxTicksLimit: 6 }, grid: { display: false } }, y: { title: { display: true, text: 'clips' }, ticks: { precision: 0 } } } } });
    bar('#hConf', hc, cssVar('--c-au'), 'confidence');
    bar('#hSucc', hs, cssVar('--c-au'), 'share of frames with success = 1');
    if (d.gap_hist) {
      const pal = ['--c-au', '--c-audio', '--c-late', '--c-early'];
      const series = d.gap_hist.series.filter((s, i, a) => a.length <= 4 || [0, Math.floor(a.length / 3), Math.floor((2 * a.length) / 3), a.length - 1].includes(i));
      chart($('#hGap'), { type: 'line', data: { labels: d.gap_hist.labels, datasets: series.map((s, i) => ({ label: `c = ${s.c}`, data: s.counts, borderColor: cssVar(pal[i % 4]), backgroundColor: cssVar(pal[i % 4]), borderWidth: 2, pointRadius: 3, tension: 0.2 })) },
        options: { plugins: { legend: { position: 'bottom' } }, scales: { x: { title: { display: true, text: 'gap length (frames)' }, grid: { display: false } }, y: { title: { display: true, text: 'gaps' }, ticks: { precision: 0 } } } } });
    }
  }
  const sv = $('#saveVis');
  if (sv) sv.onclick = async () => {
    const answers = d.visual.map((r) => ({ clip_id: r.clip_id, answer: $(`select[data-vc="${CSS.escape(r.clip_id)}"]`).value, notes: $(`input[data-vn="${CSS.escape(r.clip_id)}"]`).value }));
    try { await api('screening/visual', { method: 'POST', body: { answers } }); toast('Answers saved'); } catch (e) { toast(e.message, true); }
  };
};

/* ================================================================== RESULTS */
VIEWS.results = async (v) => {
  const r = await api('results');
  if (!r.available) { v.innerHTML = `<div class="page-head"><div class="grow"><h1>Results</h1></div></div><div class="card">${empty('No Phase 1 results yet. Run <b>S7 → S8 → S9</b> in <a href="#/pipeline">Run pipeline</a>.', 'chart')}</div>`; return; }
  const conds = r.conditions;
  const f = S.resFilter || (S.resFilter = { cond: conds.includes('early_zero') ? 'early_zero' : conds[0], actual: 'all', outcome: 'all', group: 'all', q: '' });
  if (!conds.includes(f.cond)) f.cond = conds[0];
  const groups = [...new Set(r.clips.map((c) => `${c.race} ${String(c.sex).toLowerCase()}`))].sort();
  v.innerHTML = `
    <div class="page-head"><div class="grow"><h1>Results</h1><div class="muted">Out-of-sample predictions from the ten speaker-grouped test halves (5×2cv). Every clip is predicted by models that never saw its speaker. Descriptive only: Phase 1 tests no hypothesis.</div></div>
      <a class="btn" href="#/export">${ICON.download} Export for thesis</a></div>
    ${S.cfg === 'synthetic.yaml' ? banner('bad', '<b>Synthetic data:</b> the numbers below only show that the pipeline runs.') : ''}
    <div class="grid g4">${conds.map((c) => { const d = r.descriptives.find((x) => x.condition === c) || {};
    return `<div class="card stat" style="border-top:3px solid ${colorOf(c)}"><div class="label">${COND[c].label}</div><div class="value">${fmt(d.mcc_mean)}</div>
      <div class="sub">MCC ± ${fmt(d.mcc_sd)} · BA ${fmt(d.balanced_accuracy_mean)} · AUC ${fmt(d.auc_mean)}${d.n_degenerate_runs ? ` · <span style="color:var(--warn)">${d.n_degenerate_runs} degenerate</span>` : ''}</div></div>`; }).join('')}</div>
    <div class="grid g-side" style="margin-top:16px">
      <div class="card"><div class="card-head"><h2>MCC per run</h2><div class="spacer"></div><span class="faint small">dots = the ten test halves · bar = mean ± SD</span></div><div class="chart-box tall"><canvas id="mccRun"></canvas></div></div>
      <div class="card"><h2>Reading these numbers</h2><p class="small muted">MCC runs from −1 to +1, and 0 is chance. Human raters were near chance on MU3D (about .52 accuracy), so low values are plausible and are not a pipeline fault. F1 treats "lie" as positive and can look acceptable when MCC is near 0, which is why MCC is the decision metric.</p>
        ${r.sensitivity ? `<h3 style="margin-top:12px">Sensitivity statement</h3><p class="small">The smallest mean ΔMCC the combined 5×2cv F test (α = ${r.sensitivity.alpha}) could detect, given the observed run-to-run variability: <b>${fmt(r.sensitivity.delta_min)}</b>. This is a property of the design, not a finding.</p>` : ''}
        ${r.timing ? `<h3 style="margin-top:12px">Timing</h3><dl class="kv small">${Object.entries(r.timing).map(([k, x]) => `<dt>${esc(k.replace(/_/g, ' '))}</dt><dd>${esc(x)}</dd>`).join('')}</dl>` : ''}</div>
    </div>
    <div class="card" style="margin-top:16px"><div class="card-head"><h2>Pooled confusion matrices</h2><div class="spacer"></div><span class="faint small">sum over the ten runs · deceptive = positive</span></div>
      <div class="grid g4">${conds.map((c) => { const p = r.pooled.find((x) => x.condition === c); if (!p) return ''; const tot = p.tp + p.fp + p.tn + p.fn; const cell = (n, good) => `<div class="cell" style="background:color-mix(in srgb, ${good ? 'var(--good)' : 'var(--bad)'} ${Math.round((n / tot) * 90 + 6)}%, var(--surface));color:${n / tot > 0.3 ? '#fff' : 'var(--text)'}">${n}</div>`;
    return `<div><div class="small" style="font-weight:600;margin-bottom:6px"><span class="cond-swatch" style="background:${colorOf(c)}"></span>${COND[c].label}</div>
      <div class="cm"><div></div><div class="lab">pred. truth</div><div class="lab">pred. lie</div><div class="lab">actual truth</div>${cell(p.tn, 1)}${cell(p.fp, 0)}<div class="lab">actual lie</div>${cell(p.fn, 0)}${cell(p.tp, 1)}</div></div>`; }).join('')}</div></div>
    <div class="card" style="margin-top:16px"><div class="card-head"><h2>Actual vs predicted, per clip</h2><div class="spacer"></div><span class="faint small" id="accLine"></span></div>
      <div class="row" style="margin-bottom:12px">
        <div class="seg" id="condSeg">${conds.map((c) => `<button data-c="${c}" class="${f.cond === c ? 'on' : ''}">${COND[c].label}</button>`).join('')}</div>
        <select id="fAct"><option value="all">All clips</option><option value="1">Actually deceptive</option><option value="0">Actually truthful</option></select>
        <select id="fOut"><option value="all">Right and wrong</option><option value="right">Predicted right</option><option value="wrong">Predicted wrong</option></select>
        <select id="fGrp"><option value="all">All speakers</option>${groups.map((g) => `<option>${esc(g)}</option>`).join('')}</select>
        <input type="text" id="fQ" placeholder="Clip or speaker…" value="${esc(f.q)}">
      </div>
      <div id="clipTab"></div>
      <p class="small faint" style="margin-top:8px">P(lie) = mean over the clip's test appearances (each clip is in the test half of 5 of the 10 runs). "Predicted" = majority of those 5 predictions. Click a row to open the clip in the frame viewer.</p></div>
    ${r.report_md ? `<div class="card" style="margin-top:16px"><h2>Phase 1 report (S9)</h2>${md(r.report_md)}</div>` : ''}`;
  $('#fAct').value = f.actual; $('#fOut').value = f.outcome; $('#fGrp').value = f.group;
  // MCC strip chart
  const ds = [];
  conds.forEach((c, i) => {
    const vals = r.metrics_by_run.filter((m) => m.condition === c).map((m) => m.mcc);
    ds.push({ type: 'scatter', label: COND[c].label, data: vals.map((y, k) => ({ x: i - 0.15 + (0.3 * k) / Math.max(1, vals.length - 1), y })), backgroundColor: colorOf(c), borderColor: cssVar('--surface'), borderWidth: 1.5, pointRadius: 5, pointHoverRadius: 7 });
  });
  const desc = conds.map((c) => r.descriptives.find((x) => x.condition === c) || {});
  ds.push({ type: 'scatter', label: 'mean ± SD', data: desc.map((d, i) => ({ x: i + 0.32, y: d.mcc_mean })), errors: desc.map((d) => d.mcc_sd), backgroundColor: cssVar('--text'), pointRadius: 4, pointStyle: 'rectRot' });
  chart($('#mccRun'), { type: 'scatter', data: { datasets: ds }, plugins: [{ id: 'sd', afterDatasetsDraw(ch) { const di = ch.data.datasets.length - 1, meta = ch.getDatasetMeta(di), y = ch.scales.y, ctx = ch.ctx; meta.data.forEach((pt, i) => { const m = desc[i].mcc_mean, s = desc[i].mcc_sd || 0; ctx.save(); ctx.strokeStyle = cssVar('--text'); ctx.lineWidth = 1.4; ctx.beginPath(); ctx.moveTo(pt.x, y.getPixelForValue(m - s)); ctx.lineTo(pt.x, y.getPixelForValue(m + s)); ctx.stroke(); ctx.restore(); }); } }],
    options: { plugins: { legend: { position: 'bottom', labels: { filter: (it) => it.text !== 'mean ± SD' } }, tooltip: { callbacks: { label: (c) => `${c.dataset.label}: MCC ${fmt(c.parsed.y)}` } } },
      scales: { x: { min: -0.6, max: conds.length - 0.4, ticks: { stepSize: 1, callback: (val) => (Number.isInteger(val) && conds[val] ? COND[conds[val]].label : '') }, grid: { display: false } }, y: { min: -1, max: 1, title: { display: true, text: 'MCC (test half)' }, grid: { color: (c) => (c.tick.value === 0 ? cssVar('--text-3') : cssVar('--border')) } } } } });
  const draw = () => {
    let rows = r.clips.filter((c) => c.condition === f.cond);
    if (f.actual !== 'all') rows = rows.filter((c) => String(c.label) === f.actual);
    if (f.outcome !== 'all') rows = rows.filter((c) => (c.majority_pred === c.label) === (f.outcome === 'right'));
    if (f.group !== 'all') rows = rows.filter((c) => `${c.race} ${String(c.sex).toLowerCase()}` === f.group);
    if (f.q) rows = rows.filter((c) => (c.clip_id + c.speaker_id).toLowerCase().includes(f.q.toLowerCase()));
    const right = rows.filter((c) => c.majority_pred === c.label).length;
    $('#accLine').textContent = `${rows.length} clips · ${right} predicted right (${rows.length ? pct(right / rows.length, 1) : '–'})`;
    $('#clipTab').innerHTML = table([
      { label: 'Clip', key: 'clip_id' }, { label: 'Speaker', key: 'speaker_id' }, { label: 'Group', render: (c) => `${esc(c.race)} ${esc(String(c.sex).toLowerCase())}` },
      { label: 'Actual', render: (c) => labelPill(c.label) }, { label: 'Predicted', render: (c) => labelPill(c.majority_pred) },
      { label: 'P(lie)', render: (c) => probCell(c.mean_prob) },
      { label: '', render: (c) => (c.majority_pred === c.label ? `<span class="pill good">${ICON.check.replace('<svg', '<svg width="12" height="12"')} right</span>` : `<span class="pill bad">${ICON.x.replace('<svg', '<svg width="12" height="12"')} wrong</span>`) },
      { label: 'Right in', num: 1, render: (c) => `${Math.round(c.share_correct * c.n_test_runs)} / ${c.n_test_runs} runs` }], rows, { onRow: 1, maxh: 520 });
    bindRows($('#clipTab'), rows, (c) => { location.hash = `#/viewer?clip=${encodeURIComponent(c.clip_id)}`; });
  };
  draw();
  $$('#condSeg button').forEach((b) => b.onclick = () => { f.cond = b.dataset.c; $$('#condSeg button').forEach((x) => x.classList.toggle('on', x === b)); draw(); });
  $('#fAct').onchange = (e) => { f.actual = e.target.value; draw(); };
  $('#fOut').onchange = (e) => { f.outcome = e.target.value; draw(); };
  $('#fGrp').onchange = (e) => { f.group = e.target.value; draw(); };
  $('#fQ').oninput = (e) => { f.q = e.target.value; draw(); };
};

/* ================================================================== SUBGROUPS */
VIEWS.fairness = async (v) => {
  const d = await api('fairness');
  if (!d.available) { v.innerHTML = `<div class="page-head"><div class="grow"><h1>Subgroups</h1></div></div><div class="card">${empty(esc(d.reason || 'Needs the S9 predictions.') + ' Run the models first.', 'scale')}</div>`; return; }
  const st = S.fair || (S.fair = { grouping: 'race_sex', metric: 'mcc' });
  const metrics = { mcc: 'MCC', accuracy: 'Accuracy', tpr_lie: 'Lies detected (TPR)', tnr_truth: 'Truths recognised (TNR)', share_pred_lie: 'Share predicted "lie"', auc: 'AUC' };
  v.innerHTML = `
    <div class="page-head"><div class="grow"><h1>Subgroups: speaker race and sex</h1><div class="muted">The same out-of-sample predictions as on the Results page, split by the speaker's race and sex from the MU3D file names.</div></div></div>
    ${banner('warn', esc(d.note))}
    <div class="card"><div class="card-head"><div class="seg" id="gSeg">${[['race', 'Race'], ['sex', 'Sex'], ['race_sex', 'Race × sex']].map(([k, l]) => `<button data-k="${k}" class="${st.grouping === k ? 'on' : ''}">${l}</button>`).join('')}</div>
      <div class="spacer"></div><select id="mSel">${Object.entries(metrics).map(([k, l]) => `<option value="${k}" ${st.metric === k ? 'selected' : ''}>${l}</option>`).join('')}</select></div>
      <div class="chart-box tall"><canvas id="fairChart"></canvas></div><div id="fairTab" style="margin-top:14px"></div></div>
    <div class="card" style="margin-top:16px"><h2>Screening exclusions per group</h2><div id="exTab"></div>
      <p class="small faint" style="margin-top:8px">If tracking fails more often for one group, the retained sample is no longer balanced across groups, which you would report as a limitation.</p></div>`;
  const draw = () => {
    S.charts.forEach((c) => c.destroy()); S.charts = [];
    const rows = d.summary.filter((x) => x.grouping === st.grouping);
    const groups = [...new Set(rows.map((x) => x.group))].sort();
    const conds = CONDS.filter((c) => rows.some((x) => x.condition === c));
    chart($('#fairChart'), { type: 'bar', data: { labels: groups, datasets: conds.map((c) => { const rr = groups.map((g) => rows.find((x) => x.group === g && x.condition === c) || {});
      return { label: COND[c].label, data: rr.map((x) => x[`${st.metric}_mean`]), errors: rr.map((x) => x[`${st.metric}_sd`]), backgroundColor: colorOf(c), borderRadius: 4, borderSkipped: 'start', borderColor: cssVar('--surface'), borderWidth: 1 }; }) },
      plugins: [ErrorBars], options: { animation: false, plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${fmt(c.parsed.y)} ± ${fmt(c.dataset.errors[c.dataIndex])}` } } },
        scales: { y: { title: { display: true, text: `${metrics[st.metric]} (mean ± SD over runs)` }, suggestedMin: st.metric === 'mcc' ? -0.5 : 0, suggestedMax: 1 }, x: { grid: { display: false } } } } });
    $('#fairTab').innerHTML = table([{ label: 'Group', key: 'group' }, { label: 'Condition', render: (x) => `<span class="cond-swatch" style="background:${colorOf(x.condition)}"></span>${COND[x.condition].label}` },
      { label: 'Speakers', key: 'n_speakers', num: 1 }, { label: 'Clips / run', num: 1, render: (x) => fmt(x.clips_per_run, 1) },
      { label: 'MCC', num: 1, render: (x) => pm(x.mcc_mean, x.mcc_sd) }, { label: 'Accuracy', num: 1, render: (x) => pm(x.accuracy_mean, x.accuracy_sd) },
      { label: 'TPR (lie)', num: 1, render: (x) => pm(x.tpr_lie_mean, x.tpr_lie_sd) }, { label: 'TNR (truth)', num: 1, render: (x) => pm(x.tnr_truth_mean, x.tnr_truth_sd) },
      { label: '% predicted lie', num: 1, render: (x) => pct(x.share_pred_lie_mean) }], rows.sort((a, b) => a.group.localeCompare(b.group) || CONDS.indexOf(a.condition) - CONDS.indexOf(b.condition)), { maxh: 420 });
    $('#exTab').innerHTML = table([{ label: 'Group', key: 'group' }, { label: 'Clips', key: 'clips', num: 1 }, { label: 'Excluded', key: 'excluded', num: 1 }, { label: 'Share', num: 1, render: (x) => pct(x.excluded / x.clips, 1) }],
      d.exclusions.filter((x) => x.grouping === st.grouping), { empty: 'S6 apply not run.' });
  };
  draw();
  $$('#gSeg button').forEach((b) => b.onclick = () => { st.grouping = b.dataset.k; $$('#gSeg button').forEach((x) => x.classList.toggle('on', x === b)); draw(); });
  $('#mSel').onchange = (e) => { st.metric = e.target.value; draw(); };
};

/* ================================================================== SPEAKERS */
VIEWS.speakers = async (v, p) => {
  const d = await api('speakers');
  if (!d.available) { v.innerHTML = `<div class="page-head"><div class="grow"><h1>Speakers</h1></div></div><div class="card">${empty('Run <b>S1</b> first.', 'users')}</div>`; return; }
  let sel = p.id || d.speakers[0].speaker_id;
  v.innerHTML = `<div class="page-head"><div class="grow"><h1>Speakers</h1><div class="muted">Each MU3D speaker recorded four clips (positive/negative valence × truth/lie). Pick a speaker to see tracking quality, screening and the out-of-sample predictions of each clip.</div></div>
    <input type="text" id="sq" placeholder="Filter speakers…"></div>
    <div class="grid g-side"><div class="card"><div class="spk-grid" id="spkGrid"></div></div><div id="spkDetail"></div></div>`;
  const grid = () => {
    const q = ($('#sq').value || '').toLowerCase();
    $('#spkGrid').innerHTML = d.speakers.filter((s) => !q || `${s.speaker_id} ${s.race} ${s.sex}`.toLowerCase().includes(q)).map((s) => `<div class="spk ${s.speaker_id === sel ? 'on' : ''}" data-id="${esc(s.speaker_id)}">
      <div class="row"><b>${esc(s.speaker_id)}</b><div style="flex:1"></div>${s.n_excluded ? `<span class="pill warn">${s.n_excluded} excl.</span>` : ''}</div>
      <div class="small muted">${esc(s.race)} · ${esc(s.sex)} · ${s.clips.length} clips</div>
      <div class="small faint">${s.mean_share_correct !== null && s.mean_share_correct !== undefined ? `right in ${pct(s.mean_share_correct)} of predictions` : 'no predictions yet'}</div></div>`).join('');
    $$('.spk').forEach((el) => el.onclick = () => { sel = el.dataset.id; grid(); detail(); });
  };
  const detail = () => {
    const s = d.speakers.find((x) => x.speaker_id === sel);
    if (!s) return;
    $('#spkDetail').innerHTML = `<div class="card"><h2>${esc(s.speaker_id)}</h2><p class="muted small">${esc(s.race)} · ${esc(s.sex)}</p>
      ${s.clips.map((c) => `<div style="border-top:1px solid var(--border);padding:12px 0">
        <div class="row"><b>${esc(c.clip_id)}</b>${labelPill(c.label)}<span class="pill">${c.valence === 'P' ? 'positive' : c.valence === 'N' ? 'negative' : esc(c.valence || '')} valence</span>
          ${c.excluded === true ? `<span class="pill warn" title="${esc(c.reasons)}">excluded</span>` : ''}</div>
        <div class="small faint" style="margin:4px 0 6px">tracking success ${pct(c.success_rate, 1)} · mean confidence ${fmt(c.mean_confidence, 2)}${c.voiced_proportion !== undefined && c.voiced_proportion !== null ? ` · voiced ${pct(c.voiced_proportion)}` : ''}${c.reasons ? ` · ${esc(c.reasons)}` : ''}</div>
        ${Object.keys(c.predictions).length ? `<div class="small" style="display:grid;grid-template-columns:auto 1fr auto;gap:4px 10px;align-items:center">${CONDS.filter((k) => c.predictions[k]).map((k) => { const pr = c.predictions[k]; return `<span><span class="cond-swatch" style="background:${colorOf(k)}"></span>${COND[k].label}</span>${probCell(pr.mean_prob)}<span>${pr.majority_pred === c.label ? '<span class="pill good">right</span>' : '<span class="pill bad">wrong</span>'}</span>`; }).join('')}</div>` : ''}
        <div class="row small" style="margin-top:6px"><a href="#/viewer?clip=${encodeURIComponent(c.clip_id)}">Frame viewer →</a><a href="#/transcripts?clip=${encodeURIComponent(c.clip_id)}">Transcript →</a></div></div>`).join('')}</div>`;
  };
  grid(); detail();
  $('#sq').oninput = grid;
};
