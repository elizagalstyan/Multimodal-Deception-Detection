/* Phase 1 dashboard – AU frame viewer, transcripts, single-video prediction. */
'use strict';

/* 68-point iBUG landmark groups */
const MESH = [[0, 16, false], [17, 21, false], [22, 26, false], [27, 30, false], [31, 35, false], [36, 41, true], [42, 47, true], [48, 59, true], [60, 67, true]];
/* facial region(s) of each AU, as landmark index groups (approximate FACS locations) */
const AU_REGIONS = {
  AU01: [[20, 21], [22, 23]], AU02: [[17, 18], [25, 26]], AU04: [[21, 22, 27]], AU05: [[37, 38], [43, 44]],
  AU06: [[1, 2, 41, 31], [15, 14, 46, 35]], AU07: [[40, 41], [46, 47]], AU09: [[28, 29, 31, 35]], AU10: [[50, 51, 52]],
  AU12: [[48], [54]], AU14: [[48, 4], [54, 12]], AU15: [[48, 59, 5], [54, 55, 11]], AU17: [[7, 8, 9, 57]],
  AU20: [[48, 3], [54, 13]], AU23: [[61, 62, 63, 65, 66, 67]], AU25: [[62, 66]], AU26: [[8, 57, 66]], AU45: [[36, 37, 38, 39, 40, 41], [42, 43, 44, 45, 46, 47]],
};
const LLD_LABELS = { 'F0semitoneFrom27.5Hz_sma3nz': 'Pitch F0 (semitones)', Loudness_sma3: 'Loudness', jitterLocal_sma3nz: 'Jitter', shimmerLocaldB_sma3nz: 'Shimmer (dB)',
  HNRdBACF_sma3nz: 'HNR (dB)', alphaRatio_sma3: 'Alpha ratio', hammarbergIndex_sma3: 'Hammarberg index', spectralFlux_sma3: 'Spectral flux' };
function heat(t) { /* 0..1 -> yellow -> orange -> crimson */
  const stops = [[246, 193, 90], [239, 106, 58], [214, 51, 108]];
  const x = Math.max(0, Math.min(1, t)) * 2, i = Math.min(1, Math.floor(x)), f = x - i;
  const a = stops[i], b = stops[i + 1];
  return a.map((v, k) => Math.round(v + (b[k] - v) * f));
}
const cursorPlugin = (getT) => ({
  id: 'cursor',
  afterDatasetsDraw(ch) { const t = getT(); if (t === null) return; const x = ch.scales.x.getPixelForValue(t), { top, bottom } = ch.chartArea; const ctx = ch.ctx; ctx.save(); ctx.strokeStyle = cssVar('--text'); ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]); ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke(); ctx.restore(); },
});
const failShade = (tr) => ({
  id: 'failShade',
  beforeDatasetsDraw(ch) {
    const f = tr.failed || (tr.success ? tr.success.map((s) => 1 - s) : null); if (!f) return;
    const ctx = ch.ctx, x = ch.scales.x, { top, bottom } = ch.chartArea; ctx.save(); ctx.fillStyle = 'rgba(201,48,44,.12)';
    let s = null; for (let i = 0; i <= f.length; i++) { if (f[i] && s === null) s = i; if ((!f[i] || i === f.length) && s !== null) { const a = x.getPixelForValue(s / tr.fps), b = x.getPixelForValue(i / tr.fps); ctx.fillRect(a, top, Math.max(1, b - a), bottom - top); s = null; } }
    ctx.restore();
  },
});

/* ================================================================== AU FRAME VIEWER */
VIEWS.viewer = async (v, p) => {
  const clips = await api('clips');
  const withAu = clips.filter((c) => c.has_au);
  if (!withAu.length) { v.innerHTML = `<div class="page-head"><div class="grow"><h1>AU frame viewer</h1></div></div><div class="card">${empty('No OpenFace output yet. Run <b>S4</b> (or predict a single video) first.', 'face')}</div>`; return; }
  const key = (c) => `${c.source}:${c.clip_id}`;
  const cur = withAu.find((c) => c.clip_id === p.clip && (!p.source || c.source === p.source)) || withAu[0];
  const vs = S.view || (S.view = { mesh: true, glow: true, labels: true, thr: 0.5, sel: ['AU04', 'AU12', 'AU25', 'AU45'], lld: 'F0semitoneFrom27.5Hz_sma3nz' });
  v.innerHTML = `
    <div class="page-head"><div class="grow"><h1>AU frame viewer</h1><div class="muted">The video with OpenFace's 68 landmarks, each active action unit glowing over its facial region in proportion to its intensity (0–5), and the AU and acoustic series on the same timeline.</div></div>
      <select id="clipSel" style="min-width:260px">${withAu.map((c) => `<option value="${esc(key(c))}" ${key(c) === key(cur) ? 'selected' : ''}>${esc(c.clip_id)}${c.source === 'demo' ? ' (uploaded)' : c.label ? ` · ${c.label}` : ''}</option>`).join('')}</select></div>
    <div id="vWarn"></div>
    <div class="viewer">
      <div>
        <div class="stage" id="stage"><canvas id="cv"></canvas><video id="vid" playsinline preload="auto" crossorigin="anonymous"></video><div class="hud" id="hud"></div></div>
        <div class="transport"><button class="btn" id="playBtn">${ICON.play}</button><button class="btn sm" id="prevBtn" title="previous frame (←)">‹</button><button class="btn sm" id="nextBtn" title="next frame (→)">›</button>
          <input type="range" id="scrub" min="0" value="0" step="1"><span class="mono small" id="tLab" style="min-width:110px;text-align:right"></span>
          <button class="btn sm" id="snapBtn" title="Save this frame with the overlay as PNG">${ICON.camera} PNG</button></div>
        <div class="row small" style="margin-top:8px">
          <label class="check"><input type="checkbox" id="oMesh" ${vs.mesh ? 'checked' : ''}> landmarks</label>
          <label class="check"><input type="checkbox" id="oGlow" ${vs.glow ? 'checked' : ''}> AU regions</label>
          <label class="check"><input type="checkbox" id="oLab" ${vs.labels ? 'checked' : ''}> AU labels</label>
          <span class="faint">show AUs with intensity ≥</span><input type="range" id="thr" min="0" max="3" step="0.25" value="${vs.thr}" style="width:110px"><span class="mono" id="thrLab">${vs.thr.toFixed(2)}</span>
        </div>
        <div id="trLine" class="small" style="margin-top:8px;min-height:20px"></div>
      </div>
      <div class="card" style="padding:14px"><div class="card-head"><h3>Action units in this frame</h3></div><div class="au-bars" id="auBars"></div>
        <p class="small faint" style="margin-top:10px">Click an AU to add or remove it from the timeline below. OpenFace AU intensity is 0 (absent) to 5 (maximum).</p>
        <dl class="kv small" id="frameInfo" style="margin-top:10px"></dl></div>
    </div>
    <div class="card" style="margin-top:16px"><div class="card-head"><h3>Action-unit intensity over time</h3><div class="spacer"></div><span class="faint small">red bands = frames where tracking failed · click to jump</span></div>
      <div class="chips" id="auChips" style="margin-bottom:8px"></div><div class="chart-box"><canvas id="auChart"></canvas></div></div>
    <div class="card" style="margin-top:16px"><div class="card-head"><h3>Acoustic feature over time</h3><div class="spacer"></div><div class="seg" id="lldSeg"></div></div><div class="chart-box"><canvas id="lldChart"></canvas></div></div>
    <div class="card" style="margin-top:16px"><div class="card-head"><h3>Key frames</h3><div class="spacer"></div><select id="kfSel"></select></div><div class="thumbs" id="thumbs"></div></div>`;
  $('#clipSel').onchange = (e) => { const [src, id] = e.target.value.split(/:(.+)/); location.hash = `#/viewer?clip=${encodeURIComponent(id)}&source=${src}`; };
  const q = `cfg=${encodeURIComponent(S.cfg)}&source=${cur.source}`;
  const tr = await api(`clip/${encodeURIComponent(cur.clip_id)}/tracks?source=${cur.source}`);
  const n = tr.n_frames || (tr.au ? tr.au.AU01.length : 0), fps = tr.fps;
  const aus = Object.keys(tr.au || {});
  const warn = [];
  if (!tr.landmarks) warn.push('This clip\'s OpenFace output has no landmark columns (it was extracted with <code>-aus</code> only). The AU bars and traces work; for the face overlay re-run S4 with the config flags <code>[-aus, -2Dfp, -pose]</code> (already the default in the configs) and "Redo clips" ticked.');
  if (cur.source === 'demo') warn.push('Uploaded video from <b>Predict a video</b>: not part of the corpus.');
  if (S.cfg === 'synthetic.yaml') warn.push('Synthetic corpus: the landmarks are a schematic face drawn over a test pattern.');
  $('#vWarn').innerHTML = warn.map((w) => banner('info', w)).join('');
  const vid = $('#vid'), cv = $('#cv'), ctx = cv.getContext('2d');
  vid.src = `/api/clip/${encodeURIComponent(cur.clip_id)}/video?${q}`;
  $('#scrub').max = Math.max(0, n - 1);
  let frame = 0;
  const lms = tr.landmarks;
  const fIdx = () => Math.max(0, Math.min(n - 1, Math.round(vid.currentTime * fps)));
  function drawOverlay(i, c, s) {
    const L = lms && lms[i];
    const ok = tr.success ? tr.success[i] === 1 : true;
    if (!L) return;
    let xs = L.map((pt) => pt[0]), ys = L.map((pt) => pt[1]);
    if (!ok || xs.every((x) => x === 0)) return;
    const P = (k) => [L[k][0] * s, L[k][1] * s];
    const faceW = (Math.max(...xs) - Math.min(...xs)) * s;
    if (vs.glow) {
      const active = aus.filter((a) => (tr.au[a][i] || 0) >= vs.thr && (tr.au[a][i] || 0) > 0).sort((a, b) => tr.au[a][i] - tr.au[b][i]);
      c.save(); c.globalCompositeOperation = 'source-over';
      active.forEach((a) => {
        const val = tr.au[a][i], [r, g, b] = heat(val / 4);
        (AU_REGIONS[a] || []).forEach((grp) => {
          const pts = grp.map(P), cx = pts.reduce((t, p2) => t + p2[0], 0) / pts.length, cy = pts.reduce((t, p2) => t + p2[1], 0) / pts.length;
          const rad = faceW * (0.06 + 0.025 * val) * (vs.sel.includes(a) ? 1.15 : 1);
          const gr = c.createRadialGradient(cx, cy, 0, cx, cy, rad);
          const al = Math.min(0.8, 0.4 + val * 0.12);
          gr.addColorStop(0, `rgba(${r},${g},${b},${al})`); gr.addColorStop(0.55, `rgba(${r},${g},${b},${al * 0.55})`); gr.addColorStop(1, `rgba(${r},${g},${b},0)`);
          c.fillStyle = gr; c.beginPath(); c.arc(cx, cy, rad, 0, Math.PI * 2); c.fill();
        });
      });
      c.restore();
      if (vs.labels) {
        const top = active.slice(-6).reverse();
        c.save(); c.font = `600 ${Math.max(11, faceW * 0.045)}px ${cssVar('--sans') || 'sans-serif'}`; c.textBaseline = 'middle';
        const used = [];
        top.forEach((a) => {
          const grp = (AU_REGIONS[a] || [])[AU_REGIONS[a].length > 1 ? 1 : 0]; if (!grp) return;
          const pts = grp.map(P); let cx = pts.reduce((t, p2) => t + p2[0], 0) / pts.length + faceW * 0.62 * (AU_REGIONS[a].length > 1 ? 0.55 : 0.8), cy = pts.reduce((t, p2) => t + p2[1], 0) / pts.length;
          while (used.some((u) => Math.abs(u - cy) < faceW * 0.075)) cy += faceW * 0.075;
          used.push(cy);
          const txt = `${a} ${tr.au_names[a] || ''} · ${tr.au[a][i].toFixed(1)}`, w = c.measureText(txt).width + 14, h = Math.max(18, faceW * 0.065);
          cx = Math.min(cx, c.canvas.width - w - 6);
          const [r, g, b] = heat(tr.au[a][i] / 4);
          c.strokeStyle = `rgba(${r},${g},${b},.9)`; c.lineWidth = 1.2; c.beginPath(); c.moveTo(pts[0][0], pts[0][1]); c.lineTo(cx, cy); c.stroke();
          c.fillStyle = 'rgba(12,12,14,.72)'; c.beginPath(); c.roundRect(cx, cy - h / 2, w, h, h / 2); c.fill();
          c.fillStyle = `rgb(${r},${g},${b})`; c.beginPath(); c.arc(cx + 8, cy, 3.5, 0, 7); c.fill();
          c.fillStyle = '#fff'; c.fillText(txt, cx + 15, cy + 0.5);
        });
        c.restore();
      }
    }
    if (vs.mesh) {
      c.save(); c.strokeStyle = 'rgba(255,255,255,.55)'; c.lineWidth = Math.max(1, faceW * 0.004); c.fillStyle = 'rgba(120,200,255,.95)';
      MESH.forEach(([a, b, closed]) => { c.beginPath(); for (let k = a; k <= b; k++) { const [x, y] = P(k); k === a ? c.moveTo(x, y) : c.lineTo(x, y); } if (closed) c.closePath(); c.stroke(); });
      for (let k = 0; k < 68; k++) { const [x, y] = P(k); c.beginPath(); c.arc(x, y, Math.max(1.4, faceW * 0.006), 0, 7); c.fill(); }
      c.restore();
    }
  }
  function render() {
    if (!vid.videoWidth) return;
    if (cv.width !== vid.videoWidth) { cv.width = vid.videoWidth; cv.height = vid.videoHeight; $('#stage').style.aspectRatio = `${vid.videoWidth} / ${vid.videoHeight}`; }
    frame = fIdx();
    ctx.drawImage(vid, 0, 0, cv.width, cv.height);
    const s = cv.width / (tr.width || vid.videoWidth);
    drawOverlay(frame, ctx, s);
    const failed = tr.failed ? tr.failed[frame] : (tr.success ? 1 - tr.success[frame] : 0);
    $('#hud').innerHTML = `<span class="pill">frame ${frame + 1} / ${n}</span>${tr.confidence ? `<span class="pill">confidence ${fmt(tr.confidence[frame], 2)}</span>` : ''}${failed ? '<span class="pill" style="background:rgba(201,48,44,.85)">tracking failed – AU values interpolated or missing</span>' : ''}`;
    $('#scrub').value = frame;
    $('#tLab').textContent = `${(frame / fps).toFixed(2)} s / ${(n / fps).toFixed(1)} s`;
    $('#auBars').innerHTML = aus.map((a) => { const val = tr.au[a][frame]; return `<div class="au-bar ${vs.sel.includes(a) ? 'sel' : ''}" data-a="${a}" title="${esc(tr.au_names[a] || '')}"><b>${a}</b><div class="t"><i style="width:${val === null ? 0 : Math.min(100, (val / 5) * 100)}%"></i></div><span class="v">${val === null ? '–' : val.toFixed(2)}</span></div>`; }).join('');
    $$('.au-bar').forEach((el) => el.onclick = () => { const a = el.dataset.a; vs.sel = vs.sel.includes(a) ? vs.sel.filter((x) => x !== a) : [...vs.sel, a]; drawAuChart(); render(); });
    const info = [['Time', `${(frame / fps).toFixed(2)} s`]];
    if (tr.pose) info.push(['Head pose (rad)', ['pose_Rx', 'pose_Ry', 'pose_Rz'].map((k) => fmt(tr.pose[k] && tr.pose[k][frame], 2)).join(' / ')]);
    if (tr.lld) Object.keys(tr.lld).slice(0, 2).forEach((k) => info.push([LLD_LABELS[k] || k, fmt(tr.lld[k][frame], 2)]));
    if (tr.voiced) info.push(['Voiced', tr.voiced[frame] === null ? '–' : pct(tr.voiced[frame])]);
    $('#frameInfo').innerHTML = info.map(([k, x]) => `<dt>${esc(k)}</dt><dd>${esc(x)}</dd>`).join('');
    if (tr.transcript) {
      const t = frame / fps, seg = tr.transcript.segments.find((sg) => t >= sg.start && t <= sg.end + 0.05);
      $('#trLine').innerHTML = seg ? `<span class="faint">transcript</span> ${seg.words && seg.words.length ? seg.words.map((w) => `<span class="word ${t >= w.start && t <= w.end ? 'on' : ''}">${esc(w.word)}</span>`).join(' ') : esc(seg.text)}` : '';
    }
    S.charts.forEach((c) => c.draw());
  }
  let playing = false;
  const loop = () => { render(); if (!playing) return; if (vid.requestVideoFrameCallback) vid.requestVideoFrameCallback(loop); else requestAnimationFrame(loop); };
  vid.addEventListener('loadeddata', render);
  vid.addEventListener('seeked', render);
  vid.addEventListener('ended', () => { playing = false; $('#playBtn').innerHTML = ICON.play; });
  vid.addEventListener('error', () => { $('#vWarn').insertAdjacentHTML('beforeend', banner('bad', 'The video could not be loaded. Is the corpus folder still where the config says?')); });
  const seek = (i) => { vid.currentTime = (Math.max(0, Math.min(n - 1, i)) + 0.5) / fps; };
  $('#playBtn').onclick = () => { if (vid.paused) { vid.play(); playing = true; $('#playBtn').innerHTML = ICON.pause; loop(); } else { vid.pause(); playing = false; $('#playBtn').innerHTML = ICON.play; } };
  $('#prevBtn').onclick = () => seek(frame - 1);
  $('#nextBtn').onclick = () => seek(frame + 1);
  $('#scrub').oninput = (e) => seek(+e.target.value);
  const onKey = (e) => { if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return; if (e.key === 'ArrowLeft') seek(frame - 1); if (e.key === 'ArrowRight') seek(frame + 1); if (e.key === ' ') { e.preventDefault(); $('#playBtn').click(); } };
  document.addEventListener('keydown', onKey);
  S.onLeave = () => { document.removeEventListener('keydown', onKey); vid.pause(); vid.removeAttribute('src'); vid.load(); };
  $('#oMesh').onchange = (e) => { vs.mesh = e.target.checked; render(); };
  $('#oGlow').onchange = (e) => { vs.glow = e.target.checked; render(); };
  $('#oLab').onchange = (e) => { vs.labels = e.target.checked; render(); };
  $('#thr').oninput = (e) => { vs.thr = +e.target.value; $('#thrLab').textContent = vs.thr.toFixed(2); render(); };
  $('#snapBtn').onclick = () => { cv.toBlob((b) => { const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = `${cur.clip_id}_frame${frame + 1}_AUs.png`; a.click(); }); };
  // charts
  const time = (i) => i / fps;
  const getT = () => frame / fps;
  const pal = ['--c-au', '--c-audio', '--c-late', '--c-early', '#e87ba4', '#008300', '#6250d6', '#e34948'];
  const slot = {};
  const colorFor = (a) => { if (!(a in slot)) { const used = new Set(Object.values(slot)); let k = 0; while (used.has(k) && k < pal.length - 1) k++; slot[a] = k; } const c = pal[slot[a]]; return c.startsWith('--') ? cssVar(c) : c; };
  const freeSlot = (a) => { delete slot[a]; };
  const clickSeek = (evt, el, ch) => { const x = ch.scales.x.getValueForPixel(evt.x); if (x !== undefined) seek(Math.round(x * fps)); };
  let auChart = null;
  function drawAuChart() {
    $('#auChips').innerHTML = aus.map((a) => `<span class="chip ${vs.sel.includes(a) ? 'on' : ''}" data-a="${a}" title="${esc(tr.au_names[a] || '')}" style="${vs.sel.includes(a) ? `background:${colorFor(a)};border-color:${colorFor(a)}` : ''}">${a}</span>`).join('');
    $$('#auChips .chip').forEach((el) => el.onclick = () => { const a = el.dataset.a; if (vs.sel.includes(a)) { vs.sel = vs.sel.filter((x) => x !== a); freeSlot(a); } else vs.sel = [...vs.sel, a]; drawAuChart(); render(); });
    const dsets = vs.sel.filter((a) => tr.au[a]).map((a) => ({ label: `${a} ${tr.au_names[a] || ''}`, data: tr.au[a].map((y, i) => ({ x: time(i), y })), borderColor: colorFor(a), backgroundColor: colorFor(a), borderWidth: 2, pointRadius: 0, tension: 0.15, spanGaps: false }));
    if (auChart) { auChart.data.datasets = dsets; auChart.update('none'); return; }
    auChart = chart($('#auChart'), { type: 'line', data: { datasets: dsets }, plugins: [cursorPlugin(getT), failShade(tr)],
      options: { animation: false, parsing: false, onClick: clickSeek, interaction: { mode: 'index', intersect: false }, plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { title: (it) => `${fmt(it[0].parsed.x, 2)} s` } } },
        scales: { x: { type: 'linear', min: 0, max: n / fps, title: { display: true, text: 'time (s)' } }, y: { min: 0, suggestedMax: 3, title: { display: true, text: 'intensity (0–5)' } } } } });
  }
  drawAuChart();
  let lldChart = null;
  function drawLld() {
    if (!tr.lld) { $('#lldChart').parentElement.innerHTML = '<p class="faint small">No eGeMAPS output for this clip yet (run S3 + S5).</p>'; return; }
    const keys = Object.keys(tr.lld);
    if (!keys.includes(vs.lld)) vs.lld = keys[0];
    $('#lldSeg').innerHTML = keys.slice(0, 6).map((k) => `<button data-k="${k}" class="${vs.lld === k ? 'on' : ''}">${esc((LLD_LABELS[k] || k).split(' (')[0])}</button>`).join('');
    $$('#lldSeg button').forEach((b) => b.onclick = () => { vs.lld = b.dataset.k; drawLld(); });
    const ds = [{ label: LLD_LABELS[vs.lld] || vs.lld, data: tr.lld[vs.lld].map((y, i) => ({ x: time(i), y })), borderColor: cssVar('--c-audio'), backgroundColor: cssVar('--c-audio'), borderWidth: 2, pointRadius: 0, spanGaps: false }];
    if (lldChart) { lldChart.data.datasets = ds; lldChart.options.scales.y.title.text = LLD_LABELS[vs.lld] || vs.lld; lldChart.update('none'); return; }
    lldChart = chart($('#lldChart'), { type: 'line', data: { datasets: ds }, plugins: [cursorPlugin(getT)],
      options: { animation: false, parsing: false, onClick: clickSeek, plugins: { legend: { display: false }, tooltip: { callbacks: { title: (it) => `${fmt(it[0].parsed.x, 2)} s` } } },
        scales: { x: { type: 'linear', min: 0, max: n / fps, title: { display: true, text: 'time (s)' } }, y: { title: { display: true, text: LLD_LABELS[vs.lld] || vs.lld } } } } });
  }
  drawLld();
  // key frames
  $('#kfSel').innerHTML = `<option value="_all">Most facial activity (sum of AUs)</option>` + aus.map((a) => `<option value="${a}">Peaks of ${a} ${esc(tr.au_names[a] || '')}</option>`).join('');
  const keyFrames = () => {
    const k = $('#kfSel').value;
    const score = (i) => (k === '_all' ? aus.reduce((t, a) => t + (tr.au[a][i] || 0), 0) : tr.au[k][i] || 0);
    const order = [...Array(n).keys()].filter((i) => !(tr.failed && tr.failed[i])).sort((a, b) => score(b) - score(a));
    const picked = [];
    for (const i of order) { if (picked.every((j) => Math.abs(j - i) > fps)) picked.push(i); if (picked.length === 6) break; }
    picked.sort((a, b) => a - b);
    $('#thumbs').innerHTML = picked.map((i) => `<figure data-i="${i}"><img loading="lazy" src="/api/clip/${encodeURIComponent(cur.clip_id)}/frame/${i}?${q}" alt="frame ${i + 1}"><figcaption>${(i / fps).toFixed(1)} s · ${k === '_all' ? `Σ ${score(i).toFixed(1)}` : `${k} ${score(i).toFixed(2)}`}</figcaption></figure>`).join('');
    $$('#thumbs figure').forEach((f) => f.onclick = () => { seek(+f.dataset.i); window.scrollTo({ top: 0, behavior: 'smooth' }); });
  };
  $('#kfSel').onchange = keyFrames;
  keyFrames();
};

/* ================================================================== TRANSCRIPTS */
VIEWS.transcripts = async (v, p) => {
  const [clips, env] = await Promise.all([api('clips'), api('env')]);
  if (!clips.length) { v.innerHTML = `<div class="page-head"><div class="grow"><h1>Transcripts</h1></div></div><div class="card">${empty('Run <b>S1</b> first so the dashboard knows the clips.', 'text')}</div>`; return; }
  const ts = S.tr || (S.tr = { model: 'small', lang: 'en', sel: new Set(), q: '' });
  let cur = clips.find((c) => c.clip_id === p.clip) || clips.find((c) => c.has_transcript) || clips[0];
  const nDone = clips.filter((c) => c.has_transcript).length;
  v.innerHTML = `
    <div class="page-head"><div class="grow"><h1>Transcripts</h1><div class="muted">Speech-to-text with Whisper, run locally on this computer (faster-whisper). The audio does not leave the machine; the model weights download once on first use.</div></div>
      <a class="btn" href="${fileUrl(`outputs/${(S.configs.find((c) => c.file === S.cfg) || {}).dataset}/transcripts/transcripts.csv`, true)}">${ICON.download} All transcripts (CSV)</a></div>
    ${env.faster_whisper ? '' : banner('warn', 'faster-whisper is not installed. Run <code>pip install faster-whisper</code> in the dashboard environment, then reload.')}
    ${banner('info', 'Transcripts are a dashboard extra, not one of the Phase 1 features. Whisper output can contain errors, so check any passage you quote.')}
    <div class="grid g-side" style="grid-template-columns:minmax(0,1fr) 380px">
      <div class="card" id="trMain"></div>
      <div class="card"><div class="card-head"><h3>Clips</h3><div class="spacer"></div><span class="faint small">${nDone} / ${clips.length} transcribed</span></div>
        <div class="grid g2"><label class="field">Model<select id="wm">${['tiny', 'base', 'small', 'medium', 'large-v3'].map((m) => `<option ${ts.model === m ? 'selected' : ''}>${m}</option>`).join('')}</select></label>
          <label class="field">Language<select id="wl">${[['en', 'English'], ['auto', 'detect']].map(([k, l]) => `<option value="${k}" ${ts.lang === k ? 'selected' : ''}>${l}</option>`).join('')}</select></label></div>
        <p class="small faint" style="margin-top:-4px">"small" is a good balance on a laptop CPU; "large-v3" is the most accurate and much slower.</p>
        <div class="row" style="margin-bottom:10px"><button class="btn primary sm" id="trSel">Transcribe selected</button><button class="btn sm" id="trMissing">All without a transcript</button></div>
        <input type="text" id="cq" placeholder="Filter…" style="width:100%;margin-bottom:8px" value="${esc(ts.q)}">
        <div id="cList" style="max-height:520px;overflow:auto"></div><div id="trJob" style="margin-top:12px"></div></div>
    </div>`;
  const list = () => {
    const q = $('#cq').value.toLowerCase();
    ts.q = q;
    $('#cList').innerHTML = clips.filter((c) => !q || c.clip_id.toLowerCase().includes(q)).map((c) => `<div class="row" style="padding:4px 2px;border-bottom:1px solid var(--border)">
      <input type="checkbox" data-c="${esc(c.clip_id)}" ${ts.sel.has(c.clip_id) ? 'checked' : ''}>
      <a href="#/transcripts?clip=${encodeURIComponent(c.clip_id)}" style="flex:1;${c.clip_id === cur.clip_id ? 'font-weight:700' : ''}">${esc(c.clip_id)}</a>
      ${c.source === 'demo' ? '<span class="pill">uploaded</span>' : ''}${c.has_transcript ? '<span class="pill good">done</span>' : '<span class="pill">–</span>'}</div>`).join('');
    $$('#cList input').forEach((i) => i.onchange = () => { i.checked ? ts.sel.add(i.dataset.c) : ts.sel.delete(i.dataset.c); });
  };
  list();
  $('#cq').oninput = list;
  $('#wm').onchange = (e) => { ts.model = e.target.value; };
  $('#wl').onchange = (e) => { ts.lang = e.target.value; };
  const runFor = async (ids) => {
    if (!ids.length) return toast('Nothing to transcribe', true);
    const corpus = ids.filter((id) => (clips.find((c) => c.clip_id === id) || {}).source !== 'demo');
    const demo = ids.filter((id) => (clips.find((c) => c.clip_id === id) || {}).source === 'demo');
    const steps = [];
    if (corpus.length) steps.push({ step: 'transcribe', args: { clip: corpus.join(','), whisper_model: ts.model, language: ts.lang } });
    for (const id of demo) {
      const pr = await api('predict/list');
      const it = pr.items.find((x) => x.clip_id === id);
      if (it && it.input_video) steps.push({ step: 'transcribe', args: { video: it.input_video, whisper_model: ts.model, language: ts.lang } });
    }
    try { const j = await startJob(steps, `Transcribe ${ids.length} clip(s) · ${ts.model}`, 'transcribe'); pollJob(); jobPanel($('#trJob'), j.id, (jj) => { if (jj.status === 'ok') { toast('Transcripts ready'); route(); } }); } catch (e) { toast(e.message, true); }
  };
  $('#trSel').onclick = () => runFor([...ts.sel]);
  $('#trMissing').onclick = () => runFor(clips.filter((c) => !c.has_transcript && c.source === 'corpus').map((c) => c.clip_id));
  // main panel
  const q = `cfg=${encodeURIComponent(S.cfg)}&source=${cur.source}`;
  let t = null;
  try { t = await api(`transcript/${encodeURIComponent(cur.clip_id)}`); } catch (e) { t = null; }
  const dsName = (S.configs.find((c) => c.file === S.cfg) || {}).dataset;
  $('#trMain').innerHTML = `<div class="card-head"><h2>${esc(cur.clip_id)}</h2>${cur.label ? labelPill(cur.label) : ''}<div class="spacer"></div>
      ${t ? ['txt', 'srt', 'json'].map((x) => `<a class="btn sm" href="${fileUrl(`outputs/${dsName}/transcripts/${cur.clip_id}.${x}`, true)}">.${x}</a>`).join('') + '<button class="btn sm" id="copyT">Copy text</button>' : ''}</div>
    <video class="player" id="tv" controls preload="metadata" src="/api/clip/${encodeURIComponent(cur.clip_id)}/video?${q}"></video>
    ${t ? `<p class="small faint" style="margin:10px 0">${esc(t.model)} · language ${esc(t.language)} (p = ${fmt(t.language_probability, 2)}) · ${t.segments.length} segments · click a line to play it</p>
      <div class="segments" id="segs">${t.segments.map((s, i) => `<div class="seg-row" data-i="${i}" data-s="${s.start}"><span class="ts">${s.start.toFixed(1)}s</span><span>${(s.words && s.words.length ? s.words : [{ word: s.text, start: s.start, end: s.end }]).map((w) => `<span class="word" data-s="${w.start}" data-e="${w.end}">${esc(w.word)}</span>`).join(' ')}</span></div>`).join('')}</div>`
    : `<div style="margin-top:14px">${empty('No transcript for this clip yet. Tick it in the list and press <b>Transcribe selected</b>.', 'text')}</div>`}`;
  if (t) {
    const tv = $('#tv');
    $$('.seg-row').forEach((r) => r.onclick = () => { tv.currentTime = +r.dataset.s; tv.play(); });
    tv.ontimeupdate = () => {
      const x = tv.currentTime;
      $$('.seg-row').forEach((r) => { const s = t.segments[+r.dataset.i]; r.classList.toggle('on', x >= s.start && x <= s.end); });
      $$('.word').forEach((w) => w.classList.toggle('on', x >= +w.dataset.s && x <= +w.dataset.e));
    };
    $('#copyT').onclick = () => { navigator.clipboard.writeText(t.segments.map((s) => s.text).join(' ')); toast('Copied'); };
  }
};

/* ================================================================== PREDICT A VIDEO */
VIEWS.predict = async (v) => {
  const [d, ov] = await Promise.all([api('predict/list'), api('overview')]);
  const canTrain = ov.steps.s8 && ov.steps.s8.done;
  v.innerHTML = `
    <div class="page-head"><div class="grow"><h1>Predict a video</h1><div class="muted">Upload one or more videos. Each one goes through the same extraction and screening as the corpus (S2–S6 settings), then the demo models give P(deceptive) for each condition.</div></div></div>
    ${banner('warn', '<b>Demo prediction, not a thesis result.</b> The demo models are trained on every retained clip of the corpus, with the hyperparameters S8 chose most often. The results you report are the speaker-grouped out-of-sample predictions on the <a href="#/results">Results</a> page. If you upload an MU3D clip, the demo model has already seen it in training, so its prediction is not a test; the dashboard then also shows that clip\'s out-of-sample prediction.')}
    <div class="grid g2">
      <div class="card"><h2>1 · Demo model</h2>${d.model ? `<p><span class="pill good">trained</span> <span class="small muted">${when(d.model.created_utc)} · ${d.model.n_clips} clips from ${d.model.n_speakers} speakers</span></p>
        <dl class="kv small">${Object.entries(d.model.conditions).map(([c, x]) => `<dt><span class="cond-swatch" style="background:${colorOf(c)}"></span>${COND[c].label}</dt><dd>channels ${x.params.channels}, dropout ${x.params.dropout}, lr ${Number(x.params.lr).toExponential(1)}, ${x.params.epochs} epochs</dd>`).join('')}</dl>`
    : `<p class="muted small">Not trained yet. It needs the tuning results (S8).</p>`}
        <div class="row" style="margin-top:10px"><button class="btn ${d.model ? '' : 'primary'}" id="trainBtn" ${canTrain ? '' : 'disabled'}>${d.model ? 'Retrain' : 'Train demo model'}</button>${canTrain ? '' : '<span class="faint small">run S7 + S8 first</span>'}</div>
        <div id="trainJob" style="margin-top:12px"></div></div>
      <div class="card"><h2>2 · Upload videos</h2>
        <div class="drop" id="pdrop">${ICON.upload}<div><b>Drop videos here</b> or click to choose</div><div class="small faint">Name them like MU3D (e.g. <code>BF001_1PT.wmv</code>) to see the actual label next to the prediction.</div><input type="file" id="pin" multiple accept="video/*,.wmv" hidden></div>
        <div id="queue" class="small" style="margin-top:10px"></div><div id="predJob" style="margin-top:12px"></div></div>
    </div>
    <h2 style="margin:24px 0 12px">Predictions</h2><div id="plist" class="grid g2"></div>`;
  $('#trainBtn').onclick = async () => { try { const j = await startJob([{ step: 'demo_train' }], 'Train demo model', 'demo'); pollJob(); jobPanel($('#trainJob'), j.id, (jj) => { if (jj.status === 'ok') { toast('Demo model trained'); route(); } }); } catch (e) { toast(e.message, true); } };
  const items = d.items;
  $('#plist').innerHTML = items.length ? items.map((it) => {
    const r = it.result, actual = it.parsed && it.parsed.label !== undefined ? it.parsed.label : null;
    const body = r ? CONDS.filter((c) => r.probabilities[c] !== undefined).map((c) => {
      const pr = r.probabilities[c], pred = r.predictions[c], right = actual === null ? null : pred === actual;
      return `<div style="display:grid;grid-template-columns:150px 1fr 150px;gap:10px;align-items:center;margin:7px 0"><span class="small"><span class="cond-swatch" style="background:${colorOf(c)}"></span>${COND[c].label}</span>
        <div class="gauge"><i style="width:${(pr * 100).toFixed(1)}%;background:${pr >= 0.5 ? 'var(--lie)' : 'var(--truth)'}"></i></div>
        <span class="small"><b>${fmt(pr, 2)}</b> ${pred ? 'deceptive' : 'truthful'} ${right === null ? '' : right ? '<span class="pill good">✓</span>' : '<span class="pill bad">✗</span>'}</span></div>`; }).join('')
      : '<p class="muted small"><span class="spin"></span> processing… (see the run panel above)</p>';
    const q = it.quality || {};
    return `<div class="card"><div class="card-head"><h3>${esc(it.clip_id)}</h3><div class="spacer"></div>${actual !== null ? `<span class="small faint">actual</span> ${labelPill(actual)}` : '<span class="pill">actual label unknown</span>'}</div>
      ${it.parsed && it.parsed.speaker_id ? `<p class="small muted">speaker ${esc(it.parsed.speaker_id)} · ${esc(it.parsed.race || '')} ${esc(it.parsed.sex || '')}</p>` : ''}
      ${it.in_demo_training ? banner('warn', 'This clip was in the demo model\'s training data, so this is not a test.') : ''}
      ${q.would_be_excluded ? banner('bad', `This clip would be <b>excluded</b> by the S6 rules (${pct(q.failed_frac_after_interp, 1)} of frames failed after interpolation). Treat the prediction with caution.`) : ''}
      ${body}
      <p class="small faint" style="margin-top:8px">${r ? 'Bar = P(deceptive); the line marks 0.5.' : ''} ${q.n_frames ? `${q.n_frames} frames · ${fmt(q.duration_s, 1)} s · voiced ${pct(q.voiced_proportion)} · failed ${pct(q.failed_frac_after_interp, 1)}` : ''}</p>
      ${it.held_out ? `<h3 style="margin-top:10px">Out-of-sample prediction from S9</h3><div class="small">${it.held_out.map((h) => `<div class="row" style="padding:2px 0"><span style="width:150px"><span class="cond-swatch" style="background:${colorOf(h.condition)}"></span>${COND[h.condition].label}</span>${probCell(h.mean_prob)} ${labelPill(h.majority_pred)}<span class="faint">right in ${Math.round(h.share_correct * h.n_test_runs)}/${h.n_test_runs} runs</span></div>`).join('')}</div>` : ''}
      ${r ? `<div class="row small" style="margin-top:8px"><a href="#/viewer?clip=${encodeURIComponent(it.clip_id)}&source=demo">Open in frame viewer →</a><a href="#/transcripts?clip=${encodeURIComponent(it.clip_id)}">Transcript →</a></div>` : ''}</div>`;
  }).join('') : `<div class="card">${empty('No videos predicted yet.', 'target')}</div>`;
  // upload queue: one prediction at a time
  const drop = $('#pdrop'), pin = $('#pin');
  drop.onclick = () => pin.click();
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add('over'); };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove('over'); enqueue([...e.dataTransfer.files]); };
  pin.onchange = () => enqueue([...pin.files]);
  function enqueue(files) {
    if (!d.model) return toast('Train the demo model first', true);
    S.pq = (S.pq || []).concat(files);
    next();
  }
  async function next() {
    $('#queue').innerHTML = (S.pq || []).length ? `Waiting: ${S.pq.map((f) => esc(f.name)).join(', ')}` : '';
    if (S.pqBusy || !(S.pq || []).length) return;
    S.pqBusy = true;
    const f = S.pq.shift();
    $('#queue').innerHTML = `Uploading ${esc(f.name)}…` + (S.pq.length ? ` · waiting: ${S.pq.map((x) => esc(x.name)).join(', ')}` : '');
    const fd = new FormData(); fd.append('file', f);
    try {
      const r = await api('predict/upload', { method: 'POST', body: fd });
      pollJob();
      jobPanel($('#predJob'), r.job.id, () => { S.pqBusy = false; if ((S.pq || []).length) { route(); } else route(); });
    } catch (e) { S.pqBusy = false; toast(e.message, true); }
  }
  if (S.pq && S.pq.length && !S.pqBusy) next();
  if (S.job && S.job.kind === 'predict') jobPanel($('#predJob'), S.job.id, () => { S.pqBusy = false; route(); });
};
