/* Realis arayüzü (§8.33). Metinler text.json'da; sonuç metinleri sunucudan (src/explain/wording.py) iki dilde gelir. */
(async () => {
  'use strict';
  const $ = i => document.getElementById(i);
  const MAX_BYTES = 20 * 1024 * 1024, COLORS = ['real', 'un', 'ai'], DECISIONS = ['real', 'unsure', 'ai'];
  const makeError = code => Object.assign(new Error(code), { code });
  const API = '/api/v1';
  const fetchOk = async (path, options) => {
    let r;
    try { r = await fetch(path, options); } catch { throw makeError('network'); }
    if (!r.ok) throw makeError((await r.json().catch(() => ({}))).code || (r.status === 413 ? 'too_large' : 'bad_request'));
    return r;
  };
  const post = (path, body) => fetchOk(path, { method: 'POST', headers: { 'X-Realis': '1', 'Content-Type': body.type || 'application/octet-stream' }, body: body });
  const [T, accuracy] = await Promise.all(['text', 'accuracy'].map(async name =>
    (await fetchOk('/static/' + name + '.json')).json()));
  const loadSetting = (k, v, allowed) => { try { const x = localStorage.getItem(k); return allowed.includes(x) ? x : v; } catch { return v; } };
  const saveSetting = (k, v) => { try { localStorage.setItem(k, v); } catch { /* gizli pencere */ } };

  const ICONS = {
    camera: '<path d="M5 11h6l3-4h8l3 4h6v17H5Z"/><circle cx="18" cy="19" r="6"/>',
    robot: '<rect x="7" y="12" width="22" height="17" rx="5"/><path d="M18 12V6M4 19v5M32 19v5M14 25h8"/><circle cx="18" cy="5" r="1.6"/><circle cx="13.5" cy="19" r="1.2"/><circle cx="22.5" cy="19" r="1.2"/>',
    question: '<path d="M12 13c0-8 13-8 13 0 0 5-6.5 5-6.5 10"/><circle cx="18.5" cy="30" r=".8"/>',
    search: '<circle cx="16" cy="16" r="9"/><path d="M23 23l8 8"/>',
    person: '<circle cx="18" cy="12" r="6"/><path d="M6 31c1-8 6-11 12-11s11 3 12 11"/>',
    layers: '<path d="M18 5 4 12l14 7 14-7ZM5 19l13 7 13-7M5 25l13 7 13-7"/>',
    sun: '<circle cx="18" cy="18" r="6.5"/><path d="M18 3v4M18 29v4M3 18h4M29 18h4M7.400 7.400l2.800 2.800M25.800 25.800l2.800 2.800M28.600 7.400l-2.800 2.800M10.200 25.800l-2.800 2.800"/>',
    moon: '<path d="M29 21.500A12 12 0 1 1 14.500 7 9.600 9.600 0 0 0 29 21.500Z"/>',
    scales: '<path d="M18 5v26M10 31h16M6 10h24M6 10l-4 11h8ZM30 10l-4 11h8Z"/>' };
  const icon = n => `<svg viewBox="0 0 36 36" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[n]}</svg>`;

  let lang = new URLSearchParams(location.search).get('lang');
  if (!['tr', 'en'].includes(lang)) lang = loadSetting('lang', 'tr', ['tr', 'en']);
  let L = T[lang], samples = [], page = 'home', mode = 'photo';
  const percent = v => lang === 'tr' ? `%${Math.round(v)}` : `${Math.round(v)}%`;
  const formatNumber = n => n.toLocaleString(lang === 'tr' ? 'tr-TR' : 'en-US');
  const dotsLabel = n => L.dotsLabel.replace('{n}', n);
  const dotsHtml = n => Array.from({ length: 100 }, (_, i) => `<i${i < n ? ' class="e"' : ''}></i>`).join('');
  /* Ölçüler HTML'e style="…" olarak yazılmaz (güvenlik kuralı yasaklar), sonradan verilir. */
  const applySizes = root => {
    root.querySelectorAll('[data-w]').forEach(e => { e.style.width = e.dataset.w + '%'; });
    root.querySelectorAll('.dots').forEach(d => d.querySelectorAll('.e').forEach((e, i) => e.style.setProperty('--n', i)));
  };

  /* ---------- sonuç ---------- */
  const app = $('app'), reducedMotion = matchMedia('(prefers-reduced-motion:reduce)');
  let runId = 0, current = null, objectUrl = null, waitingForModel = false, errorCode = '';
  const setState = s => { app.dataset.s = s; if (s !== 'p2') app.classList.remove('waiting'); };

  /* Olasılık ölçeği (§8.45): %0–%100 şerit, modelin karar bölgeleri ve bu fotoğrafın yeri. Puan grafiğinin yerine geldi. */
  const probabilityText = p => p < .01 ? L.scale[3] : p >= .99 ? L.scale[4] : percent(p * 100);
  const scaleHtml = card => {
    const z = card.zones, edges = [0, z.unsure_from, z.ai_from, 1], p = probabilityText(card.p_ai);
    const zone = L.seg[DECISIONS.indexOf(card.model_decision)], width = i => (100 * (edges[i + 1] - edges[i])).toFixed(1);
    const range = i => { const [a, b] = [edges[i], edges[i + 1]].map(v => Math.round(100 * v)); return lang === 'tr' ? `%${a}–${b}` : `${a}–${b}%`; };
    return `<p class="scap">${L.scale[0]}</p><div class="scale" role="img" aria-label="${L.scale[0]}: ${p}. ${zone}.">`
      + `<div class="smark" aria-hidden="true"><b>${L.scale[1]} · ${p}</b></div>`
      + `<div class="sbar" aria-hidden="true">${COLORS.map((c, i) => `<i data-w="${width(i)}" data-c="${c}"></i>`).join('')}</div>`
      + `<div class="szones" aria-hidden="true">${L.seg.map((t, i) => `<span data-w="${width(i)}" data-c="${COLORS[i]}">${t}<small>${range(i)}</small></span>`).join('')}</div></div>`
      + `<p class="key">${L.scale[2]}</p>`;
  };
  /* İşaret yazısı iğnenin tam üstünde ortalanır; kenardan taşacaksa yalnız gerektiği kadar içeri kayar.
     CSS bunun için yazının yarı genişliğini (--half) bilir; yazı görünür olunca ya da dil değişince yeniden ölçülür. */
  const markObserver = new ResizeObserver(entries => entries.forEach(e => e.target.style.setProperty('--half', e.contentRect.width / 2 + 'px')));
  const renderScale = card => {
    const box = $('scale');
    box.innerHTML = scaleHtml(card); applySizes(box);
    const sc = box.querySelector('.scale');
    sc.style.setProperty('--x', 100 * card.p_ai + '%');
    markObserver.disconnect(); markObserver.observe(sc.querySelector('.smark b'));
  };
  const renderResult = () => {
    const { card, truth } = current, m = lang === 'tr' ? current.text : current.text_en, k = DECISIONS.indexOf(card.decision);
    document.documentElement.style.setProperty('--v', `var(--${COLORS[k]})`);
    $('icon').innerHTML = icon(['camera', 'question', 'robot'][k]);
    $('headline').textContent = m.headline; $('subtitle').textContent = m.body[0]; $('reliability').textContent = m.body[1]; $('advice').textContent = m.advice[0];
    $('truth').textContent = truth ? L.truth[truth] : '';
    const n = m.dots;
    $('dots').style.display = n ? '' : 'none'; $('dots').innerHTML = n ? dotsHtml(n) : ''; applySizes($('panel')); $('dots').setAttribute('aria-label', n ? dotsLabel(n) : '');
    $('dotsKey').textContent = n ? L.dotsKey : '';
    $('area').textContent = L.area + ' · ' + m.display.area;
    $('pixelDecision').textContent = L.seg[DECISIONS.indexOf(card.model_decision)];
    $('fileRecord').textContent = m.display.source;
    $('decisionBasis').textContent = card.reason === 'provenance' ? L.byRecord : L.byPixels;
    $('context').hidden = card.reason === 'provenance';
    $('detailList').replaceChildren(...m.display.photo_details.flatMap(([a, b]) => ['dt', 'dd'].map((e, i) => Object.assign(document.createElement(e), { textContent: i ? b : a }))));
    renderScale(card);
    [...$('strip').children].forEach((e, i) => { e.textContent = L.seg[i]; e.classList.toggle('hit', i === k); e.style.setProperty('--c', i === k ? 'var(--v)' : 'transparent'); });
  };
  const showResult = r => {
    const run = ++runId;
    current = r; app.classList.remove('settled'); renderResult();
    const target = [16.667, 50, 83.333][DECISIONS.indexOf(r.card.decision)] + '%';
    $('ptr').style.setProperty('--x', reducedMotion.matches ? target : '50%');
    setState('done');
    setTimeout(() => { if (run === runId) $('ptr').style.setProperty('--x', target); }, 350);
    setTimeout(() => { if (run === runId) app.classList.add('settled'); }, 2600);      /* arka plandaki sekmede yarım kalan geçişler tamamlanır */
    if (page === 'home') $('panel').focus({ preventScroll: true });
  };
  const reset = () => { runId++; current = null; clearPreview(); clearBatch(); app.classList.remove('settled'); setState('start'); showError(''); };
  const showError = code => { errorCode = code; $('msg').textContent = code ? L.errors[code] || L.errors.bad_request : ''; };
  const renderStep = () => { $('stepText').textContent = waitingForModel ? L.preparing : L.analyzing; };

  const showImage = (url, fallback) => {
    const p = $('pic');
    const fit = () => { if (!p.naturalWidth) return; $('photo').style.setProperty('--r', p.naturalWidth / p.naturalHeight); $('photo').classList.toggle('tall', p.naturalHeight > p.naturalWidth); };
    p.onload = fit;
    p.onerror = fallback ? async () => { p.onerror = null; try { const u = await fallback(); if (p.getAttribute('src') === url) { setObjectUrl(u); p.src = u; } else URL.revokeObjectURL(u); } catch { /* hata iletisini analiz isteği gösterir */ } } : null;
    p.src = url;
  };
  const setObjectUrl = u => { if (objectUrl) URL.revokeObjectURL(objectUrl); objectUrl = u; };

  const clearPreview = () => {
    const pic = $('pic');
    pic.onload = pic.onerror = null;
    pic.removeAttribute('src');
    setObjectUrl(null);
  };
  const start = async ({ url, pending, fallback, truth }) => {
    const run = ++runId;
    clearBatch(); showError(''); app.classList.remove('settled');
    showImage(url, fallback); scrollTo({ top: 0 });
    waitingForModel = false; setState('p2'); app.classList.add('waiting'); renderStep();
    const checkReady = async () => {
      try {
        const state = await (await fetchOk(API + '/health')).json();
        if (run !== runId) return;
        waitingForModel = !state.ready && !state.failed;
        renderStep();
        if (waitingForModel) timer = setTimeout(checkReady, 1000);
      } catch { /* Analysis reports its own connection errors. */ }
    };
    let timer = setTimeout(checkReady, 400);
    try {
      const result = await pending;
      if (run === runId) showResult({ ...result, truth });
    } catch (error) {
      if (run === runId) { reset(); showError(error.code || 'bad_request'); $('drop').focus({ preventScroll: true }); }
    } finally {
      clearTimeout(timer);
    }
  };
  const analyzeFile = f => {
    if (!f) return;
    if (f.type.startsWith('video/')) { reset(); setMode('video'); showError('video'); return; }
    setMode('photo');
    if (f.size > MAX_BYTES) { reset(); showError('too_large'); return; }
    if (f.size === 0) { reset(); showError('empty'); return; }
    const u = URL.createObjectURL(f);
    setObjectUrl(u);
    if (page !== 'home') location.hash = 'home';
    start({ url: u, pending: post(`${API}/analyses`, f).then(r => r.json()), fallback: async () => URL.createObjectURL(await (await post(`${API}/previews`, f)).blob()) });
  };
  const analyzeSample = x => { clearPreview(); return start({ url: `${API}/samples/${x.id}/image`, pending: post(`${API}/samples/${x.id}/analyses`, '').then(r => r.json()), truth: x.truth }); };

  /* ---------- toplu inceleme: en çok MAX_BATCH fotoğraf; sunucuya sırayla, tek tek gönderilir ---------- */
  const MAX_BATCH = 10;
  let batch = [], batchId = 0, batchTrimmed = false, batchPreparing = false, batchFilter = 'all';
  /* Üstteki sayaçlar aynı zamanda süzgeç: birine tıklanınca yalnız o sonuç görünür; yeniden tıklanınca ya da "Tümü" ile hepsi */
  const FILTERS = ['all', ...DECISIONS];
  const fillMax = s => s.replaceAll('{max}', MAX_BATCH);
  const clearBatch = () => { batchId++; batch.forEach(it => URL.revokeObjectURL(it.url)); batch = []; batchFilter = 'all'; $('batchList').replaceChildren(); $('back').hidden = true; };
  const fileProblem = f => f.type.startsWith('video/') ? 'video' : f.size > MAX_BYTES ? 'too_large' : f.size === 0 ? 'empty' : '';
  const isHeic = f => /heic|heif/i.test(f.type) || /\.(heic|heif)$/i.test(f.name);
  const postWithRetry = async (path, body) => {        /* başka bir sekme de yüklüyorsa sıra dolabilir: biraz bekleyip yeniden dener */
    for (let i = 0; ; i++) {
      try { return await post(path, body); } catch (e) { if (e.code !== 'busy' || i === 3) throw e; await new Promise(r => setTimeout(r, 3000)); }
    }
  };
  const batchRow = (it, i) => {
    const li = document.createElement('li'), b = document.createElement('button'), img = document.createElement('img');
    const name = document.createElement('span'), status = document.createElement('span'), byModel = document.createElement('span');
    img.onerror = () => { it.noImage = true; img.removeAttribute('src'); };     /* açılamayan dosyada kırık resim simgesi görünmesin */
    b.type = 'button'; b.dataset.i = i; img.alt = ''; name.className = 'bn'; name.textContent = it.file.name; status.className = 'bs';
    byModel.className = 'bs bm'; byModel.hidden = true;
    b.append(img, name, status, byModel); li.append(b);
    return li;
  };
  /* "Etiket: Yapay zekâ · Kling"; araç adı dosyadan gelir, textContent ile yazılır */
  const labelLine = p => `${L.batchLabel[0]}: ${p.kind === 'ai_edited' ? L.batchLabel[2] : L.seg[2]}` + (p.tool ? ` · ${p.tool}` : '');
  const renderBatch = () => {
    if (!batch.length) return;
    const finished = batch.filter(it => it.state === 'done' || it.state === 'error').length;
    const progress = batchPreparing ? L.preparing : L.batch[1].replace('{done}', finished).replace('{total}', batch.length);
    $('batchTitle').textContent = L.batch[0]; $('batchHint').textContent = L.batch[6];
    const labelled = batch.filter(it => it.result?.card.reason === 'provenance').length;
    $('batchProgress').textContent = progress + (batchTrimmed ? ' ' + fillMax(L.batch[2]) : '') + (labelled ? ' ' + L.batch[8].replace('{n}', labelled) : '');
    const counts = { all: batch.length };
    DECISIONS.forEach(d => { counts[d] = batch.filter(it => it.result?.card.decision === d).length; });
    $('batchCounts').setAttribute('aria-label', L.batchFilter[0]);
    [...$('batchCounts').children].forEach(b => {
      const f = b.dataset.f;
      b.textContent = `${f === 'all' ? L.batchFilter[1] : L.seg[DECISIONS.indexOf(f)]}: ${counts[f]}`;
      b.setAttribute('aria-pressed', f === batchFilter); b.disabled = f !== 'all' && !counts[f];
    });
    [...$('batchList').children].forEach((li, i) => {
      const it = batch[i], b = li.firstChild, [img, , status, byModel] = b.children, card = it.result?.card;
      const k = card ? DECISIONS.indexOf(card.decision) : -1, byLabel = it.state === 'done' && card.reason === 'provenance';
      li.hidden = batchFilter !== 'all' && card?.decision !== batchFilter;
      if (!it.noImage && img.getAttribute('src') !== it.url) img.src = it.url;
      b.disabled = it.state !== 'done'; b.className = it.state;
      if (k < 0) delete status.dataset.c; else status.dataset.c = COLORS[k];
      status.textContent = byLabel ? labelLine(card.provenance) : it.state === 'done' ? (lang === 'tr' ? it.result.text : it.result.text_en).headline
        : it.state === 'error' ? L.errors[it.error] || L.errors.bad_request : L.batch[it.state === 'working' ? 4 : 3];
      /* Karar dosyadaki etiketten geldiyse modelin kendi kararı ayrı satırda, kendi rengiyle */
      byModel.hidden = !byLabel;
      if (byLabel) { const m = DECISIONS.indexOf(card.model_decision); byModel.dataset.c = COLORS[m]; byModel.textContent = `${L.batchLabel[1]}: ${L.seg[m]}`; }
    });
  };
  /* Tarayıcının gösteremediği HEIC için küçük resim sunucudan istenir; olmazsa sonuç yine de açılır. */
  const heicPreview = async (it, id) => {
    try {
      const u = URL.createObjectURL(await (await postWithRetry(`${API}/previews`, it.file)).blob());
      if (id === batchId) { URL.revokeObjectURL(it.url); it.url = u; it.noImage = false; } else URL.revokeObjectURL(u);
    } catch { /* küçük resim boş kalır */ }
  };
  const analyzeBatch = async files => {
    reset();
    const id = batchId;
    batchTrimmed = files.length > MAX_BATCH; batchPreparing = false;
    batch = files.slice(0, MAX_BATCH).map(f => { const error = fileProblem(f); return { file: f, url: URL.createObjectURL(f), state: error ? 'error' : 'waiting', error, result: null }; });
    $('batchList').replaceChildren(...batch.map(batchRow));
    setMode('photo'); if (page !== 'home') location.hash = 'home';
    setState('batch'); renderBatch(); scrollTo({ top: 0 }); $('batch').focus({ preventScroll: true });
    fetchOk(`${API}/health`).then(r => r.json()).then(d => { if (id === batchId && !d.ready && !d.failed && !batch.some(it => it.result)) { batchPreparing = true; renderBatch(); } }, () => {});
    for (const it of batch) {
      if (id !== batchId) return;
      if (it.state === 'error') continue;
      it.state = 'working'; renderBatch();
      try {
        it.result = await (await postWithRetry(`${API}/analyses`, it.file)).json(); it.state = 'done';
      } catch (e) { it.state = 'error'; it.error = e.code || 'bad_request'; }
      if (id !== batchId) return;
      if (it.result && isHeic(it.file)) await heicPreview(it, id);
      if (id !== batchId) return;
      batchPreparing = false; renderBatch();
    }
  };
  const openItem = it => { $('back').hidden = false; showResult({ ...it.result }); showImage(it.url, null); };
  const analyzeFiles = list => { const files = [...list]; if (files.length > 1) analyzeBatch(files); else analyzeFile(files[0]); };

  /* ---------- sayfalar ---------- */
  const stripHtml = k => `<div class="strip" aria-hidden="true">${L.seg.map((a, i) => `<span${i === k ? ` class="hit" data-c="${COLORS[i]}"` : ''}>${a}</span>`).join('')}</div>`;
  const patchesSvg = () => { let o = ''; for (let a = 0; a < 16; a++) for (let b = 0; b < 16; b++) o += `<rect x="${102 + b * 7.3}" y="${42 + a * 7.3}" width="6.3" height="6.3" rx="1" fill="var(--real)" opacity="${.4 + ((a * 3 + b * 5) % 7) * .08}"/>`; return o; };
  const renderPages = () => {
    const s = p => document.querySelector(`[data-page=${p}]`);
    const b = (cls, h, p, content) => `<section class="sec ${cls}"><div class="wrap"><h2>${h}</h2>${p ? `<p>${p}</p>` : ''}${content}</div></section>`;
    const A = L.meanings, Y = L.mistakes, C = L.work, S = L.after, V = L.video, N = L.how, D = L.accuracy, H = L.about;
    s('home').innerHTML = b('', A[0], A[1], `<div class="body c3">${A[2].map((p, k) => `<div>${stripHtml(k)}<h3>${L.headlines[k]}</h3><p>${p}</p></div>`).join('')}</div>`)
      + b('s', Y[0], Y[1], `<div class="body c3">${Y[2].map(([h, p, n]) => `<div><div class="dots" role="img" aria-label="${dotsLabel(n)}">${dotsHtml(n)}</div><h3>${h}</h3><p>${p}</p></div>`).join('')}</div><a class="more" href="#accuracy">${Y[3]}</a>`)
      + b('', C[0], '', `<div class="body nums">${C[1].map(([x, y]) => `<div><b>${x}</b><span>${y}</span></div>`).join('')}</div>`)
      + b('s', S[0], S[1], `<div class="body todo">${S[2].map(([h, p], i) => `<div>${icon(['search', 'person', 'layers', 'scales'][i])}<h3>${h}</h3><p>${p}</p></div>`).join('')}</div>`)
      + `<section class="cta"><div class="wrap"><div><h2>${V[0]}</h2><p>${V[1]}</p></div><a class="b" href="#how">${V[2]}</a></div></section>`;
    const sv = ['<rect x="50" y="35" width="220" height="130" rx="8" fill="var(--off)"/><rect x="95" y="35" width="130" height="130" fill="var(--real)" opacity=".6"/><rect x="95" y="35" width="130" height="130" fill="none" stroke="var(--ink)" stroke-width="3"/>', patchesSvg(),
      `<g stroke="var(--line)" stroke-width="2">${[40, 70, 100, 130, 160].map(y => `<path d="M90 ${y}L186 100"/>`).join('')}</g><g fill="var(--un)">${[40, 70, 100, 130, 160].map(y => `<circle cx="80" cy="${y}" r="11"/>`).join('')}</g><circle cx="232" cy="100" r="46" fill="var(--ink)"/><text x="232" y="106" fill="var(--panel)" font-size="19" font-weight="600" text-anchor="middle">${N[3][0]}</text>`,
      '<g transform="rotate(-6 160 100)"><rect x="40" y="70" width="240" height="60" rx="10" fill="var(--panel)" stroke="var(--line)" stroke-width="2"/><rect x="50" y="80" width="70" height="40" rx="6" fill="var(--real)"/><rect x="125" y="80" width="70" height="40" rx="6" fill="var(--un)"/><rect x="200" y="80" width="70" height="40" rx="6" fill="var(--ai)"/></g>'];
    s('how').innerHTML = `<section class="sec"><div class="wrap steps4">${N[2].map(([h, p], i) => `<div class="st"><svg viewBox="0 0 320 200" aria-hidden="true">${sv[i]}</svg><div><h3 aria-level="2">${h}</h3><p>${p}</p></div></div>`).join('')}</div></section>` + b('s', N[4], '', `<div class="body two"><p>${N[5]}</p><p>${N[6]}</p></div>`);
    const barHtml = ([h, caption, r]) => `<div class="br"><div><b>${h}</b><small>${caption}</small></div><div class="bb" role="img" aria-label="${r.map((v, i) => L.seg[i] + ' ' + percent(v)).join(', ')}">${r.map((v, i) => v ? `<i data-w="${v}" data-c="${COLORS[i]}">${v >= 6 ? percent(v) : ''}</i>` : '').join('')}</div></div>`;
    const caption = (n, t, source) => `${formatNumber(n)} ${t}${source ? ', ' + source : ''}`;
    const {real: G, generated: Z, s2} = accuracy;
    const s2Text = L.examResult.replace(/\{(\w+)\}/g, (_, key) => s2[key]);
    const decimalPercent = value => new Intl.NumberFormat(lang === 'tr' ? 'tr-TR' : 'en-GB', {style:'percent', maximumFractionDigits:2}).format(value);
    const values = [s2.hits / s2.ai_total, s2.false_alarms / s2.real_total, s2.auc];
    const countRows = [s2.ai_counts, s2.real_counts].map((counts, i) => {
      const total = counts.reduce((sum, n) => sum + n, 0);
      return `<div class="exam-row"><h3>${L.s2Rows[i]}</h3><div class="bb" aria-hidden="true">${counts.map((n, j) => n ? `<i data-c="${COLORS[j]}" data-w="${100*n/total}">${n}</i>` : '').join('')}</div>
        <ul>${counts.map((n,j) => `<li><span>${L.s2Counts[j]}</span><b>${n}</b></li>`).join('')}</ul></div>`;
    }).join('');
    const overview = `<section class="sec exam"><div class="wrap"><h2>${L.s2Title}</h2><p>${L.s2Intro}</p>
      <div class="exam-metrics">${values.map((v,i) => `<div><h3>${L.metricTitles[i]}</h3><b>${decimalPercent(v)}</b><p>${L.metricNotes[i]}</p></div>`).join('')}</div>
      <div class="exam-results">${countRows}</div><div class="exam-note"><h3>${L.s2Original}</h3><p>${s2Text}</p><p>${L.s2Limit}</p></div></div></section>`;
    s('accuracy').innerHTML = overview + `<section class="sec"><div class="wrap"><h2>${L.allTests}</h2><div class="leg">${D[2].map((x, i) => `<span data-c="${COLORS[i]}">${x}</span>`).join('')}</div><h2 class="grp">${D[3]}</h2><div class="bars">${G.map(([n, k, r], i) => barHtml([D[5][i], caption(n, D[7], k), r])).join('')}</div><h2 class="grp">${D[4]}</h2><div class="bars">${Z.map(([n, k, r], i) => barHtml([D[6][i], caption(n, D[8], k), r])).join('')}</div><p class="note">${D[9]}</p></div></section>`;
    s('faq').innerHTML = `<section class="sec"><div class="wrap"><div class="q">${L.faq[2].map(([h, p], i) => `<details${i ? '' : ' open'}><summary>${h}</summary><p>${p}</p></details>`).join('')}</div></div></section>`;
    const twoColumns = x => `<section class="sec"><div class="wrap two">${x.map(([h, p]) => `<div><h3 aria-level="2">${h}</h3><p>${p}</p></div>`).join('')}</div></section>`;
    s('about').innerHTML = twoColumns([H[2], H[3], ...H[4]]);
    s('privacy').innerHTML = twoColumns(L.privacy[2]);
    applySizes(document.querySelector('main'));
  };
  const renderTitle = () => { const t = { how: L.how, accuracy: L.accuracy, faq: L.faq, about: L.about, privacy: L.privacy }[page]; if (t) { $('pageTitle').textContent = t[0]; $('pageNote').textContent = t[1]; } document.title = t ? `${t[0]} · Realis` : L.title; };

  /* ---------- tema ---------- */
  const isDark = () => (document.documentElement.dataset.theme || (matchMedia('(prefers-color-scheme:dark)').matches ? 'dark' : 'light')) === 'dark';
  const renderTheme = () => { const k = isDark(), name = L.theme[k ? 1 : 0]; $('theme').innerHTML = icon(k ? 'sun' : 'moon'); $('theme').title = name; $('theme').setAttribute('aria-label', name); };

  /* ---------- sonucu resim olarak indirme (tarayıcıda çizilir, hiçbir yere gönderilmez) ---------- */
  const downloadResult = async () => {
    const { card } = current, m = lang === 'tr' ? current.text : current.text_en, k = DECISIONS.indexOf(card.decision), color = ['#79b0ff', '#bcc6dd', '#ff9d61'][k];
    const W = 1200, P = 56, X = 640, TEXT_WIDTH = W - P - X, fontFamily = '"Red Hat Text", "Segoe UI", system-ui, sans-serif';
    const c = document.createElement('canvas'), x = c.getContext('2d');
    const wrapLines = (t, font, width) => { x.font = font; const o = ['']; for (const s of t.split(' ')) { const a = o[o.length - 1], b = a ? a + ' ' + s : s; if (a && x.measureText(b).width > width) o.push(s); else o[o.length - 1] = b; } return o; };
    const FONTS = { title: `700 42px ${fontFamily}`, body: `400 23px ${fontFamily}`, medium: `600 23px ${fontFamily}`, small: `400 20px ${fontFamily}` };
    const s1 = wrapLines(m.headline, FONTS.title, TEXT_WIDTH), s2 = wrapLines(m.body[0], FONTS.body, TEXT_WIDTH), s3 = wrapLines(m.body[1], FONTS.body, TEXT_WIDTH);
    const top = 150, pic = $('pic'), scale = Math.min((X - P - 50) / pic.naturalWidth, 520 / pic.naturalHeight), gw = pic.naturalWidth * scale, gh = pic.naturalHeight * scale;
    const textHeight = s1.length * 50 + 14 + s2.length * 32 + 34 + 54 + 46 + 34 + s3.length * 32, H = Math.round(top + Math.max(gh, textHeight) + 120);
    c.width = W; c.height = H;
    const g = x.createRadialGradient(W * .6, H * .3, 0, W * .6, H * .3, W); g.addColorStop(0, '#234a9c'); g.addColorStop(.5, '#12306f'); g.addColorStop(1, '#0b1f4b');
    x.fillStyle = g; x.fillRect(0, 0, W, H);
    const roundedPath = (a, b, w, h, r) => { x.beginPath(); x.roundRect(a, b, w, h, r); };
    const logo = new Image(); logo.src = '/static/logo.svg'; await logo.decode(); x.drawImage(logo, P, 44, 62, 62);
    x.fillStyle = '#fff'; x.font = `700 36px ${fontFamily}`; x.fillText('Realis', P + 80, 76); x.fillStyle = '#d5e1fb'; x.font = FONTS.small; x.fillText(L.tagline, P + 80, 104);
    x.save(); roundedPath(P, top, gw, gh, 18); x.clip(); x.drawImage(pic, P, top, gw, gh); x.restore();
    let y = top + 38;
    const drawLines = (ss, font, r, lineHeight) => { x.font = font; x.fillStyle = r; for (const t of ss) { x.fillText(t, X, y); y += lineHeight; } };
    drawLines(s1, FONTS.title, color, 50); y += 4; drawLines(s2, FONTS.body, '#e6edfd', 32); y += 14;
    const width = (TEXT_WIDTH - 12) / 3;
    L.seg.forEach((t, i) => { x.fillStyle = i === k ? color : '#ffffff22'; roundedPath(X + i * (width + 6), y, width, 54, 10); x.fill(); x.fillStyle = i === k ? '#0a1430' : '#d5e1fb'; x.font = `${i === k ? 600 : 400} 20px ${fontFamily}`; x.textAlign = 'center'; x.fillText(t, X + i * (width + 6) + width / 2, y + 34); x.textAlign = 'left'; });
    y += 54 + 46; drawLines([L.reliability], FONTS.medium, '#fff', 34); drawLines(s3, FONTS.body, '#e6edfd', 32);
    x.fillStyle = '#ffffff33'; x.fillRect(P, H - 84, W - 2 * P, 1); x.font = FONTS.small; x.fillStyle = '#d5e1fb'; x.fillText(L.footer, P, H - 42);
    const date = new Date().toLocaleDateString(lang === 'tr' ? 'tr-TR' : 'en-GB', { day: 'numeric', month: 'long', year: 'numeric' }); x.textAlign = 'right'; x.fillText(date, W - P, H - 42);
    const b = await new Promise(r => c.toBlob(r, 'image/png')), u = URL.createObjectURL(b);
    Object.assign(document.createElement('a'), { href: u, download: `realis-${new Date().toISOString().slice(0, 10)}.png` }).click();
    setTimeout(() => URL.revokeObjectURL(u), 10000);
  };

  const DROP_ICONS = { photo: $('dropIcon').innerHTML, video: '<rect x="5" y="11" width="27" height="26" rx="5"/><path d="M32 21l11-6v18l-11-6"/>' };
  const renderMode = () => {
    const v = mode === 'video', [f, w] = $('mode').children;
    $('dropText').textContent = v ? L.videoDrop : L.drop; $('dropNote').textContent = v ? L.videoNote : L.private; $('dropLimit').textContent = v ? '' : fillMax(L.batch[7]); $('drop').classList.toggle('soon', v); $('dropIcon').innerHTML = DROP_ICONS[mode];
    f.textContent = L.modes[0]; w.children[0].textContent = L.modes[1]; w.children[1].textContent = L.modes[2];
    f.setAttribute('aria-pressed', !v); w.setAttribute('aria-pressed', v); $('mode').setAttribute('aria-label', L.modes[3]);
  };
  const setMode = t => { mode = t; showError(''); renderMode(); };
  const renderSamples = () => {
    $('samples').hidden = !samples.length;
    $('pick').innerHTML = samples.map((x, i) => `<button type="button" data-i="${i}"><img src="${API}/samples/${x.id}/image" alt=""><span>${x.name[lang]}</span></button>`).join('');
  };
  const renderAll = () => {
    L = T[lang]; document.documentElement.lang = lang;
    document.querySelectorAll('[data-t]').forEach(e => { e.textContent = L[e.dataset.t]; });
    $('nav').setAttribute('aria-label', L.navLabel); document.querySelectorAll('#nav a').forEach((a, i) => { a.textContent = L.nav[i]; });
    $('f1').textContent = L.nav[3]; $('f2').textContent = L.nav[4]; $('f3').textContent = L.privacy[0]; $('pic').alt = L.imageAlt; $('back').textContent = L.batch[5];
    document.querySelectorAll('#lang button').forEach(x => x.setAttribute('aria-pressed', x.dataset.d === lang));
    renderMode(); renderStep(); renderSamples(); renderPages(); renderTitle(); showError(errorCode);
    renderTheme(); renderBatch(); if (current) renderResult();
  };
  const route = () => {
    const h = location.hash.slice(1);
    page = ['how', 'accuracy', 'faq', 'about', 'privacy'].includes(h) ? h : 'home';
    document.querySelectorAll('[data-page]').forEach(e => { e.hidden = e.dataset.page !== page; });
    app.hidden = page !== 'home'; $('title').hidden = page === 'home'; renderTitle();
    document.querySelectorAll('#nav a').forEach(a => a.hash === '#' + page ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'));
    scrollTo({ top: 0 });
  };

  /* ---------- olaylar ---------- */
  $('lang').onclick = e => { const b = e.target.closest('button'); if (b) { lang = b.dataset.d; saveSetting('lang', lang); renderAll(); } };
  $('mode').onclick = e => { const b = e.target.closest('button'); if (b) setMode(b.dataset.m); };
  $('pick').onclick = e => { const b = e.target.closest('button'); if (b) { setMode('photo'); analyzeSample(samples[+b.dataset.i]); } };
  $('drop').onclick = () => { if (mode === 'photo') $('file').click(); };
  $('file').onchange = e => { const files = [...e.target.files]; e.target.value = ''; analyzeFiles(files); };
  $('batchList').onclick = e => { const b = e.target.closest('button'); if (b && !b.disabled) openItem(batch[+b.dataset.i]); };
  $('back').onclick = () => { runId++; current = null; app.classList.remove('settled'); setState('batch'); scrollTo({ top: 0 }); $('batch').focus({ preventScroll: true }); };
  $('batchCounts').innerHTML = FILTERS.map(f => `<button type="button" data-f="${f}"${f === 'all' ? '' : ` data-c="${COLORS[DECISIONS.indexOf(f)]}"`}></button>`).join('');
  $('batchCounts').onclick = e => {
    const b = e.target.closest('button');
    if (b && !b.disabled) { batchFilter = b.dataset.f === batchFilter ? 'all' : b.dataset.f; renderBatch(); }
  };
  $('batchAgain').onclick = () => { reset(); scrollTo({ top: 0 }); $('drop').focus({ preventScroll: true }); };
  $('theme').onclick = () => { const t = isDark() ? 'light' : 'dark'; document.documentElement.dataset.theme = t; saveSetting('theme', t); renderTheme(); };
  matchMedia('(prefers-color-scheme:dark)').addEventListener('change', renderTheme);
  $('skipLink').onclick = e => { e.preventDefault(); $(page === 'home' ? 'app' : 'title').focus(); };
  $('download').onclick = () => downloadResult().catch(() => {});
  $('again').onclick = () => { reset(); scrollTo({ top: 0 }); $('drop').focus({ preventScroll: true }); };
  for (const a of [$('logo'), $('nav').children[0]]) a.addEventListener('click', () => { if (page === 'home') reset(); });
  let dragDepth = 0;
  const hasFiles = e => e.dataTransfer && [...e.dataTransfer.types].includes('Files');
  addEventListener('dragenter', e => { if (hasFiles(e)) { dragDepth++; $('drop').classList.add('dragover'); } });
  addEventListener('dragleave', e => { if (hasFiles(e) && --dragDepth <= 0) { dragDepth = 0; $('drop').classList.remove('dragover'); } });
  addEventListener('dragover', e => { if (hasFiles(e)) e.preventDefault(); });
  addEventListener('drop', e => { if (!hasFiles(e)) return; e.preventDefault(); dragDepth = 0; $('drop').classList.remove('dragover'); analyzeFiles(e.dataTransfer.files); });
  addEventListener('paste', e => { const files = [...(e.clipboardData?.files || [])]; if (files.length) analyzeFiles(files); });
  addEventListener('hashchange', () => { route(); $(page === 'home' ? 'app' : 'title').focus({ preventScroll: true }); });   /* ekran okuyucu yeni sayfayı duyurur */

  renderAll(); route();
  fetchOk(`${API}/samples`).then(r => r.json()).then(o => { samples = o; renderSamples(); }, () => {});
})();
