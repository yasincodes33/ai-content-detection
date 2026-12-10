/* Realis arayüzü (§8.33). Metinler metin.json'da; sonuç metinleri sunucudan (src/explain/anlatim.py) iki dilde gelir. */
(async () => {
  'use strict';
  const $ = i => document.getElementById(i);
  const AZAMI = 20 * 1024 * 1024, RENK = ['real', 'un', 'ai'], KARAR = ['gerçek', 'emin değilim', 'sahte'];
  const hataNes = kod => Object.assign(new Error(kod), { kod });
  const API = '/api/v1';
  const al = async (yol, secenek) => {
    let r;
    try { r = await fetch(yol, secenek); } catch { throw hataNes('ag'); }
    if (!r.ok) throw hataNes((await r.json().catch(() => ({}))).code || (r.status === 413 ? 'buyuk' : 'istek'));
    return r;
  };
  const gonder = (yol, govde) => al(yol, { method: 'POST', headers: { 'X-Realis': '1', 'Content-Type': govde.type || 'application/octet-stream' }, body: govde });
  const T = await (await al('/static/metin.json')).json();
  const oku = (k, v, izin) => { try { const x = localStorage.getItem(k); return izin.includes(x) ? x : v; } catch { return v; } };
  const kaydet = (k, v) => { try { localStorage.setItem(k, v); } catch { /* gizli pencere */ } };

  const I = {
    kamera: '<path d="M5 11h6l3-4h8l3 4h6v17H5Z"/><circle cx="18" cy="19" r="6"/>',
    robot: '<rect x="7" y="12" width="22" height="17" rx="5"/><path d="M18 12V6M4 19v5M32 19v5M14 25h8"/><circle cx="18" cy="5" r="1.6"/><circle cx="13.5" cy="19" r="1.2"/><circle cx="22.5" cy="19" r="1.2"/>',
    soru: '<path d="M12 13c0-8 13-8 13 0 0 5-6.5 5-6.5 10"/><circle cx="18.5" cy="30" r=".8"/>',
    ara: '<circle cx="16" cy="16" r="9"/><path d="M23 23l8 8"/>',
    kisi: '<circle cx="18" cy="12" r="6"/><path d="M6 31c1-8 6-11 12-11s11 3 12 11"/>',
    kat: '<path d="M18 5 4 12l14 7 14-7ZM5 19l13 7 13-7M5 25l13 7 13-7"/>',
    gunes: '<circle cx="18" cy="18" r="6.5"/><path d="M18 3v4M18 29v4M3 18h4M29 18h4M7.400 7.400l2.800 2.800M25.800 25.800l2.800 2.800M28.600 7.400l-2.800 2.800M10.200 25.800l-2.800 2.800"/>',
    ay: '<path d="M29 21.500A12 12 0 1 1 14.500 7 9.600 9.600 0 0 0 29 21.500Z"/>',
    terazi: '<path d="M18 5v26M10 31h16M6 10h24M6 10l-4 11h8ZM30 10l-4 11h8Z"/>' };
  const icon = n => `<svg viewBox="0 0 36 36" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${I[n]}</svg>`;

  let dil = new URLSearchParams(location.search).get('dil');
  if (!T[dil]) dil = oku('dil', 'tr', ['tr', 'en']);
  let L = T[dil], ORNEK = [], GOSTERGE = null, sayfa = 'ana', tur = 'foto';
  const yuzde = v => dil === 'tr' ? `%${Math.round(v)}` : `${Math.round(v)}%`;
  const sayi = n => n.toLocaleString(dil === 'tr' ? 'tr-TR' : 'en-US');
  const noktaAd = n => L.nokta.replace('{n}', n);
  const noktalar = n => Array.from({ length: 100 }, (_, i) => `<i${i < n ? ' class="e"' : ''}></i>`).join('');
  /* Ölçüler HTML'e style="…" olarak yazılmaz (güvenlik kuralı yasaklar), sonradan verilir. */
  const sus = kok => {
    kok.querySelectorAll('[data-w]').forEach(e => { e.style.width = e.dataset.w + '%'; });
    kok.querySelectorAll('.dots').forEach(d => d.querySelectorAll('.e').forEach((e, i) => e.style.setProperty('--n', i)));
  };

  /* ---------- sonuç ---------- */
  const app = $('app'), st = [...$('steps').children], azalt = matchMedia('(prefers-reduced-motion:reduce)');
  let no = 0, adimi = 0, son = null, gecti = () => {}, adres = null, bekliyor = false, hatali = '';
  const durum = s => { app.dataset.s = s; if (s !== 'p2') app.classList.remove('uzun'); };

  /* Puan grafiği: bilinen gerçek ve yapay zekâ görüntülerinin puan dağılımı ve bu görüntünün yeri */
  const egri = k => {
    if (!GOSTERGE) return '';
    const G = GOSTERGE, x0 = G.x[0], x1 = G.x[G.x.length - 1], ust = Math.max(...G.gercek, ...G.sahte, ...G.buyuk_gercek);
    const px = v => 20 + (Math.min(Math.max(v, x0), x1) - x0) / (x1 - x0) * 400, py = v => 112 - v / ust * 66;
    const yol = n => G.x.map((x, i) => `${i ? 'L' : 'M'}${px(x).toFixed(1)} ${py(G[n][i]).toFixed(1)}`).join('');
    const alan = (n, r) => `<path d="${yol(n)}L420 112L20 112Z" fill="var(--${r})" fill-opacity=".2"/><path d="${yol(n)}" fill="none" stroke="var(--${r})" stroke-width="2"/>`;
    const m = px(k.skor), s = px(G.sinir), tx = Math.min(Math.max(m, 58), 382), b = k.goruntu.buyuk;
    return `<svg class="curve" viewBox="0 0 440 ${b ? 172 : 150}" role="img" aria-label="${L.egri[4]}">${alan('gercek', 'real')}${alan('sahte', 'ai')}${b ? `<path d="${yol('buyuk_gercek')}" fill="none" stroke="var(--mut)" stroke-width="1.8" stroke-dasharray="5 4"/>` : ''}<path d="M${s} 34V116" stroke="var(--mut)" stroke-dasharray="2 4"/><path d="M${m} 26V112" stroke="var(--ink)" stroke-width="2.5"/><circle cx="${m}" cy="112" r="6" fill="var(--ink)"/><g font-size="14" fill="var(--ink)"><text x="${tx}" y="18" text-anchor="middle">${L.egri[0]}</text><text x="20" y="138">${L.egri[1]}</text><text x="${s}" y="138" text-anchor="middle">${L.egri[2]}</text><text x="420" y="138" text-anchor="end">${L.egri[3]}</text>${b ? `<path d="M20 159h26" stroke="var(--mut)" stroke-width="1.8" stroke-dasharray="5 4"/><text x="54" y="164">${L.egri[5]}</text>` : ''}</g></svg>`;
  };
  const yaz = () => {
    const { kart, dogru } = son, m = dil === 'tr' ? son.metin : son.metin_en, k = KARAR.indexOf(kart.karar);
    document.documentElement.style.setProperty('--v', `var(--${RENK[k]})`);
    $('ic').innerHTML = icon(['kamera', 'soru', 'robot'][k]);
    $('t').textContent = m.baslik; $('sub').textContent = m.govde[0]; $('g').textContent = m.govde[1]; $('tip').textContent = m.uyarilar[0];
    $('asil').textContent = dogru ? L.asil[dogru] : '';
    const n = m.nokta;
    $('dots').style.display = n ? '' : 'none'; $('dots').innerHTML = n ? noktalar(n) : ''; sus($('panel')); $('dots').setAttribute('aria-label', n ? noktaAd(n) : '');
    $('key').textContent = n ? L.key : '';
    $('dl').replaceChildren(...m.ayrinti.flatMap(([a, b]) => ['dt', 'dd'].map((e, i) => Object.assign(document.createElement(e), { textContent: i ? b : a }))));
    $('curve').innerHTML = egri(kart);
    [...$('strip').children].forEach((e, i) => { e.textContent = L.seg[i]; e.classList.toggle('hit', i === k); e.style.setProperty('--c', i === k ? 'var(--v)' : 'transparent'); });
  };
  const bitir = r => {
    const ben = ++no;
    son = r; app.classList.remove('sabit'); yaz(); $('ayr').open = false;
    const hedef = [16.667, 50, 83.333][KARAR.indexOf(r.kart.karar)] + '%';
    $('ptr').style.setProperty('--x', azalt.matches ? hedef : '50%');
    durum('done');
    setTimeout(() => { if (ben === no) $('ptr').style.setProperty('--x', hedef); }, 350);
    setTimeout(() => { if (ben === no) app.classList.add('sabit'); }, 2600);      /* arka plandaki sekmede yarım kalan geçişler tamamlanır */
    if (sayfa === 'ana') $('panel').focus({ preventScroll: true });
  };
  const basa = () => { no++; son = null; gecti(); app.classList.remove('sabit'); durum('start'); hataYaz(''); };
  const hataYaz = kod => { hatali = kod; $('msg').textContent = kod ? L.hata[kod] || L.hata.istek : ''; };
  const say = () => { $('say').textContent = bekliyor ? L.hazirlik : L.adim[adimi]; };

  const resimKoy = (url, yedek, ben) => {
    const p = $('pic');
    const boyut = () => { if (ben !== no || !p.naturalWidth) return; $('photo').style.setProperty('--r', p.naturalWidth / p.naturalHeight); $('photo').classList.toggle('dik', p.naturalHeight > p.naturalWidth); };
    p.onload = boyut;
    p.onerror = yedek ? async () => { p.onerror = null; try { const u = await yedek(); if (ben === no) { adresKoy(u); p.src = u; } } catch { /* hata iletisini analiz isteği gösterir */ } } : null;
    p.src = url;
  };
  const adresKoy = u => { if (adres) URL.revokeObjectURL(adres); adres = u; };

  /* kaynak: {url, istek: Promise<sonuç>, yedek?, dogru?} */
  const baslat = async ({ url, istek, yedek, dogru }) => {
    const ben = ++no; gecti();
    hataYaz(''); app.classList.remove('sabit'); resimKoy(url, yedek, ben); scrollTo({ top: 0 });
    let sonuc = null, hata = null;
    const bitti = istek.then(r => { sonuc = { ...r, dogru }; }, e => { hata = e; });
    const hataP = new Promise(r => bitti.then(() => hata && r()));
    const gecP = new Promise(r => { gecti = r; });
    const bekle = ms => Promise.race([new Promise(r => setTimeout(r, azalt.matches ? 0 : ms)), gecP, hataP]);
    const adim = i => { adimi = i; bekliyor = false; durum('p' + (i + 1)); say(); st.forEach((e, j) => { e.className = j < i ? 'ok' : j === i ? 'on' : ''; }); };
    const dur = () => ben !== no;
    const patla = () => { basa(); hataYaz(hata.kod || 'istek'); };
    adim(0); await bekle(600); if (dur()) return; if (hata) return patla();
    adim(1); await bekle(1300); if (dur()) return;
    if (!sonuc && !hata) {
      app.classList.add('uzun');
      al(`${API}/health`).then(r => r.json()).then(d => { if (!dur() && !d.ready && !d.failed && !sonuc) { bekliyor = true; say(); } }, () => {});
      await bitti; if (dur()) return;
    }
    if (hata) return patla();
    adim(2); await bekle(800); if (dur()) return;
    bitir(sonuc);
  };
  const dosyaVer = f => {
    if (!f) return;
    if (f.type.startsWith('video/')) { basa(); turSec('video'); hataYaz('video'); return; }
    turSec('foto');
    if (f.size > AZAMI) { basa(); hataYaz('buyuk'); return; }
    if (f.size === 0) { basa(); hataYaz('bos'); return; }
    const u = URL.createObjectURL(f);
    adresKoy(u);
    if (sayfa !== 'ana') location.hash = 'ana';
    baslat({ url: u, istek: gonder(`${API}/analyses`, f).then(r => r.json()), yedek: async () => URL.createObjectURL(await (await gonder(`${API}/previews`, f)).blob()) });
  };
  const ornekVer = x => baslat({ url: `${API}/samples/${x.id}/image`, istek: gonder(`${API}/samples/${x.id}/analyses`, '').then(r => r.json()), dogru: x.dogru });

  /* ---------- sayfalar ---------- */
  const serit = k => `<div class="strip" aria-hidden="true">${L.seg.map((a, i) => `<span${i === k ? ` class="hit" data-c="${RENK[i]}"` : ''}>${a}</span>`).join('')}</div>`;
  const parcalar = () => { let o = ''; for (let a = 0; a < 16; a++) for (let b = 0; b < 16; b++) o += `<rect x="${102 + b * 7.3}" y="${42 + a * 7.3}" width="6.3" height="6.3" rx="1" fill="var(--real)" opacity="${.4 + ((a * 3 + b * 5) % 7) * .08}"/>`; return o; };
  const sayfaYaz = () => {
    const s = p => document.querySelector(`[data-page=${p}]`);
    const b = (sinif, h, p, ic) => `<section class="sec ${sinif}"><div class="wrap"><h2>${h}</h2>${p ? `<p>${p}</p>` : ''}${ic}</div></section>`;
    const A = L.anlam, Y = L.yanil, C = L.calisma, S = L.sonra, V = L.video, N = L.nasil, D = L.dogru, H = L.hak;
    s('ana').innerHTML = b('', A[0], A[1], `<div class="body c3">${A[2].map((p, k) => `<div>${serit(k)}<h3>${L.bas[k]}</h3><p>${p}</p></div>`).join('')}</div>`)
      + b('s', Y[0], Y[1], `<div class="body c3">${Y[2].map(([h, p, n]) => `<div><div class="dots" role="img" aria-label="${noktaAd(n)}">${noktalar(n)}</div><h3>${h}</h3><p>${p}</p></div>`).join('')}</div><a class="more" href="#dogruluk">${Y[3]}</a>`)
      + b('', C[0], '', `<div class="body nums">${C[1].map(([x, y]) => `<div><b>${x}</b><span>${y}</span></div>`).join('')}</div>`)
      + b('s', S[0], S[1], `<div class="body todo">${S[2].map(([h, p], i) => `<div>${icon(['ara', 'kisi', 'kat', 'terazi'][i])}<h3>${h}</h3><p>${p}</p></div>`).join('')}</div>`)
      + `<section class="cta"><div class="wrap"><div><h2>${V[0]}</h2><p>${V[1]}</p></div><a class="b" href="#nasil">${V[2]}</a></div></section>`;
    const sv = ['<rect x="50" y="35" width="220" height="130" rx="8" fill="var(--off)"/><rect x="95" y="35" width="130" height="130" fill="var(--real)" opacity=".6"/><rect x="95" y="35" width="130" height="130" fill="none" stroke="var(--ink)" stroke-width="3"/>', parcalar(),
      `<circle cx="118" cy="100" r="56" fill="var(--real)"/><circle cx="232" cy="100" r="42" fill="var(--un)"/><path d="M178 100h8" stroke="var(--ink)" stroke-width="4" stroke-linecap="round"/><g fill="var(--on)" font-size="19" font-weight="600" text-anchor="middle"><text x="118" y="106">${N[3][0]}</text><text x="232" y="106">${N[3][1]}</text></g>`,
      '<g transform="rotate(-6 160 100)"><rect x="40" y="70" width="240" height="60" rx="10" fill="var(--panel)" stroke="var(--line)" stroke-width="2"/><rect x="50" y="80" width="70" height="40" rx="6" fill="var(--real)"/><rect x="125" y="80" width="70" height="40" rx="6" fill="var(--un)"/><rect x="200" y="80" width="70" height="40" rx="6" fill="var(--ai)"/></g>'];
    s('nasil').innerHTML = `<section class="sec"><div class="wrap steps4">${N[2].map(([h, p], i) => `<div class="st"><svg viewBox="0 0 320 200" aria-hidden="true">${sv[i]}</svg><div><h3 aria-level="2">${h}</h3><p>${p}</p></div></div>`).join('')}</div></section>` + b('s', N[4], '', `<div class="body two"><p>${N[5]}</p><p>${N[6]}</p></div>`);
    const cubuk = ([h, alt, r]) => `<div class="br"><div><b>${h}</b><small>${alt}</small></div><div class="bb" role="img" aria-label="${r.map((v, i) => L.seg[i] + ' ' + yuzde(v)).join(', ')}">${r.map((v, i) => v ? `<i data-w="${v}" data-c="${RENK[i]}">${v >= 6 ? yuzde(v) : ''}</i>` : '').join('')}</div></div>`;
    const alt = (n, t, kay) => `${sayi(n)} ${t}${kay ? ', ' + kay : ''}`;
    /* %2 bütçeli son karar kuralı: val_rest, WildAIGC-Bench, OpenFake, MS COCOAI */
    const G = [[91931, '', [97, 2, 1]], [638, 'WildAIGC-Bench', [52, 25, 23]], [600, 'OpenFake', [44, 23, 33]]];
    const Z = [[91931, '', [0, 1, 99]], [22500, 'MS COCOAI', [1, 2, 97]], [7500, 'MS COCOAI', [19, 25, 56]], [7500, 'MS COCOAI', [35, 27, 38]], [600, 'OpenFake', [15.3, 26.3, 58.3]], [600, 'WildAIGC-Bench', [44, 23, 33]]];
    s('dogruluk').innerHTML = `<section class="sec"><div class="wrap"><div class="leg">${D[2].map((x, i) => `<span data-c="${RENK[i]}">${x}</span>`).join('')}</div><h2 class="grp">${D[3]}</h2><div class="bars">${G.map(([n, k, r], i) => cubuk([D[5][i], alt(n, D[7], k), r])).join('')}</div><h2 class="grp">${D[4]}</h2><div class="bars">${Z.map(([n, k, r], i) => cubuk([D[6][i], alt(n, D[8], k), r])).join('')}</div><p class="note">${D[9]}</p></div></section>`;
    s('sorular').innerHTML = `<section class="sec"><div class="wrap"><div class="q">${L.sss[2].map(([h, p], i) => `<details${i ? '' : ' open'}><summary>${h}</summary><p>${p}</p></details>`).join('')}</div></div></section>`;
    const ikili = x => `<section class="sec"><div class="wrap two">${x.map(([h, p]) => `<div><h3 aria-level="2">${h}</h3><p>${p}</p></div>`).join('')}</div></section>`;
    s('hakkinda').innerHTML = ikili([H[2], H[3], ...H[4]]);
    s('gizlilik').innerHTML = ikili(L.gizlilik[2]);
    sus(document.querySelector('main'));
  };
  const baslik = () => { const t = { nasil: L.nasil, dogruluk: L.dogru, sorular: L.sss, hakkinda: L.hak, gizlilik: L.gizlilik }[sayfa]; if (t) { $('pt').textContent = t[0]; $('pp').textContent = t[1]; } document.title = t ? `${t[0]} · Realis` : L.baslik; };

  /* ---------- tema ---------- */
  const koyuMu = () => (document.documentElement.dataset.theme || (matchMedia('(prefers-color-scheme:dark)').matches ? 'dark' : 'light')) === 'dark';
  const temaYaz = () => { const k = koyuMu(), ad = L.tema[k ? 1 : 0]; $('tema').innerHTML = icon(k ? 'gunes' : 'ay'); $('tema').title = ad; $('tema').setAttribute('aria-label', ad); };

  /* ---------- sonucu resim olarak indirme (tarayıcıda çizilir, hiçbir yere gönderilmez) ---------- */
  const indir = async () => {
    const { kart } = son, m = dil === 'tr' ? son.metin : son.metin_en, k = KARAR.indexOf(kart.karar), renk = ['#79b0ff', '#bcc6dd', '#ff9d61'][k];
    const W = 1200, P = 56, X = 640, GEN = W - P - X, yazi = '"Red Hat Text", "Segoe UI", system-ui, sans-serif';
    const c = document.createElement('canvas'), x = c.getContext('2d');
    const satirlar = (t, font, gen) => { x.font = font; const o = ['']; for (const s of t.split(' ')) { const a = o[o.length - 1], b = a ? a + ' ' + s : s; if (a && x.measureText(b).width > gen) o.push(s); else o[o.length - 1] = b; } return o; };
    const B = { baslik: `700 42px ${yazi}`, alt: `400 23px ${yazi}`, orta: `600 23px ${yazi}`, kucuk: `400 20px ${yazi}` };
    const s1 = satirlar(m.baslik, B.baslik, GEN), s2 = satirlar(m.govde[0], B.alt, GEN), s3 = satirlar(m.govde[1], B.alt, GEN);
    const ust = 150, pic = $('pic'), olcek = Math.min((X - P - 50) / pic.naturalWidth, 520 / pic.naturalHeight), gw = pic.naturalWidth * olcek, gh = pic.naturalHeight * olcek;
    const metinH = s1.length * 50 + 14 + s2.length * 32 + 34 + 54 + 46 + 34 + s3.length * 32, H = Math.round(ust + Math.max(gh, metinH) + 120);
    c.width = W; c.height = H;
    const g = x.createRadialGradient(W * .6, H * .3, 0, W * .6, H * .3, W); g.addColorStop(0, '#234a9c'); g.addColorStop(.5, '#12306f'); g.addColorStop(1, '#0b1f4b');
    x.fillStyle = g; x.fillRect(0, 0, W, H);
    const yuvarlak = (a, b, w, h, r) => { x.beginPath(); x.roundRect(a, b, w, h, r); };
    const logo = new Image(); logo.src = '/static/logo.svg'; await logo.decode(); x.drawImage(logo, P, 44, 62, 62);
    x.fillStyle = '#fff'; x.font = `700 36px ${yazi}`; x.fillText('Realis', P + 80, 76); x.fillStyle = '#d5e1fb'; x.font = B.kucuk; x.fillText(L.etiket, P + 80, 104);
    x.save(); yuvarlak(P, ust, gw, gh, 18); x.clip(); x.drawImage(pic, P, ust, gw, gh); x.restore();
    let y = ust + 38;
    const bas = (ss, font, r, sat) => { x.font = font; x.fillStyle = r; for (const t of ss) { x.fillText(t, X, y); y += sat; } };
    bas(s1, B.baslik, renk, 50); y += 4; bas(s2, B.alt, '#e6edfd', 32); y += 14;
    const gen = (GEN - 12) / 3;
    L.seg.forEach((t, i) => { x.fillStyle = i === k ? renk : '#ffffff22'; yuvarlak(X + i * (gen + 6), y, gen, 54, 10); x.fill(); x.fillStyle = i === k ? '#0a1430' : '#d5e1fb'; x.font = `${i === k ? 600 : 400} 20px ${yazi}`; x.textAlign = 'center'; x.fillText(t, X + i * (gen + 6) + gen / 2, y + 34); x.textAlign = 'left'; });
    y += 54 + 46; bas([L.guven], B.orta, '#fff', 34); bas(s3, B.alt, '#e6edfd', 32);
    x.fillStyle = '#ffffff33'; x.fillRect(P, H - 84, W - 2 * P, 1); x.font = B.kucuk; x.fillStyle = '#d5e1fb'; x.fillText(L.alt, P, H - 42);
    const tarih = new Date().toLocaleDateString(dil === 'tr' ? 'tr-TR' : 'en-GB', { day: 'numeric', month: 'long', year: 'numeric' }); x.textAlign = 'right'; x.fillText(tarih, W - P, H - 42);
    const b = await new Promise(r => c.toBlob(r, 'image/png')), u = URL.createObjectURL(b);
    Object.assign(document.createElement('a'), { href: u, download: `realis-${new Date().toISOString().slice(0, 10)}.png` }).click();
    setTimeout(() => URL.revokeObjectURL(u), 10000);
  };

  const DIC = { foto: $('dic').innerHTML, video: '<rect x="5" y="11" width="27" height="26" rx="5"/><path d="M32 21l11-6v18l-11-6"/>' };
  const turYaz = () => {
    const v = tur === 'video', [f, w] = $('tur').children;
    $('d1').textContent = v ? L.video1 : L.birak; $('d2').textContent = v ? L.video2 : L.gizli; $('drop').classList.toggle('bekle', v); $('dic').innerHTML = DIC[tur];
    f.textContent = L.tur[0]; w.children[0].textContent = L.tur[1]; w.children[1].textContent = L.tur[2];
    f.setAttribute('aria-pressed', !v); w.setAttribute('aria-pressed', v); $('tur').setAttribute('aria-label', L.tur[3]);
  };
  const turSec = t => { tur = t; hataYaz(''); turYaz(); };
  const ornekYaz = () => {
    $('ornekler').hidden = !ORNEK.length;
    $('pick').innerHTML = ORNEK.map((x, i) => `<button type="button" data-i="${i}"><img src="${API}/samples/${x.id}/image" alt=""><span>${x.ad[dil]}</span></button>`).join('');
  };
  const ciz = () => {
    L = T[dil]; document.documentElement.lang = dil;
    document.querySelectorAll('[data-t]').forEach(e => { e.textContent = L[e.dataset.t]; });
    $('nav').setAttribute('aria-label', L.navad); document.querySelectorAll('#nav a').forEach((a, i) => { a.textContent = L.nav[i]; });
    $('f1').textContent = L.nav[3]; $('f2').textContent = L.nav[4]; $('f3').textContent = L.gizlilik[0]; $('pic').alt = L.resim;
    document.querySelectorAll('#dil button').forEach(x => x.setAttribute('aria-pressed', x.dataset.d === dil));
    turYaz(); say(); ornekYaz(); sayfaYaz(); baslik(); hataYaz(hatali);
    temaYaz(); if (son) yaz();
  };
  const git = () => {
    const h = location.hash.slice(1);
    sayfa = ['nasil', 'dogruluk', 'sorular', 'hakkinda', 'gizlilik'].includes(h) ? h : 'ana';
    document.querySelectorAll('[data-page]').forEach(e => { e.hidden = e.dataset.page !== sayfa; });
    app.hidden = sayfa !== 'ana'; $('title').hidden = sayfa === 'ana'; baslik();
    document.querySelectorAll('#nav a').forEach(a => a.hash === '#' + sayfa ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'));
    scrollTo({ top: 0 });
  };

  /* ---------- olaylar ---------- */
  $('dil').onclick = e => { const b = e.target.closest('button'); if (b) { dil = b.dataset.d; kaydet('dil', dil); ciz(); } };
  $('tur').onclick = e => { const b = e.target.closest('button'); if (b) turSec(b.dataset.m); };
  $('pick').onclick = e => { const b = e.target.closest('button'); if (b) { turSec('foto'); ornekVer(ORNEK[+b.dataset.i]); } };
  $('drop').onclick = () => { if (tur === 'foto') $('dosya').click(); };
  $('dosya').onchange = e => { const f = e.target.files[0]; e.target.value = ''; dosyaVer(f); };
  $('tema').onclick = () => { const t = koyuMu() ? 'light' : 'dark'; document.documentElement.dataset.theme = t; kaydet('tema', t); temaYaz(); };
  matchMedia('(prefers-color-scheme:dark)').addEventListener('change', temaYaz);
  $('atla').onclick = e => { e.preventDefault(); $(sayfa === 'ana' ? 'app' : 'title').focus(); };
  $('indir').onclick = () => indir().catch(() => {});
  $('skip').onclick = () => gecti();
  $('again').onclick = () => { basa(); scrollTo({ top: 0 }); $('drop').focus({ preventScroll: true }); };
  for (const a of [$('logo'), $('nav').children[0]]) a.addEventListener('click', () => { if (sayfa === 'ana') basa(); });
  let derin = 0;
  const dosyali = e => e.dataTransfer && [...e.dataTransfer.types].includes('Files');
  addEventListener('dragenter', e => { if (dosyali(e)) { derin++; $('drop').classList.add('ust'); } });
  addEventListener('dragleave', e => { if (dosyali(e) && --derin <= 0) { derin = 0; $('drop').classList.remove('ust'); } });
  addEventListener('dragover', e => { if (dosyali(e)) e.preventDefault(); });
  addEventListener('drop', e => { if (!dosyali(e)) return; e.preventDefault(); derin = 0; $('drop').classList.remove('ust'); dosyaVer(e.dataTransfer.files[0]); });
  addEventListener('paste', e => { const f = [...(e.clipboardData?.files || [])][0]; if (f) dosyaVer(f); });
  addEventListener('hashchange', () => { git(); $(sayfa === 'ana' ? 'app' : 'title').focus({ preventScroll: true }); });   /* ekran okuyucu yeni sayfayı duyurur */

  ciz(); git();
  al(`${API}/samples`).then(r => r.json()).then(o => { ORNEK = o; ornekYaz(); }, () => {});
  al(`${API}/score-distribution`).then(r => r.json()).then(g => { GOSTERGE = g; if (son) yaz(); }, () => {});
})();
