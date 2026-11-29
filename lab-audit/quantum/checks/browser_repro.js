// Paste into the console of harness.html (served as in browser_exercise.js): reproduces the on-screen findings.
await (async () => {
  const sleep = ms => new Promise(r => setTimeout(r, ms)), out = {};
  const load = async f => { const fr = document.createElement('iframe'); fr.style.cssText = 'width:1100px;height:800px'; document.body.appendChild(fr);
    await new Promise(r => { fr.onload = r; fr.src = 'labs_h/' + f; }); await sleep(300); return [fr.contentWindow, fr.contentDocument]; };
  const text = (d, id) => d.getElementById(id).textContent.trim();
  const set = (w, d, id, v) => { const e = d.getElementById(id); e.value = v; e.dispatchEvent(new w.Event('input', { bubbles: true })); };
  let [w, d] = await load('surface_code_lab.html');
  d.getElementById('clearBtn').click();
  { const c = d.getElementById('gridCanvas'), r = c.getBoundingClientRect(), step = Math.min((Math.floor(r.width) - 76) / 4, (Math.floor(r.height) - 72) / 4),
      ox = (Math.floor(r.width) - step * 4) / 2, oy = (Math.floor(r.height) - step * 4) / 2;
    for (let col = 0; col < 5; col++) c.dispatchEvent(new w.PointerEvent('pointerdown', { clientX: r.left + ox + col * step, clientY: r.top + oy, bubbles: true })); }
  out.lab7_full_row = [text(d, 'defectCount'), text(d, 'logicalBadge')];
  [w, d] = await load('contextuality_magic_viz.html');
  let n = 0; for (let k = 0; k < 9; k++) { const cells = [...d.querySelectorAll('#magicGrid button')]; cells[k].click(); n++; }
  out.lab54_cells = [n, text(d, 'classicalScorePill')];
  d.querySelector('[data-tab="magic"]').click(); d.querySelector('[data-p="18"]').click(); out.lab54_18pct = text(d, 'magicPhasePill');
  [w, d] = await load('josephson_squid_viz.html');
  d.querySelector('[data-tab="shapiro"]').click(); await sleep(300); out.lab60_default = [text(d, 'valVavg'), text(d, 'valStepN')];
  d.querySelector('[data-preset="overdamped"]').click(); await sleep(300); out.lab60_overdamped_1_40 = text(d, 'valVavg');
  [w, d] = await load('phononic_topological_sound_viz.html');
  d.querySelector('[data-tab="bragg"]').click(); set(w, d, 'slBrM2', 4.5); set(w, d, 'slBrW', 1.58); await sleep(1500); out.lab84_badge = text(d, 'brBadge');
  d.querySelector('[data-tab="meta"]').click(); d.querySelector('[data-mw="1.120"]').click(); out.lab84_preset = text(d, 'mmBadge');
  d.querySelector('[data-mw="0.82"]').click(); out.lab84_positive = d.getElementById('mmMetrics').textContent.replace(/\s+/g, ' ');
  [w, d] = await load('qkd_bb84_e91_bell_viz.html');
  d.getElementById('tabBtn1').click(); set(w, d, 'slE91Q', 12); out.lab91_pill = text(d, 't1StatusPill');
  [w, d] = await load('fibonacci_bell_viz.html'); out.lab9 = [text(d, 'braidReadout'), text(d, 'stateReadout')];
  [w, d] = await load('tunneling_wigner_viz.html'); d.getElementById('btnCat').click(); out.lab12_cat = text(d, 'wigStat');
  return out;
})();
