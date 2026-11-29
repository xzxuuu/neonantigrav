// Lab 14 (penrose_hofstadter_viz.html), page side. Run from repo root: node lab-audit/batch-01-17/checks/lab14.js [dumpfile]
const fs = require('fs');
const { load } = require('./harness');
const h = load('penrose_hofstadter_viz.html');
const $ = h.els, get = (c) => h.run(c);
for (let g = 1; g <= 5; g++) {
  $.genSlider.value = String(g); $.genSlider.fire('input');
  const T = get('cachedTris'), angles = {};
  for (const [t, ax, ay, bx, by, cx, cy] of T) {
    const a = Math.abs(Math.atan2((bx - ax) * (cy - ay) - (by - ay) * (cx - ax), (bx - ax) * (cx - ax) + (by - ay) * (cy - ay))) * 180 / Math.PI;
    angles[t + ':' + Math.round(a)] = (angles[t + ':' + Math.round(a)] || 0) + 1;
  }
  const area = T.reduce((s, [, ax, ay, bx, by, cx, cy]) => s + Math.abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) / 2, 0);
  console.log(`gen ${g}: type:apex-angle counts ${JSON.stringify(angles)} total area ${area.toFixed(6)} (decagon ${(5 * Math.sin(Math.PI / 5)).toFixed(6)}) readout "${$.ratioReadout.textContent}"`);
}
// Bragg mode: radii actually drawn
const arcs = [], ctx = $.penroseCanvas.getContext('2d');
ctx.arc = (x, y, r) => arcs.push(r);
h.texts.length = 0;
$.braggBtn.fire('click');
const R = Math.min(600, 400) * 0.44, ringR = [...new Set(arcs.filter((r) => r > 20).map((r) => +(r / R).toFixed(4)))];
console.log('Bragg ring radii drawn (units of patch radius):', ringR, 'successive ratios:', ringR.slice(1).map((r, i) => (r / ringR[i]).toFixed(3)).join(' '));
console.log('Bragg texts:', h.texts.join(' | '), '| readout:', $.ratioReadout.textContent);
$.genSlider.value = '1'; arcs.length = 0; $.genSlider.fire('input');
console.log('with Gen=1 in Bragg mode, radii:', [...new Set(arcs.filter((r) => r > 20).map((r) => +(r / R).toFixed(4)))]);
// alpha readout while dragging
const drag = (a) => { $.hofCanvas.fire('pointerdown', { clientX: 34 + a * (600 - 48) }); $.hofCanvas.fire('pointerup'); return $.alphaReadout.textContent; };
for (const a of [0.607, 0.6180339887, 0.629, 0.64, 0, 1]) console.log('cursor at alpha', a, '-> readout:', drag(a));
$.iprBtn.fire('click'); console.log('IPR mode readout:', $.alphaReadout.textContent);
const out = { BUTTERFLY: get('BUTTERFLY'), AA_LAM: get('AA_LAM'), AA_IPR: get('AA_IPR'),
  verts: (() => { const m = new Map(); for (const t of get('buildPenrose(5)')) for (const i of [1, 3, 5]) m.set(t[i].toFixed(4) + ',' + t[i + 1].toFixed(4), [t[i], t[i + 1]]); return [...m.values()]; })() };
if (process.argv[2]) fs.writeFileSync(process.argv[2], JSON.stringify(out));
