// Lab 17 (gauss_minkowski_viz.html). Run from repo root: node lab-audit/batch-01-17/checks/lab17.js
const { load } = require('./harness');
const h = load('gauss_minkowski_viz.html');
const $ = h.els, g = (c) => h.run(c);
// Mobius: the arrow the page draws vs the surface normal obtained by finite differences
const R = 1.45;
const pt = (u, s) => [(R + s * Math.cos(u / 2)) * Math.cos(u), s * Math.sin(u / 2), (R + s * Math.cos(u / 2)) * Math.sin(u)];
const arrows = [];
const ctx = $.topoCanvas.getContext('2d');
let last;
ctx.moveTo = (x, y) => { last = [x, y]; };
ctx.lineTo = (x, y) => { if (ctx.lineWidth === 2.6) arrows.push([last, [x, y]]); };
const proj = g('proj3');
let worst = 0;
for (const u of [0.3, 2, 6.28, 8, 12]) {
  g(`walkU=${u}; drawTopo()`);
  const e = 1e-6, a = pt(u + e, 0).map((v, i) => (v - pt(u - e, 0)[i]) / (2 * e)), b = pt(u, e).map((v, i) => (v - pt(u, -e)[i]) / (2 * e));
  let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  n = n.map((v) => v / Math.hypot(...n));
  const tip = pt(u, 0).map((v, i) => v + 0.68 * n[i]);
  const want = proj(...tip, 300, 200, 400 * 0.21), got = arrows.at(-1)[1];
  worst = Math.max(worst, Math.hypot(want[0] - got[0], want[1] - got[1]));
  console.log(`u=${u}: readout "${$.topoReadout.textContent}", n.n0 = ${n[1].toFixed(3)} at this u`);
}
console.log('max arrow-tip error (px):', worst.toExponential(1), '| n(2pi).n(0) = -1, n(4pi).n(0) = +1 by the formula');
// torus curvature integral for the page's torus
let pos = 0, neg = 0; const N = 20000;
for (let i = 0; i < N; i++) { const v = (i + 0.5) / N * 2 * Math.PI, K = Math.cos(v) / (0.56 * (1.35 + 0.56 * Math.cos(v))), dA = 0.56 * (1.35 + 0.56 * Math.cos(v)); (K > 0 ? (pos += K * dA) : (neg += K * dA)); }
const f = 2 * Math.PI * 2 * Math.PI / N;
console.log('torus: int K>0 =', (pos * f / Math.PI).toFixed(5), 'pi, int K<0 =', (neg * f / Math.PI).toFixed(5), 'pi');
console.log('|K| inner/outer equator:', ((1.35 + 0.56) / (1.35 - 0.56)).toFixed(2), '(page shades both with the same opacity)');
g("topoMode='torus'; drawTopo()"); console.log('torus readout:', $.topoReadout.textContent);
// Minkowski
for (const b of [-0.85, 0, 0.55, 0.85]) {
  $.betaSlider.value = String(b); $.betaSlider.fire('input');
  console.log(`beta ${b}: "${$.betaVal.textContent}" "${$.relReadout.textContent}" expected gamma ${(1 / Math.sqrt(1 - b * b)).toFixed(2)} eta ${Math.atanh(b).toFixed(2)}`);
}
console.log('0.6c (+) 0.8c =', ((0.6 + 0.8) / (1 + 0.48)).toFixed(4));
