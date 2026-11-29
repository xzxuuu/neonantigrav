// Lab 3 (e8_mandala_viz.html). Run from repo root: node lab-audit/batch-01-17/checks/lab03.js
const { load } = require('./harness');
const p = load('e8_mandala_viz.html');
const get = (n) => p.run(n);
const R = get('ROOTS'), E = get('EDGES'), U1 = get('U1'), U2 = get('U2'), W1 = get('W1'), W2 = get('W2'), P1 = get('P1'), P2 = get('P2');
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
console.log('roots', R.length, 'distinct', new Set(R.map(String)).size, 'norms^2', [...new Set(R.map((r) => dot(r, r)))], 'edges', E.length);
const B = [U1, U2, W1, W2];
console.log('Gram of (U1,U2,W1,W2):', B.map((a) => B.map((b) => dot(a, b).toFixed(4)).join(' ')).join(' | '));
for (const [name, P] of [['plane 1', P1], ['plane 7', P2]]) {
  const groups = {};
  for (const [x, y] of P) { const k = Math.hypot(x, y).toFixed(3); (groups[k] ||= []).push(Math.atan2(y, x)); }
  console.log(name, 'radius:count', Object.entries(groups).sort((a, b) => a[0] - b[0]).map(([k, v]) => k + ':' + v.length).join(' '));
  // 30-fold: rotating by 12 degrees must map the point set onto itself
  const rot = Math.PI / 15, c = Math.cos(rot), s = Math.sin(rot);
  let worst = 0;
  for (const [x, y] of P) worst = Math.max(worst, Math.min(...P.map(([u, v]) => Math.hypot(c * x - s * y - u, s * x + c * y - v))));
  console.log('  max mismatch after 12 deg rotation', worst.toExponential(2));
}
// Zamolodchikov masses from the closed forms (units of m1)
const C = (a) => Math.cos(a);
const m2 = 2 * C(Math.PI / 5), m = [1, m2, 2 * C(Math.PI / 30), 2 * m2 * C(7 * Math.PI / 30), 2 * m2 * C(2 * Math.PI / 15), 2 * m2 * C(Math.PI / 30),
  4 * m2 * C(Math.PI / 5) * C(7 * Math.PI / 30), 4 * m2 * C(Math.PI / 5) * C(2 * Math.PI / 15)];
const MASSES = get('MASSES'), RN = get('RING_NORM');
console.log('closed-form masses ', m.map((x) => x.toFixed(4)).join(' '));
console.log('page MASSES        ', MASSES.join(' '));
console.log('page ring radii/r1 ', RN.map((x) => x.toFixed(4)).join(' '));
console.log('max |mass - closed|', Math.max(...m.map((x, i) => Math.abs(x - MASSES[i]))).toExponential(2), ' max |ring - closed|', Math.max(...m.map((x, i) => Math.abs(x - RN[i]))).toExponential(2));
console.log('golden pairs m2/m1 m6/m3 m7/m4 m8/m5', [m[1] / m[0], m[5] / m[2], m[6] / m[3], m[7] / m[4]].map((x) => x.toFixed(6)).join(' '));
console.log('script pairs r[i+4]/r[i] (labelled "phi" in proofs/e8_moonshine_lab.py)', [0, 1, 2, 3].map((i) => (m[i + 4] / m[i]).toFixed(4)).join(' '));
// buttons / slider extremes
for (const v of ['0', '90']) { p.els.tilt8Slider.value = v; p.els.tilt8Slider.fire('input'); console.log('tilt', v, '->', p.els.e8Sub.textContent); }
p.els.edgeBtn.fire('click'); p.els.spinBtn.fire('click');
console.log(p.els.edgeBtn.textContent, '|', p.els.spinBtn.textContent);
