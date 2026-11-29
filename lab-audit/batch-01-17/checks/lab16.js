// Lab 16 (noether_higgs_viz.html). Run from repo root: node lab-audit/batch-01-17/checks/lab16.js
const { load } = require('./harness');
const h = load('noether_higgs_viz.html');
const $ = h.els, g = (c) => h.run(c);
const state = () => g('({p1,p2,v1,v2,pot,stepVerlet,MU,LAM})');
const Q = () => { const s = state(); return s.p1 * s.v2 - s.p2 * s.v1; };
const E = () => { const s = state(); return 0.5 * (s.v1 ** 2 + s.v2 ** 2) + s.pot(s.p1 ** 2 + s.p2 ** 2); };
const step = g('stepVerlet');
console.log('V(0)', g('V0'), 'V(vacuum r=1)', g('pot(1)'));
for (const id of [null, 'ssbBtn', 'higgsBtn', 'goldBtn']) {
  if (id) $[id].fire('click');
  const q0 = Q(), e0 = E(); let dq = 0, de = 0, rmin = 9, rmax = 0, last = 0;
  for (let i = 0; i < 20000; i++) { step(0.014); dq = Math.max(dq, Math.abs(Q() - q0)); de = Math.max(de, Math.abs(E() - e0)); const r = Math.hypot(g('p1'), g('p2')); rmin = Math.min(rmin, r); rmax = Math.max(rmax, r); last = r; }
  h.frames(1);
  console.log(`${id || 'initial'}: Q0=${q0.toFixed(4)} drift ${dq.toExponential(1)} | E0=${e0.toFixed(4)} drift ${de.toExponential(1)} | |phi| ranges ${rmin.toFixed(3)}..${rmax.toFixed(3)} after 20000 steps | readout "${$.noetherReadout.textContent}"`);
}
// small radial oscillation frequency with the page's integrator
g('p1=1.001; p2=0; v1=0; v2=0');
let prev = 0.001, cross = [], t = 0;
for (let i = 0; i < 20000; i++) { step(0.014); t += 0.014; const d = g('p1') - 1; if (prev < 0 && d >= 0) cross.push(t - 0.014 * d / (d - prev)); prev = d; }
console.log('radial frequency', (2 * Math.PI * (cross.length - 1) / (cross.at(-1) - cross[0])).toFixed(4), 'sqrt2*mu =', (Math.SQRT2 * 1.5).toFixed(4));

// true static global-vortex profile for THIS potential: f'' + f'/r - n^2 f/r^2 + mu^2 f (1 - f^2) = 0
function profile(n, mu2, R = 12, N = 600) {
  const dr = R / N; let f = Array.from({ length: N + 1 }, (_, i) => Math.tanh(i * dr)); f[0] = 0; f[N] = 1 - n * n / (2 * mu2 * R * R);
  for (let it = 0; it < 200; it++) {            // Newton, tridiagonal
    const a = [], b = [], c = [], d = [];
    for (let i = 1; i < N; i++) {
      const r = i * dr, F = (f[i + 1] - 2 * f[i] + f[i - 1]) / dr ** 2 + (f[i + 1] - f[i - 1]) / (2 * dr * r) - n * n * f[i] / r ** 2 + mu2 * f[i] * (1 - f[i] ** 2);
      a[i] = 1 / dr ** 2 - 1 / (2 * dr * r); c[i] = 1 / dr ** 2 + 1 / (2 * dr * r); b[i] = -2 / dr ** 2 - n * n / r ** 2 + mu2 * (1 - 3 * f[i] ** 2); d[i] = -F;
    }
    for (let i = 2; i < N; i++) { const m = a[i] / b[i - 1]; b[i] -= m * c[i - 1]; d[i] -= m * d[i - 1]; }
    const x = []; x[N - 1] = d[N - 1] / b[N - 1];
    for (let i = N - 2; i > 0; i--) x[i] = (d[i] - c[i] * x[i + 1]) / b[i];
    let max = 0; for (let i = 1; i < N; i++) { f[i] += x[i]; max = Math.max(max, Math.abs(x[i])); }
    if (max < 1e-12) break;
  }
  return (r) => f[Math.round(r / dr)];
}
for (const n of [1, 2]) {
  const f = profile(n, 2.25);
  console.log(`n=${n}  r: true f(r) vs page tanh(0.85 r):`, [0.4, 0.8, 1.2, 2, 2.8].map((r) => `${r}: ${f(r).toFixed(3)}/${Math.tanh(0.85 * r).toFixed(3)}`).join('  '));
}
const f1 = profile(1, 1);
console.log('profile with coefficient 1 (what the script solves): f(1)=', f1(1).toFixed(3), 'f(2)=', f1(2).toFixed(3), '| page potential needs coefficient 2.25: f(1)=', profile(1, 2.25)(1).toFixed(3));
// buttons
for (const b of ['1', '2', '-1', 'pair']) { g(`vortexMode='${b}'; drawVortex()`); console.log(b, '->', $.vortexReadout.textContent); }
