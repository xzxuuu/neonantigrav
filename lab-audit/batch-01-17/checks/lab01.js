// Lab 1 (circumpunct_mirror.html). Run from repo root: node lab-audit/batch-01-17/checks/lab01.js
const { load } = require('./harness');
const p = load('circumpunct_mirror.html');
const zeros = p.run('ZETA_ZEROS');
console.log('N zeros in page', zeros.length);
// Page curve f(x) = -sum cos(gamma_n ln x), exactly as drawZeta builds it.
const f = (x, N) => { let s = 0; for (let k = 0; k < N; k++) s -= Math.cos(zeros[k] * Math.log(x)); return s; };
const xs = []; for (let x = 1.4; x <= 24.5; x += 0.001) xs.push(x);
const primes = [2, 3, 5, 7, 11, 13, 17, 19, 23], pp = [2, 3, 4, 5, 7, 8, 9, 11, 13, 16, 17, 19, 23];
for (const N of [1, 2, 5, 10, 15, 20, 24, 30]) {
  const v = xs.map((x) => f(x, N));
  const peaks = [];
  for (let i = 1; i < v.length - 1; i++) if (v[i] > v[i - 1] && v[i] >= v[i + 1]) peaks.push([xs[i], v[i]]);
  const near = primes.map((q) => Math.min(...peaks.map((a) => Math.abs(a[0] - q))));
  const k = pp.length;
  const top = [...peaks].sort((a, b) => b[1] - a[1]).slice(0, k);
  const hit = top.filter((a) => pp.some((q) => Math.abs(a[0] - q) < 0.25)).length;
  console.log(`N=${N} peaks=${peaks.length} nearest-peak distance at primes: ${near.map((d) => d.toFixed(2)).join(' ')} | of ${k} tallest peaks, ${hit} within 0.25 of a prime power`);
}
// Pointer extremes and the 1/z readout
const c = p.els.poincareCanvas;
for (const [x, y] of [[300, 200], [600, 0], [414, 200], [250, 150]]) {
  c.fire('pointerdown', { clientX: x, clientY: y });
  console.log(p.els.dualReadout.textContent, '|', p.els.coordReadout.textContent);
}
p.els.zerosSlider.value = '1'; p.texts.length = 0; p.els.zerosSlider.fire('input');
console.log(p.texts.filter((t) => t.includes('lock')));
