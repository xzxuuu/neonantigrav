// Lab 4 (gaussian_celestial_viz.html). Run from repo root: node lab-audit/batch-01-17/checks/lab04.js
const { load } = require('./harness');
// The page wraps everything in an IIFE; unwrap it so its functions are reachable.
const fs = require('fs');
const src = fs.readFileSync('labs/gaussian_celestial_viz.html', 'utf8');
const body = src.match(/<script>\s*\(\(\) => \{([\s\S]*?)\}\)\(\);\s*<\/script>/)[1];
const { els, texts, run } = load('gaussian_celestial_viz.html');
run('var __g = (() => {' + body + '\nreturn {gPrimes, computeMoatBFS, ulamCells, eulerSet, stars, constellations, BOX};})();');
const g = run('__g');

// independent Gaussian primality and moat, large box
const isP = (n) => { if (n < 2) return false; for (let d = 2; d * d <= n; d++) if (n % d === 0) return false; return true; };
const isG = (a, b) => (a && b) ? isP(a * a + b * b) : (isP(Math.abs(a + b)) && Math.abs(a + b) % 4 === 3);
function moat(stepSq, box) {
  const key = (a, b) => (a + box) * (2 * box + 1) + (b + box);
  const seen = new Set([key(1, 1)]), q = [[1, 1]]; let far = [1, 1], edge = false;
  const L = Math.floor(Math.sqrt(stepSq));
  for (let h = 0; h < q.length; h++) {
    const [a, b] = q[h];
    if (a * a + b * b > far[0] ** 2 + far[1] ** 2) far = [a, b];
    if (Math.abs(a) >= box - 2 || Math.abs(b) >= box - 2) edge = true;
    for (let x = -L; x <= L; x++) for (let y = -L; y <= L; y++) {
      if (!(x || y) || x * x + y * y > stepSq) continue;
      const c = a + x, d = b + y;
      if (Math.abs(c) > box || Math.abs(d) > box || seen.has(key(c, d)) || !isG(c, d)) continue;
      seen.add(key(c, d)); q.push([c, d]);
    }
  }
  return { count: q.length, maxR: Math.hypot(...far).toFixed(3), far, touchesBox: edge };
}
for (const [label, s2, step] of [['sqrt2', 2, 1.415], ['2', 4, 2.001], ['sqrt8', 8, 2.829]]) {
  const m = g.computeMoatBFS(step);
  console.log('step', label, 'page:', m.count, m.maxR.toFixed(3), m.touchesEdge ? 'escapes box' : 'trapped', '| independent (box 150):', JSON.stringify(moat(s2, 150)), '| script box 40:', moat(s2, 40).count, moat(s2, 40).maxR);
}
console.log('page Gaussian primes agree with independent test:', (() => { let n = 0; for (let a = -24; a <= 24; a++) for (let b = -24; b <= 24; b++) if (isG(a, b)) n++; return [n, g.gPrimes.length, g.gPrimes.every((p) => isG(p.a, p.b))]; })());

// Euler polynomial in the page's Ulam spiral
const euler = []; for (let n = 0; n < 40; n++) euler.push(n * n + n + 41);
console.log('Euler 40 values all prime:', euler.every(isP), '| ulam primes', g.ulamCells.length);
const pos = g.ulamCells.filter((c) => c.euler).sort((a, b) => a.k - b.k);
console.log('highlighted', pos.length, 'first 12 positions (k:x,y):', pos.slice(0, 12).map((c) => `${c.k}:${c.x},${c.y}`).join('  '));
const onDiag = pos.filter((c) => Math.abs(c.x) === Math.abs(c.y)).length;
const best = {};
for (const c of pos) for (const [nm, v] of [['x-y', c.x - c.y], ['x+y', c.x + c.y]]) best[nm + '=' + v] = (best[nm + '=' + v] || 0) + 1;
console.log('on a diagonal through the centre (|x|=|y|):', onDiag, '| most on any single diagonal line:', Object.entries(best).sort((a, b) => b[1] - a[1])[0]);

// Celestial sphere: aberration vs z' = exp(-eta) z, and circles stay circles
const stereo = (v) => [v.x / (1 + v.z), v.y / (1 + v.z)];
for (const beta of [-0.95, 0, 0.75, 0.95]) {
  const gam = 1 / Math.sqrt(1 - beta * beta), sh = Math.sqrt((1 - beta) / (1 + beta));
  let worst = 0, res = 0;
  for (const s of g.stars) {
    const d = 1 + beta * s.z;
    const b = { x: s.x / (gam * d), y: s.y / (gam * d), z: (s.z + beta) / d };
    const [u, v] = stereo(b), [a, c] = stereo(s);
    worst = Math.max(worst, Math.hypot(u - sh * a, v - sh * c) / (1 + Math.hypot(u, v)));
  }
  for (const con of g.constellations) {
    const P = con.pts.map(stereo).map(([a, b]) => [sh * a, sh * b]);
    const [p0, p1, p2] = [P[0], P[21], P[42]];
    const D = 2 * (p0[0] * (p1[1] - p2[1]) + p1[0] * (p2[1] - p0[1]) + p2[0] * (p0[1] - p1[1]));
    const sq = (p) => p[0] ** 2 + p[1] ** 2;
    const cx = (sq(p0) * (p1[1] - p2[1]) + sq(p1) * (p2[1] - p0[1]) + sq(p2) * (p0[1] - p1[1])) / D;
    const cy = (sq(p0) * (p2[0] - p1[0]) + sq(p1) * (p0[0] - p2[0]) + sq(p2) * (p1[0] - p0[0])) / D;
    const R = Math.hypot(p0[0] - cx, p0[1] - cy);
    res = Math.max(res, ...P.map((p) => Math.abs(Math.hypot(p[0] - cx, p[1] - cy) - R) / R));
  }
  els.betaSlider.value = String(beta); els.betaSlider.fire('input');
  console.log(`beta=${beta}: Lorentz vs Mobius err ${worst.toExponential(1)}, circle residual ${res.toExponential(1)}; readout "${els.betaVal.textContent}" "${els.rightStat.textContent}" expected e^-eta=${sh.toFixed(2)} gamma=${gam.toFixed(2)}`);
}
els.btnUlam.fire('click'); console.log('ulam:', els.leftSub.textContent, '|', els.leftStat.textContent);
els.btnGauss.fire('click'); console.log('gauss:', els.leftStat.textContent);
