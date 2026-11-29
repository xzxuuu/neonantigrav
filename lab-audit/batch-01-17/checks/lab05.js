// Lab 5 (apollonian_ford_viz.html). Run from repo root: node lab-audit/batch-01-17/checks/lab05.js
const fs = require('fs');
const { load } = require('./harness');
const src = fs.readFileSync('labs/apollonian_ford_viz.html', 'utf8');
const body = src.match(/<script>\s*\(\(\) => \{([\s\S]*?)\}\)\(\);\s*<\/script>/)[1];
const h = load('apollonian_ford_viz.html');
h.run('var __a = (() => {' + body + `
return { gen(g, m) { curGasket = g; maxB = m; generateApol(); updateApolUI(); return apolCircles; }, GASKETS,
  ford(q, zoom) { qMax = q; zoomPhi = zoom; targetMinX = zoom ? INV_PHI - 0.145 : -0.02; targetMaxX = zoom ? INV_PHI + 0.145 : 1.02; buildFordCircles(); updateFordUI(); return fordList; } };})();`);
const a = h.run('__a');

// Independent generator: complete packing = orbit under all four reflections (no ">" pruning).
// Circles are keyed by (b, bz) so equal curvatures at different places stay distinct.
function complete(seed, limit) {
  const key = (c) => `${c.b}|${c.wx.toFixed(4)}|${c.wy.toFixed(4)}`;
  const circles = new Map(seed.map((c) => [key(c), c]));
  const quads = new Set(), q = [seed];
  while (q.length) {
    const Q = q.pop();
    for (let i = 0; i < 4; i++) {
      const o = Q.filter((_, j) => j !== i);
      const n = {};
      for (const k of ['b', 'wx', 'wy']) n[k] = 2 * (o[0][k] + o[1][k] + o[2][k]) - Q[i][k];
      if (n.b > limit) continue;
      const nq = [...o, n], sig = nq.map(key).sort().join(';');
      if (quads.has(sig)) continue;
      quads.add(sig); circles.set(key(n), n); q.push(nq);
    }
  }
  return [...circles.values()];
}
for (const g of ['sym', 'mid', 'asym']) {
  const seed = a.GASKETS[g].seed;
  const mult = { sym: 1, mid: 1.4, asym: 2.2 }[g];
  const Bs = seed.map((c) => c.b);
  console.log(`\n${g} seed ${Bs} Descartes residual ${Bs.reduce((s, b) => s + b, 0) ** 2 - 2 * Bs.reduce((s, b) => s + b * b, 0)}`);
  console.log('  seed bz:', seed.map((c) => `(${+c.wx.toFixed(5)}, ${+c.wy.toFixed(5)})`).join(' '));
  for (const m of [25, 220, 450]) {
    const page = a.gen(g, m), truth = complete(seed, m * mult);
    const lower = page.filter((c) => c.wy / c.b < -1e-9).length, upper = page.filter((c) => c.wy / c.b > 1e-9).length;
    let overlap = 0, offZ = 0;
    for (let i = 0; i < page.length; i++) {
      const c = page[i];
      offZ = Math.max(offZ, Math.abs(c.wx - Math.round(c.wx)), Math.abs(c.wy - Math.round(c.wy)));
      for (let j = i + 1; j < page.length; j++) {
        const d = page[j];
        if (c.b < 0 || d.b < 0) continue;
        if (Math.hypot(c.x - d.x, c.y - d.y) < c.r + d.r - 1e-7) overlap++;
      }
    }
    console.log(`  b<=${Math.round(m * mult)}: page ${page.length} circles (above axis ${upper}, below ${lower}); complete packing ${truth.length}; overlaps ${overlap}; max |bz - Gaussian integer| ${offZ.toExponential(1)}; stat "${h.els.apolStat.textContent}"`);
  }
}
const seedSym = a.GASKETS.sym.seed;
const t600 = complete(seedSym, 600);
console.log('\nb<=600 symmetric packing: complete', t600.length, '(the claim and proofs/apollonian_ford_lab.py say 863)');
console.log('complete first curvatures:', t600.map((c) => c.b).filter((b) => b > 0).sort((x, y) => x - y).slice(0, 12).join(' '));
a.gen('sym', 220);
console.log('page first curvatures    :', a.gen('sym', 220).map((c) => c.b).filter((b) => b > 0).slice(0, 12).join(' '));
// dimension estimate from the complete packing
const pos = t600.filter((c) => c.b > 0).map((c) => c.b);
const xs = [], ys = [];
for (let i = 0; i < 40; i++) { const B = 50 * 12 ** (i / 39); xs.push(Math.log(B)); ys.push(Math.log(pos.filter((b) => b <= B).length)); }
const mx = xs.reduce((s, v) => s + v) / 40, my = ys.reduce((s, v) => s + v) / 40;
console.log('counting-law slope (complete packing, B 50..600):', (xs.reduce((s, v, i) => s + (v - mx) * (ys[i] - my), 0) / xs.reduce((s, v) => s + (v - mx) ** 2, 0)).toFixed(4));

// Ford circles
const gcd = (x, y) => (y ? gcd(y, x % y) : x);
for (const [q, zoom] of [[3, false], [12, false], [24, false], [3, true], [24, true]]) {
  const F = a.ford(q, zoom);
  let over = 0, mism = 0;
  for (let i = 0; i < F.length; i++) for (let j = i + 1; j < F.length; j++) {
    const u = F[i], v = F[j];
    // exact integer test: tangent iff (p s - q r)^2 = 1, overlap iff < 1
    const d2 = (u.p * v.q - u.q * v.p) ** 2;
    if (d2 < 1) over++;
    const gap = Math.hypot(u.x - v.x, u.r - v.r) - (u.r + v.r);
    if ((Math.abs(gap) < 1e-12) !== (d2 === 1)) mism++;
  }
  console.log(`Q slider ${q} zoom=${zoom}: ${F.length} circles, maxq ${Math.max(...F.map((c) => c.q))}, overlaps ${over}, tangency mismatches ${mism}, qVal ${h.els.qVal.textContent}, stat "${h.els.fordStat.textContent}"`);
}
