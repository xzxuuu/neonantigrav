// Lab 15 (hopf_berry_viz.html). Run from repo root: node lab-audit/batch-01-17/checks/lab15.js
const { load } = require('./harness');
const h = load('hopf_berry_viz.html');
const $ = h.els;
const sample = h.run('sampleHopfFiber');
// Gauss linking integral on the curves exactly as the page draws them (page x, y=up, z)
function link(a, b) {
  const seg = (c) => c.slice(0, -1).map((p, i) => ({ m: p.map((v, k) => (v + c[i + 1][k]) / 2), d: c[i + 1].map((v, k) => v - p[k]) }));
  let s = 0;
  for (const u of seg(a)) for (const v of seg(b)) {
    const r = u.m.map((x, k) => x - v.m[k]);
    const cr = [u.d[1] * v.d[2] - u.d[2] * v.d[1], u.d[2] * v.d[0] - u.d[0] * v.d[2], u.d[0] * v.d[1] - u.d[1] * v.d[0]];
    s += (r[0] * cr[0] + r[1] * cr[1] + r[2] * cr[2]) / Math.hypot(...r) ** 3;
  }
  return s / (4 * Math.PI);
}
for (const [t1, p1, t2, p2] of [[Math.PI / 3, 0.2, 2 * Math.PI / 3, 1.7], [Math.PI / 2, 0, Math.PI / 2, Math.PI], [0.42, 0, 1.2, 2]]) {
  const a = sample(t1, p1, 600), b = sample(t2, p2, 600);
  const swap = (c) => c.map(([x, y, z]) => [x, z, y]);
  console.log(`Lk of page curves (theta ${t1.toFixed(2)}, ${t2.toFixed(2)}): ${link(a, b).toFixed(4)} ; with y,z swapped back to the script's axes: ${link(swap(a), swap(b)).toFixed(4)}`);
}
// is the display handedness right-handed? (screen right, screen up, nearer)
const proj = h.run('proj3D');
const e = (v) => proj(...v, 0, 0, 1, 0, 0);
console.log('unit x ->', e([1, 0, 0]).map((n) => n.toFixed(2)), 'unit y ->', e([0, 1, 0]).map((n) => n.toFixed(2)), 'unit z ->', e([0, 0, 1]).map((n) => n.toFixed(2)), '(screen y points down; third entry larger = nearer)');
// precession direction vs the sign of the Berry phase shown. Display point (x, up, z) = (X, Z, -Y)
const phys = (p) => [Math.cos(p), -Math.sin(p)];                   // (X, Y) of the drawn state at parameter p
console.log('drawn state azimuth at precess=0.1:', Math.atan2(phys(0.1)[1], phys(0.1)[0]).toFixed(2), 'rad (decreasing)');
function pancharatnam(theta, dir, M = 4000) {
  let arg = 0;
  for (let k = 0; k < M; k++) {
    const dphi = dir * 2 * Math.PI / M;
    const c2 = Math.cos(theta / 2) ** 2, s2 = Math.sin(theta / 2) ** 2;
    arg += Math.atan2(s2 * Math.sin(dphi), c2 + s2 * Math.cos(dphi));
  }
  return -arg;
}
for (const deg of [15, 60, 90, 120, 165]) {
  $.thetaSlider.value = String(deg); $.thetaSlider.fire('input'); h.frames(1);
  const th = deg * Math.PI / 180, up = pancharatnam(th, 1), down = pancharatnam(th, -1);
  console.log(`theta ${deg}: page "${$.berryReadout.textContent}" | phi increasing: gamma=${(up / Math.PI).toFixed(2)}pi | phi decreasing (as drawn): gamma=${(down / Math.PI).toFixed(2)}pi, Im=${Math.sin(down).toFixed(2)}`);
}
// how much of the gold torus is distorted by the clamps in sampleHopfFiber
for (const deg of [15, 90, 150, 165]) {
  const th = deg * Math.PI / 180, s = Math.sin(th / 2);
  let n = 0, N = 0;
  for (let i = 0; i < 2000; i++) { const x4 = s * Math.sin(2 * Math.PI * i / 2000); const r = Math.sqrt(1 - x4 * x4) / Math.max(0.18, 1 - x4); N++; if (r > 2.4 || 1 - x4 < 0.18) n++; }
  console.log(`theta ${deg}: fraction of fibre points moved off true stereographic position ${(n / N).toFixed(2)}`);
}
