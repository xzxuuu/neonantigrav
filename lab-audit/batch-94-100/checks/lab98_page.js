// Lab 98: drive the page's own engine headlessly.  Run: node lab-audit/batch-94-100/checks/lab98_page.js <project root>
const { load } = require('./harness');
const root = process.argv[2] || '.';
const fresh = () => load('labs/ricci_flow_perelman_viz.html', root,
  ['buildShapeU', 'stats2D', 'perelmanData', 'computeDiscreteK', 'discMesh', 'discU', 'eval3DFields', 'a3D', 'L3D', 't3D', 'evalMidPsi', 'u2D', 't2D', 'didSurgery', 'sigHist0']);
let pg = fresh();
console.log('== Tab 0: the PAGE initial shapes (script uses 0.55,-0.16,0.05) ==');
for (const s of ['peanut', 'trilobe', 'octupole', 'oblate']) {
  const { buildShapeU, stats2D } = pg.peek();
  const st = stats2D(buildShapeU(s));
  console.log(`  ${s.padEnd(9)} K in [${st.kMin.toFixed(2)}, ${st.kMax.toFixed(2)}]  sigma=${st.sigK.toFixed(4)}`);
}
console.log('== Tab 0: run each shape in the page loop; value when the "K ≡ 1.000" pill first appears, and at the t=3.6 stop ==');
for (const s of ['peanut', 'trilobe', 'octupole', 'oblate']) {
  pg = fresh(); pg.win.loadShape(s);
  const s0 = pg.peek().stats2D(pg.peek().u2D).sigK; let shown = null;
  for (let i = 0; i < 900; i++) {
    pg.frames(1);
    if (!shown && /UNIFORM ROUND/.test(pg.text('t0StatusPill')))
      shown = `pill at t=${pg.peek().t2D.toFixed(2)} with K in ${pg.text('kpiKRange')}`;
  }
  const st = pg.peek().stats2D(pg.peek().u2D);
  console.log(`  ${s.padEnd(9)} ${shown}; end t=${pg.peek().t2D.toFixed(2)} sigma=${st.sigK.toExponential(2)} smoothing=${(s0 / st.sigK).toExponential(2)}x GB=${pg.text('kpiGB')} area=${pg.text('kpiArea')}`);
}

console.log('== Tab 1: 3D presets, press Run and let the page loop go ==');
for (const m of ['thin', 'fat', 'round']) {
  pg = fresh(); pg.win.switchTab(1); pg.win.load3D(m); pg.win.togglePlay1();
  let surg = null, last = null;
  const snap = () => `t=${pg.text('kpiT3')} neck/lobe=${pg.text('kpiPsi3')} Rmax=${pg.text('kpiR3')} ${pg.text('kpiTopo3')}`;
  console.log(`  [${m}] start: ${snap()}`);
  for (let i = 0; i < 1500; i++) {
    const before = snap();
    pg.frames(1);
    if (!surg && pg.peek().didSurgery) { surg = 1; console.log(`  [${m}] last frame before surgery: ${before}\n  [${m}] first after surgery : ${snap()}`); }
    if (snap() === last) break; last = snap();
  }
  console.log(`  [${m}] final: ${snap()}\n  [${m}] pill: ${pg.text('t1StatusPill')}`);
}
console.log('== Tab 1: "Do Surgery" at t=0 on the fat peanut (no neck singularity) ==');
pg = fresh(); pg.win.load3D('fat'); pg.win.triggerSurgeryNow(); console.log('  ' + pg.text('t1StatusPill'));
pg = fresh(); pg.win.load3D('thin'); pg.win.triggerSurgeryNow(); console.log('  thin, t=0: ' + pg.text('t1StatusPill'));

console.log('== Tab 2: page F and W curves ==');
pg = fresh();
const { Fs, Ws } = pg.peek().perelmanData;
const inc = a => a.every((v, i) => !i || v > a[i - 1]);
console.log(`  F ${Fs[0].toFixed(4)} -> ${Fs.at(-1).toFixed(4)} increasing=${inc(Fs)};  W ${Ws[0].toFixed(4)} -> ${Ws.at(-1).toFixed(4)} increasing=${inc(Ws)}`);

console.log('== Tab 2: discrete flow; are the converged triangles valid? ==');
for (const g of ['sphere', 'torus', 'genus2']) {
  pg = fresh(); pg.win.loadDiscreteGeom(g);
  pg.win.stepDiscrete(400);
  const { discMesh: M, discU: u } = pg.peek();
  let bad = 0;
  for (const [i, j, k] of M.faces) {
    const l = [[j, k], [i, k], [i, j]].map(([p, q]) => Math.exp(0.5 * (u[p] + u[q]))).sort((a, b) => a - b);
    if (l[2] >= l[0] + l[1]) bad++;
  }
  const edges = new Set(); M.faces.forEach(f => [[0, 1], [1, 2], [0, 2]].forEach(([a, b]) => edges.add([f[a], f[b]].sort((x, y) => x - y).join('-'))));
  console.log(`  ${g.padEnd(7)} V=${M.V} E=${edges.size} F=${M.faces.length} chi=${M.V - edges.size + M.faces.length}  max|K-Kbar|=${pg.text('kpiDiscErr')}  sumK/2pi=${pg.text('kpiDiscChi')}  degenerate faces=${bad}  u range [${Math.min(...u).toFixed(3)}, ${Math.max(...u).toFixed(3)}]`);
}
console.log('non-finite draw calls in last instance:', pg.draws.nonfinite.length);
