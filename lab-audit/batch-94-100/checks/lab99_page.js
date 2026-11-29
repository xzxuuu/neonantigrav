// Lab 99: drive the page headlessly.  Run: node lab-audit/batch-94-100/checks/lab99_page.js <project root>
const { load } = require('./harness');
const root = process.argv[2] || '.';
const names = ['rhsHNN', 'rhsStdODE', 'velCFM', 'velVP', 'velReflow', 'curTrajs', 'refTrajs', 'mus0', 'x0Pts', 'z1ExactCFM', 'integratePt', 'buildOdeWeights', 'evalNeuralOde', 'odeWeights', 'odeMode'];
let pg = load('labs/flow_matching_world_model_viz.html', root, names);
console.log('== Tab 0: S(Z), NFE error, transport cost, mean distance of endpoints to nearest target mode ==');
const dmode = (trajs, mus) => trajs.reduce((s, t) => { const e = t.path.at(-1); return s + Math.min(...mus.map(m => Math.hypot(e[0] - m[0], e[1] - m[1]))); }, 0) / trajs.length;
for (const tg of ['ring', 'odot', 'moons', 'square']) {
  for (const m of ['vp', 'cfm', 'reflow']) {
    pg.win.setTarget(tg); pg.win.setFlowMethod(m);
    const row = [];
    for (const n of [1, 4, 12, 40]) {
      pg.win.setNFE(n); const s = pg.peek();
      row.push(`NFE${n}: err ${pg.text('kpiNfeErr')} toMode ${dmode(s.curTrajs, s.mus0).toFixed(2)}`);
    }
    console.log(`  ${tg.padEnd(6)} ${m.padEnd(6)} S=${pg.text('kpiStraight')} cost=${pg.text('kpiCost')} | ${row.join(' | ')}`);
  }
}
console.log('== Tab 1: page rhs functions are hand-written (no training, no H_theta). Source: ==');
pg.win.setTarget('ring');
console.log(pg.peek().rhsHNN.toString());
console.log(pg.peek().rhsStdODE.toString());
console.log('== Tab 1: readouts after N frames (rolling window keeps 420 samples) ==');
for (const preset of ['swing', 'separatrix', 'harmonic', 'whirl']) {
  for (const noise of [0.01, 0.06, 0.14]) {
    const p = load('labs/flow_matching_world_model_viz.html', root, names);
    p.el('slNoise1').value = noise; p.win.switchTab(1); p.win.loadWorldPreset(preset); p.win.onNoise1(String(noise));
    const out = []; let done = 0;
    for (const n of [0, 300, 1000, 3000]) { p.frames(n - done); done = n; out.push(`f${n}: HNN ${p.text('kpiEhnn')} ODE ${p.text('kpiEode')}`); }
    console.log(`  ${preset.padEnd(10)} sigma=${noise}: ${out.join(' | ')}`);
  }
}
console.log('== Tab 1: probe R2 readout is a constant string: ==');
console.log('  ' + (require('fs').readFileSync(root + '/labs/flow_matching_world_model_viz.html', 'utf8').match(/.*kpiR2'\)\.textContent.*/)[0].trim()));
console.log('== Tab 2: which fields are neural networks; live errors ==');
pg = load('labs/flow_matching_world_model_viz.html', root, names);
pg.win.switchTab(2);
for (const k of ['swirl', 'squeeze', 'symplectic', 'random']) {
  if (k === 'random') pg.win.randomizeOde(); else pg.win.setOdeField(k);
  let traceMax = 0; const s = pg.peek();
  for (let x = -1.5; x <= 1.5; x += 0.5) for (let y = -1.5; y <= 1.5; y += 0.5) traceMax = Math.max(traceMax, Math.abs(s.evalNeuralOde(x, y, 0.3, s.odeWeights).tr));
  console.log(`  ${k.padEnd(10)} cnfErr=${pg.text('kpiCnfErr')}  recon=${pg.text('kpiAdjRecon')}  max|trace J|=${traceMax.toExponential(2)}`);
}
console.log('non-finite draw calls:', pg.draws.nonfinite.length);
