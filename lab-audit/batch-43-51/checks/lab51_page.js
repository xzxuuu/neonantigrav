// Lab 51: run the page's own dynamics in node. Run: node lab51_page.js <repo root>
const load = require('./stub_page.js'), root = process.argv[2];
const P = load(root + '/labs/token_sphere_viz.html', ['mode','beta','tokens','seedCounter','platonicN','alphaDeg','initTokens','stepODE','countClusters','effectiveRank','freeEnergy','computeAttention','lastSpeed','simTime']);
const x = P.x, dot = (a, b) => a.x*b.x + a.y*b.y + a.z*b.z;
const start = (mode, beta, seed, N) => { x.mode = mode; x.beta = beta; x.seedCounter = seed; if (N) x.platonicN = N; x.initTokens(); };
const run = n => { for (let i = 0; i < n; i++) x.stepODE(0.055); };
const med = a => [...a].sort((p, q) => p - q)[a.length >> 1];
// 1. energy monotonicity
for (const beta of [0.5, 1, 4, 8, 14]) {
  let drops = 0, steps = 0, worst = 0, seeds = 0;
  for (let s = 7; s < 27; s++) { start('attractive', beta, s); let E = x.freeEnergy(), d = 0;
    for (let i = 0; i < 1500; i++) { x.stepODE(0.055); const e = x.freeEnergy(); if (e < E - 1e-10) { d++; worst = Math.max(worst, E - e); } E = e; }
    drops += d; steps += 1500; if (d) seeds++; }
  console.log(`attractive beta=${beta}: free-energy drops ${drops}/${steps} (seeds with any drop ${seeds}/20, largest ${worst.toExponential(1)})`);
}
// default run: staircase and final state
start('attractive', 8, 7); let t = 0; const out = [];
for (const T of [0, 5, 15, 30, 60, 200, 600]) { run(Math.round((T - t) / 0.055)); t = T; out.push(`t=${T}: K=${x.countClusters()} r=${x.effectiveRank().toFixed(2)}`); }
console.log('page default beta=8:', out.join(' | '));
// 2. repulsive mode: Platonic?
const want = { 4: [[-1/3, 6]], 6: [[-1, 3], [0, 12]], 12: [[-1, 6], [-1/Math.sqrt(5), 30], [1/Math.sqrt(5), 30]] };
for (const beta of [0.5, 3, 8, 14]) for (const N of [4, 6, 12]) {
  const ideal = want[N].flatMap(([v, n]) => Array(n).fill(v)).sort((a, b) => a - b); const errs = [];
  for (let s = 7; s < 27; s++) { start('repulsive', beta, s, N); run(4000); const T = x.tokens, d = [];
    for (let i = 0; i < T.length; i++) for (let j = i + 1; j < T.length; j++) d.push(dot(T[i], T[j]));
    d.sort((a, b) => a - b); errs.push(Math.max(...d.map((v, k) => Math.abs(v - ideal[k])))); }
  console.log(`repulsive beta=${beta} N=${N} (4000 steps = t 220): Platonic (max dot error<0.01) in ${errs.filter(e => e < 0.01).length}/20 seeds; median error ${med(errs).toExponential(1)}`);
}
// 3. sinkhorn: row/column sums of the page's 10-iteration attention
for (const beta of [6.5, 14]) { start('sinkhorn', beta, 7); let row = 0, col = 0;
  for (let i = 0; i < 400; i++) { const A = x.computeAttention(x.tokens), N = x.tokens.length;
    for (let a = 0; a < N; a++) { let r = 0, c = 0; for (let b = 0; b < N; b++) { r += A[a][b]; c += A[b][a]; } row = Math.max(row, Math.abs(r - 1)); col = Math.max(col, Math.abs(c - 1)); }
    x.stepODE(0.055); }
  console.log(`sinkhorn beta=${beta}: worst |row sum-1| ${row.toExponential(1)}, worst |column sum-1| ${col.toExponential(1)} over 400 steps`); }
// sinkhorn vs softmax rank, same start, over seeds
for (const T of [2, 7, 15, 20, 40]) { const g = [];
  for (let s = 7; s < 37; s++) { const r = {}; for (const m of ['attractive', 'sinkhorn']) { start('sinkhorn', 6.5, s); x.mode = m; run(Math.round(T / 0.055)); r[m] = x.effectiveRank(); } g.push(r.sinkhorn / r.attractive - 1); }
  console.log(`sinkhorn rank gain over softmax at t=${T}, 30 seeds: median ${(100*med(g)).toFixed(0)}%, range ${(100*Math.min(...g)).toFixed(0)}..${(100*Math.max(...g)).toFixed(0)}%, worse in ${g.filter(v => v < -1e-3).length}/30`); }
// 4. rotational
for (const a of [0, 30, 60, 72, 90]) { start('rotational', 5.5, 7); x.alphaDeg = a; run(Math.round(100 / 0.055));
  console.log(`rotational alpha=${a} t=100: mean speed ${x.lastSpeed.toFixed(3)}, clusters ${x.countClusters()}, eff rank ${x.effectiveRank().toFixed(2)}`); }
