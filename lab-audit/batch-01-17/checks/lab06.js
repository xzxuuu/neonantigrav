// Lab 6 (crypto_zk_viz.html). Run from repo root: node lab-audit/batch-01-17/checks/lab06.js
const fs = require('fs');
const { load } = require('./harness');
const src = fs.readFileSync('labs/crypto_zk_viz.html', 'utf8');
const body = src.match(/<script>\s*\(\(\) => \{([\s\S]*?)\}\)\(\);\s*<\/script>/)[1];
const h = load('crypto_zk_viz.html');
h.run('var __z = (() => {' + body + `
return { ecAll, ecOrbit, ZK_EDGES, SECRET_HONEST, SECRET_CHEAT, challengeEdge, drawEC, realP, realQ, realY,
  st: () => ({ roundsPassed, caught }), mode: (m) => { ecMode = m; } };})();`);
const z = h.run('__z');
const $ = h.els;
// curve: brute-force point count and group law
let n = 1; for (let x = 0; x < 79; x++) for (let y = 0; y < 79; y++) if ((y * y - x * x * x - 7) % 79 === 0) n++;
const keys = z.ecOrbit.slice(1).map((p) => p && p.join());
console.log('group order', n, 'page affine points', z.ecAll.length, 'distinct kG for k=1..66:', new Set(keys).size, 'all on curve:', z.ecOrbit.slice(1).every(([x, y]) => (y * y - x * x * x - 7) % 79 === 0), '| 66G = -G:', String(z.ecOrbit[66]), 'G=', String(z.ecOrbit[1]));
for (const k of ['1', '66']) { $.kSlider.value = k; $.kSlider.fire('input'); console.log(' k', k, $.ecStat.textContent); }
// graph colorings
const bad = (c) => z.ZK_EDGES.filter(([u, v]) => c[u] === c[v]);
console.log('edges', z.ZK_EDGES.length, '| honest bad edges', bad(z.SECRET_HONEST).length, '| "CHEATER (1 bad edge)" coloring has bad edges:', bad(z.SECRET_CHEAT).length, JSON.stringify(bad(z.SECRET_CHEAT)));
// soundness readout when the user keeps clicking one good edge with the cheater
$.btnCheat.fire('click');
const good = z.ZK_EDGES.findIndex(([u, v]) => z.SECRET_CHEAT[u] !== z.SECRET_CHEAT[v]);
for (let i = 0; i < 60; i++) z.challengeEdge(good);
console.log('cheater, 60 clicks on edge', String(z.ZK_EDGES[good]), '->', $.zkRound.textContent, '|', $.zkStat.textContent);
// per-round catch rate with random challenges
let c = 0; const T = 20000;
for (let i = 0; i < T; i++) { $.btnCheat.fire('click'); $.btnCheat.fire('click'); z.challengeEdge(Math.floor(Math.random() * 16)); c += z.st().caught; }
console.log('cheater caught per random round', (c / T).toFixed(3), '(1/16 =', (1 / 16).toFixed(3), ', 3/16 =', (3 / 16).toFixed(3), ')');
$.btnPeek.fire('click'); console.log('with Peek on (all colours shown):', $.zkRound.textContent);
// real-curve panel: P = -Q reached by dragging both points to the clamp
z.mode('real'); h.texts.length = 0;
const pts = [];
const ctx = h.els.ecCanvas.getContext('2d');
ctx.arc = (x, y) => pts.push([x, y]);
Object.assign(z.realP, { x: 1.65, sgn: 1 }); Object.assign(z.realQ, { x: 1.65, sgn: -1 });
z.drawEC();
const W = 600, H = 400, back = ([X, Y]) => [((X - W * 0.44) / (W / 4.3)).toFixed(3), ((H / 2 - Y) / (H / 6)).toFixed(3)];
console.log('P=(1.65,+y), Q=(1.65,-y): true sum is the point at infinity; page draws P,Q,R,P+Q at', JSON.stringify(pts.slice(-4).map(back)));
