// Lab 50: run the page's own sheet code from 40 random starts. Run: node lab50_page_dump.js <repo root> > sheets.json
const load = require('./stub_page.js');
const P = load(process.argv[2] + '/labs/grid_place_cells_viz.html', ['sheet', 'seedNoise', 'stepAttractor']);
const out = [];
for (let k = 0; k < 40; k++) { P.x.seedNoise(); const rec = {}; let done = 0;
  for (const t of [65, 500, 4000]) { P.x.stepAttractor(t - done); done = t; rec[t] = Array.from(P.x.sheet, v => +v.toFixed(5)); } out.push(rec); }
console.log(JSON.stringify(out));
