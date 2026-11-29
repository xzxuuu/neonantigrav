// Lab 98 tab 0: is r = e^u sin(theta) embeddable with ds = e^u dtheta?  (page clamps dz^2 >= 0.08 ds^2)
// Run: node lab-audit/batch-94-100/checks/lab98_embed.js <project root>
const { load } = require('./harness');
const pg = load('labs/ricci_flow_perelman_viz.html', process.argv[2] || '.', ['buildShapeU', 'gl2', 'N2D']);
const { buildShapeU, gl2, N2D } = pg.peek();
for (const s of ['peanut', 'trilobe', 'octupole', 'oblate']) {
  const u = buildShapeU(s); let n = 0, clamp = 0;
  for (let j = 1; j < N2D; j++) {
    const th = k => Math.acos(gl2.x[k]), r = k => Math.exp(u[k]) * Math.sin(th(k));
    const ds = 0.5 * (Math.exp(u[j - 1]) + Math.exp(u[j])) * Math.abs(th(j) - th(j - 1)), dr = r(j) - r(j - 1);
    n++; if (ds * ds - dr * dr < 0.08 * ds * ds) clamp++;
  }
  console.log(`${s.padEnd(9)} initial shape: ${clamp}/${n} meridian segments hit the clamp (drawn length is not the metric's)`);
}
