// Lab 98: what the surgery step does to curvature.  Run: node lab-audit/batch-94-100/checks/lab98_surgery.js <project root>
const { load } = require('./harness');
const root = process.argv[2] || '.';
const pg = load('labs/ricci_flow_perelman_viz.html', root, ['eval3DFields', 'a3D', 'L3D', 'evalMidPsi', 'didSurgery', 'M3']);
pg.win.chkAutoSurg = false; pg.el('chkAutoSurg').checked = false; pg.win.onAutoSurgChange();
pg.win.switchTab(1); pg.win.load3D('thin'); pg.win.togglePlay1(); pg.frames(2000);
let s = pg.peek();
let f = s.eval3DFields(s.a3D, s.L3D);
const cut = s.M3 / 2 - 4, rc = f.psi[cut];
console.log(`auto-surgery off, stopped at neck psi=${s.evalMidPsi(s.a3D).toFixed(4)}: peak R=${Math.max(...f.Rsc).toFixed(1)} (middle R=${f.Rsc[s.M3/2].toFixed(1)})`);
console.log(`page's cut point index ${cut}: psi there r_cut=${rc.toFixed(4)}, so a round cap of that radius has R = 6/r^2 = ${(6/rc/rc).toFixed(1)}`);
pg.win.triggerSurgeryNow();
s = pg.peek(); f = s.eval3DFields(s.a3D, s.L3D);
const m = Math.max(...f.Rsc), j = f.Rsc.indexOf(m);
console.log(`just after 'Do Surgery': peak R=${m.toFixed(1)} at grid index ${j}/${s.M3}, min R=${Math.min(...f.Rsc).toFixed(1)}, max psi=${Math.max(...f.psi).toFixed(3)}`);
console.log(`pill: ${pg.text('t1StatusPill')}`);
console.log('drawn objects: drawLobeProfile is called twice with the SAME psi array (second one mirrored); only one lobe is evolved.');
