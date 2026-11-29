// Browser sweep used on all eight pages. Serve a copy of the project, open a lab, then evaluate:
//   eval(await (await fetch('/sweep.js')).text())     (sweep.js = a copy of this file at the server root)
// Audio is stubbed out. Clicks every button (tab by tab), sets each slider to min, max and back.
(async () => {
  window.AudioContext = window.webkitAudioContext = undefined;
  const bad = new Set(), errs = [];
  addEventListener('error', e => errs.push(e.message));
  const P = CanvasRenderingContext2D.prototype;
  for (const m of ['moveTo','lineTo','arc','fillRect','strokeRect','bezierCurveTo','quadraticCurveTo','ellipse','fillText','roundRect']) {
    const f = P[m];
    P[m] = function (...a) {
      if (a.some(v => typeof v === 'number' && !Number.isFinite(v))) bad.add(m + ':nonfinite');
      if (m === 'fillText' && /NaN|undefined|Infinity/.test(String(a[0]))) bad.add('text:' + a[0]);
      return f.apply(this, a);
    };
  }
  const wait = () => new Promise(r => setTimeout(r, 60));
  const scan = tag => { const m = document.body.innerText.match(/.{0,30}(NaN|undefined|Infinity).{0,30}/); if (m) bad.add(tag + ' dom:' + m[0]); };
  const tabs = [...document.querySelectorAll('[data-tab]')];
  let nb = 0, ns = 0;
  for (const t of tabs.length ? tabs : [null]) {
    if (t) t.click(); await wait(); scan('tab');
    const vis = el => el.offsetParent !== null;
    const ids = [...document.querySelectorAll('button')].filter(b => !b.dataset.tab && vis(b));
    for (const b of ids) { if (!b.isConnected) continue; b.click(); nb++; await wait(); scan(b.textContent.trim()); }
    for (const b of ids) { if (!b.isConnected) continue; b.click(); await wait(); scan('2nd ' + b.textContent.trim()); }
    for (const s of [...document.querySelectorAll('input[type=range]')].filter(vis)) {
      const v0 = s.value; ns++;
      for (const v of [s.min, s.max, v0]) { s.value = v; s.dispatchEvent(new Event('input', { bubbles: true })); await wait(); scan(s.id + '=' + v); }
    }
  }
  return JSON.stringify({ page: location.pathname, tabs: tabs.length, buttons: nb, sliders: ns, errors: errs, issues: [...bad].slice(0, 8) });
})()
