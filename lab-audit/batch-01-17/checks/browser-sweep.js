// Paste into the browser console on a lab page served from a copy of the repository
// (python3 -m http.server 8872). Clicks every visible button, drives every slider to
// both ends under every button state, and reports script errors, NaN/undefined/Infinity
// text (DOM and canvas) and non-finite canvas coordinates.
(async () => {
  const errs = [], bad = new Set(); let nonFinite = 0, actions = 0;
  addEventListener('error', (e) => errs.push(e.message));
  addEventListener('unhandledrejection', (e) => errs.push(String(e.reason)));
  const P = CanvasRenderingContext2D.prototype;
  for (const m of ['moveTo', 'lineTo', 'arc', 'fillRect']) {
    const f = P[m];
    P[m] = function (...a) { if (a.slice(0, 4).some((v) => typeof v === 'number' && !Number.isFinite(v))) nonFinite++; return f.apply(this, a); };
  }
  const ft = P.fillText;
  P.fillText = function (s, ...a) { if (/NaN|undefined|Infinity/.test(String(s))) bad.add('canvas: ' + s); return ft.call(this, s, ...a); };
  const wait = () => new Promise((r) => setTimeout(r, 90));
  const check = (tag) => { for (const line of document.body.innerText.split('\n')) if (/NaN|undefined|Infinity|\[object/.test(line)) bad.add(tag + ': ' + line); };
  const vis = (el) => el.offsetParent !== null;
  const name = (el) => el.id || el.innerText.trim() || el.type;
  const ranges = async (tag) => {
    for (const s of [...document.querySelectorAll('input[type=range]')].filter(vis)) {
      const keep = s.value;
      for (const v of [s.min, s.max, keep]) { s.value = v; s.dispatchEvent(new Event('input', { bubbles: true })); actions++; await wait(); check(tag + ' ' + s.id + '=' + v); }
    }
  };
  await ranges('start');
  const seen = [];
  for (let pass = 0; pass < 2; pass++) {
    for (const b of [...document.querySelectorAll('button, input[type=checkbox]')]) {
      if (!vis(b)) continue;
      b.click(); actions++; await wait(); check('after ' + name(b));
      if (pass === 0) { seen.push(name(b)); await ranges('after ' + name(b)); }
    }
  }
  return JSON.stringify({ page: location.pathname.split('/').pop(), buttons: seen, actions, errors: [...new Set(errs)].slice(0, 5), badText: [...bad].slice(0, 6), nonFinite });
})();
