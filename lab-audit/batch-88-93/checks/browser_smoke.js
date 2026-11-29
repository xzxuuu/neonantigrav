// Paste into the page console (served: python3 -m http.server 8880 from the scratch copy).
// Clicks every button (except audio) and sets every slider to both ends; reports errors,
// NaN/undefined/Infinity text (DOM and canvas) and non-finite canvas coordinates.
await (async () => {
  const errs = new Set(), bad = new Set(), nonfin = new Set();
  window.addEventListener('error', e => errs.add(String(e.message)));
  const P = CanvasRenderingContext2D.prototype;
  for (const m of ['moveTo','lineTo','arc','fillRect','strokeRect','fillText','rect','quadraticCurveTo','bezierCurveTo','ellipse']) {
    const o = P[m];
    P[m] = function (...a) {
      if (a.some(x => typeof x === 'number' && !Number.isFinite(x))) nonfin.add(m + ' ' + this.canvas.id);
      if (m === 'fillText' && /NaN|undefined|Infinity/.test(a[0])) bad.add('canvas:' + a[0]);
      return o.apply(this, a);
    };
  }
  const wait = () => new Promise(r => setTimeout(r, 40));
  const scan = tag => { const t = document.body.innerText.match(/.{0,30}(NaN|undefined|Infinity).{0,20}/g); if (t) bad.add(tag + ': ' + t[0]); };
  const skip = b => /sound|audio|🔊|🔇|mute|sonif|listen|play tone/i.test(b.textContent + b.id);
  const tabs = [...document.querySelectorAll('.tab-btn')];
  let nb = 0, ns = 0;
  for (const t of (tabs.length ? tabs : [null])) {
    if (t) { t.click(); await wait(); }
    for (const b of [...document.querySelectorAll('button:not(.tab-btn)')].filter(b => b.offsetParent && !skip(b))) { b.click(); nb++; await wait(); scan(b.textContent.trim().slice(0,25)); }
    for (const s of [...document.querySelectorAll('input[type=range]')].filter(s => s.offsetParent)) {
      for (const v of [s.min, s.max]) { s.value = v; s.dispatchEvent(new Event('input', {bubbles:true})); s.dispatchEvent(new Event('change', {bubbles:true})); ns++; await wait(); scan(s.id + '=' + v); }
    }
  }
  return {buttons: nb, sliderEnds: ns, errors: [...errs], badText: [...bad].slice(0,6), nonFinite: [...nonfin].slice(0,6)};
})()
