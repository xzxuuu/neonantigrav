// Browser sweep: paste into the console of a lab page (or fetch+eval). Every tab, button, slider end; errors, NaN text, non-finite canvas args, blank canvases.
(async () => {
  const errs = [], bad = new Set(), text = new Set(), blank = new Set();
  window.addEventListener('error', e => errs.push(String(e.message)));
  const oe = console.error; console.error = (...a) => { errs.push(a.join(' ')); oe(...a) };
  for (const m of ['moveTo','lineTo','arc','fillRect','strokeRect','fillText','ellipse','rect']) {
    const o = CanvasRenderingContext2D.prototype[m];
    CanvasRenderingContext2D.prototype[m] = function (...a) {
      if (a.some(x => typeof x === 'number' && !Number.isFinite(x))) bad.add(this.canvas.id + ':' + m);
      return o.apply(this, a);
    };
  }
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const vis = el => el.offsetParent !== null;
  const scan = where => {
    const m = document.body.innerText.match(/.{0,30}(NaN|undefined|Infinity).{0,20}/g);
    if (m) m.forEach(s => text.add(where + ' | ' + s));
  };
  const tabs = [...document.querySelectorAll('#tabBar .tab-btn')];
  let nb = 0, ns = 0;
  for (const t of tabs) {
    t.click(); await wait(250);
    const root = document.getElementById('tab-' + t.dataset.tab);
    for (const c of root.querySelectorAll('canvas')) {
      const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data, seen = new Set();
      for (let i = 0; i < d.length; i += 4 * 97) seen.add((d[i] << 16) | (d[i+1] << 8) | d[i+2]);
      if (seen.size < 3) blank.add(c.id);
    }
    const sliders = () => [...root.querySelectorAll('input[type=range]')];
    const buttons = () => [...root.querySelectorAll('button')];
    for (let i = 0; i < buttons().length; i++) {
      const b = buttons()[i]; if (!b) continue;
      const label = b.textContent.trim(); b.click(); nb++; await wait(40); scan(t.dataset.tab + ' btn ' + label);
    }
    for (const s of sliders()) {
      const keep = s.value;
      for (const v of [s.min, s.max]) { s.value = v; s.dispatchEvent(new Event('input', {bubbles:true})); ns++; await wait(40); scan(t.dataset.tab + ' ' + s.id + '=' + v); }
      s.value = keep; s.dispatchEvent(new Event('input', {bubbles:true}));
    }
  }
  return { tabs: tabs.length, buttonClicks: nb, sliderSets: ns, errors: [...new Set(errs)].slice(0, 8), nonFinite: [...bad], badText: [...text].slice(0, 8), blankCanvases: [...blank] };
})()
