// Browser pass for one lab page. Serve the repo (python3 -m http.server 8875), copy this file to the repo copy's
// root, open a lab page and run in its console:
//   await new Promise(r=>{const s=document.createElement('script');s.src='/__audit.js';s.onload=r;document.head.appendChild(s)}); await __audit()
window.__audit = async () => {
  const errs = [], bad = [], txt = new Set();
  window.addEventListener('error', e => errs.push(String(e.message)));
  const oe = console.error; console.error = (...a) => { errs.push(a.join(' ')); oe(...a); };
  const P = CanvasRenderingContext2D.prototype;
  for (const k of ['moveTo','lineTo','arc','fillRect','fillText','drawImage','quadraticCurveTo']) {
    const f = P[k]; P[k] = function (...a) {
      if (a.some(v => typeof v === 'number' && !isFinite(v))) bad.push(k + ' ' + a.slice(0, 4));
      if (k === 'fillText') txt.add(String(a[0]));
      return f.apply(this, a);
    };
  }
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const states = [];
  const snap = tag => { const s = document.body.innerText; states.push(tag + ' :: ' + s.replace(/\s+/g, ' ').slice(-170)); if (/NaN|undefined|Infinity/.test(s)) bad.push('text@' + tag); };
  window.dispatchEvent(new Event('resize')); await wait(400); snap('load');
  for (const b of document.querySelectorAll('button')) { b.click(); window.dispatchEvent(new Event('resize')); await wait(250); snap('btn ' + b.textContent.trim()); }
  for (const r of document.querySelectorAll('input[type=range]')) for (const v of [r.min, r.max]) { r.value = v; r.dispatchEvent(new Event('input', { bubbles: true })); await wait(250); snap(r.id + '=' + v); }
  for (const c of document.querySelectorAll('canvas')) { const q = c.getBoundingClientRect();
    for (const [fx, fy] of [[.5,.5],[.5,.14],[.05,.05],[.99,.99]]) for (const t of ['pointerdown','pointermove','pointerup']) {
      try { c.dispatchEvent(new PointerEvent(t, { clientX: q.left + q.width*fx, clientY: q.top + q.height*fy, bubbles: true, pointerId: 1 })); } catch (e) { errs.push(String(e)); } }
    await wait(150); snap('canvas ' + c.id); }
  await wait(300);
  for (const t of txt) if (/NaN|undefined|Infinity/.test(t)) bad.push('canvas text ' + t);
  const canv = [...document.querySelectorAll('canvas')].map(c => { const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; const set = new Set(); for (let i = 0; i < d.length; i += 4 * 97) set.add((d[i]<<16)|(d[i+1]<<8)|d[i+2]|(d[i+3]<<24)); return c.id + ' ' + c.width + 'x' + c.height + ' colours=' + set.size; });
  return { visible: document.visibilityState, errs: errs.filter(e => !/willReadFrequently/.test(e)), bad: [...new Set(bad)].slice(0, 12), canv, canvasText: [...txt].slice(0, 30), states };
};
