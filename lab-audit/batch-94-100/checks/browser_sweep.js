// Browser pass. Serve a COPY of the project (python3 -m http.server 8881), open each lab page,
// then evaluate this whole file in the page console. Returns a report object.
(async () => {
  const rep = { errors: [], nonfinite: {}, badText: [], buttons: 0, ranges: 0, checks: 0 };
  window.addEventListener('error', e => rep.errors.push(String(e.message)));
  const P = CanvasRenderingContext2D.prototype;
  for (const k of ['moveTo','lineTo','arc','fillRect','strokeRect','fillText','ellipse','quadraticCurveTo','bezierCurveTo','createRadialGradient','createLinearGradient','roundRect']) {
    const f = P[k]; if (!f) continue;
    P[k] = function (...a) { if (a.some(v => typeof v === 'number' && !Number.isFinite(v))) rep.nonfinite[k] = (rep.nonfinite[k] || 0) + 1; return f.apply(this, a); };
  }
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const scan = where => { const t = document.body.innerText; for (const m of t.matchAll(/.{0,30}\b(NaN|undefined|Infinity)\b.{0,20}/g)) { const s = where + ': ' + m[0].replace(/\s+/g, ' '); if (rep.badText.length < 8) rep.badText.push(s); } };
  const tabs = [...document.querySelectorAll('.tab-btn')];
  for (const tb of tabs.length ? tabs : [null]) {
    if (tb) tb.click(); await wait(250); scan('tab');
    const panel = tb ? document.getElementById('tab' + tabs.indexOf(tb)) : document.body;
    for (const b of panel.querySelectorAll('button')) { try { b.click(); } catch (e) { rep.errors.push(b.textContent + ': ' + e.message); } rep.buttons++; await wait(120); scan(b.textContent.trim()); }
    for (const r of panel.querySelectorAll('input[type=range]')) for (const v of [r.min, r.max]) { r.value = v; r.dispatchEvent(new Event('input', { bubbles: true })); rep.ranges++; await wait(150); scan(r.id + '=' + v); }
    for (const c of panel.querySelectorAll('input[type=checkbox]')) for (let i = 0; i < 2; i++) { c.click(); rep.checks++; await wait(100); scan(c.id); }
    for (const cv of panel.querySelectorAll('canvas')) { const q = cv.getBoundingClientRect(); for (const [fx, fy] of [[.25,.5],[.5,.5],[.75,.3],[.02,.02],[.98,.98]]) for (const type of ['mousedown','mouseup','click']) cv.dispatchEvent(new MouseEvent(type, { bubbles: true, clientX: q.left + fx*q.width, clientY: q.top + fy*q.height })); await wait(150); scan('canvas click'); }
  }
  if (tabs.length) tabs[0].click();
  return rep;
})()
