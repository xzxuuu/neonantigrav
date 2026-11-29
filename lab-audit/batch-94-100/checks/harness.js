// Runs a lab page's own inline <script> in node with a stub DOM, so its engine can be driven and read.
// Usage:  const {load} = require('./harness');  const pg = load('labs/x_viz.html', ROOT, extraExports)
// ROOT defaults to argv[2] or '.'. extraExports: names of closure variables to expose on pg.peek().
const fs = require('fs'), path = require('path'), vm = require('vm');

function load(rel, root = process.argv[2] || '.', exportsList = []) {
  const html = fs.readFileSync(path.join(root, rel), 'utf8');
  let src = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
  // expose closure state: insert getters before the final closing of the IIFE
  const hook = 'globalThis.__peek = () => ({' + exportsList.join(',') + '});\n';
  const end = Math.max(src.lastIndexOf('})();'), src.lastIndexOf('})()'));
  if (end > 0) src = src.slice(0, end) + hook + src.slice(end); else src += hook;

  const els = {}, draws = { nonfinite: [], text: [], calls: [] };
  const ctxFor = id => new Proxy({}, {
    get(t, k) {
      if (k in t) return t[k];
      if (k === 'measureText') return () => ({ width: 10 });
      if (k === 'createLinearGradient' || k === 'createRadialGradient')
        return () => ({ addColorStop() {} });
      if (k === 'createImageData') return (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) });
      if (k === 'getImageData') return (x, y, w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) });
      return (...a) => {
        if (a.some(v => typeof v === 'number' && !Number.isFinite(v))) draws.nonfinite.push([id, k, a]);
        if (k === 'fillText') draws.text.push([id, String(a[0]), a[1], a[2]]);
        if (draws.record) draws.calls.push([id, k, a, t.fillStyle, t.strokeStyle]);
      };
    },
    set(t, k, v) { t[k] = v; return true; }
  });
  const el = id => {
    if (els[id]) return els[id];
    const listeners = {};
    const cls = new Set();
    const m = html.match(new RegExp('<[^>]*id="' + id + '"[^>]*>'));
    const tag = m ? m[0] : '';
    const attr = n => (tag.match(new RegExp('\\s' + n + '="([^"]*)"')) || [])[1];
    return (els[id] = {
      id, textContent: '', innerHTML: '', style: {}, dataset: {},
      value: attr('value') ?? '', checked: /\schecked/.test(tag),
      width: +(attr('width') || 800), height: +(attr('height') || 500),
      classList: { add: c => cls.add(c), remove: c => cls.delete(c), contains: c => cls.has(c),
        toggle: (c, f) => (f ?? !cls.has(c)) ? cls.add(c) : cls.delete(c) },
      addEventListener: (n, f) => { (listeners[n] ||= []).push(f); },
      fire: (n, ev) => (listeners[n] || []).forEach(f => f(ev)),
      getContext() { return this._ctx ||= ctxFor(id); },
      getBoundingClientRect() { return { left: 0, top: 0, width: this.width, height: this.height }; },
      appendChild() {}, setAttribute() {}, querySelectorAll: () => []
    });
  };
  const rafQ = [], timers = [];
  const sandbox = {
    console, Math, Float64Array, Float32Array, Int32Array, Uint8Array, Uint8ClampedArray, Uint32Array, Int8Array, Int16Array,
    document: {
      getElementById: el, createElement: () => el('__tmp' + Math.random()),
      documentElement: { classList: { contains: () => false }, getAttribute: () => 'dark', dataset: {}, style: { setProperty() {} } },
      body: { classList: { contains: () => false } }, addEventListener() {}, querySelectorAll: () => [], head: { appendChild() {} }
    },
    requestAnimationFrame: f => { rafQ.push(f); return rafQ.length; }, cancelAnimationFrame() {},
    setInterval: f => { timers.push(f); return timers.length; }, clearInterval: i => { timers[i - 1] = null; },
    setTimeout: f => { rafQ.push(f); return 1; }, clearTimeout() {},
    performance: { now: () => 0 }, addEventListener() {}, devicePixelRatio: 1
  };
  sandbox.window = sandbox; sandbox.globalThis = sandbox;
  vm.createContext(sandbox);
  vm.runInContext(src, sandbox, { filename: rel });
  return {
    win: sandbox, el, draws,
    text: id => el(id).textContent,
    frames(n) { for (let i = 0; i < n; i++) { const q = rafQ.splice(0); if (!q.length) break; q.forEach(f => f(16 * i)); } },
    ticks(n) { for (let i = 0; i < n; i++) timers.forEach(f => f && f()); },
    peek: () => sandbox.__peek()
  };
}
module.exports = { load };
