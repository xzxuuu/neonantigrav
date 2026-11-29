// Loads a lab page's inline <script> blocks into a Node vm with a stub DOM, so
// the page's own functions can be called and compared with independent code.
// Paths are relative to the repository root: run `node lab-audit/batch-01-17/checks/<file>.js`.
const fs = require('fs');
const path = require('path');
const vm = require('vm');

function load(page, opts = {}) {
  const html = fs.readFileSync(path.resolve('labs', page), 'utf8');
  const texts = [];                 // every string drawn with fillText
  const els = {};
  const mkCtx = () => new Proxy({ canvas: null }, {
    get(t, k) {
      if (k in t) return t[k];
      if (k === 'measureText') return () => ({ width: 10 });
      if (k === 'createImageData' || k === 'getImageData')
        return (a, b, c, d) => { const w = c || a, h = d || b; return { width: w, height: h, data: new Uint8ClampedArray(4 * w * h) }; };
      if (k === 'createLinearGradient' || k === 'createRadialGradient') return () => ({ addColorStop() {} });
      if (k === 'fillText') return (s) => texts.push(String(s));
      return () => {};
    },
    set(t, k, v) { t[k] = v; return true; },
  });
  const mkEl = (id, attrs = {}) => {
    const listeners = {};
    const ctx = mkCtx();
    return {
      id, value: attrs.value ?? '', min: attrs.min, max: attrs.max, checked: 'checked' in attrs,
      textContent: '', innerHTML: '', innerText: '', style: {}, dataset: {}, className: '',
      width: opts.w || 600, height: opts.h || 400,
      classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
      getContext: () => ctx,
      getBoundingClientRect: () => ({ left: 0, top: 0, width: opts.w || 600, height: opts.h || 400 }),
      get clientWidth() { return opts.w || 600; }, get clientHeight() { return opts.h || 400; },
      get offsetWidth() { return opts.w || 600; }, get offsetHeight() { return opts.h || 400; },
      addEventListener(t, f) { (listeners[t] ||= []).push(f); },
      removeEventListener() {}, setPointerCapture() {}, releasePointerCapture() {},
      appendChild() {}, setAttribute() {}, getAttribute: () => null,
      querySelectorAll: () => [], querySelector: () => null,
      fire(t, e = {}) {
        const ev = { preventDefault() {}, stopPropagation() {}, target: this, currentTarget: this, clientX: 0, clientY: 0, pointerId: 1, ...e };
        (listeners[t] || []).forEach((f) => f.call(this, ev));
        const h = this['on' + t]; if (h) h.call(this, ev);
      },
    };
  };
  for (const m of html.matchAll(/<(\w+)\b([^>]*?\bid="([^"]+)"[^>]*)>/g)) {
    const attrs = {};
    for (const a of m[2].matchAll(/([\w-]+)(?:="([^"]*)")?/g)) attrs[a[1]] = a[2] ?? '';
    els[m[3]] = mkEl(m[3], attrs);
  }
  const rafQ = [];
  const document = {
    getElementById: (id) => (els[id] ||= mkEl(id)),
    documentElement: mkEl('html'), body: mkEl('body'),
    createElement: (t) => mkEl(t),
    querySelectorAll: () => [], querySelector: () => null,
    addEventListener() {},
  };
  const sandbox = {
    document, console, Math, Float64Array, Float32Array, Int32Array, Uint8Array, Uint8ClampedArray,
    getComputedStyle: () => ({ getPropertyValue: () => '' }),
    requestAnimationFrame: (f) => { rafQ.push(f); return rafQ.length; },
    cancelAnimationFrame() {},
    setTimeout: (f) => { rafQ.push(f); return 0; }, clearTimeout() {},
    setInterval: () => 0, clearInterval() {},
    performance: { now: () => 0 },
  };
  sandbox.window = sandbox;
  sandbox.devicePixelRatio = 1;
  sandbox.innerWidth = opts.w || 600; sandbox.innerHeight = opts.h || 400;
  sandbox.addEventListener = () => {};
  sandbox.matchMedia = () => ({ matches: false, addEventListener() {} });
  vm.createContext(sandbox);
  for (const m of html.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/g))
    vm.runInContext(m[1], sandbox, { filename: page });
  return {
    els, texts, html,
    run: (code) => vm.runInContext(code, sandbox),
    frames: (n) => { for (let i = 0; i < n; i++) { const q = rafQ.splice(0); q.forEach((f) => f(i * 16)); } },
  };
}
module.exports = { load };
