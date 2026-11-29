// Load a lab page's inline <script> in node with a stub DOM and expose named internals.
const fs = require('fs'), vm = require('vm');
module.exports = (file, expose) => {
  const html = fs.readFileSync(file, 'utf8');
  let src = [...html.matchAll(/<script(?![^>]*src=)[^>]*>([\s\S]*?)<\/script>/g)].map(m => m[1]).join('\n');
  const ctx = new Proxy({}, { get: (t, p) => p in t ? t[p] : p === 'createImageData' ? (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) })
    : String(p).startsWith('create') ? () => ({ addColorStop() {} }) : () => {}, set: (t, p, v) => (t[p] = v, true) });
  const els = {};
  const el = id => els[id] || (els[id] = { id, h: {}, style: {}, dataset: {}, textContent: '', value: '', width: 600, height: 400,
    classList: { toggle() {}, add() {}, remove() {} }, getContext: () => ctx, getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 400 }),
    addEventListener(t, f) { this.h[t] = f; }, setPointerCapture() {} });
  const attr = sel => [...html.matchAll(/<button[^>]*>/g)].filter(m => sel.startsWith('.') ? new RegExp('class="[^"]*\\b' + sel.slice(1) + '\\b').test(m[0]) : false)
    .map(m => { const e = el(m[0]); for (const a of m[0].matchAll(/data-(\w+)="([^"]*)"/g)) e.dataset[a[1]] = a[2]; return e; });
  const box = { Math, console, Array, Float64Array, Float32Array, Uint8Array, Uint8ClampedArray, Number, String, Object,
    window: { addEventListener() {}, devicePixelRatio: 1 }, requestAnimationFrame: () => 0, getComputedStyle: () => ({ getPropertyValue: () => '' }),
    document: { getElementById: el, querySelectorAll: attr, createElement: () => el('_off'), documentElement: el('_root') } };
  const i = src.lastIndexOf('})();');
  const exp = `\n;globalThis.__x={${expose.map(n => `get ${n}(){return ${n}},set ${n}(v){${n}=v}`).join(',')}};\n`;
  src = i >= 0 ? src.slice(0, i) + exp + src.slice(i) : src + exp;
  vm.createContext(box); vm.runInContext(src, box);
  return { x: box.__x, el };
};
