(() => {
  const THEMES = {
    dark: {
      '--background': '#090d16',
      '--foreground': '#e6edf7',
      '--card': '#101726',
      '--card-border': '#1e2a40',
      '--border': '#22304a',
      '--muted-foreground': '#94a3b8',
      '--primary': '#38bdf8',
      '--primary-foreground': '#06111e',
      '--chart-1': '#38bdf8',
      '--chart-2': '#fbbf24',
      '--chart-3': '#a78bfa',
      '--chart-4': '#34d399',
    },
    light: {
      '--background': '#f8fafc',
      '--foreground': '#0f172a',
      '--card': '#ffffff',
      '--card-border': '#e2e8f0',
      '--border': '#cbd5e1',
      '--muted-foreground': '#475569',
      '--primary': '#0284c7',
      '--primary-foreground': '#ffffff',
      '--chart-1': '#0284c7',
      '--chart-2': '#d97706',
      '--chart-3': '#7c3aed',
      '--chart-4': '#059669',
    },
  };

  function resolveTheme() {
    try {
      const p = new URLSearchParams(window.location.search).get('theme');
      if (p === 'light' || p === 'dark') return p;
      const stored = window.localStorage.getItem('neonantigrav-theme');
      if (stored === 'light' || stored === 'dark') return stored;
    } catch (_) {}
    return 'dark';
  }

  function applyTheme(mode, notify) {
    const t = THEMES[mode === 'light' ? 'light' : 'dark'];
    const root = document.documentElement;
    root.dataset.theme = mode === 'light' ? 'light' : 'dark';
    root.style.colorScheme = mode === 'light' ? 'light' : 'dark';
    for (const [k, v] of Object.entries(t)) {
      root.style.setProperty(k, v);
    }
    if (notify) {
      window.dispatchEvent(new CustomEvent('themechange', { detail: { theme: root.dataset.theme } }));
    }
  }

  // Apply immediately before body paints
  applyTheme(resolveTheme(), false);

  // Subtle base polish so standalone or embedded labs have consistent scrollbars & bg
  const style = document.createElement('style');
  style.textContent = `
    html, body {
      background-color: var(--background);
      color: var(--foreground);
      min-height: 100%;
    }
    body.bg-transparent {
      background-color: var(--background) !important;
      padding: 12px !important;
    }
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 999px; }
  `;
  document.head.appendChild(style);

  window.addEventListener('message', (ev) => {
    if (ev.data && ev.data.type === 'neon-theme') {
      applyTheme(ev.data.theme, true);
    }
  });

  window.addEventListener('storage', (ev) => {
    if (ev.key === 'neonantigrav-theme' && ev.newValue) {
      applyTheme(ev.newValue, true);
    }
  });
})();
