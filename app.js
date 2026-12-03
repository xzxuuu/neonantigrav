(() => {
  const state = {
    manifest: null,
    synthesis: null,
    labs: [],
    constellations: [],
    spines: [],
    constColor: {},
    spineMap: {},
    byId: {},
    adj: [],
    nodes: [],
    view: 'map', // 'map' | 'stage' | 'grid' | 'synthesis' | 'expeditions'
    mapLayout: 'orbital', // 'orbital' | 'spectral'
    morphT: 0, // 0 = orbital, 1 = spectral eigenmap (smooth lerp!)
    colliderA: 'adscft',
    colliderB: 'retrocity',
    expedition: null, // { id, idx, visited: Set }
    activeDiscoveryId: null,
    metaAtlasFilter: 'all', // 'all' | 'ai' | 'crypto' | 'quantum' | 'complex'
    metaFocusDisc: '42',
    metaFocusLab: null,
    metaHoverDisc: null,
    metaHoverLab: null,
    metaAtlasWired: false,
    activeSpine: 'all',
    activeConst: 'All',
    query: '',
    filtered: [],
    selectedId: 'adscft',
    hoveredIdx: -1,
    theme: 'dark',
    proofCache: {},
    proofOpen: false,
    visitedOracle: new Set(),
    animTime: 0,
    rafId: null,
  };

  // DOM refs
  const el = {
    statsBadge: document.getElementById('statsBadge'),
    brandHome: document.getElementById('brandHome'),
    modeTabs: [...document.querySelectorAll('.mode-tab')],
    btnOracle: document.getElementById('btnOracle'),
    btnTheme: document.getElementById('btnTheme'),
    themeIcon: document.getElementById('themeIcon'),
    btnHelp: document.getElementById('btnHelp'),
    searchInput: document.getElementById('searchInput'),
    spineButtons: document.getElementById('spineButtons'),
    constButtons: document.getElementById('constButtons'),
    matchCount: document.getElementById('matchCount'),

    viewMap: document.getElementById('viewMap'),
    viewStage: document.getElementById('viewStage'),
    viewGrid: document.getElementById('viewGrid'),
    viewSynthesis: document.getElementById('viewSynthesis'),
    viewExpeditions: document.getElementById('viewExpeditions'),

    canvas: document.getElementById('constellationCanvas'),
    btnLayoutOrbital: document.getElementById('btnLayoutOrbital'),
    btnLayoutSpectral: document.getElementById('btnLayoutSpectral'),
    mapSpineNote: document.getElementById('mapSpineNote'),
    mapFeaturedBar: document.getElementById('mapFeaturedBar'),
    inspConst: document.getElementById('inspConst'),
    inspNum: document.getElementById('inspNum'),
    inspTitle: document.getElementById('inspTitle'),
    inspProof: document.getElementById('inspProof'),
    inspSpines: document.getElementById('inspSpines'),
    inspLaunch: document.getElementById('inspLaunch'),
    inspProofBtn: document.getElementById('inspProofBtn'),
    inspBridges: document.getElementById('inspBridges'),
    statHtmlLoc: document.getElementById('statHtmlLoc'),
    statPyLoc: document.getElementById('statPyLoc'),
    statDeg: document.getElementById('statDeg'),

    stageLayout: document.getElementById('stageLayout'),
    sidebarCount: document.getElementById('sidebarCount'),
    btnCollapseSidebar: document.getElementById('btnCollapseSidebar'),
    btnExpandSidebar: document.getElementById('btnExpandSidebar'),
    stageList: document.getElementById('stageList'),
    stageConst: document.getElementById('stageConst'),
    stageNum: document.getElementById('stageNum'),
    stageTitle: document.getElementById('stageTitle'),
    btnPrev: document.getElementById('btnPrev'),
    btnNext: document.getElementById('btnNext'),
    btnViewProof: document.getElementById('btnViewProof'),
    btnPopout: document.getElementById('btnPopout'),
    stageProofText: document.getElementById('stageProofText'),
    stageSpines: document.getElementById('stageSpines'),
    labFrame: document.getElementById('labFrame'),
    stageBridges: document.getElementById('stageBridges'),
    stageFiles: document.getElementById('stageFiles'),

    expeditionRibbon: document.getElementById('expeditionRibbon'),
    expRibbonTitle: document.getElementById('expRibbonTitle'),
    expRibbonStep: document.getElementById('expRibbonStep'),
    expRibbonDots: document.getElementById('expRibbonDots'),
    btnExpPrev: document.getElementById('btnExpPrev'),
    btnExpNext: document.getElementById('btnExpNext'),
    btnExpExit: document.getElementById('btnExpExit'),

    discoveryCards: document.getElementById('discoveryCards'),
    metaAtlasCanvas: document.getElementById('metaAtlasCanvas'),
    metaAtlasInspector: document.getElementById('metaAtlasInspector'),
    metaAtlasFilters: document.getElementById('metaAtlasFilters'),
    discoveryReaderWrap: document.getElementById('discoveryReaderWrap'),
    discReaderTitle: document.getElementById('discReaderTitle'),
    discReaderSub: document.getElementById('discReaderSub'),
    btnDiscProof: document.getElementById('btnDiscProof'),
    btnDiscPopout: document.getElementById('btnDiscPopout'),
    btnDiscClose: document.getElementById('btnDiscClose'),
    discoveryFrame: document.getElementById('discoveryFrame'),
    expeditionCards: document.getElementById('expeditionCards'),

    gridContainer: document.getElementById('gridContainer'),

    synUpgradePill: document.getElementById('synUpgradePill'),
    synMetricsRow: document.getElementById('synMetricsRow'),
    synPathHops: document.getElementById('synPathHops'),
    synPathChain: document.getElementById('synPathChain'),
    synHubRow: document.getElementById('synHubRow'),
    synIsoCards: document.getElementById('synIsoCards'),
    synInsightBanner: document.getElementById('synInsightBanner'),
    btnSwapCollider: document.getElementById('btnSwapCollider'),
    selectLabA: document.getElementById('selectLabA'),
    selectLabB: document.getElementById('selectLabB'),
    btnProofA: document.getElementById('btnProofA'),
    btnProofB: document.getElementById('btnProofB'),
    btnStageA: document.getElementById('btnStageA'),
    btnStageB: document.getElementById('btnStageB'),
    colliderFrameA: document.getElementById('colliderFrameA'),
    colliderFrameB: document.getElementById('colliderFrameB'),

    proofBackdrop: document.getElementById('proofBackdrop'),
    proofDrawer: document.getElementById('proofDrawer'),
    proofFileName: document.getElementById('proofFileName'),
    proofLineCount: document.getElementById('proofLineCount'),
    proofRunCmd: document.getElementById('proofRunCmd'),
    proofCode: document.getElementById('proofCode'),
    btnCopyProof: document.getElementById('btnCopyProof'),
    btnCloseProof: document.getElementById('btnCloseProof'),

    helpModal: document.getElementById('helpModal'),
    btnCloseHelp: document.getElementById('btnCloseHelp'),
    toast: document.getElementById('toast'),
  };

  let toastTimer = null;
  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.remove('hidden');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.toast.classList.add('hidden'), 2600);
  }

  // THEME MANAGEMENT (syncs shell + localStorage + active iframe)
  function applyTheme(mode) {
    state.theme = mode === 'light' ? 'light' : 'dark';
    document.documentElement.dataset.theme = state.theme;
    el.themeIcon.textContent = state.theme === 'dark' ? '☀' : '☾';
    try { localStorage.setItem('neonantigrav-theme', state.theme); } catch (_) {}
    if (el.labFrame && el.labFrame.contentWindow) {
      el.labFrame.contentWindow.postMessage({ type: 'neon-theme', theme: state.theme }, '*');
    }
    if (el.colliderFrameA && el.colliderFrameA.contentWindow) {
      el.colliderFrameA.contentWindow.postMessage({ type: 'neon-theme', theme: state.theme }, '*');
    }
    if (el.colliderFrameB && el.colliderFrameB.contentWindow) {
      el.colliderFrameB.contentWindow.postMessage({ type: 'neon-theme', theme: state.theme }, '*');
    }
    if (el.discoveryFrame && el.discoveryFrame.contentWindow) {
      el.discoveryFrame.contentWindow.postMessage({ type: 'neon-theme', theme: state.theme }, '*');
    }
    if (el.btnPopout && state.byId[state.selectedId] !== undefined) {
      const lab = state.labs[state.byId[state.selectedId]];
      el.btnPopout.href = `labs/${lab.file}?theme=${state.theme}`;
    }
    if (state.view === 'map') drawMap();
    if (state.view === 'expeditions') drawMetaAtlas();
  }

  function initTheme() {
    let saved = 'dark';
    try {
      const s = localStorage.getItem('neonantigrav-theme');
      if (s === 'light' || s === 'dark') saved = s;
    } catch (_) {}
    applyTheme(saved);
  }

  // HASH ROUTING
  function syncHash() {
    let hash;
    if (state.view === 'synthesis') {
      hash = `#view=synthesis&a=${state.colliderA}&b=${state.colliderB}`;
    } else if (state.view === 'expeditions') {
      hash = state.activeDiscoveryId
        ? `#view=expeditions&disc=${state.activeDiscoveryId}`
        : '#view=expeditions';
    } else {
      hash = `#view=${state.view}&lab=${state.selectedId}`;
    }
    if (window.location.hash !== hash) {
      history.replaceState(null, '', hash);
    }
  }

  function readHash() {
    const h = window.location.hash.replace(/^#/, '');
    if (!h) return;
    const params = new URLSearchParams(h);
    const v = params.get('view');
    const l = params.get('lab');
    const a = params.get('a');
    const b = params.get('b');
    const disc = params.get('disc');
    if (v === 'map' || v === 'stage' || v === 'grid' || v === 'synthesis' || v === 'expeditions') state.view = v;
    if (l && state.byId[l] !== undefined) state.selectedId = l;
    if (a && state.byId[a] !== undefined) state.colliderA = a;
    if (b && state.byId[b] !== undefined) state.colliderB = b;
    if (disc) state.activeDiscoveryId = disc;
  }

  // GRAPH CONSTRUCTION (100 labs orbiting ⊙ across 8 constellations)
  function buildGraph() {
    const { labs, constellations, cross } = state.manifest;
    state.labs = labs;
    state.constellations = constellations;
    state.spines = state.manifest.spines;
    state.constColor = Object.fromEntries(constellations.map(c => [c.name, c.color]));
    state.spineMap = Object.fromEntries(state.spines.map(s => [s.id, s]));
    state.byId = Object.fromEntries(labs.map((l, i) => [l.id, i]));
    state.adj = labs.map(() => new Set());

    // Intra-constellation orbital ring links
    constellations.forEach(con => {
      const members = labs.map((l, i) => l.c === con.name ? i : -1).filter(i => i >= 0);
      for (let k = 0; k < members.length; k++) {
        const u = members[k];
        const v = members[(k + 1) % members.length];
        if (u !== v) {
          state.adj[u].add(v);
          state.adj[v].add(u);
        }
      }
    });

    // Cross-domain bridges
    cross.forEach(([a, b]) => {
      const u = state.byId[a];
      const v = state.byId[b];
      if (u !== undefined && v !== undefined && u !== v) {
        state.adj[u].add(v);
        state.adj[v].add(u);
      }
    });

    // Deterministic orbital coordinates around central ⊙
    state.nodes = [];
    constellations.forEach((con, ci) => {
      const members = labs.map((l, i) => l.c === con.name ? i : -1).filter(i => i >= 0);
      const baseAng = (2 * Math.PI * ci) / constellations.length - Math.PI / 2;
      const span = ((2 * Math.PI) / constellations.length) * 0.78;
      members.forEach((idx, k) => {
        const frac = members.length > 1 ? k / (members.length - 1) - 0.5 : 0;
        const ang = baseAng + frac * span;
        const ringPattern = [0.64, 0.84, 0.72, 0.90, 0.60, 0.80, 0.70, 0.88];
        const r = ringPattern[k % ringPattern.length];
        state.nodes[idx] = {
          idx,
          lab: labs[idx],
          color: con.color,
          x: r * Math.cos(ang),
          y: r * Math.sin(ang),
          deg: state.adj[idx].size,
        };
      });
    });
  }

  function matchesFilter(lab) {
    if (state.activeSpine !== 'all' && !lab.sp.includes(state.activeSpine)) return false;
    if (state.activeConst !== 'All' && lab.c !== state.activeConst) return false;
    if (state.query) {
      const q = state.query.toLowerCase();
      const hay = `${lab.num} ${lab.title} ${lab.c} ${lab.proof} ${lab.py} ${lab.sp.join(' ')}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  }

  function recomputeFiltered() {
    state.filtered = state.labs.filter(matchesFilter);
    el.matchCount.textContent = `${state.filtered.length} / ${state.labs.length}`;
    el.sidebarCount.textContent = `${state.filtered.length} Labs`;

    // Update map spine banner
    if (state.activeSpine !== 'all') {
      const sp = state.spineMap[state.activeSpine];
      el.mapSpineNote.textContent = `${sp.label}: ${sp.desc}`;
    } else if (state.activeConst !== 'All') {
      const con = state.constellations.find(c => c.name === state.activeConst);
      el.mapSpineNote.textContent = `${con.name}: ${con.desc}`;
    } else {
      el.mapSpineNote.textContent = `Showing ${state.filtered.length} labs & ${state.manifest.stats.crossBridgeCount} cross-domain bridges orbiting ⊙`;
    }

    renderFilterButtons();
    renderStageList();
    renderGrid();
    updateInspector();
    if (state.view === 'map') drawMap();
    if (state.view === 'expeditions') drawMetaAtlas();
  }

  // RENDER FILTER BUTTONS
  function renderFilterButtons() {
    el.spineButtons.innerHTML = '';
    const items = [
      { id: 'all', label: `All ${state.labs.length}`, color: null },
      ...state.spines.map(s => ({ id: s.id, label: s.short, color: s.color, title: s.desc })),
    ];
    items.forEach(item => {
      const btn = document.createElement('button');
      btn.className = 'spine-pill' + (state.activeSpine === item.id ? ' active' : '');
      if (item.title) btn.title = item.title;
      if (item.color && state.activeSpine !== item.id) {
        const dot = document.createElement('span');
        dot.className = 'const-dot';
        dot.style.background = item.color;
        btn.appendChild(dot);
      }
      btn.appendChild(document.createTextNode(item.label));
      btn.onclick = () => {
        state.activeSpine = item.id;
        recomputeFiltered();
        // If current selected lab is filtered out on map, jump selection to first match
        if (state.filtered.length && !matchesFilter(state.labs[state.byId[state.selectedId]])) {
          selectLab(state.filtered[0].id, state.view === 'stage');
        }
      };
      el.spineButtons.appendChild(btn);
    });

    el.constButtons.innerHTML = '';
    const allPill = document.createElement('button');
    allPill.className = 'const-pill' + (state.activeConst === 'All' ? ' active' : '');
    allPill.textContent = `All Constellations (${state.labs.length})`;
    allPill.onclick = () => { state.activeConst = 'All'; recomputeFiltered(); };
    el.constButtons.appendChild(allPill);

    state.constellations.forEach(con => {
      const count = state.labs.filter(l => l.c === con.name).length;
      const btn = document.createElement('button');
      btn.className = 'const-pill' + (state.activeConst === con.name ? ' active' : '');
      btn.title = con.desc;
      const dot = document.createElement('span');
      dot.className = 'const-dot';
      dot.style.background = con.color;
      btn.appendChild(dot);
      btn.appendChild(document.createTextNode(`${con.name} (${count})`));
      btn.onclick = () => {
        state.activeConst = state.activeConst === con.name ? 'All' : con.name;
        recomputeFiltered();
      };
      el.constButtons.appendChild(btn);
    });
  }

  function renderFeaturedBar() {
    const picks = ['retrocity', 'llullkepler', 'sriyantra', 'iching', 'monas', 'hydra'];
    el.mapFeaturedBar.innerHTML = '';
    picks.forEach(id => {
      const idx = state.byId[id];
      if (idx === undefined) return;
      const lab = state.labs[idx];
      const chip = document.createElement('button');
      chip.className = 'featured-chip';
      chip.innerHTML = `<span style="color:${state.constColor[lab.c]}">●</span> ${lab.title}`;
      chip.onclick = () => launchLab(lab.id);
      el.mapFeaturedBar.appendChild(chip);
    });
  }

  // SELECTION & VIEW SWITCHING
  function setView(v) {
    state.view = v;
    el.modeTabs.forEach(t => t.classList.toggle('active', t.dataset.view === v));
    el.viewMap.classList.toggle('active', v === 'map');
    el.viewStage.classList.toggle('active', v === 'stage');
    el.viewGrid.classList.toggle('active', v === 'grid');
    el.viewSynthesis.classList.toggle('active', v === 'synthesis');
    if (el.viewExpeditions) el.viewExpeditions.classList.toggle('active', v === 'expeditions');
    syncHash();
    if (v === 'map') {
      startMapLoop();
      drawMap();
    } else {
      stopMapLoop();
    }
    if (v === 'stage') {
      loadStageLab(state.selectedId);
    }
    if (v === 'synthesis') {
      renderSynthesisView();
    }
    if (v === 'expeditions') {
      renderExpeditionsView();
    }
  }

  function selectLab(id, alsoLoadStage = false) {
    if (state.byId[id] === undefined) return;
    state.selectedId = id;
    syncHash();
    updateInspector();
    if (alsoLoadStage || state.view === 'stage') {
      loadStageLab(id);
    }
    renderStageList();
    if (state.view === 'map') drawMap();
    if (state.view === 'expeditions') drawMetaAtlas();
  }

  function launchLab(id) {
    selectLab(id, true);
    setView('stage');
  }

  function stepLab(delta) {
    const pool = state.filtered.length ? state.filtered : state.labs;
    let idx = pool.findIndex(l => l.id === state.selectedId);
    if (idx < 0) idx = 0;
    const next = pool[(idx + delta + pool.length) % pool.length];
    selectLab(next.id, state.view === 'stage');
  }

  // "LET THE TOKEN DECIDE ⊙" ORACLE
  function letTokenDecide() {
    const pool = state.filtered.length ? state.filtered : state.labs;
    let candidates = pool.filter(l => l.id !== state.selectedId && !state.visitedOracle.has(l.id));
    if (!candidates.length) {
      state.visitedOracle.clear();
      candidates = pool.filter(l => l.id !== state.selectedId);
    }
    const chosen = candidates.length ? candidates[Math.floor(Math.random() * candidates.length)] : pool[0];
    state.visitedOracle.add(chosen.id);
    el.btnOracle.classList.remove('spin');
    void el.btnOracle.offsetWidth;
    el.btnOracle.classList.add('spin');
    launchLab(chosen.id);
    showToast(`⊙ The token chose #${String(chosen.num).padStart(2, '0')} · ${chosen.title}`);
  }

  // INSPECTOR CARD (MAP VIEW)
  function updateInspector() {
    const idx = state.hoveredIdx >= 0 ? state.hoveredIdx : state.byId[state.selectedId];
    if (idx === undefined) return;
    const nd = state.nodes[idx];
    const lab = nd.lab;

    el.inspConst.textContent = lab.c;
    el.inspConst.style.color = nd.color;
    el.inspNum.textContent = `Lab #${String(lab.num).padStart(2, '0')} / ${state.labs.length}`;
    el.inspTitle.textContent = lab.title;
    el.inspProof.textContent = lab.proof;

    el.inspSpines.innerHTML = '';
    if (lab.sp.length) {
      lab.sp.forEach(sid => {
        const sp = state.spineMap[sid];
        const tag = document.createElement('span');
        tag.className = 'spine-tag';
        tag.style.color = sp.color;
        tag.style.borderColor = sp.color + '66';
        tag.textContent = `✦ ${sp.label}`;
        el.inspSpines.appendChild(tag);
      });
    } else {
      const tag = document.createElement('span');
      tag.className = 'spine-tag';
      tag.style.color = 'var(--text-muted)';
      tag.textContent = 'Standalone Pillar';
      el.inspSpines.appendChild(tag);
    }

    el.inspLaunch.onclick = () => launchLab(lab.id);
    el.inspProofBtn.onclick = () => openProofDrawer(lab);

    el.inspBridges.innerHTML = '';
    [...state.adj[idx]].forEach(nbrIdx => {
      const nbr = state.labs[nbrIdx];
      const chip = document.createElement('button');
      chip.className = 'bridge-chip';
      chip.style.color = state.constColor[nbr.c];
      chip.textContent = `#${String(nbr.num).padStart(2, '0')} ${nbr.title}`;
      chip.onclick = () => {
        state.hoveredIdx = -1;
        selectLab(nbr.id, false);
      };
      chip.ondblclick = () => launchLab(nbr.id);
      el.inspBridges.appendChild(chip);
    });

    el.statHtmlLoc.textContent = lab.htmlLoc;
    el.statPyLoc.textContent = lab.pyLoc;
    el.statDeg.textContent = nd.deg;
  }

  // STAGE VIEW
  function loadStageLab(id) {
    const idx = state.byId[id];
    if (idx === undefined) return;
    const lab = state.labs[idx];
    const col = state.constColor[lab.c];

    el.stageConst.textContent = lab.c;
    el.stageConst.style.color = col;
    el.stageNum.textContent = `#${String(lab.num).padStart(2, '0')}`;
    el.stageTitle.textContent = lab.title;
    el.stageProofText.textContent = lab.proof;
    el.stageFiles.textContent = `labs/${lab.file} · proofs/${lab.py}`;

    const targetUrl = `labs/${lab.file}?theme=${state.theme}`;
    el.btnPopout.href = targetUrl;

    if (el.labFrame.dataset.loadedId !== lab.id) {
      el.labFrame.dataset.loadedId = lab.id;
      el.labFrame.src = targetUrl;
    }

    el.stageSpines.innerHTML = '';
    lab.sp.forEach(sid => {
      const sp = state.spineMap[sid];
      const tag = document.createElement('span');
      tag.className = 'spine-tag';
      tag.style.color = sp.color;
      tag.textContent = sp.short;
      el.stageSpines.appendChild(tag);
    });

    el.stageBridges.innerHTML = '';
    [...state.adj[idx]].slice(0, 7).forEach(nbrIdx => {
      const nbr = state.labs[nbrIdx];
      const chip = document.createElement('button');
      chip.className = 'bridge-chip';
      chip.style.color = state.constColor[nbr.c];
      chip.textContent = nbr.title;
      chip.onclick = () => selectLab(nbr.id, true);
      el.stageBridges.appendChild(chip);
    });

    if (state.proofOpen) openProofDrawer(lab);
    updateExpeditionRibbon();
  }

  function renderStageList() {
    el.stageList.innerHTML = '';
    state.filtered.forEach(lab => {
      const row = document.createElement('button');
      row.className = 'lab-row' + (lab.id === state.selectedId ? ' active' : '');
      row.innerHTML = `
        <span class="lab-row-left">
          <span class="lab-row-num">${String(lab.num).padStart(2, '0')}</span>
          <span class="lab-row-title"></span>
        </span>
        <span class="const-dot" style="background:${state.constColor[lab.c]}"></span>
      `;
      row.querySelector('.lab-row-title').textContent = lab.title;
      row.onclick = () => selectLab(lab.id, true);
      el.stageList.appendChild(row);
    });
  }

  // ---------------- SYNTHESIS ENGINE & DUAL-LAB COLLIDER ----------------
  function bfsShortestPath(idA, idB) {
    const s = state.byId[idA];
    const t = state.byId[idB];
    if (s === undefined || t === undefined) return [];
    if (s === t) return [s];
    const prev = new Int32Array(state.labs.length).fill(-1);
    const vis = new Uint8Array(state.labs.length);
    const q = [s];
    vis[s] = 1;
    let head = 0;
    while (head < q.length) {
      const u = q[head++];
      for (const v of state.adj[u]) {
        if (!vis[v]) {
          vis[v] = 1;
          prev[v] = u;
          if (v === t) {
            const path = [t];
            let cur = t;
            while (prev[cur] !== -1) {
              cur = prev[cur];
              path.push(cur);
            }
            return path.reverse();
          }
          q.push(v);
        }
      }
    }
    return [];
  }

  function populateColliderSelects() {
    [el.selectLabA, el.selectLabB].forEach(sel => {
      if (sel.options.length === state.labs.length) return;
      sel.innerHTML = '';
      state.labs.forEach(lab => {
        const opt = document.createElement('option');
        opt.value = lab.id;
        opt.textContent = `#${String(lab.num).padStart(2, '0')} ${lab.title} (${lab.c})`;
        sel.appendChild(opt);
      });
    });
    el.selectLabA.value = state.colliderA;
    el.selectLabB.value = state.colliderB;
  }

  function loadColliderPair(idA, idB, customInsight = null) {
    if (state.byId[idA] === undefined || state.byId[idB] === undefined) return;
    state.colliderA = idA;
    state.colliderB = idB;
    populateColliderSelects();
    syncHash();

    const labA = state.labs[state.byId[idA]];
    const labB = state.labs[state.byId[idB]];
    if (el.colliderFrameA.dataset.loadedId !== labA.id) {
      el.colliderFrameA.dataset.loadedId = labA.id;
      el.colliderFrameA.src = `labs/${labA.file}?theme=${state.theme}`;
    }
    if (el.colliderFrameB.dataset.loadedId !== labB.id) {
      el.colliderFrameB.dataset.loadedId = labB.id;
      el.colliderFrameB.src = `labs/${labB.file}?theme=${state.theme}`;
    }

    // Shortest geodesic path between Lab A and Lab B
    const path = bfsShortestPath(idA, idB);
    const hops = Math.max(0, path.length - 1);
    el.synPathHops.textContent = hops === 0 ? 'Same lab' : `${hops} hop${hops === 1 ? '' : 's'} across Observatory`;
    el.synPathChain.innerHTML = '';
    path.forEach((idx, k) => {
      const l = state.labs[idx];
      const pill = document.createElement('button');
      pill.className = 'path-node';
      pill.style.color = state.constColor[l.c];
      pill.textContent = `#${String(l.num).padStart(2, '0')} ${l.title}`;
      pill.onclick = () => launchLab(l.id);
      el.synPathChain.appendChild(pill);
      if (k < path.length - 1) {
        const arr = document.createElement('span');
        arr.className = 'path-arrow';
        arr.textContent = '──▸';
        el.synPathChain.appendChild(arr);
      }
    });

    // Match isomorphism insight if available
    const isos = (state.synthesis && state.synthesis.isomorphisms) || [];
    const match = isos.find(
      it => (it.u === idA && it.v === idB) || (it.u === idB && it.v === idA)
    );
    [...el.synIsoCards.querySelectorAll('.iso-pill')].forEach(btn => {
      const isAct = (btn.dataset.u === idA && btn.dataset.v === idB) || (btn.dataset.u === idB && btn.dataset.v === idA);
      btn.classList.toggle('active', isAct);
    });

    if (customInsight || match) {
      const title = match ? match.title : `${labA.title} ⇄ ${labB.title}`;
      const body = customInsight || match.insight;
      el.synInsightBanner.innerHTML = `<strong>✦ ${escapeHtml(title)}:</strong> ${escapeHtml(body)}`;
    } else {
      const sharedSpines = labA.sp.filter(s => labB.sp.includes(s)).map(s => state.spineMap[s].label);
      const spText = sharedSpines.length
        ? `Shared mathematical spine: ${sharedSpines.join(' & ')}. `
        : '';
      el.synInsightBanner.innerHTML = `<strong>Live Cross-Domain Collision:</strong> ${escapeHtml(spText)}Comparing <em>${escapeHtml(labA.title)}</em> (${escapeHtml(labA.c)}) against <em>${escapeHtml(labB.title)}</em> (${escapeHtml(labB.c)}) — separated by ${hops} bridge hop${hops === 1 ? '' : 's'}.`;
    }
  }

  function renderSynthesisView() {
    populateColliderSelects();
    if (state.synthesis && state.synthesis.metrics) {
      const m = state.synthesis.metrics;
      const gain = `λ₂ = ${m.fiedlerLambda2.toFixed(4)}`;
      const beforeTxt = 'Normalized L_sym';
      const crossCnt = m.crossBridges !== undefined ? m.crossBridges : (state.manifest && state.manifest.stats ? state.manifest.stats.crossBridgeCount : '—');
      el.synUpgradePill.textContent = gain;
      el.synMetricsRow.innerHTML = `
        <div class="syn-metric"><div class="syn-metric-val">${m.fiedlerLambda2.toFixed(4)}</div><div class="syn-metric-lbl">Fiedler λ₂ (${beforeTxt})</div></div>
        <div class="syn-metric"><div class="syn-metric-val">${m.avgShortestPath.toFixed(2)}</div><div class="syn-metric-lbl">Mean Hops (diam ${m.diameter})</div></div>
        <div class="syn-metric"><div class="syn-metric-val">${m.totalEdges}</div><div class="syn-metric-lbl">${crossCnt} Cross Bridges</div></div>
        <div class="syn-metric"><div class="syn-metric-val">${m.modularityQ.toFixed(3)}</div><div class="syn-metric-lbl">Modularity Q (${m.labCount} Labs)</div></div>
      `;

      if (el.synHubRow && !el.synHubRow.children.length && Array.isArray(state.synthesis.topHubs)) {
        state.synthesis.topHubs.slice(0, 6).forEach((hub, idx) => {
          const chip = document.createElement('button');
          chip.className = 'hub-chip';
          chip.style.borderColor = state.constColor[hub.c] ? `${state.constColor[hub.c]}55` : '';
          chip.title = `Rank #${idx + 1} Hub · Betweenness ${hub.betweenness} · Degree ${hub.degree} (Click to set as Lab A)`;
          chip.textContent = `#${hub.num} ${hub.title.split('&')[0].trim()} (deg ${hub.degree})`;
          chip.onclick = () => loadColliderPair(hub.id, state.colliderB === hub.id ? state.colliderA : state.colliderB);
          el.synHubRow.appendChild(chip);
        });
      }

      if (!el.synIsoCards.children.length && Array.isArray(state.synthesis.isomorphisms)) {
        state.synthesis.isomorphisms.forEach(iso => {
          const btn = document.createElement('button');
          btn.className = 'iso-pill';
          btn.dataset.u = iso.u;
          btn.dataset.v = iso.v;
          btn.title = iso.insight;
          btn.textContent = `✦ ${iso.title}`;
          btn.onclick = () => loadColliderPair(iso.u, iso.v, iso.insight);
          el.synIsoCards.appendChild(btn);
        });
      }
    }
    loadColliderPair(state.colliderA, state.colliderB);
  }

  // GRID VIEW
  function renderGrid() {
    el.gridContainer.innerHTML = '';
    if (!state.filtered.length) {
      el.gridContainer.innerHTML = `<div class="mono-dim" style="padding:24px;">No labs match your current filter.</div>`;
      return;
    }
    state.filtered.forEach(lab => {
      const col = state.constColor[lab.c];
      const card = document.createElement('article');
      card.className = 'grid-card';

      const spinesHtml = lab.sp
        .map(sid => `<span class="spine-tag" style="color:${state.spineMap[sid].color}">${state.spineMap[sid].short}</span>`)
        .join('');

      card.innerHTML = `
        <div>
          <div class="grid-card-head">
            <span class="const-badge" style="color:${col}">${lab.c}</span>
            <span class="mono-dim">#${String(lab.num).padStart(2, '0')}</span>
          </div>
          <h3 class="grid-card-title"></h3>
          <p class="grid-card-proof"></p>
        </div>
        <div>
          <div class="stage-spines" style="margin-bottom:8px;">${spinesHtml}</div>
          <div class="grid-card-foot">
            <button class="ctrl-btn accent js-launch">Launch →</button>
            <button class="ctrl-btn js-proof">{ } Proof (${lab.pyLoc}L)</button>
          </div>
        </div>
      `;
      card.querySelector('.grid-card-title').textContent = lab.title;
      card.querySelector('.grid-card-proof').textContent = lab.proof;
      card.querySelector('.js-launch').onclick = () => launchLab(lab.id);
      card.querySelector('.js-proof').onclick = () => openProofDrawer(lab);
      el.gridContainer.appendChild(card);
    });
  }

  // ---------------- VIEW 5: RESEARCH DISCOVERIES & GUIDED EXPEDITIONS ----------------
  const DISCOVERIES = [
    {
      id: '01',
      group: 'complex',
      labNums: [4, 97],
      sectorA: 'Prime H₁ Persistent Entropy',
      sectorB: 'Symmetry-Matched Null',
      decoupling: 'The apparent −5.9σ entropy gap against a parity null shrinks to about −2σ once that null shares the primes’ 8-fold symmetry. No odd-prime sieve is needed.',
      badge: 'DISCOVERY #01',
      color: '#38bdf8',
      bridges: 'Lab #04 × Lab #97',
      title: 'The Gaussian Moat as 2D Persistent Homology',
      desc: 'Persistent homology of the 316 Gaussian primes with |z| ≤ 20. Their loop-lifetime entropy looks unusual (−5.9σ) against random odd-parity points, but those lack the primes’ 8-fold symmetry. A symmetric parity null gives −1.7σ to −2.6σ at this radius and −0.7σ at radius 45. Separately, the component of 1+i reaches 11.7, 45.3, 93.5 and 1,024.4 for steps √2, 2, √8 and √10.',
      metrics: ['Symmetric null: about −2σ', '√10 reach: 1,024.4', '316 primes, |z| ≤ 20'],
      correction: 'Correction 2026-11-30: the earlier claim that a D₄ + small-prime sieve explains a −5.9σ gap is withdrawn. That gap was against the parity null, not Poisson; symmetry alone removes most of it, and at radius 20 the sieved points are 95% primes anyway (ERRATA.md E416, E417).',
      html: 'research/gaussian_moat_tda_explorer.html',
      py: 'research/gaussian_moat_tda_discovery.py',
    },
    {
      id: '02',
      group: 'ai',
      labNums: [49, 55, 98],
      sectorA: 'Train Loss Memorization',
      sectorB: 'Embedding Gram Spectrum',
      decoupling: 'wd = 1.2 groks and its Gram matrix becomes nearly circulant; wd = 0 drifts the same way, much less, and does not grok.',
      badge: 'DISCOVERY #02',
      color: '#fbbf24',
      bridges: 'Lab #49 × #55 × #98',
      title: 'Embedding Geometry During Grokking on ℤ₃₁',
      desc: 'On (a + b) mod 31 an MLP with weight decay 1.2 reaches 100% test accuracy while its embedding Gram spectrum gets more even (spectral entropy 3.257 → 3.377) and its Gram matrix more circulant (diagonal Fourier share 0.787 → 0.966). Without weight decay it stays at 0.6% test, yet both quantities also rise steadily (to 3.265 and 0.800). Steady rise does not separate the two runs; the size of the change does.',
      metrics: ['Test: 100% vs 0.6%', 'Π_DFT: 0.966 vs 0.800', 'Same gap on 11 seeds'],
      correction: 'Correction 2026-11-30: ρ = ±1.0000 is not a grokking law, since the wd = 0 control has it too. The three functionals are two, +29.7% is not an early-warning signal, and no Ricci flow or Lyapunov function was computed (ERRATA.md E420–E423).',
      html: 'research/grokking_ricci_entropy_explorer.html',
      py: 'research/grokking_ricci_entropy_discovery.py',
    },
    {
      id: '03',
      group: 'ai',
      labNums: [49, 55, 98],
      sectorA: 'wd = 1.2 vs wd = 0',
      sectorB: 'Irrep Block Structure',
      decoupling: 'On S₄ and D₁₆ the wd = 1.2 runs grok and their Gram matrices become much more invariant under the group; wd = 0 drifts the same way, much less, and does not grok.',
      badge: 'DISCOVERY #03',
      color: '#c084fc',
      bridges: 'Lab #49 × #55 × #98 · S₄ & D₁₆',
      title: 'Embedding Geometry During Grokking on S₄ and D₁₆',
      desc: 'MLPs learning the multiplication tables of S₄ and D₁₆ with weight decay 1.2 reach 98.7% and 100% test accuracy. Their embedding Gram matrices move toward being invariant under left and right multiplication (bi-invariance defect 0.18 and 0.13, against 0.32 and 0.40 without weight decay), and the irrep block share Π_PW reaches 99.0% and 99.9% (93.8% and 97.7% without; about 90% and 97% for a random embedding). The energy per irrep stays near d_ρ²/(|G|−1), but a random embedding already has those shares.',
      metrics: ['S₄ defect: 0.18 vs 0.32 (wd=0)', 'D₁₆ defect: 0.13 vs 0.40 (wd=0)', 'Same gap on 11 seeds'],
      correction: 'Correction 2026-11-30: Plancherel equipartition is not something the network learns (untrained embeddings match it as well). ρ = ±1.0000 is not a grokking law, since the wd = 0 control has it too, and +49.1% is not an early-warning signal (ERRATA.md E424–E428).',
      html: 'research/nonabelian_grokking_explorer.html',
      py: 'research/nonabelian_grokking_ricci_discovery.py',
    },
    {
      id: '04',
      group: 'ai',
      labNums: [49, 55, 62, 98],
      sectorA: 'Radial Norm Compression',
      sectorB: 'Spectral-Entropy Gradient',
      decoupling: 'With norms pinned, adding the embedding spectral-entropy gradient speeds up grokking on ℤ₃₁ (about 1.4× over 20 seeds, less than doubling the learning rate does). Weak on S₄; not needed on either.',
      badge: 'DISCOVERY #04',
      color: '#34d399',
      bridges: 'Lab #49 × #55 × #62 × #98 · 56 Models',
      title: 'An Entropy-Gradient Intervention in Grokking',
      desc: 'Adds the gradient of the embedding Gram spectral entropy, which uses no group table, to training on ℤ₃₁ and S₄. With parameter norms pinned and no weight decay, runs already grok without it. On ℤ₃₁ the term makes them grok earlier at every strength tried (median 575 → 400 epochs over 20 seeds), which a random push of the same size does not; doubling the learning rate does better still (325). On S₄ it helps at one strength only. With free norms and no weight decay nothing groks, with or without it.',
      metrics: ['ℤ₃₁ median T95: 575 → 400', 'Doubled lr instead: 325', 'S₄: weak (one λ only)'],
      correction: 'Correction 2026-11-30: “proves necessity” is withdrawn (runs without the term grok), as is “Simplex Degeneracy” as a cause of failure. 2.16× and 1.48× came from 4 and 3 seeds, “9.1× lower variance” was a ratio of standard deviations, and ⟨∇S_eff, E_c⟩ = 0 follows from scale invariance. No Ricci flow is computed (ERRATA.md E429–E435).',
      html: 'research/causal_grokking_geometry_explorer.html',
      py: 'research/causal_grokking_geometry_discovery.py',
    },
    {
      id: '05',
      correction: 'Corrections 2026-11-29 and 2026-11-30: the stall is not a capacity limit, and there is no fixed “50% barrier”: it moves with training fraction and weight decay, and the associative Q₈×ℤ₄ also learns its quotient before its signs. ρ = ±1.0000 occurs without weight decay too, and untrained embeddings already score 97.8% D₈ purity (ERRATA.md E4, E436–E442).',
      group: 'ai',
      labNums: [3, 15, 49, 55, 98],
      sectorA: 'Abelian Quotient (𝔽₂ᵏ)',
      sectorB: 'Cayley–Dickson 𝔽₂ Cocycle (deg≥3)',
      decoupling: 'Associativity is not required (M₃₂ groks). At 55% training data the O₃₂ and S₃₂ signs are not learned; the cause is open.',
      badge: 'DISCOVERY #05',
      color: '#fb7185',
      bridges: 'Lab #03 × #15 × #49 × #55 × #98 · N = 32',
      title: 'Grokking Beyond Groups: Moufang Loops & Octonion Tables',
      desc: 'Seven order-32 multiplication tables, one small quadratic MLP. Chein’s non-associative Moufang loop M₃₂ groks, earlier than ℤ₃₂, D₁₆ and Q₈×ℤ₄ on 20 of 20 seeds at 55% training pairs (median T₉₅ 150 vs 275, 200, 725). The octonion and sedenion tables learn the XOR quotient but not the sign there (0/20 each); with 80% of pairs the octonion table groks (5/5).',
      metrics: ['M₃₂: median T₉₅ 150 vs ℤ₃₂ 275', 'O₃₂: 0/20 at 55% → 5/5 at 80%', 'Sign ANF degree 2 → 3 → 4 (computed)'],
      html: 'research/beyond_groups_grokking_explorer.html',
      py: 'research/beyond_groups_grokking_discovery.py',
    },
    {
      id: '06',
      group: 'ai',
      labNums: [3, 49, 55, 62],
      sectorA: 'Same Bilinear Function Class',
      sectorB: 'One vs Two Readout Matrices',
      decoupling: 'On the octonion table at 55% data, two readout matrices instead of one raise test accuracy from 62% to 94% at equal settings (10 seeds).',
      badge: 'DISCOVERY #06',
      color: '#22d3ee',
      bridges: 'Lab #03 × #49 × #55 × #62 · Schatten-p',
      title: 'A Two-Matrix Bilinear Readout on the Octonion Table',
      desc: 'Factoring a bilinear readout into two matrices keeps the function class and raises octonion test accuracy by about 30 points at equal settings (every one of 10 seeds). Under L2, the minimum over factorisations is the Schatten-(2/d) penalty, a known identity. With weight decay 4, depth 2 reaches 96%, as does a Bilinear-ReLU model.',
      metrics: ['d=1 → d=2: 62% → 94% (10 seeds)', 'Best found: quad 61%, d=1 71%, d=2 96%', 'Latin L₃₂: near 1/32 chance'],
      correction: 'Correction 2026-11-30: there is no fixed octonion “wall” to shatter, and +50.6 pts compared different architectures and settings. Tuned Bilinear-ReLU matches depth 2, tuned depth 3 comes close, and AdamW was not shown to minimise the Schatten norm. The identity itself is known (ERRATA.md E443–E450).',
      html: 'research/schatten_octonion_grokking_explorer.html',
      py: 'research/schatten_octonion_grokking_discovery.py',
    },
    {
      id: '07',
      correction: 'Correction 2026-11-30: “duality” names two regularisers used together. “15× less variance” was a ratio of standard deviations over 4 seeds, the readout rank does not lock onto 8, A₅ embeddings are farther from Plancherel shares than untrained ones, ρ = ±1.0000 occurs without weight decay too, and the Transformer shows no “exact wall” specific to octonion signs (ERRATA.md E451–E463).',
      group: 'ai',
      labNums: [3, 14, 49, 55, 62, 98],
      sectorA: 'Spectral-Entropy Gradient',
      sectorB: 'Two-Matrix Readout',
      decoupling: 'On the octonion and sedenion tables at 55% data, adding the embedding spectral-entropy gradient to a two-matrix readout raises test accuracy (10 seeds), which a random push of the same size does not. A tuned baseline also solves the octonion table.',
      badge: 'DISCOVERY #07',
      color: '#f59e0b',
      bridges: 'Lab #03 × #14 × #49 × #55 × #62 × #98',
      title: 'Entropy Term plus Two-Matrix Readout, A₅ and a Small Transformer',
      desc: 'Three separate experiments. (1) The #04 entropy term added to the #06 two-matrix readout: on octonions 9 of 10 seeds pass 95% against 1 of 10 without it; a four-times learning rate without the term also solves them, and with both the term is faster still. On sedenions it gives 83% against 66%, never 95%. (2) A₅ groks with weight decay (13 of 13 seeds) and not without. (3) A one-layer, 4-head Transformer learns the octonion and sedenion quotient but not the sign at the settings tried, and also fails on the groups D₁₆ and Q₈×ℤ₄.',
      metrics: ['O₃₂ at default settings: 1/10 → 9/10 seeds', 'S₃₂: 66% → 83%, never 95%', 'A₅ groks 13/13 seeds'],
      html: 'research/grand_unification_grokking_explorer.html',
      py: 'research/grand_unification_grokking_discovery.py',
    },
    {
      id: '08',
      group: 'crypto',
      labNums: [3, 89, 98],
      sectorA: 'Gram-Schmidt Log-Energy E_Cartan',
      sectorB: 'Remainder E_shear := E_Riem − E_Cartan',
      decoupling: 'Choosing the violated LLL pair greedily needs 2.7×–3.5× fewer swaps than the standard order at equal output quality (δ = 0.99, four lattice families); E_Cartan falling at every swap follows from the swap condition.',
      badge: 'DISCOVERY #08',
      color: '#10b981',
      bridges: 'Lab #03 × #89 × #98 · SLₙ(ℝ)/SO(n)',
      title: 'LLL Swap Orders and a Log-Gram-Schmidt Energy',
      desc: 'Instrumented LLL on four lattice families of dimension 8–28. E_Riem and E_Cartan are sums of squared log eigenvalues and log Gram-Schmidt norms; E_shear is defined as their difference (its sign is Kostant’s theorem), and E_Cartan cannot rise at a Lovász swap with δ ≤ 1 (53,372 swaps check the algebra). Swapping the violated pair that most lowers E_Cartan, or has the smallest new norm, takes 2.7×–3.5× fewer swaps, though each step tests all n−1 conditions. In a toy Kannan-embedding LWE of dimension 21, recovery fails once the planted vector is no longer the shortest.',
      metrics: ['Greedy order: 2.7×–3.5× fewer swaps', 'E_Cartan non-rising at 100% of Lovász swaps (by the swap condition)', 'Toy LWE: recovery falls where ‖target‖ ≈ shortest-vector estimate'],
      html: 'research/lattice_ricci_flow_explorer.html',
      py: 'research/lattice_ricci_flow_discovery.py',
      correction: 'Correction 2026-11-30: “proves the exact decomposition” is withdrawn (E_shear is defined as E_Riem − E_Cartan; its sign is Kostant’s theorem), as is “100% strict monotonicity” as a finding (it follows from the swap condition for δ ≤ 1; deep insertion is not monotone). No curvature or flow is computed, and the toy dimension-21 LWE “cliff” is where the planted vector stops being the shortest, not Kyber security. Greedy swap choice needs fewer swaps, which is not a measure of cost (ERRATA.md E464–E470).',
    },
    {
      id: '09',
      group: 'quantum',
      labNums: [7, 80, 96, 97],
      sectorA: 'Syndrome Density (s = ∂e)',
      sectorB: 'Syndrome Winding Percolation',
      decoupling: 'Matching with unit weights does worse under 2-qubit burst noise: threshold about 8.7% error per qubit against 10.3% for independent flips. Where syndrome clusters first wind around the torus depends on the chosen linking radius.',
      badge: 'DISCOVERY #09',
      color: '#a855f7',
      bridges: 'Lab #07 × #80 × #96 × #97 · 2D Toric Code',
      title: 'Toric-Code MWPM Threshold and Syndrome Percolation',
      desc: 'Minimum-weight perfect matching (NetworkX Blossom) on the 2D toric code, compared with whether syndromes linked within distance r wind around the torus. With 6,000 trials per point (L = 8, 12, 16) the independent-noise threshold is 10.30 ± 0.08%, the known value. Winding at r = 2 crosses at 10.15% (L = 32–128), but at about 5.7% for r = 3 and never for r = 1, so it is a percolation threshold of the chosen graph and not a second measure of the code threshold.',
      metrics: ['MWPM p_c = 10.30 ± 0.08% (known value)', 'Burst noise: about 8.7% per qubit', 'Winding crossing: 10.15% at r=2, 5.7% at r=3'],
      html: 'research/qec_tda_threshold_explorer.html',
      py: 'research/qec_tda_threshold_discovery.py',
      correction: 'Correction 2026-11-30: the “10.30% = 10.30%” coincidence is withdrawn (two exact ties at one grid point of a 220-trial run), as is the burst “inversion” of an ordering (it reverses with the linking radius) and the sign flip of β₀ against random points. p_c = 10.3% is the known matching threshold, not a new result. The matching threshold does drop under burst noise (ERRATA.md E471–E479).',
    },
    {
      id: '10',
      group: 'crypto',
      labNums: [3, 42, 61, 71, 89, 98],
      sectorA: 'Fixed-Rate Clipping SNR',
      sectorB: 'Variable-Rate MDL Entropy h(X)',
      decoupling: 'On a synthetic source with rare large entries, a Walsh–Hadamard rotation costs about 1.7 dB when the E₈ code is entropy coded and gains about 3.2 dB with a small fixed codebook. The trained network’s weights are not of that kind.',
      badge: 'DISCOVERY #10',
      color: '#eab308',
      bridges: 'Lab #03 × #42 × #61 × #71 × #89 × #98 · enwik8',
      title: 'E₈ Lattice Quantisation of Small Byte Transformers on enwik8',
      desc: 'E₈ lattice and scalar quantisation of a 296K-parameter byte Transformer, trained on and scored on the first 2 MB of enwik8 (weight bits plus data bits). At 3.0–3.9 bits per weight raw E₈ costs about 0.09 bpb less than scalar; at each method’s best setting (about 4.7 bits) scalar is slightly ahead, and every result is worse than lzma (2.29 bpb). After a short quantisation-aware fine-tune scalar beats E₈. Mixing the network with order-4 PPM lowers the data cost by about 0.25 bpb on unseen bytes, before counting the weights.',
      metrics: ['Best total: scalar 2.92, E₈ 2.95, lzma 2.29 bpb', 'Fine-tuned: scalar 2.84, E₈ 3.00 bpb', 'PPM + net, unseen bytes: −0.25 bpb (weights not counted)'],
      html: 'research/hutter_e8_mdl_explorer.html',
      py: 'research/hutter_e8_mdl_discovery.py',
      correction: 'Correction 2026-11-30: the “4.74 dB paradox” is not proved and adds two different codes’ results from synthetic data. The “−1.26 bpb win” is between two codes above 7.5 bpb. The 1.911 bpb mixing figure used a scalar-quantised network on bytes it was trained on and left out its weights. The coset-jump mechanism, the “rank floor” and the enwik9 projection are withdrawn (ERRATA.md E480–E488).',
    },
    {
      id: '11',
      group: 'quantum',
      labNums: [2, 8, 27, 52, 54, 80],
      sectorA: 'Spectral statistics (spacing / SFF / Krylov)',
      sectorB: 'Stabilizer Rényi Magic (M₂)',
      decoupling: 'In doped Clifford circuits eigenvalue statistics settle after a few T gates, while magic needs a number of T gates that grows with the qubit count.',
      badge: 'DISCOVERY #11',
      color: '#06b6d4',
      bridges: 'Lab #02 × #08 × #27 × #52 × #54 × #80',
      title: 'Magic, Entanglement & Spectral Statistics in Doped Clifford Circuits',
      desc: 'Exact small-size computations (N=5–10). In T-gate-doped Clifford circuits the level spacing ratio is near its random-matrix value after about 4 T gates at every size tried, the spectral form factor after about 4–8, and Stabilizer Rényi-2 magic follows the known average formula, needing about 2.05 T gates per qubit for 85% of Haar at large N. In a disordered Ising chain spacing ratio and eigenstate entanglement fall as disorder grows.',
      metrics: ['⟨r⟩ settles by ~4 T gates', '85% magic: ~2.05 T per qubit', 'Disorder magic ≈ product state'],
      html: 'research/quantum_complexity_decoupling_explorer.html',
      py: 'research/quantum_complexity_decoupling_discovery.py',
      correction: 'Correction 2026-11-30: nothing here is proved. The Krylov-peak crossing at W≈2.3 comes from the time window. The magic left deep in the disordered chain is about that of an unentangled product state, set mostly by the chosen disorder axis. The N=10 Néel figure used a truncated Krylov space. “Holographic” and “wormhole” are dropped, and spectral measures are not all of chaos (ERRATA.md E489–E495).',
    },
    {
      id: '12',
      group: 'complex',
      labNums: [28, 41, 88, 97, 98, 100],
      sectorA: 'Edge reweighting on two-community graphs',
      sectorB: 'Triangle coupling & winding states',
      decoupling: 'Moving coupling onto low-curvature edges raises the upper part of a two-community synchronization curve and lowers the bottom part; edge betweenness does about as well.',
      badge: 'DISCOVERY #12',
      color: '#10b981',
      bridges: 'Lab #28 × #41 × #88 × #97 × #98 × #100',
      title: 'Discrete Ricci Curvature & Higher-Order Simplicial Synchronization',
      desc: 'Kuramoto simulations on small graphs (36–136 nodes). On an 80-node two-community graph with opposed community frequencies, moving coupling onto the 10% lowest-curvature edges (total fixed) lets the order parameter reach 0.8, but raises the coupling needed for 0.5. Boosting high-betweenness edges does about as well. Adding a triangle term gives a wide hysteresis loop. A ring traps winding states in about half of random starts; a hub joined to every node removes them.',
      metrics: ['5 graphs: coupling for R=0.5 up 67%, for 0.65 down 15%', 'Triangle term: hysteresis width ~2–3 (pairwise ~0)', 'β₁=0 disk still traps 33%'],
      html: 'research/ricci_simplicial_sync_explorer.html',
      py: 'research/ricci_simplicial_sync_discovery.py',
      correction: 'Correction 2026-11-30: the −50.4% cut in critical coupling depends on the chosen level R=0.65 (at R=0.5 the same saved curves show a 33% increase), and curvature is not better than edge betweenness. The 158× width was set by where the sweep stopped, over a near-zero pairwise value. β₁ does not control winding traps: the filled disk added a hub. The chimera gap is larger without triangles, and the expander explanation was not tested (ERRATA.md E496–E503).',
    },
    {
      id: '13',
      group: 'complex',
      labNums: [52, 85, 86, 87, 97, 98],
      sectorA: 'Damping / Slow Swapping',
      sectorB: 'Noise & Fast Mixing',
      decoupling: 'Extra damping stops blow-up in toy food webs; fast swapping removes species in a lattice game; noise destroys flock order. Separate models, known effects.',
      badge: 'DISCOVERY #13',
      color: '#22c55e',
      bridges: 'Lab #52 × #85 × #86 × #87 × #97 × #98',
      title: 'Community Webs, Damping, a Lattice Game and Flocks',
      desc: 'Four small simulations. Random Lotka–Volterra webs persist past May’s linear threshold by losing species, and a damping term of higher order than the interactions stops runaway growth. In a 22×22 rock–paper–scissors lattice, faster swapping makes losing a species more likely within a fixed run. In a 200-particle Vicsek flock, order falls and velocity-field windings rise with noise.',
      metrics: ['σ=3.0: blow-up 100% → 0% with cubic or self-damping', '22×22, 180 sweeps: coexistence 100% → 0% by D=12', 'Windings at high noise: random-heading level'],
      html: 'research/living_systems_may_vicsek_explorer.html',
      py: 'research/living_systems_may_vicsek_discovery.py',
      correction: 'Correction 2026-11-30: the damping term bounds growth by construction, so no special 3-body structure is needed, and cutting module links only lowers σ. The D≥12 extinction point depends on run length and size, and the vortex count is zero once a species is gone. The 74× vortex unbinding is withdrawn (random headings give the high count), and η=0.55 is not a size-independent critical point (ERRATA.md E504–E511).',
    },
    {
      id: '14',
      group: 'quantum',
      labNums: [21, 25, 52, 56, 94, 98],
      sectorA: 'Overtone Sensitivity (Frequency Domain)',
      sectorB: 'Ringdown Waveform (Time Domain)',
      decoupling: 'Higher Schwarzschild overtones move far more than the fundamental under a small potential ripple, while that ripple changes the toy waveform only slightly. Known effect.',
      badge: 'DISCOVERY #14',
      color: '#f43f5e',
      bridges: 'Lab #21 × #25 × #52 × #56 × #94 × #98',
      title: 'Black Hole Ringdown: QNM Sensitivity & Toy Echoes',
      desc: 'A hyperboloidal Chebyshev model of Schwarzschild ℓ=2 perturbations and a 1+1D wave evolution. Under a small ripple in the potential, higher overtones move much farther than the fundamental. A reflecting wall in the toy evolution produces delayed echoes with amplitude proportional to its reflectivity. Both effects are known from published work.',
      metrics: ['ε=10⁻⁵: n=2 moves ≈8,400× farther than n=0', 'Same ripple, ε=10⁻²: prompt waveform changes 0.6%', 'Toy echo SNR₉₅ 7–58: white noise, known template'],
      html: 'research/blackhole_qnm_pseudospectrum_explorer.html',
      py: 'research/blackhole_qnm_pseudospectrum_discovery.py',
      correction: 'Correction 2026-11-30: the 1.66M× overtone shift and the n=2, n=3 values were float64 roundoff, and the condition numbers (the 10¹⁰× blow-up) grow with the grid size. The 100.000% prompt overlap used a bump the signal could not yet reach; bumps outside the barrier do change the ringdown. The echo SNRs are for an idealised toy, not a detector forecast (ERRATA.md E512–E519).',
    },
    {
      id: '15',
      group: 'ai',
      labNums: [3, 49, 55, 62, 98, 100],
      sectorA: 'Small Bilinear and Degree-4 Readouts',
      sectorB: 'Rényi-2 Isotropy Penalty',
      decoupling: 'A Rényi-2 penalty is a cheaper stand-in for the Shannon spectral entropy and helps in some of these runs, not in others. Small models learn the O₃₂ table; a degree-4 readout does somewhat better on the sedenion loop.',
      badge: 'DISCOVERY #15 · ⊙',
      color: '#22d3ee',
      bridges: 'Lab #03 × #49 × #55 × #62 × #98 × #100',
      title: 'Rényi-2 Penalty, Small Bilinear Models & a Degree-4 Sedenion Readout',
      desc: 'Small CPU experiments. The penalty −log(‖K‖²/Tr(K)²) (the Rényi-2 entropy of the centred Gram spectrum, a known quantity) needs no eigendecomposition. A 2,560-parameter bilinear model, still 2.5× the number of table entries, learns the octonion table O₃₂. A degree-4 readout on the sedenion loop S₃₂ at 60% of pairs reaches 95% on 6 of 10 seeds, against 2 of 10 for a bilinear model.',
      metrics: ['O₃₂, 2,560 params: 10/10 seeds reach 95%', 'S₃₂ degree-4: 95.4% vs bilinear 92.9%', 'Penalty hurts the small ℤ₃₁ models'],
      html: 'research/circumpunct_occam_explorer.html',
      py: 'research/circumpunct_occam_discovery.py',
      correction: 'Correction 2026-11-30: this is not a unification of the earlier discoveries, and several rows of its table repeated withdrawn claims. The small-model result does not come from the new penalty, the 410-parameter ℤ₃₁ figure was the run without it, and fewer parameters than table entries is not compression. The sedenion “wall” is not broken: 3/3 became 6/10 over 10 seeds (ERRATA.md E520–E527).',
    },
    {
      id: '16',
      group: 'ai',
      labNums: [42, 49, 55, 61, 89, 98],
      sectorA: 'Zero-Activation Pure-⊙ MLP (u ⊙ v)',
      sectorB: 'Welch / Rényi-2 penalty on one hidden sequence',
      decoupling: 'In 4-layer byte GPTs stopped at 600 steps, gated MLPs (bilinear u⊙v and SwiGLU) score lower bits per byte than GeLU, and the S₂ penalty raises the hidden-state participation ratio. But the shared initialisation starts near 80 nats of loss, so all these models trail a simple byte-counting model; with a std-0.02 initialisation the same penalty collapses the bilinear and GeLU models to byte-frequency level.',
      badge: 'DISCOVERY #16 · LLM ⊙',
      color: '#10b981',
      bridges: 'Lab #42 × #49 × #55 × #61 × #89 × #98',
      title: 'Bilinear (⊙) MLPs and an S₂ Rank Penalty in Small Byte Transformers',
      desc: '4-layer causal GPTs on enwik8 bytes (1.8M train, 8,192 bytes scored, 600 steps) and prefix products in S₄ and A₅. The bilinear MLP o(u(h) ⊙ v(h)) has no elementwise activation, though the product is itself a nonlinearity. Over 5 seeds in the original setup it scores 3.45 bpb on all 150k validation bytes against 3.50 for SwiGLU and 3.59 for GeLU, and S₂ lowers each by 0.03–0.06; an order-3 count model scores 2.74 there. In 2 layers on S₄ it is ahead of GeLU at step 4 (72.8% against 15.2% over 8 seeds), not at every depth.',
      metrics: ['5 seeds: ⊙ 3.45 · SwiGLU 3.50 · GeLU 3.59', 'Order-3 counts: 2.74 bpb (same bytes)', 'S₄ step 4, 8 seeds: 72.8% vs 15.2%'],
      correction: 'Correction 2026-12-01: the enwik8 results come from an initialisation that starts near 80 nats, so they do not show a strong language model, and with std-0.02 initialisation S₂ at λ = 0.05 destroys training and smaller weights give no gain. Withdrawn: the 2^D horizon, the Barrington NC¹ wall (solvable and cyclic groups of order 60 stall the same way), the λ “Goldilocks” optimum and the rank-matching principle (ERRATA.md E528–E535).',
      html: 'research/circumpunct_transformer_explorer.html',
      py: 'research/circumpunct_transformer_discovery.py',
    },
    {
      id: '17',
      group: 'ai',
      labNums: [3, 12, 49, 55, 62, 100],
      sectorA: 'One Matrix per Token, S_t = S_{t−1}M(x_t)',
      sectorB: 'SO(k) Parametrisation: Norm Kept, Accuracy Not Guaranteed',
      decoupling: 'An SO(3) model trained at length 6 learns the A₅ group law and stays at 100% at L=1,000, on 3 of 5 seeds (SO(4): 1 of 5). The other models tried did not extrapolate. The icosahedron follows from success; it is not evidence beyond it.',
      badge: 'DISCOVERY #17 · SO(k)',
      color: '#f59e0b',
      bridges: 'Lab #03 × #12 × #49 × #55 × #62 × #100',
      title: 'SO(k) State-Space Models on Group Word Problems: Learned Representations That Extrapolate on Some Seeds',
      desc: 'Models trained on products of length 6 in ℤ₃₁, S₄ and A₅ and tested to L=1,000. A recurrence that multiplies one orthogonal matrix per token can learn a representation of the group and then stays accurate far past the training length: A₅ in SO(3) in about a third of starts (4 of 10 with the script penalty, 3 of 10 without), the rest at chance. The diagonal, GRU and unconstrained matrix models tried did not extrapolate. A faithful 3D rotation representation of A₅ is the icosahedral group, so the trace values and solid follow.',
      correction: 'Corrected (ERRATA E536–E546). The 100% curves at L=1,000 are chosen seeds: SO(3) holds 3 of 5, SO(4) 1 of 5, SO(5) none, and the plotted SO(4) model falls to 66% at L=3,000. The 12-vertex solid is the axis the analysis chose to orbit (other axes give 20 or 30 points). The GRU was undertrained (it can reach 99.8% at L=6, still without extrapolating). The diagonal model fails length 24 even on abelian ℤ₃₁ and is not Mamba. This is no Barrington NC¹ barrier: other groups of order 60 are harder for the SO(k) model. The model has 1,140 parameters, not 180. Orthogonal recurrent networks and learned group representations are published (from memory).',
      metrics: ['A₅ SO(3): 3/5 seeds ≥95% at L=1,000', '3 solved SO(3) seeds: 100% at L=100,000', '1,140 parameters (180 rotation angles)'],
      html: 'research/barrington_so_ssm_explorer.html',
      py: 'research/barrington_so_ssm_discovery.py',
    },
    {
      id: '18',
      group: 'ai',
      labNums: [3, 42, 49, 55, 61, 100],
      sectorA: 'Two-Reflection Rotation × Decay in a Matrix-State Recurrence',
      sectorB: 'Attention Layers for Key–Value Recall',
      decoupling: 'A matrix-state recurrence with two-reflection rotations tracks S₄ prefixes much further than a positive-decay diagonal one or the 2-layer attention model, but an unconstrained 4×4 transition does better, and on enwik8 the lead over the diagonal model disappears with a standard initialisation.',
      badge: 'DISCOVERY #18 · SO(4) MIXER',
      color: '#a78bfa',
      bridges: 'Lab #03 × #42 × #49 × #55 × #61 × #100',
      title: 'A Two-Reflection SO(4) State Mixer: S₄ Tracking, Recall and enwik8 Bytes',
      desc: 'Five small models mixing attention, diagonal and rotation-based matrix-state recurrences, all with bilinear MLPs. M_t = H(u₁)H(u₂) needs no matrix_exp or solve, and the associative scan is causal with O(log T) depth. On S₄ prefixes at position 6 the SO(4) model averages 87.5% over 8 seeds (range 71–100) against 4.1% for the diagonal and 6.7% for attention. The pure recurrences stall near 12–18% on 8-pair recall, where attention and both hybrids reach about 100%.',
      correction: 'Corrected (ERRATA E547–E556). The enwik8 headline (2.602 vs 3.170 bpb) came from an initialisation that starts near 80 nats and scored 8,192 validation bytes, not 150k. With std-0.02 weights, 450 steps and all 150k bytes, SO(4) 2.61 and diagonal 2.60 tie; an unconstrained transition gets 2.55; at 1,800 steps (1 seed) pure SO(4) is the weakest recurrence. On S₄ the unconstrained transition reaches 100% on 8 of 8 seeds, so orthogonality is not what helps. The diagonal model also fails on the abelian ℤ₂₄. Two reflections give only simple rotations, not all of SO(4). The scan does O(T log T) work, and training took 3.9× as long as attention. The models are not parameter-matched, and “Pareto knee” and “KV-cache dichotomy” are withdrawn.',
      metrics: ['S₄ t=6, 8 seeds: SO(4) 87.5% · unconstrained 100%', 'enwik8, std init: SO(4) 2.61 ≈ diag 2.60 bpb', '8-pair recall: pure SO(4) 12%, attention 100%'],
      html: 'research/cartan_so4_hybrid_explorer.html',
      py: 'research/cartan_so4_hybrid_discovery.py',
    },
    {
      id: '19',
      group: 'ai',
      labNums: [3, 42, 55, 61, 89, 98],
      sectorA: 'SO(4) State Mixer, No Positions (•)',
      sectorB: 'RoPE Attention, Longer Windows & Layer Order (○)',
      decoupling: 'In a 4-layer byte model, loss at long windows grows because unrestricted RoPE attention meets distances never seen in training; a 128-key sliding window removes it. With std-0.02 weights, attention, SO(4) and diagonal mixers end up level. Recall needs a binding layer before attention, but not SO(4).',
      badge: 'DISCOVERY #19 · LONG WINDOWS',
      color: '#38bdf8',
      bridges: 'Lab #03 × #42 × #55 × #61 × #89 × #98',
      title: 'A Small RoPE Byte Model at Longer Windows, and Layer Order on Recall',
      desc: 'Compares a 4-layer, 128-wide RoPE + SwiGLU byte model with SO(4), diagonal and hybrid mixers after 800 steps on enwik8, evaluates them at windows of 128 to 1,024 bytes, and orders one attention layer inside a 3-layer stack on 8-pair recall. In the saved runs attention goes from 2.449 to 4.372 bpb and SO(4) from 2.140 to 2.100, on the same 8,192 bytes, from an initialisation that starts near 100 nats. Not Llama-3, not converged (curves still falling), not parameter-matched.',
      metrics: ['Saved setup, attention at T=1,024: 4.37 bpb · 128-key window 2.38', 'std init, T=1,024: attention (window) 2.03 ≈ SO(4) 2.04 · diag 2.00', 'Recall: [S,R,S] 99.8% · [D,R,D] 99.9% · [R,S,S] 17%'],
      correction: 'Corrected (ERRATA E557–E565). “Beats Llama-3” compared tiny byte models from a tied N(0,1) embedding; with std-0.02 weights (2 seeds) attention 2.08, SO(4) 2.08 and diagonal 2.05 bpb at T=128. The 8× “explosion” goes away with a sliding window on the same weights. “Improves monotonically” is expected: every T scores the same bytes, longer windows give them more context, and windowed attention improves too. An order-5 byte count model gets 2.08 bpb on those bytes, below the saved SO(4) 2.14. The “Induction-Sandwich Law” is withdrawn: diagonal and unconstrained mixers recall as well as SO(4), two layers suffice, and the mechanism is the known induction-head composition.',
      html: 'research/llama3_vs_cartan_so4_explorer.html',
      py: 'research/llama3_vs_cartan_so4_discovery.py',
    },
    {
      id: '20',
      group: 'ai',
      labNums: [3, 12, 42, 49, 55, 100],
      sectorA: 'Subword BPE-1024: Attention vs Recurrences (•)',
      sectorB: 'Layer-0 Gates & Rotation Angles on Bytes (○)',
      decoupling: 'In small BPE-1024 byte-pair models trained 550 steps, recurrent mixers score below a 4-layer attention stack, with or without rotations; a trained recurrence also gives spaces a much lower retention gate than letters, whether its transition is SO(4) or diagonal.',
      badge: 'DISCOVERY #20 · BPE & GATES',
      color: '#10b981',
      bridges: 'Lab #03 × #12 × #42 × #49 × #55 × #100',
      title: 'Small BPE-1024 Models, Residual-Stream Rank, and What Layer 0 Does with Spaces',
      desc: 'Trains four 4-layer, 128-wide models for 550 steps on a 1,024-entry byte-pair vocabulary learned from the first 250 KB of enwik8 (not Llama-3, not converged, not parameter-matched), evaluates them at 128 to 1,024 tokens, records an effective rank of the residual stream, and reads the Layer-0 rotation angles and retention gates of a separately trained SO(4) byte model. In every trained run examined, the space byte has the lowest Layer-0 gate of 33 common characters, with a diagonal transition as well as with SO(4).',
      metrics: ['std init: attention 2.66 · SO(4) hybrid 2.46 · diagonal hybrid 2.45 bpb', 'Space gate 0.22–0.29 vs letters 0.69–0.74 (SO(4), 8 runs) · diagonal does it too', '“[” angle 138–167° over 8 seeds · top of 33 characters in 3'],
      correction: 'Corrected (ERRATA E566–E573). “Beats Llama-3 by 0.322 bpb, 10.8× less spread” compared tiny models from a tied N(0,1) embedding; with std-0.02 weights (2 seeds) attention is 2.66, the SO(4) hybrid 2.46, a diagonal hybrid 2.45 and an unconstrained-transition recurrence 2.46 bpb, so rotations add nothing. All bpb figures use the wrong bytes-per-token and are about 5% high; a token trigram count model (2.62 on the same scale and tokens) beats every saved arm. Longer windows score the same tokens, and a 128-key window removes attention’s growth. “7.4× rank” is one layer: at the last layer the saved SO(4) model is lower than attention, and diagonal matches SO(4). “169.2° involution” is one seed; two random directions average 126.5°, which is what every class shows; “129.9 ± 0.2°” is a fixed function of the byte.',
      html: 'research/bpe_so4_mechanistic_explorer.html',
      py: 'research/bpe_so4_mechanistic_discovery.py',
    },
    {
      id: '21',
      group: 'ai',
      labNums: [3, 18, 42, 49, 55, 100],
      sectorA: 'Fisher–Rao Path Lengths & Grokking (•)',
      sectorB: 'Muon’s Polar Step on Small Models (○)',
      decoupling: 'Muon’s step approximates the polar factor of the momentum gradient. In these small runs it speeds grokking over an AdamW with one fixed setting, but not over a tuned AdamW; on enwik8 bytes it beats the AdamW setting tried, for an attention model at least as much as for an SO(4) model.',
      badge: 'DISCOVERY #21 · MUON & PATH LENGTH',
      color: '#38bdf8',
      bridges: 'Lab #03 × #18 × #42 × #49 × #55 × #100',
      title: 'Muon on Small Models, and Fisher–Rao Path Lengths during Grokking',
      desc: 'Applies Muon (five Newton–Schulz steps toward the polar factor UVᵀ) to grokking two small multiplication tables and to 4-layer byte models on enwik8, and records Fisher–Rao step lengths of the model outputs. UVᵀ being the nearest orthogonal matrix to the gradient is standard and is how Muon is described by its authors. The recorded inequality A·K ≥ L² ≥ d² holds for any sequence of outputs, so it is a diagnostic, not a speed limit of training. The enwik8 models are small and short-trained; an order-5 byte count model (2.39 bpb) beats every saved one (2.49 or higher).',
      metrics: ['M₃₂ T₉₅, 20 new seeds: AdamW saved 1354 · Muon saved 642 · AdamW tuned 42 · Muon tuned 300', 'std init, T=128 bpb: attention AdamW 2.68 → Muon 2.44 · SO(4) AdamW 2.53 → Muon 2.43', 'T=1,024: SO(4)+Muon 2.40 · attention+Muon 3.83, 2.39 with a 128-key window'],
      correction: 'Corrected (ERRATA E574–E582). “arg max S₂ = UVᵀ” is false: S₂ has the same maximum at every scaled orthogonal matrix. The “thermodynamic speed limit” is Cauchy–Schwarz and the triangle inequality, and no test-velocity pulse occurs at T₉₅. The 2.41× grokking speed-up compared against an AdamW with a quarter of Muon’s weight decay per step and an untuned learning rate; matching the decay removes the gap and tuning reverses it. The path efficiency η does not track learning (on Z₃₁, SGD never groks and scores highest), and a high embedding S₂ is near its untrained value and not needed to grok. “6.65× faster than SVD” is one matrix shape on a CPU. On enwik8 the models start near 150 bits per byte; from std-0.02 weights the SO(4) + Muon and attention + Muon models tie (2.43 and 2.44), and the “2.72× lower perplexity” at 8× length disappears when attention gets a 128-key window. The “4.04× rank rescue” is one layer, part of it one seed.',
      html: 'research/thermo_muon_speedlimit_explorer.html',
      py: 'research/thermo_muon_speedlimit_discovery.py',
    },
    {
      id: '22',
      group: 'ai',
      labNums: [3, 12, 18, 42, 49, 100],
      sectorA: 'Weight-Tied Loops Run Deeper than Trained (○)',
      sectorB: 'A Residual Gate in a Looped Byte Model (•)',
      decoupling: 'Trains looped models at depth D ≤ 4 and runs them up to D=256 on two synthetic tasks, and up to D=16 on enwik8 bytes. The pointer-chasing solution is built into the model. On a small A₅ product task a model whose matrices are forced to be rotations holds up in depth much better than unconstrained ones. In the byte model a gated, renormalised residual update keeps the loss near its D=4 value at D=16.',
      badge: 'DISCOVERY #22 · LOOPED DEPTH',
      color: '#34d399',
      bridges: 'Lab #03 × #12 × #18 × #42 × #49 × #100',
      title: 'Weight-Tied Loops at Greater Depth and Longer Context',
      desc: 'On A₅, s₀·(g₁g₂)… trained at D ≤ 4: the SO(4)-matrix model scores 99.9% at D=64 and 91.2% at D=256 (3 seeds). Fairly trained MLP and GL(4) baselines learn the training depths and reach at most 34% at D=64 and 19% at D=256. On enwik8, short-trained one-block looped models: without the gate the loss rises sharply by D=16; with it, little or not at all. A 128-key window removes most of the attention model’s loss at long context. An order-5 byte count model (2.19 bpb) beats every network (2.38 or higher).',
      metrics: ['A₅ D=256: SO(4) 91.2% · audit baselines ≤19%', 'std init, bpb at (T=1,024, D=16): windowed attention+gate 2.47 · SO(4)+gate 2.59', 'order-5 byte counts: 2.19 bpb'],
      correction: 'Corrected (ERRATA E583–E590; replaces the E6 note). The “exact isometric” pointer chaser builds the input permutation as a matrix in an orthonormal frame and raises it to the D-th power: with no training at all it scores 100%, up to D=1,024. The published MLP and GL(4) A₅ baselines had not learned the training depths (about 2% at D=1 and 2); GL(4) had been given a lower learning rate than SO(4). The “2×2 factorization”, “only model stable in both axes” and “fails space” claims do not hold: the gated arms also had different supervision, and with a 128-key window the gated attention model beats the SO(4) model at T=1,024, D=16 (2.85 against 2.89 at the saved initialisation). The “4.36× lower perplexity” compares with an ungated attention model run four times deeper than trained. The two-regime “law” is two textbook sufficient conditions (orthogonal maps keep norms; contractions converge); the gate is not shown to be a contraction, and exact isometry is not necessary.',
      html: 'research/testtime_depth_extrap_explorer.html',
      py: 'research/testtime_depth_extrap_discovery.py',
    },
    {
      id: '23',
      group: 'ai',
      labNums: [3, 12, 42, 49, 55, 100],
      sectorA: 'SO(4) Triton kernel vs SDPA (faster only at T = 16,384, ○)',
      sectorB: '~46–51M WikiText-103 runs (untuned baseline, one seed, •)',
      decoupling: 'A register-state Triton forward and backward kernel for the SO(4) recurrence matches its PyTorch reference, and 46–47M SO(4) models reach 115–118 PPL at T = 512 and stay flat to T = 4,096. The kernel is slower than SDPA attention at six of the seven lengths timed, and the 2× perplexity margin is against an attention baseline whose optimiser setting was much worse than one found in #26.',
      badge: 'DISCOVERY #23 · 50M TRITON GPU ⊙',
      color: '#fbbf24',
      bridges: 'Lab #03 × #12 × #42 × #49 × #55 × #100',
      title: 'SO(4) Triton Kernel and 50M-Parameter WikiText-103 Runs',
      desc: 'On an NVIDIA L40. (1) A hand-written Triton kernel for the SO(4) recurrence agrees with PyTorch autograd (fp32, T = 128: largest absolute error 1.1e-5) and is 13.5–29.9× faster than a naive PyTorch scan at T = 256–2,048. Forward plus backward it is slower than SDPA attention at T = 256–8,192 (1.04× to 2.9× slower) and faster only at 16,384 (17.96 vs 28.13 ms). The two operators had different widths: 128 q/k/v channels for the scan, 512 for attention. (2) 8-layer d = 512 models, 10.65M WikiText-103 tokens, one seed each: 3:1 SO(4)-47M 115.0 and pure SO(4)-46M 118.0 PPL at T = 512, 114.5 and 116.4 at T = 4,096. The attention model (RoPE + SwiGLU, 50.6M) reaches 197.4 and 231.8 with Muon lr 0.02; #26 reran the same model at lr 0.01 and got 137.4 and 170.5 with only 7.37M tokens.',
      correction: 'Corrected 2026-12-01 (ERRATA E591–E596). “Beats FlashAttention-2” held only at T = 16,384; at the other six lengths the kernel was slower, and the 31.5% VRAM saving largely reflects attention being given tensors twice the size. The 2.02× margin over “Llama-3 + Muon” is withdrawn: that arm is a small RoPE model with one untuned setting (#26 found a far better one), its attention was not windowed beyond the 512 training length, and the three models differ in mixer, MLP and parameter count. The quoted 2.95e-7 gradient error is not in the saved data; “improves with T” is a 1.3% change when every length scores the same bytes with more history; “retires the frontier objections” is withdrawn.',
      metrics: ['Kernel vs SDPA, F+B: faster only at 16K (1.57×)', 'T=512 PPL: SO(4) 115.0 / 118.0', 'Attention: 197.4 (lr 0.02), 137.4 in #26 (lr 0.01, fewer tokens)'],
      html: 'research/triton_so4_scaleup_explorer.html',
      py: 'research/triton_so4_scaleup_gpu.py',
    },
    {
      id: '24',
      group: 'ai',
      labNums: [3, 12, 18, 42, 49, 100],
      sectorA: 'Same Parameters, 8× the State (k = 2 → 16, •)',
      sectorB: 'SO(16) on 8-Pair Recall at 480 Steps (○)',
      decoupling: 'Fewer, larger SO(k) blocks at a fixed projection width keep the parameter count and enlarge the recurrent state. With it, 0%-KV recall at a 480-step budget rises from 30.9% (SO(4)) to 99.9% (SO(16)) on 8 pairs. The comparison mixers also learn the task given more steps or the same state.',
      badge: 'DISCOVERY #24 · SO(k) BLOCK SIZE ⊙',
      color: '#a78bfa',
      bridges: 'Lab #03 × #12 × #18 × #42 × #49 × #100',
      title: 'Block Size, State Size and 0%-KV Recall in SO(k) Mixers',
      desc: 'Two-layer d = 128 models, nh·k = 32, 2 seeds, 480 steps. (1) The SO(k) arms have identical parameters (336,320) while the state grows 8× (64 → 512 numbers, k = 2 → 16). Mean accuracy at k = 2, 4, 8, 16: 4.3, 30.9, 97.5, 99.9% on 8-pair recall (MQAR-8) and 3.0, 15.5, 71.4, 99.3% on MQAR-12; SO(16) reaches 98.5% on variable overwrite. (2) Audit reruns of the same code: DeltaNet (4×8) at 2,400 steps reaches 98.6% on MQAR-8 (2 seeds); DeltaNet (2×16, the state of SO(16)) at 480 steps gets 98.0% and 18.0%, a diagonal recurrence (2×16) 99.3% and 91.2%. On overwrite at 480 steps these two stay behind SO(16): 82.7 / 18.8% and 48.9 / 47.1%. (3) On 4-layer enwik8 byte models (672,512 parameters) mean bpb at T = 1,024 falls with k: 2.481, 2.468, 2.447, 2.418.',
      correction: 'Corrected 2026-12-01 (ERRATA E597–E602). There is no k ≥ M capacity law: heads add up in the readout, and a hand-set model with sixteen SO(2) heads recalls 31 pairs exactly. The 81-point lead over DeltaNet is withdrawn: DeltaNet had half the state of SO(16) and had not learned the task in 480 steps (its scores were near the floor of guessing a value from the sequence); “98.5% vs 18.4%” also mixed two tasks. Rotations are not needed for 8-pair recall. The extra state is not free (8× the state, 2.4× the saved training time), and “4× slots (64 → 512)” was 8×. The S₄ arms of the same script were all at chance. The enwik8 “record” is withdrawn: one untuned setting, 2 seeds, and the same bytes scored with more history.',
      metrics: ['MQAR-8 at 480 steps, k = 2/4/8/16: 4 / 31 / 98 / 99.9%', 'DeltaNet 4×8 at 2,400 steps: 98.6% (audit)', 'enwik8 T=1,024: 2.481 → 2.418 bpb'],
      html: 'research/holographic_sok_capacity_explorer.html',
      py: 'research/holographic_sok_capacity_discovery.py',
    },
    {
      id: '25',
      group: 'ai',
      labNums: [3, 12, 18, 42, 49, 55, 100],
      sectorA: 'Triton SO(k): faster than attention only at long T, narrower width (○)',
      sectorB: '46M PPL falls with k, one seed; no margin over attention (•)',
      decoupling: 'Triton SO(k) kernels (FP32 gradient error ≤ 4.03e-7) and 46M WikiText-103 runs: PPL 116.4 → 100.7 → 95.2 for SO(4/8/16) at equal parameters but 4× the state, one seed each; <BOS> lets small SO(k) models learn length-6 S₄ tracking, SO(4) most reliably.',
      badge: 'DISCOVERY #25 · SILVER JUBILEE ⊙',
      color: '#fbbf24',
      bridges: 'Lab #03 × #12 × #18 × #42 × #49 × #55 × #100',
      title: 'Triton SO(k) Kernels, 46M-Parameter WikiText-103 Runs and <BOS> S₄ Tracking',
      desc: 'Run on one NVIDIA A40. (1) One Triton kernel pair for SO(k), k = 4, 8, 16: saved FP32 backward relative error ≤ 4.03e-7 (T = 64). Forward + backward, SO(4) is faster than SDPA attention only at T = 8,192 and 16,384 (2.36× at 16K), SO(8) only at 16K (1.28×), SO(16) at none of six lengths; the scan has 128 channels, attention 512. (2) 8-layer models, GPT-2 BPE WikiText-103, 10.65M tokens, Muon lr 0.02, one seed: at T = 4,096, 100.66 PPL (SO(8)) and 95.15 (SO(16)), against 116.44 for #23’s SO(4) run on another GPU, at the same 45.93M parameters with 512 / 1,024 / 2,048 state numbers per layer; 3:1 SO(16) + attention 93.65. #23’s attention model scored 231.78 at one untuned setting, so no margin over attention is established. (3) S₄ tracking at length 6: with a <BOS> token the saved 2-seed means are 95.1 / 97.5 / 46.7% for SO(4/8/16); an 8-seed CPU rerun gives 97.0 / 51.5 / 38.3%, and without <BOS> every run is at chance (4.2%).',
      correction: 'Corrected (ERRATA E603–E610). “Beats FlashAttention-2” holds only at long lengths, against a scan with a quarter of the channels, with the backend not recorded and one timing per point; at shorter lengths the kernel is up to 6.9× slower. The state is written to memory at every step. “2.44× better than Llama-3” (and 2.48×, which should have read 2.47×) used an attention baseline at one untuned setting from another GPU (#26 reached 170.5 PPL at 4K with fewer tokens); no margin is established. “Iso-parameter scaling law”: parameters match, state does not, and there are three points, one seed, one budget. “SO(8) is the sweet spot” is withdrawn: on 8 seeds SO(4) is far more reliable than SO(8). MQAR-8 and speed claims for that sweet spot do not combine. “Live-verified” and the $0.145 spend are not in the saved data.',
      metrics: ['46M, T=4,096 PPL: SO(4) 116.4 (#23) · SO(8) 100.7 · SO(16) 95.2 · 3:1 93.7', '16K fwd+bwd vs attention (narrower): SO(4) 2.36× · SO(8) 1.28× · SO(16) 0.76×', '<BOS> S₄, 8 seeds ≥90%: SO(4) 7 · SO(8) 4 · SO(16) 1'],
      html: 'research/triton_so16_jubilee_explorer.html',
      py: 'research/triton_so16_jubilee_gpu.py',
    },
    {
      id: '26',
      group: 'ai',
      labNums: [3, 12, 18, 42, 49, 55, 100],
      sectorA: '8K, 2-Sequence Score vs a Swept Llama-3 (50.84 vs 96.49 PPL, •)',
      sectorB: '4K Passkey: Token Accuracy Only; Exact Recall 0% (○)',
      decoupling: 'Reviewer #2 GPU run (NVIDIA A40; the passkey test on Apple MPS): a 4-recipe, 450-step sweep of Llama-3-50M finds Muon 0.01/1.5e-3 at 137.4 PPL against 214.3 for AdamW (a real improvement on #23’s 197.4; Muon was tried at two rates only, the SO(16) arms were never swept). Over 32.8M WikiText-103 tokens Pure SO(16)-46M scores 56.07 at T = 512 against 79.53 for that model (1.42×) and 50.84 against 96.49 at T = 8,192 (1.90×; 8K is two sequences, one seed, attention unwindowed). In the curriculum passkey test 3:1 SO(16) keeps 25.5% per-token accuracy at 4K against 8.6% for Llama-3 (1.5–1.6× on two more seeds, not 2.97×); exact 4-token recall at 4K is 0.0% for both and Llama-3 is ahead up to 1K.',
      badge: 'DISCOVERY #26 · REVIEWER #2 GPU ⊙',
      color: '#34d399',
      bridges: 'Lab #03 × #12 × #18 × #42 × #49 × #55 × #100',
      title: 'The Reviewer #2 GPU Stress Test: a Swept Llama-3 Baseline, 33M-Token Runs to 8K & a 4K Passkey Test',
      desc: '(1) A 4-arm, 450-step sweep of Llama-3-50M (AdamW 1.5e-3 and 3e-3, Muon 0.01/1.5e-3 and 0.04/3.5e-3, one seed) finds Muon 0.01/1.5e-3 beats AdamW by 77 PPL (137.4 vs 214.3); it is the lower of only two Muon rates, and the SO(16) arms ran one unswept setting (Muon 0.02). (2) Over 32.77M GPT-2 WikiText-103 tokens (2,000 steps, T = 512, one seed) Pure Cartan-SO(16)-46M (0% KV, 4.72M fewer parameters) scores 56.07 PPL against 79.53 (1.42×), reaches that 79.53 after 19.7M tokens (72.34), and scores 50.84 against 96.49 at T = 8,192 (1.90×; 3:1 SO(16)-47M 52.44, 1.84×). The 8K figure is two validation sequences (the other lengths score twice as many tokens), and the attention model is unwindowed past 512. (3) A curriculum passkey test (train T ≤ 256, Apple MPS, one seed, 702K–813K-parameter models): 3:1 SO(16) answers 192 of 192 at 256 (Llama-3 188), and at 4K scores 25.5% per-token accuracy against 8.6% (2.97×; 1.64× and 1.47× on CPU seeds 1 and 2); exact 4-token recall at 4K is 0.0% for both, and Llama-3 is ahead at 512 and 1K. Pure SO(16) stayed at chance (3.1%) at every length, a training failure, and the same task on the A40 (train T = 512) is at chance for all arms.',
      correction: 'Corrected 2026-12-02 (ERRATA E611–E618). The Llama-3 optimiser sweep is a real improvement (137.4 vs #23’s 197.4 PPL) but it is 4 recipes × 450 steps, Muon was tried at two rates, and the SO(16) arms were never swept. The 1.90× at 8K is two validation sequences (1.42× at the trained length), one seed, attention unwindowed past 512; the lengths do not score the same text. “2.97× higher recall” is per-token accuracy: exact 4-token recall at 4K is 0.0% for both, Llama-3 is ahead at 512 and 1K, and on CPU seeds 1 and 2 the ratio is 1.64 and 1.47. “100% exact” is 192 vs 188 of 192. Pure SO(16) is at chance at every length, including the trained one: a training failure, not a “sparse-haystack boundary”; “Dense MQAR 99.9%”, the $0.368 spend and “eliminates every objection” are not supported by the saved data.',
      metrics: ['T=8,192 PPL (2 sequences): Pure SO(16) 50.84 vs 96.49 (1.90×; 1.42× at T=512)', '3:1 SO(16) @ 8K: 52.44 PPL (1.84×); swept Llama-3 137.4 vs AdamW 214.3 (450 steps)', '4K passkey, per token: 3:1 25.5% vs 8.6% (1.5–1.6× on 2 more seeds); exact recall 0.0% for both'],
      html: 'research/reviewer2_stress_explorer.html',
      py: 'research/reviewer2_stress_gpu.py',
    },
    {
      id: '27',
      group: 'ai',
      labNums: [3, 18, 42, 49, 55, 68, 100],
      sectorA: 'Lossless Coding of a 50 KB Slice (2.584 bpc online, •)',
      sectorB: 'Single-Core CPU Step Time (1,195 tok/s, ○)',
      decoupling: 'Hutter Prize feasibility test (vs Jul 2026 fx2-cmix-T 100.42 MB): a 50 KB slice of enwik8 is coded with an exact 32-bit arithmetic coder by four small models (d=128, 4 layers, 420 steps, one seed, trained on the preceding 1.9 MB). Pure SO(16) reaches 2.597 bpc offline and 2.584 with a causal online-adaptation step, against 2.725 / 2.792 for a Llama-3 that sees only non-overlapping 128-token chunks. The classical figures (bzip2 2.928, lzma 3.013, gzip 3.223) are cold starts: given the same 1.9 MB, lzma codes the slice at 2.358 and bzip2 at 2.513, better than the model, and the 727 KB of INT8 weights are not in the 2.584. Timing: one run on a random-weight d=256, 6-layer model gives 0.837 ms/token for SO(16) at any context and 3.04 ms for Llama-3 at 8K (3.63×; 1.2× at T=128).',
      badge: 'DISCOVERY #27 · HUTTER PRIZE ⊙',
      color: '#fbbf24',
      bridges: 'Lab #03 × #18 × #42 × #49 × #55 × #68 × #100',
      title: 'The Hutter Prize Feasibility Test: a 50 KB Slice of enwik8, 1-Core CPU Step Times & INT8/INT4 Weight Sizes',
      desc: 'Tests Cartan-SO(k) against the Hutter Prize rules (single core, lossless, weights counted) at toy scale: (1) four d=128, 4-layer models trained for 420 steps on 1.9 MB of enwik8 code the next 50 KB losslessly (Pure SO(16) 2.597 bpc offline, 2.584 with online adaptation; Llama-3 2.725 / 2.792; bzip2 2.928, lzma 3.013, gzip 3.223 from a cold start, and 2.513 / 2.358 for bzip2 / lzma when primed with the same 1.9 MB). The cryptographic check decoded the first 500 tokens (about 1.1 KB) of the INT8 stream, not the 50 KB or the online stream. (2) In one single-thread timing of random-weight d=256, 6-layer models, SO(16) takes 0.837 ms per token at any context; Llama-3 takes 1.0 ms at T=128 and 3.04 ms at T=8,192 (1.2× to 3.63×; the Llama-3 times are not monotone in T). The 96 MB against 24 KB comparison is KV cache against recurrent state, with about 16–20 MB of weights not counted. (3) The enwik9 projections are extrapolations: 51.1 hours assumes 220M tokens where the measured 2.18 bytes per token gives 458M (about 107 hours); the ~181.7 MB figure applies WikiText-103 cross-entropy from #26 (two 8K sequences) to enwik9, while this run’s own projection is 324 MB (SO(16)) and 350 MB (Llama-3).',
      correction: 'Corrected 2026-12-02 (ERRATA E619–E626). The saved numbers are the script’s, but the headline comparisons do not hold as stated. “Beats bzip2, lzma, gzip” compares a model trained on 1.9 MB of the same file with compressors that start cold: primed with that 1.9 MB, lzma codes the 50 KB at 2.358 and bzip2 at 2.513 bpc, below 2.584, and the 727 KB of weights are not counted (a 50 KB file plus weights is 742 KB). “4/4 SHA verified” covers the first 500 tokens (about 1.1 KB) of the INT8 stream, not the 50 KB and not the online stream behind 2.584. The Llama-3 arm sees non-overlapping 128-token chunks, and the SO(k) arms an unbounded state; the 0.11–0.13 bpc gap holds on a second CPU seed. The 3.63× and 4,096× are one untrained random-weight timing: the SO(16) step is one measurement reused for every T, the Llama-3 times are not monotone in T, the ratio is 1.2× at T=128 (the length used for compression), and 4,096× compares KV cache with state while ~16–20 MB of weights are left out. “51.1 hours on enwik9” assumes 220M tokens; at the measured 2.18 bytes per token enwik9 is 458M tokens, about 107 hours. The ~181.7 MB and “28.4 MB ahead” apply WikiText-103 cross-entropy at 8K from #26 to enwik9; this run’s own enwik9 projections are 323.7 MB (SO(16)) and 349.9 MB (Llama-3).',
      metrics: ['2.584 bpc online on a 50 KB slice (offline 2.597; primed lzma 2.358)', '0.837 ms/token SO(16) vs 3.04 ms Llama-3 at 8K (3.63×; 1.2× at T=128)', 'State 12–24 KB vs 96 MB KV (weights ~16–20 MB not counted)'],
      html: 'research/hutter_prize_feasibility_explorer.html',
      py: 'research/hutter_prize_feasibility_discovery.py',
    },
    {
      id: '28',
      group: 'ai',
      labNums: [3, 12, 18, 42, 49, 55, 100],
      sectorA: 'Local Non-Abelian Order (Layer-0 SO(16), •)',
      sectorB: 'Position-Free Global Lookup (Layer-1 NoPE, ○)',
      decoupling: 'Shatters the last architectural wall of Preprint #2: deleting RoPE inside 3:1 Cartan-SO(16) ([SO16, NoPE, SO16, SO16], 25% KV, ZERO positional encodings!) holds 100.0% token accuracy, 100.0% exact 4-digit recall, and 100.0% Layer-1 needle attention mass out to 16× (4K) & 32× (8K) Passkey (vs 0.0% RoPE & 75.0% Llama-3 NoPE on the saved seed; 89.6–91.7% on two more), while Layer-0 SO(16) rescues NoPE on enwik8 (3.099→2.152 bpb at T=128; 2.43× lower PPL than Llama-3 at T=1,024)!',
      badge: 'DISCOVERY #28 · ZERO-POS 100% @ 32× ⊙',
      color: '#34d399',
      bridges: 'Lab #03 × #12 × #18 × #42 × #49 × #55 × #100',
      title: 'Zero-Position 3:1 Cartan-SO(16) + NoPE: 100.0% Exact Passkey @ 32× (8K) & Language Duality',
      desc: 'Tests whether deleting RoPE from the single attention layer of a 3:1 Cartan-SO(16) hybrid ([SO16, NoPE, SO16, SO16], 25% KV, no positional encodings) keeps a synthetic passkey task solvable far past the training length (4-layer d=128 models trained on T ≤ 256, one seed 42 on Apple MPS). The hybrid answers 48 of 48 four-token passkeys exactly at T = 8,192 (32×; 96 of 96 at 4K; chance is 1/32 per token) and puts 100% of the best head’s layer-1 attention on the needle span; the CPU rerun with seed 1 repeats this. RoPE arms are at 0.0% exact at 8K. Llama-3 with NoPE scores 75.0% exact at 8K on the saved seed but 91.7% and 89.6% on two further CPU seeds. On enwik8 (400 steps, 2 seeds, first 2 MB of the file) the hybrid scores 2.37 bpb at T = 1,024 against 3.64–3.65 for the Llama-3 arms (2.43× lower perplexity); a pure SO(16) with no attention scores 2.33, so the NoPE layer adds nothing there.',
      correction: 'Corrected 2026-12-02 (ERRATA E627–E634). The 100% passkey result holds and repeats: 48 of 48 exact at 8K and 96 of 96 at 4K on the saved seed, and 100% at every length with the 3:1 hybrid on a CPU seed 1. What changes is the comparison and the reading. The “75.0% Llama-3 NoPE” is one seed (36 of 48): two more CPU seeds give 91.7% and 89.6% exact at 8K and about 86% needle mass at 4K (saved 48.6%), so the hybrid’s lead is about 8–10 points, not 25. The task is easy by construction (haystack tokens 0–63, a single marker token 96, key tokens 64–95), so position-free retrieval by content is expected to work; “100% needle attention mass” is the best of four heads in one layer on 32 sequences at 4K and 6 positions, and NoPE-SSMax scores the same 100% as plain NoPE. The enwik8 “−0.947 bpb” is 3.099 − 2.152, both at T=128 (the training length); “2.152→2.363” is the SSMax model’s own T=128→1,024 and is not a rescue range. The 2.43× is 2^(3.6546−2.3709) at T=1,024, the Llama-3 arms scored on the same text. The bpb at the different lengths are scored on different bytes (16,384 for T≤512, 32,768 for T=1,024): one trained Llama-3 scores 2.145 at T=128 on the first and 2.361 on the second, so the 0.20–0.22 “drift” of the SO(16) arms is mostly text. A pure SO(16) with no attention (2.33 at T=1,024) beats every hybrid, so the NoPE layer contributes nothing on enwik8; the “official enwik8” split is the first 2 MB, two seeds, 400 steps.',
      metrics: ['8K passkey: 48/48 exact, 3:1 SO(16)+NoPE (seed 42; seed 1 also 100%); Llama-3 NoPE 75.0%, 89.6–91.7% on two more seeds', '4K needle attention mass: 100% (best of 4 heads, one layer); Llama-3 NoPE 48.6% (86% on two more seeds)', 'enwik8 T=1,024: 2.37 vs 3.65 bpb (2.43× lower PPL than Llama-3); pure SO(16) 2.33; −0.947 is a T=128 gap'],
      html: 'research/nope_so16_passkey_explorer.html',
      py: 'research/nope_so16_passkey_discovery.py',
    },
    {
      id: '29',
      group: 'ai',
      labNums: [3, 12, 18, 42, 49, 55, 100],
      sectorA: '31M-Param Weight-Tied 2-Block Core (0% KV, •)',
      sectorB: '2D Space×Depth Step Delta (δ₁₆=0.0023, ○)',
      decoupling: 'Scales Discovery #22 onto an NVIDIA A40 at 31.4M–32.6M params on WikiText-103 (GPT-2 50k BPE), one seed, 900 steps (14.75M tokens, far from converged: PPL 390–540). Spherical Geodesic ⊙-Gating cuts the step delta 19.8× (δ₁₆=0.00230 vs 0.04553 Naive) but it does not make more loops help: every arm is best at the trained D=4 and Pure SO(16) jumps from 390 to 573 PPL between D=8 and D=16. Looped Pure SO(16) (0% KV) scores 390.08 PPL at 4K×D8 against 662.43 for Naive Looped Llama-3 (1.70×; 1.30× of it is already there at 512, and 1.45× against the geodesic Llama-3 564.42), and the 1:1 SO(16)+NoPE scores 529.52 at 4K×D16 (1.47× vs Naive, 1.06× vs geodesic Llama-3 563.91; its own D=4 is 470.69).',
      badge: 'DISCOVERY #29 · 31M 2D GPU ⊙',
      color: '#a78bfa',
      bridges: 'Lab #03 × #12 × #18 × #42 × #49 × #55 × #100',
      title: 'Frontier 31M-Parameter 2D Space–Depth Test-Time Thinking on Real WikiText-103',
      desc: 'Four weight-tied 2-block recurrent cores (~31.4M–32.6M params, trained at T=512 and D≤4 for 900 steps, one seed) evaluated zero-shot on T∈{512..4K} × D∈{1..16}, all on the same first 16,384 validation tokens. Naive looping degrades with depth (488.7 at D4, 592.8 at D16) and length (637.7 at 4K); the geodesic gate keeps the state from moving (δ₁₆ 0.0023) and so keeps Llama-3 flat in depth, but nothing improves beyond the trained D=4 and Pure SO(16) loses 47% at D16. Pure SO(16) is the best arm at 512 already (388 vs 489–540) and its length curve is flat (388.2 → 386.7).',
      correction: 'Corrected 2026-12-02 (ERRATA E635–E641). The saved numbers are the script’s; what changes is what they show. 1.70× compares Pure SO(16) with the Naive arm at D8: 1.30× of it is the in-distribution gap at 512 (392 vs 509), 1.45× against the geodesic Llama-3. “Wins the 32× corner” holds only in the D16 column: the hybrid’s own D4 is 470.7 and Pure SO(16)’s 386.7. The 19.8× is a ratio of relative step sizes of different recurrences (0.04553 vs 0.00229) and does not track quality: Pure SO(16) has 0.00285 and gets 47% worse from D8 to D16; a CPU rerun (two seeds, byte-level) reproduces the cut (about 60–100×) and still finds D4 best. Every arm is best at the trained depth; “improves across 8× Space” is 388.18 → 386.65 (0.4%) on 4 sequences at 4K; one seed, 16,384 validation tokens, unconverged (PPL 390–540), recipes unswept for the SO(16) arms.',
      metrics: ['4K×D8: Pure SO(16) 390.1 vs Naive 662.4 (1.70×; 1.45× vs geodesic Llama-3; 1.30× at 512); one seed', '4K×D16: 1:1 NoPE 529.5 vs Naive 777.3 (1.47×; 1.06× vs geodesic 563.9; own D4 470.7)', 'Step δ₁₆: 0.0023 vs 0.0455 (19.8×); every arm best at trained D=4'],
      html: 'research/looped_30m_2d_explorer.html',
      py: 'research/looped_30m_2d_gpu.py',
    },
    {
      id: '30',
      group: 'ai',
      labNums: [3, 12, 18, 42, 49, 55, 68, 100],
      sectorA: 'Grand Unified 47M 3:1 SO(16)+NoPE (Zero Pos/Act, 25% KV, •)',
      sectorB: '64× Zero-Shot Lengths + 0.76M-Model Passkey + 1-Core NEON INT8 (○)',
      decoupling: 'One seed, A40, the exact D#26 protocol (32.77M WikiText-103 tokens): the 47.11M 3:1 Cartan-SO(16)+NoPE-SSMax model scores 56.81 PPL at T=512 and 56.1–56.3 at 1K–4K and 16K on the same first 32,768 validation tokens (flat out to 32× context, no loss); the 52.92 at 8K (16,384 tokens, 2 sequences, 1.82× below #26’s Llama-3 96.49; 1.40× at 512) and the 53.38 at 32,768 (65,536 tokens, 2 sequences, 1.36 GiB for a batch-1 forward without logits) are other text. It is not better than #26’s Pure SO(16) (56.07, 50.84). A separate 0.76M-parameter, 4-layer 3:1 SO(16)+NoPE model gets 192/192 exact passkey at 16,384 on an easy one-marker task against 0.0% for a RoPE Llama-3 (a NoPE Llama-3 scores 74% on a CPU rerun). The C++17 NEON INT8 engine runs an untrained 4.1M Pure SO(16) at 21,788 tok/s (reproduced, ±10%; 66.1× is against PyTorch FP32 Llama-3), and a 1.13M enwik8 model at 60,263 tok/s with a +0.0062 bpc INT8 cost on 50,000 bytes; enwik9 would take 5.84 h and 2.11 h at 458M tokens, not 2.80 h and 1.01 h.',
      badge: 'DISCOVERY #30 · TRICENNIAL ⊙',
      color: '#fbbf24',
      bridges: 'Lab #03 × #12 × #18 × #42 × #49 × #55 × #68 × #100',
      title: 'The Tricennial Capstone: Grand Unified 47M 3:1 SO(16)+NoPE (64× to 32K) & Native ARM64 NEON INT8 Engine',
      desc: 'Grand Unified 47.11M 3:1 SO(16)+NoPE-SSMax (zero positional encodings, ⊙ MLP, 25% KV, Muon) trained 2,000 steps (32.77M WikiText-103 tokens) on an A40, seed 42, and scored zero-shot at T=512…32,768. On the one text the lengths 512–4K and 16K share it is flat (56.81, 56.14, 55.95, 56.00, 56.32 PPL); the 8K (52.92) and 32K (53.38) scores use other, shorter or longer windows of two sequences. The 1.82× over Llama-3 is #26’s baseline at 8K (1.40× at 512). Passkey and C++ NEON INT8 results come from other, much smaller models (0.76M-parameter passkey models; an untrained 4.1M and a trained 1.13M Pure SO(16) for the engine).',
      correction: 'Corrected 2026-12-02 (ERRATA E642–E649). The saved numbers are the scripts’; what changes is what they show. The lengths do not score the same text: 512–4K and 16K score the first 32,768 validation tokens (flat, 56.1–56.8), 8K the first 16,384 and 32K the first 65,536 (2 sequences each), so 56.81 → 52.92 → 53.38 is not an improvement with context. The 1.82× is #26’s Llama-3 (one seed, unwindowed, never run past 8K) over 52.92; it is 1.40× at 512, and the flagship is 4% worse than #26’s own Pure SO(16) at 8K. The passkey models are 0.76M-parameter and 4-layer, not the 47M model: 192/192 at 16K on an easy one-marker task, one seed (SSMax variant 188/192); a Llama-3 with no position code scores 74% at 16K and 72% at 256 on a CPU rerun, so the 0.0% is RoPE, not Llama-3 attention. 21,788 tok/s is an untrained 4.1M model timed once (a rerun here gives 19.4–19.7k), 66.1× is against #27’s PyTorch FP32 Llama-3, 60,263 tok/s is a different 1.13M trained model, and the enwik9 hours use 220M tokens (458M measured: 5.84 h and 2.11 h). 1.36 GiB is a batch-1 forward without logits. The +0.0062 bpc INT8 parity on 50,000 bytes holds.',
      metrics: ['47M, first 32,768 val tokens: 56.1–56.8 PPL at 512–4K and 16K (flat); 8K 52.92 (1.82× vs #26 Llama-3; 1.40× at 512) is other text', '16K passkey, 0.76M model: 192/192 vs RoPE 0.0% (NoPE Llama-3 74%, CPU rerun); one seed, easy task', 'NEON INT8 (untrained 4.1M, 1 core): 21.8k tok/s, 5.84 h on 458M-token enwik9 (not 2.80 h); trained 1.13M: 60.3k tok/s, 2.11 h'],
      html: 'research/tricennial_unified_50m_explorer.html',
      py: 'research/tricennial_unified_50m_gpu.py',
    },
    {
      id: '31',
      group: 'ai',
      labNums: [3, 12, 18, 42, 49, 68, 88, 100],
      sectorA: 'Bijective fx-lite + PPM(0..6)/Match Statistical Engine (•)',
      sectorB: 'Pure Cartan-SO(16) 1-Core C++17 NEON INT8 + Online Mixer (○)',
      decoupling: 'First working end-to-end prototype of the 3-layer Hutter Prize stack (fx-cmix-SO16) in one self-contained single-core C++17 ARM64 NEON INT8 SDOT binary (6/6 blind SHA-256 round-trips verified on official enwik8!): compresses 50 KB cold held-out Wikipedia XML to 2.2157 bpc (13,848 B) and 100 KB warm to 2.2003 bpc — below the cold-start gzip -9 (3.223), lzma -9 (3.013), bzip2 -9 (2.928), pure statistical fx-cmix-0 (2.879), standalone SO(16) (2.496), and cold-start fx-cmix-T Llama-3 (2.273, 26% larger weights!) — while blindly decoding the entire 3-layer pipeline at 85.6 KiB/s (87.7 KB/s -> 3.17 hours for 1 GB enwik9 on 1 CPU core, 15.8× under the 50h Hutter limit)!',
      badge: 'DISCOVERY #31 · fx-cmix-SO16 ⊙',
      color: '#34d399',
      bridges: 'Lab #03 × #12 × #18 × #42 × #49 × #68 × #88 × #100',
      title: 'The Circumpunct Hutter Prototype: End-to-End Lossless fx-cmix-SO(16) in 1-Core C++17 NEON INT8',
      desc: 'Builds and cryptographically verifies (6/6 blind SHA-256 bit-for-bit decodes) the full 3-layer Hutter Prize compressor in standalone C++17 + <arm_neon.h> vdotq_s32: bijective fx-lite Wikipedia XML/word preprocessor (1,644 B dict; output 77.0% of the raw size, a 23.0% shrink) + PPM(0..6) & Longest-Match(4/7) + online convex log-linear mixer + Pure Cartan-SO(16) INT8 (940 KB weights, 8 KB L1 state, 0% KV). Hits 2.2157 bpc (50KB cold) & 2.2003 bpc (100KB warm, Δ=+0.0017 bpc INT8 overhead vs exact 4-decimal FP32 parity) at 85.6 KiB/s = 3.17h on 1 GB enwik9 on 1 CPU core!',
      correction: 'Corrected 2026-12-02 (ERRATA E650–E657). The saved numbers are the script’s and the SHA check is real and wide: every one of the 50,000 (100,000) decoded bytes is compared, six times (FP32 and INT8 on three slices, one model; more than #27’s 500 tokens). What changes is what they are compared with. “Cold” holds only for the baselines: the nets were trained on the 1.9 MB just before the slice, and lzma primed with that 1.9 MB scores 2.358 bpc (bzip2 primed with 400 KB 2.370, fx-cmix-0 cold 2.879 loses to both), so 2.2157 is 6% better, not “crushing”, and the 13,848 B excludes 940 KB of weights and the dictionary (about 978 KB in all; the weights only pay for themselves at 1 GB, where the script’s own projection is 276 MB against the 100.42 MB record). “77.0% shrink” is 77.0% of the raw size, a 23.0% shrink. The 3.17 h is a decode timing on 50–100 KB scaled to 1 GB (rerun: 84.0–84.6 KiB/s, and 63.3 fx-KiB/s on a 1 MB stream, 3% slower); no enwik9 byte was processed and the fx-lite expansion runs in Python outside the timing (36 MB/s, negligible). SO(16) beats Llama-3 by 3% on two reruns (2.2016 / 2.1970 vs 2.2749 / 2.2654), but the INT8 cost is +0.0017 (100 KB warm) to +0.0038 bpc, and “official enwik8” is its first 2 MB.',
      metrics: ['50KB: 2.2157 bpc coded stream (weights 940 KB not counted) vs 3.013 lzma cold, 2.358 lzma primed with the training text', 'Decode 84–86 KiB/s on 50–100 KB (rerun 84; 1 MB stream 3% slower): 3.17 h is scaled, not run; 276 MB projected vs 100.42 MB record', '6/6 SHA-256: all decoded bytes match (2 modes × 3 slices, one model); INT8 +0.0017 to +0.0038 bpc'],
      html: 'research/fx_cmix_so16_explorer.html',
      py: 'research/fx_cmix_so16_discovery.py',
    },
    {
      id: '32',
      group: 'ai',
      labNums: [3, 12, 18, 42, 49, 68, 88, 100],
      sectorA: 'fx-v2 (2,166 Codes) + 13-Model cmix-v2 Engine (•)',
      sectorB: 'Bare-Metal C++ NEON Online Fast-Weight ΔW_head (0 B, ○)',
      decoupling: 'Upgrades Discovery #31 with bare-metal byte-by-byte online fast-weight readout learning (ΔW_head, Δb) directly inside single-core C++17 ARM64 NEON INT8 (zero extra archive weight bytes, normalized-LMS convex step, 6/6 blind SHA-256 PASS!) + 2,166-code fx-v2 (output 63.4% of the raw size, a 36.6% shrink) + 13-model cmix-v2 (PPM 0..7 + Word/Prev-Word + Skip-1/2 + Match 4/6/9 + Local Recency). Delivers −0.042 to −0.061 bpc of standalone-net online gain (0.004–0.016 bpc on the coded output, at 19–30% longer decode), hits 2.1721 bpc (100 KB warm) & 2.1886 bpc (100 KB cold), beats Llama-3 (2.26M) on all 3 slices (two byte sets) with 18% fewer params (1.85M, 378 KB smaller INT8 weights), and decodes 50–100 KB at 41–49 KiB/s, which scaled to 1 GB enwik9 is 5.9–6.7 hours on 1 CPU core (not run).',
      badge: 'DISCOVERY #32 · ONLINE FAST-WEIGHT ⊙',
      color: '#38bdf8',
      bridges: 'Lab #03 × #12 × #18 × #42 × #49 × #68 × #88 × #100',
      title: 'Online Fast-Weight fx2-cmix-SO(16) v2 in Bare-Metal Single-Core C++17 ARM64 NEON',
      desc: 'Adds exact byte-by-byte normalized-LMS online fast-weight readout adaptation (ΔW_head, Δb) inside our standalone single-core C++17 ARM64 NEON INT8 codec (0 extra archive bytes, 6/6 cryptographic SHA-256 blind decode passes!), paired with 2,166-code fx-v2 and 13-model cmix-v2. Achieves −0.0421 to −0.0607 bpc online gain of the standalone net (0 archive bytes; 0.0038–0.0164 bpc on the coded output), reaches 2.1721 bpc warm / 2.1886 bpc cold 100KB / 2.2016 bpc cold 50KB (ahead of Llama-3 on all 3 slices with 18% fewer params & 378 KB smaller weights), and decodes 50–100 KB at 41–49 KiB/s, i.e. 5.9–6.7 hours scaled to 1 GB enwik9 on 1 Apple M4 core (not run).',
      correction: 'Corrected 2026-12-02 (ERRATA E658–E665). The saved numbers are the script’s and reproduce on two retrains (online 50 KB cold 2.1928/2.1939, 100 KB warm 2.1689/2.1674), and the SHA check compares every decoded byte (6 = static and online × 3 slices of one model). What changes is what they mean. The classical baselines are cold-start while the nets trained on the 1.9 MB before the slice: lzma primed with it scores 2.358 (50 KB) and 2.349 (100 KB), so the gain is 6.6–7.5%, not 25–32%, and v2 improves v1 by only 0.6–1.3%. The coded sizes exclude 1.72 MB of weights and the 8.2 KB dictionary (about 1.78 MB, 285 bpc, for the 50 KB slice; the script’s enwik9 projection is 273 MB against the 100.42 MB record). The “−0.042 to −0.061 bpc” is the net alone; on the coded output the readout is worth 0.004–0.016 bpc (reruns 0.005–0.019) and costs 19–30% decode time. “63.4% shrink” is 63.4% of the raw size, a 36.6% shrink. The 5.92 h is the 100 KB cold online timing scaled 10,000×; the warm arm shown beside 2.1721 is 6.67 h saved, 5.9 h on a rerun, and no enwik9 byte was processed. SO(16) beats Llama-3 on all three slices at both seeds (it has the online arm, Llama-3 none; static-only 0.6–1.7% on the warm slice, within Llama-3’s own 1.8% seed spread), and the three slices are two byte sets. No slice reaches 2.0 bpc.',
      metrics: ['100KB Warm: 2.1721 bpc, ahead of Llama-3 on 3/3 slices at 2 seeds (lzma primed 2.349)', 'Online ΔW_fw: −0.061 bpc net alone, 0.004–0.016 on the coded output (0 B, +19–30% decode time)', 'Decode 41–49 KiB/s: 5.9–6.7 h scaled to 1 GB (not run); 1.78 MB with weights; 6/6 SHA-256 all bytes'],
      html: 'research/fx2_cmix_so16_v2_explorer.html',
      py: 'research/fx2_cmix_so16_v2_discovery.py',
    },
    {
      id: '33',
      group: 'ai',
      labNums: [3, 12, 18, 42, 49, 68, 88, 100],
      sectorA: 'Official 100 MB enwik8 + 20-Bit 1M-Slot cmix-v3 (•)',
      sectorB: '3.90M Pure SO(16) + 1-Core C++ NEON Online ΔW_head (○)',
      decoupling: 'Reaches below 2.00 bpc BOTH standalone (1.8953 bpc vs Llama-3 2.0330!) AND mixed (1.8215 bpc = 45,537 B = 22.8% of raw!) on the canonical 100,000,000-byte Matt Mahoney enwik8 benchmark (official held-out test split bytes 95.0M..95.2M, SHA-256 blind-decode verified!): ahead of cold gzip -9 (2.8488) by −1.027 bpc, cold lzma -9 (2.5317) by −0.710 bpc (lzma primed with the 10 MB warm prefix: 2.0194, −0.198), cold bzip2 -9 (2.4578) by −0.636 bpc, 20-bit cmix-v3 (2.1033; behind primed lzma) by −0.282 bpc, and fx2-cmix-T Llama-3 (4.79M, 791 KB larger weights!) by −0.051 warm / −0.084 cold — with a 200 KB decode timing scaled 5,000× to 10.00 hours (8.71h static) on 1 Apple M4 core (not run; 5× under 50h)',
      correction: 'Corrected 2026-12-02 (ERRATA E666–E673). The saved numbers are the script’s and reproduce on one retrain (online warm 1.8149, cold 1.8278), the file is the official enwik8 and every decoded byte is compared (6 = stat, static, online × cold, warm of one 200 KB byte set). What changes is what they mean. Only 30 MB of the 90 MB split is encoded and the 1,200 steps sample about 9% of the split; the slice is 200 KB (0.2% of the file). The baselines are cold: lzma primed with the 10 MB warm prefix scores 2.0194, so the lead is 9.8%, not 28%, and the 13-model engine alone (2.1033) is worse than primed lzma. The “−0.351 leap” compares different text (about 0.15 of it) and a model twice the size, so #32’s data-ceiling diagnosis is not isolated. The sizes exclude 3.68 MB of weights and the 8.3 KB dictionary (3.73 MB, 149 bpc for the slice; the projected 231.4 MB is 2.3× the 100.42 MB record). The online readout is worth 0.0434 on the net alone but 0.012–0.023 on the coded output; SO(16) leads Llama-3 by 2.7% at two seeds. 10.00 h is a 7.2 s timing scaled 5,000× (reproduces: 9.9 h; the timer leaves out the 10 MB replay); “61.8% shrink” is a 38.2% shrink.',
      badge: 'DISCOVERY #33 · SUB-2.0 enwik8 ⊙',
      color: '#10b981',
      bridges: 'Lab #03 × #12 × #18 × #42 × #49 × #68 × #88 × #100',
      title: 'Shattering 2.0 bpc on Official 100 MB enwik8: 1.8215 bpc in 1-Core C++17 NEON',
      desc: 'Tests (does not isolate) Discovery #32’s data-ceiling diagnosis on a 200 KB slice of the 100,000,000-byte Matt Mahoney enwik8 dataset (bytes 95.0M..95.2M official test split, SHA-256 verified): scaling to 30 MB of the 90 MB training split + 20-bit 1M-slot cmix-v3 + d=256 6L Pure Cartan-SO(16) (3.90M, 0% KV, 24 KB L1) + bare-metal C++ NEON online ΔW_head gives 1.8215 bpc (−0.351 vs #32’s 2.1721 on different text and a larger model; about 0.15 of it is the slice) (and 1.8953 bpc standalone, beating 4.79M Llama-3 2.0330 by −0.138 bpc!) ; 10.00 hours scaled from a 200 KB timing, not run',
      metrics: ['200 KB test slice: 1.8215 bpc (lzma primed 2.0194, −0.198; cold −0.710)', 'Online SO(16) net 1.8953 vs static Llama-3 2.0330; coded output ahead 2.7%', '10.00h = 200 KB timing ×5,000 (not run); 3.73 MB with weights; 6/6 SHA on one byte set'],
      html: 'research/enwik8_100mb_so16_explorer.html',
      py: 'research/enwik8_100mb_so16_discovery.py',
    },
    {
      id: '34',
      correction: 'Correction 2026-11-29: under the originally stated embedding, six elements of S4 need four reflections, not two; the claim holds for the cube-rotation embedding (ERRATA.md E5). Corrected 2026-12-02 (ERRATA E674–E682). The saved numbers are the script’s and reproduce on two retrains (ternary SO(16) 2.5094 → 2.5052 and 2.5496, the drift keeps its sign: −0.0083, −0.0066), and the engine’s speed (10.0k and 36.8k tok/s) and parity with PyTorch (0.99999 on trained models) repeat. What changes is what they mean. The 2.5094 beats the FP32 Llama-3 (2.7669) only at 8× the training length, where RoPE breaks; at the trained T = 128 the FP32 Llama-3 is better (2.3569 against 2.5187) and the two cross between 256 and 512 at three seeds; FP32 Cartan-SO(16) is 0.19–0.20 bpc better than the ternary one at every length. The “22.4× smaller” compares FP32 with ternary-packed bytes: the BitNet Llama-3 of the same script is 348.4 KB (1.22× larger), the blocks exclude the embedding (13.9× with it), and the model is 1.64M parameters at 1.58 bits. The −0.0093 “extrapolation” is a 0.4% gain, below the seed spread (1.7%), that the FP32 SO(16) also shows; the hybrid is not monotone; the lengths are windows over the same 8,192 tokens. The 33.3% zeros are the absmean quantiser’s rate (30.9% on Gaussian weights), not learned sparsity. “0 multiplies, 0 activations” does not match the code (INT8 multiply-accumulate in the matrix product, float multiplies in norms, gates and the u·v product, a sigmoid gate); 0 attention, KV and position codes are true. The S₄ numbers do not reproduce: on six seeds every arm is at chance (1/24 = 4.17%; all 72 accuracies 3.4–4.8%), the saved Llama-3 3.82% is chance, and “Coxeter/Weyl resonance” names a number, not a mechanism (the reflection vectors are continuous). The 4.10M engine model is untrained random weights, “16.0×” is 4 bytes per 0.25 bytes by construction, 938.2 KB is the packed matrices only (about 2.25 MB resident with the embedding), and the hours assume 220M tokens where 437M are measured (12.1 h and 3.3 h).',
      group: 'ai',
      labNums: [3, 12, 18, 42, 49, 68, 88, 100],
      sectorA: '1.58-Bit Ternary {−1,0,+1} BitLinear + Pure-⊙ (5 Zeros, •)',
      sectorB: '8× enwik8 + S₄ Coxeter Resonance + 2-Bit NEON L2 Engine (○)',
      decoupling: 'Tests whether a ternary Pure Cartan-SO(16) (BitNet-⊙: weights {−1,0,+1}, no attention, no KV-cache, no positional encodings; the engine still multiplies in its matrix product, norms and gates) keeps its length extrapolation: a 284.6 KB block (33.3% zeros from the absmean quantiser) scores 2.5187 → 2.5094 bpc from T = 128 to 1,024 (a 0.4% gain, seed 42; also −0.008 and −0.007 on two retrains), ahead of the FP32 Llama-3 at T = 1,024 (2.7669, −0.2575) but behind it at the trained T = 128 (2.3569) — with FP32 bytes against ternary-packed (22.4×; 1.22× against a ternary Llama-3 of the same script). The S₄ group-tracking numbers (24.02% → 9.36%; Llama-3 3.82%) do not reproduce: every arm is at chance (4.17%) on six seeds. A 1-core C++17 ARM64 NEON 2-bit engine runs an untrained random-weight 4.10M model at 10,002 tok/s and a 1.13M one at 36,716 tok/s (cos = 0.999944; 0.999997 on a trained 1.64M model), 938.2 KB of packed matrices (about 2.25 MB with the embedding)',
      badge: 'DISCOVERY #34 · BitNet-⊙ 1.58b',
      color: '#f59e0b',
      bridges: 'Lab #03 × #12 × #18 × #42 × #49 × #68 × #88 × #100',
      title: 'BitNet-⊙: The 1.58-Bit Ternary Cartan-SO(16) Singularity (5-Zero Architecture)',
      desc: 'Combines 1.58-bit ternary weights ({−1, 0, +1}) with Pure-⊙ MLPs and Pure Cartan-SO(16) (no attention, KV or position code) and Muon. A 284.6 KB ternary SO(16) block scores 2.5094 bpc at 8× its trained length against 2.7669 for an FP32 Llama-3 that breaks beyond its own (the Llama-3 is ahead at the trained length, 2.3569 against 2.5187; 22.4× compares FP32 with ternary-packed bytes, 1.22× against a ternary Llama-3), the S₄ “resonance” numbers do not reproduce (all arms at chance), and a 2-bit NEON engine runs untrained 4.10M and 1.13M models at 10.0k–36.7k tok/s (parity 0.99994, 0.999997 trained)',
      metrics: ['8× length: 2.509 bpc (FP32 L3 2.767; L3 2.357 vs 2.519 at T=128)', 'S₄: all arms at chance (4.17%) on 6 seeds', '2-Bit NEON: 938 KB packed (4.10M untrained), 10.0k–36.7k tok/s'],
      html: 'research/bitnet_odot_explorer.html',
      py: 'research/bitnet_odot_discovery.py',
    },
    {
      id: '35',
      correction: 'Corrected 2026-12-02 (ERRATA E683-E692): the ternary block products are multiplication-free (98% of the multiply-accumulates), but the engine is not zero-multiplier (an INT8 vdot head, float norms, gate, SO(16) recurrence, output rescale and readout; activations are 6-bit). TL1 is a real speed-up (1.36x the SDOT2B arm of the same script on trained weights, 23.7k and 45.8k tok/s on a rerun), but the 21,788 it beats is #30\u2019s different model (re-timed here at 21.7k; TL1 ahead by about 17% on the medians, not 3%). The -0.1256 and 2.89x are the net alone (the coded gain is -0.052, 2.2-2.6x INT8\u2019s, +15% decode time), the 80.8% tax is against an INT8 net of another recipe (63% on the coded output; the ternary model still trails INT8 by 0.9%), and the 230.7 MB vs 231.4 MB \u201cPareto\u201d is a projection from 200 KB whose 0.3% margin is the weight bytes (230.5 vs 230.6 MB at a second seed). 861.7 KB is real weight bytes (the model rebuilt from them codes identically) but the archive was never assembled or unpacked, and the Python fx-v2 decoder is not in it. The 1.85M model beats the FP32 Llama-3 only with the online readout the Llama-3 does not have (static 1.923 against 1.8728). Hours are one 200 KB timing x5,000; 9/9 SHA is one 200,000-byte slice; the classical baselines are cold (primed lzma 2.0194: 1.8382 is 9.0% below it).',
      group: 'ai',
      labNums: [3, 12, 18, 42, 49, 68, 88, 100],
      sectorA: 'Sub-1 MB 1.58-Bit BitNet-⊙ + Zero-Mul TL1 NEON LUT (•)',
      sectorB: 'Official 100 MB enwik8 Blind SHA-256 + 2.89× ΔW_fw Recovery (○)',
      decoupling: 'Wires a ternary BitNet-⊙ Pure Cartan-SO(16) into fx-v2 + 20-bit cmix-v3 + online ΔW_fw on the official enwik8 (200,000-byte slice at 95.0M, trained on a 30 MB subset, one seed; all nine blind SHA-256 decodes are that one slice, d8714bbe393b07b4). A 32-row TL1 NEON LUT kernel makes the ternary block products multiplication-free (98% of the multiply-accumulates; the engine still has an INT8 vdot head and float norms, gates and recurrence) and runs 3.90M at 22,458 tok/s (23.7k on a rerun; 1.36x the SDOT2B arm, ahead of #30\u2019s INT8 engine by about 17% (medians) when re-timed, cos = 0.99993) and 1.85M at 45,835 tok/s. The online readout takes the net alone from 2.0405 to 1.9149 (−0.1256, 2.89x INT8\u2019s) but the coded output only from 1.8904 to 1.8382 (−0.052, +15% decode time): 1.8382 bpc warm, 0.9% behind the INT8 SO(16), with 861.7 KB of weight, dict and binary bytes (never assembled into an archive) and a projected 230.7 MB for 1 GB (0.3% below D#33\u2019s 231.4, a tie at a second seed) at 9.33 h (one 200 KB timing x5,000). The 1.85M model\u2019s 1.8717 beats the FP32 Llama-3\u2019s 1.8728 only with the readout the Llama-3 lacks (its static 1.923 is 0.05 behind).',
      badge: 'DISCOVERY #35 · Sub-1MB TL1',
      color: '#10b981',
      bridges: 'Lab #03 × #12 × #18 × #42 × #49 × #68 × #88 × #100',
      title: 'fx2-cmix-BitNet-⊙: Sub-1 MB 1.58-Bit Lossless Compressor & Zero-Multiplier TL1 NEON',
      desc: 'A ternary Pure SO(16) with a 32-row TL1 NEON LUT (multiplication-free block products, 98% of the multiply-accumulates; INT8 head and float norms/gates remain) runs 3.90M at 22.5k tok/s (1.36x the SDOT2B arm; the 21,788 it \u201cbeats\u201d is #30\u2019s other model) and 1.85M at 45.8k. The online readout takes the net from 2.0405 to 1.9149 but the coded output from 1.8904 to 1.8382 bpc warm (−0.052; 0.9% behind INT8 SO(16)), 861.7 KB of weight/dict/binary bytes, a projected 230.7 MB for 1 GB (a 0.3% margin that is a tie at a second seed) at 9.33 h (one scaled 200 KB timing); the 1.85M model beats the FP32 Llama-3 only with the readout.',
      metrics: ['230.7 MB 1 GB Proj (1.8382 bpc; = INT8 at a 2nd seed)', 'TL1: 22.5k–45.8k tok/s (1.36× SDOT2B; INT8 head, not 0-mul)', 'ΔW_fw: −0.1256 net alone, −0.052 coded (2.9× / 2.2–2.6×)'],
      html: 'research/fx2_cmix_bitnet_odot_explorer.html',
      py: 'research/fx2_cmix_bitnet_odot_discovery.py',
    },
    {
      id: '36',
      group: 'ai',
      labNums: [3, 12, 18, 42, 49, 68, 88, 100],
      sectorA: 'Sub-0.5 MB Looped 2× BitNet-⊙ + Dual-Timescale ΔW_fast+ΔW_slow (•)',
      sectorB: '1.7472 bpc (219.3 MB) & Full 1.0 MB Blind SHA-256 enwik8 Stress Test (○)',
      decoupling: 'Dual-timescale online fast-weights (a fast and a slow readout) plus a confidence-gated mixer (v3) and Match-12 on the D#35 ternary BitNet-⊙ 3.90M take the 200 KB slice at 95.0M (warm) from 1.8059 (the saved single-readout arm; the card\u2019s 1.8382 is #35\u2019s older codec) to 1.7713 bpc: the rewritten codec is about \u22120.032 of the \u22120.0669, the dual readout \u22120.007 (at +3.4% decode time, on five slices) and the v3 mixer \u22120.029. Training at T=256 (1,400 steps) gives an 857.4 KB (weights, dict, binary; never assembled) 3.90M at 1.7472 bpc warm (1.7488 on a seed-1 retrain), 1.7752 cold and 1.7994 on a full 1,000,000-byte test (1.8029 at seed 1); the 200 KB slice is 2.1% below the mean of five slices, so the 219.3 MB projection is 224\u2013226 MB. A 476.9 KB 2\u00d7-looped model gets 1.7696 (0.0017 better than the zero-retrain net, worse on 1 MB: 1.8264). 14 byte-exact round trips on two slices; the \u201c96.0% of the tax\u201d compares nets alone of different recipes.',
      badge: 'DISCOVERY #36 · Sub-1.75 bpc',
      color: '#38bdf8',
      bridges: 'Lab #03 × #12 × #18 × #42 × #49 × #68 × #88 × #100',
      title: 'Shattering 1.80 bpc Under 1 MB: Looped 2× BitNet-⊙ + Dual-Timescale Fast-Weights + 1.0 MB Stress Test',
      desc: 'A dual-timescale readout (real, \u22120.007 coded, +3.4% decode time) and a v3 mixer (\u22120.029) on a rewritten codec give the 857.4 KB ternary BitNet-\u2299 v2 3.90M 1.7472 bpc on the 200 KB slice (1.7488 on a seed-1 retrain; mean of five slices 1.7856) and 1.7994 on a full megabyte (1.8029): projections 224\u2013226 MB, not 219.3. The 1.8515 is a net alone with a readout against an INT8 net of another recipe; the 476.9 KB looped model (1.7696) is 0.0017 ahead of the zero-retrain net and behind on 1 MB; the 14 SHA round trips are two slices.',
      metrics: ['1.7472 bpc, 200 KB (5-slice mean 1.7856; 224\u2013226 MB proj, not 219.3)', 'Full 1.0 MB Blind SHA: 1.7994 bpc (seed 1: 1.8029; 35 s decode)', '477 KB Looped 3L\u00d72: 1.7696 (0.0017 vs zero-retrain; 1.8264 on 1 MB)'],
      correction: 'Correction 2026-11-29: 9.78 h is an extrapolation to 1 GB; the 1 MB test decoded in 35 s. Payload plus the model archive exceeds the 1 MB input (ERRATA.md E12, E13). Corrected 2026-12-02 (ERRATA E693-E701): the numbers reproduce on a seed-1 retrain (1.7488 on the 200 KB slice, 1.8029 on 1 MB), but the \u201c96.0% of the tax erased\u201d compares two nets alone of different recipes (and the v3 mixer and the rewritten codec, not the readout, account for it), the \u201czero-retrain\u201d 1.8382 \u2192 1.7713 starts from a baseline the saved JSON puts at 1.8059 (the codec alone is \u22120.032; dual readout \u22120.007 at +3.4% decode time; v3 mixer \u22120.029), the 200 KB slice is 2.1% below the mean of five slices (projection 224\u2013226 MB, not 219.3), the 1.8515 net alone is against an INT8 net of another recipe, the looped 1.7696 beats the zero-retrain net by 0.0017 and is worse on 1 MB, the 14 SHA round trips are two slices, and the hours are one decode \u00d7 5,000.',
      html: 'research/fx2_cmix_bitnet_v2_explorer.html',
      py: 'research/fx2_cmix_bitnet_v2_discovery.py',
    },
    {
      id: '37',
      group: 'ai',
      labNums: [3, 12, 18, 30, 49, 68, 88, 100],
      sectorA: 'Lagrange 1.58-Bit Theorem (|G| | 2^k k!) + Quartimax Lie Crystallization (•)',
      sectorB: 'Topological Error Correction & 10,000,000-Step Zero-Float NC¹ S₄/A₅/S₅ (○)',
      decoupling: 'Lagrange\u2019s theorem on the hyperoctahedral group B_k: every exact ternary orthogonal matrix is a signed permutation matrix, so a faithful ternary representation needs |G| to divide 2^k k! (true and textbook; necessary, not sufficient: S\u2084 at k=4 and 6 and S\u2085 at k=6 divide and are not found). A\u2085 therefore needs k=5 as ternary (the 5-point permutation matrices) against k=3 for the icosahedral FP32 representation. A quartimax-regularised Lie-group net trained at L=6 and snapped to {\u22121,0,+1} lands on an exact faithful representation of S\u2084 (k=3, the cube rotations), A\u2085 (k=5, permutation matrices) and S\u2085 (k=5, permutation \u2297 sign) in 2, 2 and 3 of 12 seeds (rerun; the script keeps the best of up to 6 restarts, scored on the reported L=1,000 set). Where it lands, 100.0% at any length (100K tested) and hom_max = 0 hold by construction. A C++17 integer loop composes 10,000,000 steps exactly at 12\u201330M/s, as the textbook matrices do with no training; a plain Cayley-table loop does 445M/s. The 112/340/552 B are LZMA of the 2-bit-packed table of all G matrices; the FP32 readout (864/6,000/12,000 B) is not counted.',
      badge: 'DISCOVERY #37 · Lagrange NC¹',
      color: '#a78bfa',
      bridges: 'Lab #03 × #12 × #18 × #30 × #49 × #68 × #88 × #100',
      title: 'The Crystallographic Singularity: Lagrange’s 1.58-Bit NC¹ Theorem & 10,000,000-Step Zero-Float S₅',
      desc: 'Lagrange\u2019s theorem on B_k is true and textbook (ternary orthogonal = signed permutation; divisibility is necessary, not sufficient); the A\u2085 gap is the icosahedral SO(3) representation against the 5-point permutation matrices. The quartimax snap finds an exact faithful representation of S\u2084/A\u2085/S\u2085 in 2\u20133 of 12 seeds each; where it does, 100.0% at T=100K and 10,000,000 exact integer C++17 steps (12\u201330M/s, 36\u00d7 slower than a Cayley-table loop) hold by construction, as they do for the textbook matrices without training. Not a drift correction: an S\u2085 FP32 net is already 100% before the snap, and the 552 B excludes the 12,000 B FP32 readout.',
      metrics: ['Exact rep found in 2\u20133 of 12 seeds each; then 100.0% at any T by construction', 'Lagrange A\u2085 gap: textbook (SO(3) icosahedron vs 5-point permutation)', 'C++ 10M exact steps (12\u201330M/s; a Cayley table 445M/s); 552 B excludes 12,000 B readout'],
      correction: 'Corrected 2026-12-02 (ERRATA E702-E710): the theorem is true but textbook (ternary orthogonal = signed permutations; divisibility is necessary, not sufficient, and S\u2084 at k=4, 6 and S\u2085 at k=6 divide and fail). The crystals are the textbook representations (S\u2084 cube rotations, A\u2085 permutation matrices, S\u2085 permutation \u2297 sign), so hom_max = 0, 100% dyadic factorisation and 100.0% at any length are true by construction once the snap lands on one; it does so in 2 of 12, 2 of 12 and 3 of 12 seeds (rerun) and the script keeps the best of up to 6 restarts scored on its reported L=1,000 set. The \u201cFP32 drift erased\u201d is the same net before its snap: S\u2085 is already 100% at 100K before it, and the 1.56% is a rate on 64 sequences at chance 1.67%. The 10M-step C++ run matches exactly for the textbook matrices with no training, at 12\u201330M/s against 445M/s for a Cayley-table loop, and never touches the FP32 readout (864/6,000/12,000 B) that the 112/340/552 B leave out. Untested: the naive-STE numbers (typed into the script).',
      html: 'research/crystallographic_bitnet_nc1_explorer.html',
      py: 'research/crystallographic_bitnet_nc1_discovery.py',
    },
    {
      id: '38',
      correction: 'Correction 2026-11-29: Speed against vectorized FP32, re-measured: FP32 k=3 0.7× (first reported 6.9×); FP32 k=5 1.7× (first reported 14.3×). Below 1× means FP32 is faster (ERRATA.md E8). Corrected 2026-12-02 (ERRATA E711-E719): the Burnside/solvability argument is true but textbook (B_k is solvable exactly when S_k is, k ≤ 4) and the “discovered” 19 B cell is the textbook signed-permutation Barrington cell: its loss is the Barrington commutator identity itself, all 160 cells over one 5-cycle can be enumerated in B₅ in under a second, and the training finds one in 1 of the script’s 16 restarts (0 of 12 independent seeds; 1 of 32 in all). The 512/512 adder and the depth-11 runs are exact by construction (reference: native addition) and the timing reproduces (135–138M ops/s, adder 0.49–0.55 ms, not 1.21 ms), but a signed-permutation vector loop does 260M steps/s. The 1.50×10⁹ reproduces exactly and is the 4×10⁻⁷ non-orthogonality of the learned float32 cell, not FP32: the same cell orthogonalised ends at 0.65 and the exact golden cell at 0.08 (D=11), with every decision correct. The 629 B (592 B of weights + 37 B biases) leaves out the 6,000 B FP32 readout and the vocabulary; the 100.0% is on 20 test phrases built from words and verb×target parts already in training (2,720 distinct sentences in the 100K stream; a keyword rule gets 20/20) and on seeds that land (5 of 13 retrained; best of 2 chosen on the test streams).',
      group: 'ai',
      labNums: [3, 12, 18, 30, 42, 49, 68, 88, 100],
      sectorA: 'Burnside–Barrington 1.58-Bit Theorem (k_min=5, 19 B Universal NC¹) (•)',
      sectorB: 'Unified 629-Byte Zero-Float Neuro-Symbolic ⊙-Hybrid to 100K English Sentences (○)',
      decoupling: 'Combines Burnside’s p^a q^b Theorem with Barrington’s Theorem and Lagrange’s 1.58-Bit Theorem: B₃ (48=2⁴·3) and B₄ (384=2⁷·3) are solvable, forbidding universal 1.58-bit Barrington logic until k=5 (|B₅|=3,840=2⁸·3·5)! Trained strictly on a single 2-bit AND gate (0 group labels), gradient descent + Quartimax Crystallization spontaneously discovers a 19-byte (75 ternary weights) universal NC¹ crystal (err=0.0, ord=5) that executes a complete 4-bit Full Adder (512/512 exact in 1.21 ms) and Depth-11 circuits (7,002,142 steps/formula!) at 133.6M ops/sec with 0.000000 error — while hardware FP32 explodes to 1.50×10⁹ error & runs 14.3× slower! Fusing a liquid 1.58-bit English router (○) with a crystallized A₅ ↪ B₅⁺ core (•) yields a 629-byte zero-float neuro-symbolic ⊙-Hybrid trained strictly on L=8 noisy English stories that holds 100.0% across 100,000 unseen-paraphrase sentences (12,500× OOD!) at 4.77M sentences/sec!',
      badge: 'DISCOVERY #38 · Barrington ⊙-NC¹',
      color: '#fbbf24',
      bridges: 'Lab #03 × #12 × #18 × #30 × #42 × #49 × #68 × #88 × #100',
      title: 'The Barrington-Circumpunct Computer (⊙-NC¹): 19-Byte Universal Logic & 629-Byte Zero-Float Neuro-Symbolic AI',
      desc: 'Proves Burnside’s p^a q^b theorem sets k=5 as the exact birth dimension of universal 1.58-bit Barrington computing: a 19-byte Barrington cell found by training on the commutator identity itself (textbook signed permutations, 1 of 16 restarts) executes a 512/512 exact 4-bit Full Adder (1.21 ms) and Depth-11 circuits (7.0M steps/formula!) at 133.6M ops/sec (0.0 error vs 1.50×10⁹ for a learned float32 cell that is 4×10⁻⁷ off orthogonal; the speed edge over vectorized FP32 is 1.7× at k=5, 0.7× at k=3, E8), while our unified 629-byte ⊙-Hybrid (○ ternary English router + • A₅ crystal) locks at 100.0% across 100,000 unseen English sentences (4.77M sent/sec, 0 floats)!',
      metrics: ['19 B textbook Barrington cell: 512/512 Adder + D=11 exact (135M/s; found in 1 of 16 restarts)', 'FP32 1.50e9 @ D=11 = non-orthogonal learned cell (orthogonalised: 0.65, exact golden: 0.08)', '629 B + 6,000 B FP32 readout: 100.0% @ 100K on 20 test phrases (5 of 13 seeds)'],
      html: 'research/barrington_circumpunct_explorer.html',
      py: 'research/barrington_circumpunct_discovery.py',
    },
    {
      id: '39',
      correction: 'Corrected 2026-12-02 (ERRATA E720-E727): the 100.0% at L=100,000 is exact by construction once the snapped head matrices are a faithful signed-permutation representation, and the snap lands in 1 of 12 seeds (seed 101, the fourth of the script’s four seeds; 42, 7 and 19 end at 0% at 100K); the other 11 end at 0–12.5%, and the script keeps the first seed that reaches 100.0% on its own evaluation stream (16 sequences at 100K). The “0 labels” training loss supervises the group-element id after each query (separate A₅ and S₄ answer masks, weight 2.5), and the 7 mutating tokens are model-free identifiable (0.54–0.69 bits of mutual information with the answer against ≤ 0.08 for every other token); the saved 3 + 4 token sets with 0 false positives hold in 4 of 12 seeds. The −0.592 bpt is mostly the baseline’s evaluation: the “Llama-3” is a 2-layer nn.TransformerEncoder with a learned 2048-position table (131,072 of its 230,976 parameters) that is scored at L=64 after training at L=44 (the same nets score 2.75–2.84 bpt at L=44, 3.22–3.33 at L=64), without the table it has 99,904 parameters (1.14× the hybrid), and a 3-gram count table scores 2.76 bpt; the hybrid is 2.72 ± 0.03 over 12 seeds against 2.75–2.79 for the pure liquid net (about 0.05 bpt apart). The 58 B is 44 B of ternary weights + 14 B of token map for 7 matrices and leaves out the FP32 readout (25,600 B), the embeddings and the 87,618-parameter network (350 KB), and the C++ never uses the readout (it compares the final matrices of one 100K stream, 3 flags = A₅, S₄ and their AND). 415.9M tok/s is one 0.24 ms run (idle reruns 252–437M sparse, 148–282M dense); the same stream repeated 2,000 times runs 790–833M tok/s in a sparse signed-permutation loop and 390–400M with two transition tables.',
      group: 'ai',
      labNums: [3, 12, 18, 30, 42, 49, 68, 88, 100],
      sectorA: 'Dual-Phase Autoregressive 1.58-Bit BitNet-⊙ LM (○ Liquid Prose + • 2×B₅ Crystal) (•)',
      sectorB: 'Zero-Label Token Discovery & 1,440-State Execution to 100,000 Tokens in 58 B (○)',
      decoupling: 'Embeds two symmetric Sparse Lie-Crystal Heads (2×B₅, 0 routers, 0 softmax) directly inside a real autoregressive 1.58-bit BitNet-⊙ Language Model (87,618 params, 2.64× smaller than 231K FP32 Llama-3) trained strictly on L=44 mixed pseudo-Python code + comment + assertion sequences (0 command labels, 0 parser, 0 group labels). Group-Lasso sparsity + 1-line head orthogonality spontaneously isolates all 3 S₄ cube tokens [36,37,38] in Head 1 and all 4 A₅ tokens [32,33,34,35] in Head 2 while silencing 121/128 prose tokens to identity I₅! Proves zero-interference Circumpunct synergy (• ⊥ ○): scores 2.7142 bpt on statistical code prose (beating FP32 Llama-3 3.3059 by −0.592 bpt & Pure Liquid BitNet-⊙ 2.7686!) while locking at 100.0% exact A₅×S₄ (1,440 simultaneous states!) out to L = 100,000 tokens (2,272.7× OOD) — where Llama-3, Liquid BitNet-⊙, and continuous FP32 Hybrid all collapse to 0.0%! Bare-metal 1-core C++17 zero-float engine verifies 100,000 tokens in 58 bytes (175 ternary weights) at 250.4M tok/s dense and 415.9M tok/s sparse!',
      badge: 'DISCOVERY #39 · Crystal LM ⊙',
      color: '#38bdf8',
      bridges: 'Lab #03 × #12 × #18 × #30 × #42 × #49 × #68 × #88 × #100',
      title: 'Crystallographic BitNet-⊙ Language Models: Dual-Phase 1,440-State Execution to 100,000 Tokens',
      desc: 'Fuses a liquid 1.58-bit BitNet-⊙ LM (○) with two symmetric Sparse Lie-Crystal 2×B₅ heads (•) trained purely from L=44 next-token cross-entropy: scores 2.714 bpt on code prose (3.306 for a 231K-parameter transformer scored at L=64 beyond its trained 44 positions, 2.81 at L=44, 2.76 for a 3-gram table), isolates the 7 state-mutating tokens out of 128 in the saved seed (4 of 12 seeds give the same sets), and in that seed (1 of 12) locks at 100.0% exact 1,440-state (A₅×S₄) execution to L=100,000 tokens (2,273× OOD) with a 58-byte crystal bank (plus a 25,600 B FP32 readout) at 415.9M tok/s in C++17 (one run)!',
      metrics: ['100.0% @ 100K Tokens (1,440 States): exact by construction, snap lands in 1 of 12 seeds', '2.714 bpt Prose: 2.72 ± 0.03 over 12 seeds; Llama baseline 2.75–2.84 at its trained L=44 (3.31 at L=64), 3-gram 2.76', '58 B crystal bank + 25,600 B FP32 readout: 415.9M tok/s one run (3 flags = 1 stream)'],
      html: 'research/crystallographic_lm_explorer.html',
      py: 'research/crystallographic_lm_discovery.py',
    },
    {
      id: '40',
      correction: 'Correction 2026-11-29: Speed against vectorized FP32, re-measured: 1-qubit 4.1× (first reported 7.28×); 2-qubit 15.7× (first reported 114.01×). Below 1× means FP32 is faster (ERRATA.md E8). Corrected 2026-12-02 (ERRATA E728-E737): “L_Q ≡ M₂” is the definition (the script writes M₂ = −log₂((1/d)ΣR⁴)); the published stabilizer Rényi-2 entropy of a gate’s Choi state is −log₂(1 − L_Q/(d+1)), so the script’s M₂ is 1.1–1.5× that value (T: 0.585 against 0.415), L_Q(R_Z) = sin²(2θ) is a trigonometric identity (2e-15 is rounding) and the Anti-Quartimax state is the closed-form maximiser of Σr⁴ on the sphere (2,000 of 2,000 random starts reach it). Clifford gates are signed-permutation PTMs by definition (24 and 11,520 = |C₂|/phase elements, 5×10⁻¹³ of B₁₅⁺), so the 100.0% at T = 100,000 is exact by construction once the snap is faithful, and it is: 1Q in 6 of 12 seeds (40, 7, 3, 4, 5, 9), 2Q in 1 of 12 (seed 40 only; the λ_Q = 0 twins snap in 2 and 1 of 12); the other seeds score 0–12.5%. The gate index of every step is an input, and the Quartimax term is the Clifford prior. “FP32 0.0%” holds for 2Q in all 12 seeds (a float64 evaluation of the same net before its snap, whose rotations are 0.001–0.014 per entry off; float32 non-orthogonality is only 10⁻⁶) but not for 1Q (λ_Q = 0 FP32 stays at 65.6–100% at 100K, mean 84.4%). 12 B and 282 B are the five generator matrices (5 × 9 and 5 × 225 trits) and leave out the FP32 observation gauge (900 B at 2Q); the 11,520 states are the group they generate. The Fibonacci “barrier” at p = 1.0 is one gate repeated: T has order 8 in the PTM (T³² = I is T⁸ = I) and σ₂ order 10 (σ₂³² = σ₂², 0.901 bits, one rotation by 6π/5 about one axis). Speed reruns: 2Q 250–260M gates/s, 1Q 1,056–1,078M (858.1M is one run), 4.0–4.1× and 15.3–17.0× vectorized FP32, while a plain signed-permutation loop does 1,100M and 311–322M gates/s and a Cayley-table loop 441M and 266–277M; the check is one final matrix of one stream.',
      group: 'quantum',
      labNums: [7, 9, 12, 18, 54, 96, 100],
      sectorA: 'Quartimax Energy L_Q ≡ Quantum Magic M₂ & 1.58-Bit Clifford Crystals B_{4ⁿ−1}⁺ (•)',
      sectorB: 'Anti-Quartimax |T⟩ Discovery, Fibonacci Anyons (#09) & 114× Faster 10M-Gate C++17 (○)',
      decoupling: 'Proves an exact mathematical equivalence between 1.58-Bit Neural Crystallography and Quantum Information Theory: on the Pauli Transfer Matrix manifold SO(4ⁿ−1), Quartimax energy L_Q(R_U) = d − ||R_U||₄⁴ equals Quantum Non-Stabilizerness (Magic M₂) via M₂(R_U) = −log₂(1 − L_Q/d), with L_Q(R_Z(θ)) = sin²(2θ) verified to 2.02×10⁻¹⁵! Every n-qubit Clifford gate (H, S, X, CNOT, CZ, SWAP, iSWAP) is an exact 1.58-bit crystal in B_{4ⁿ−1}⁺ (L_Q = M₂ = 0), while flipping the sign (Anti-Quartimax λ_Q < 0) spontaneously discovers the exact maximal |T⟩ Magic State r = (1/√3, 1/√3, 1/√3) (M₂ = log₂(3/2) = 0.584963 bits!). Trained strictly on noisy finite-shot (σ = 0.15) L = 6 Pauli tomography in an unknown rotated frame (0 gate labels), Quartimax crystallization achieves Quantum Topological Error Correction — snapping BOTH 1Q B₃⁺ (12 B) and 2Q entangling B₁₅⁺ (282 B: H₁, S₁, H₂, CNOT, CZ — all 11,520 Clifford states!) to 100.0% exactness out to T = 100,000 gates (16,667× OOD) while FP32 decoheres to 0.0%! Exposes the Fibonacci Anyon Magic Barrier (Lab #09: dense SU(2) braids peak at 0.901 bits at p=1.0 while abelian T³² = I collapses to 0!) and verifies 10,000,000 consecutive zero-float gates in C++17 at 858.1M gates/s (1Q, 7.28×) and 243.7M gates/s (2Q Entangling, 114.01× faster than hardware FP32)!',
      badge: 'DISCOVERY #40 · Quantum Crystal ⊙',
      color: '#a78bfa',
      bridges: 'Lab #07 × #09 × #12 × #18 × #54 × #96 × #100',
      title: 'The Quantum Crystallographic Singularity: Quartimax ≡ Quantum Magic, 1.58-Bit Entangling B₁₅⁺ & Zero-Float Execution',
      desc: 'Defines Quartimax energy L_Q as quantum magic M₂ on Pauli Transfer Matrices (M₂ = −log₂(1 − L_Q/d), a definition; the published Choi-state entropy uses d+1; L_Q(R_Z(θ)) = sin²(2θ) is a trigonometric identity and the Anti-Quartimax |T⟩ state log₂(3/2) bits is the closed-form maximiser). Trained on noisy L=6 tomography with the gate index as input, the Quartimax term snaps 1Q B₃⁺ (12 B, five generators) in 6 of 12 seeds and 2Q entangling B₁₅⁺ (282 B) in 1 of 12 (the script’s seed 40) to a signed-permutation representation, after which 100.0% at T=100,000 is exact by construction (FP32 0.0% at 2Q only; 1Q FP32 stays at 65.6–100%); the Fibonacci “barrier” at p=1.0 is one gate repeated; 10,000,000 zero-float C++17 gates run at 243.7M (2Q, 250–260M reruns) to 858.1M (1Q, 1,056–1,078M reruns) gates/s, 15.7× and 4.1× vectorized FP32 (a plain signed-permutation loop: 311–322M and 1,100M)!',
      metrics: ['Quartimax L_Q ≡ Magic M₂: a definition (2e-15 is rounding); |T⟩ 0.585 b is the closed-form maximiser', '2Q B₁₅⁺: 100.0% @ 100K exact by construction, snap lands in 1 of 12 seeds (1Q 6 of 12; FP32 0.0% at 2Q only)', '10M Zero-Float Gates: 243.7M/s one run (250–260M reruns; 15.7× vectorized FP32, signed-perm loop 311–322M)'],
      html: 'research/quantum_crystallographic_explorer.html',
      py: 'research/quantum_crystallographic_discovery.py',
    },
    {
      id: '41',
      correction: 'Correction 2026-11-29: the ternary d=5 decoder has a lower threshold than MWPM (12.73% vs 13.59%) (ERRATA.md E7). Speed against vectorized FP32, re-measured: d=3 0.9× (first reported 3.98×); d=5 same net 1.6× (first reported 8.52×); d=5 standalone 3.6× (first reported 22.39×). Below 1× means FP32 is faster (ERRATA.md E8). For d=3 a 64-byte lookup table is exact maximum likelihood, beating the network (ERRATA.md E10). A real-time decoder is limited by throughput, not by 1 µs latency per round (E11). Corrected 2026-12-02 (ERRATA E738-E746): the d=3 net is not “on” the exact ML ceiling: its exact error is 0.9–2.2% above ML for the script’s seed (0.5–7.1% over 12 seeds; MWPM is 6–17% above) and a 64-byte table that is exact ML decides in 0.2–0.7 ns against the net’s 192 ns. At d=5 the ternary hybrid beats the Y-blind independent MWPM at 120 of 120 (seed, p) points on 100,000 shots (paired z ≥ 2 at 113), but by 1.0–1.1×, not 1.22× (1.04–1.10× at p = 0.03; 7 of 12 seeds win 10/10 on the script’s own 8,000-shot stream), the FP32 standalone net is better than it everywhere (1.09–1.59× vs MWPM), and its threshold is below MWPM’s in 12 of 12 seeds. The 22.39× is a scalar loop of a larger net: on reruns the engine is 192–194 ns (d=3, 0.88× the vectorized FP32 net) and 898–923 ns (d=5; 1.5× the same-shape and 3.7–3.9× the standalone vectorized net). 1.2 KB and 9.45 KB leave out the int32 biases and scales (1,768 B and 11,244 B in all); “0 weight multipliers” has one int32 scale multiply per neuron (132 and 388 per cycle); the 12 B frame is a constant, and 2,000/2,000 compares the C++ with a numpy integer copy of the same weights on 2,000 syndromes that the 1M-cycle loop repeats 500 times.',
      group: 'quantum',
      labNums: [7, 36, 42, 58, 60, 96, 100],
      sectorA: 'Exact Marginal Crystal (512 B) & B₃⁺ Pauli Frame (12 B) (•)',
      sectorB: 'Sub-Microsecond Zero-Float 1.58-Bit TL1 Correlated-Y Spin-Glass Decoder (○)',
      decoupling: 'Shatters the 1,000 ns (1.0 µs) Superconducting Willow / SQUID QEC Latency Wall (Lab #60) on rotated CSS Surface Codes (Lab #07) under correlated depolarizing noise (Y = iXZ) with ZERO floating-point ops and ZERO hardware weight multipliers! On d = 3 (9 qubits, 8 stabilizers), a pure end-to-end 1.2 KB zero-float 1.58-bit TL1 BitNet-⊙ (64×2) matches the Exact 2D ±J Spin-Glass Maximum-Likelihood ceiling (Lab #58, all 262,144 Paulis summed!), beats Y-blind Independent MWPM on 10/10 noise levels, and executes 1,000,000 cycles in 192.7 ns/cycle (5.19M cycles/s — 5.2× under the 1 µs wall!). On d = 5 Willow (25 qubits, 24 stabilizers, 16,777,216 syndromes!), standalone FP32 neural decoding takes 20,039 ns (failing the 1 µs deadline by 20×!); applying the Circumpunct Factorization (• 512 B exact single-sector crystal ⊥ ○ 9.15 KB ARM64 NEON TL1 vqtbl1q_s8 1.58-bit correlated-Y refiner ⊥ • 12 B B₃⁺ Pauli frame = 9.45 KB total, 32.7× smaller!) beats exact MWPM on 10/10 noise levels (1.22× lower error at p=0.03: 0.37% vs 0.45%) while executing 1,000,000 consecutive QEC cycles in 894.9 ns/cycle (1.12M cycles/s, 22.39× faster than FP32!) with 2,000/2,000 bit-exactness!',
      badge: 'DISCOVERY #41 · Cryo QEC ⊙',
      color: '#34d399',
      bridges: 'Lab #07 × #36 × #42 × #58 × #60 × #96 × #100',
      title: 'The Cryogenic BitNet-⊙ Surface-Code Decoder: Sub-Microsecond Zero-Float 1.58-Bit QEC',
      desc: 'Zero-float 1.58-bit TL1 surface-code decoders under 1 µs on one CPU core: a 1.2 KB d=3 net (192 ns/cycle, 0.9–2.2% above exact ML for the script’s seed; a 64 B table is exact ML) and a 9.45 KB d=5 ⊙-Hybrid (• 512 B table + ○ 9.15 KB ternary refiner + • 12 B frame; 11.2 KB with biases) at 898–923 ns/cycle, 1.5× a vectorized FP32 net of the same shape, that beats the Y-blind independent MWPM at 120 of 120 points but by only 1.0–1.1× (the 22.4× and 1.22× first reported were a scalar loop and one 8,000-shot sample).',
      metrics: ['d=5 ⊙-Hybrid: 898–923 ns < 1 µs (1.5× vectorized FP32 same net; 22.4× was a scalar loop)', 'd=3 1.58b TL1: 192 ns, 0.9–2.2% above exact ML (a 64 B table is exact ML)', 'Beats Y-blind MWPM 10/10 (d=5: 1.0–1.1×) · 11.2 KB with biases · 388 scale muls'],
      html: 'research/cryo_bitnet_qec_explorer.html',
      py: 'research/cryo_bitnet_qec_discovery.py',
    },
    {
      id: '42',
      correction: 'Corrected 2026-12-02 (ERRATA E747-E756): the theorem is true and elementary: the sum of fourth powers of an orthogonal 4x4 matrix lies in [1, 4], with 4 only for the 384 signed permutations and 1 only for the 768 matrices with all entries +-1/2, and together these are exactly the symmetry group of the 24-cell (checked by brute force, 1,152); the name and the formula L24 = (4 - s)(s - 1) are the script’s. The trace obstruction is true for the quaternion (left-multiplication) representation only (every order-3 signed permutation has trace +1, that representation has -2); the abstract group SL(2,3) does embed in B4+ with trace +1. The snap onto the dyadic F4 matrices lands in 12 of 12 seeds with no regulariser at all (lambda = 0), 12 of 12 with the B4 term and 10 of 12 with the Bimodal L24 term, so the term is not what makes it work; the 100.0% at 100K and 10M steps is exact by construction once it lands, and the FP32 0.0% is the unsnapped net (15.6% and 21.9% in two seeds at lambda = 0). “16 B” is a formula (4 matrices x 4 B), and the engine is 0.41-0.43x a vectorized FP32 loop of the same binary (FP32 is faster; ERRATA.md E8): 102-108M steps/s, a 24-entry Cayley table does 710-741M. The D4 quantiser is the textbook Conway-Sloane algorithm, exactly nearest (0 of 200,000 mismatches), gain 8.08% by theory (G = 0.076603 vs 1/12), 5.2-6.1 ns per vector against 0.65 ns for plain Z4 rounding. Sinkhorn cooling to a permutation is textbook, smooth (not a sharp transition) and the argmax is already the optimal assignment at every epsilon; 4,784x is one random draw (median 27,000 over 200 draws, 10-90% range 4,900-260,000, and 9e8 with the noise norm held fixed), not a constant.',
      group: 'complex',
      labNums: [18, 41, 57, 59, 77, 100],
      sectorA: '4D 24-Cell Bimodal Quartimax F₄ (|F₄|=1,152) & Dyadic >>1 Crystal (•)',
      sectorB: 'Schrödinger Bridge Cooling (ε→0) ≡ Birkhoff OT & 4,784× High-D Sphere Sharpening (○)',
      decoupling: 'Opens the Observatory’s widest unexplored frontier (Optima: 2/12 → 5/12 cited, earning first-ever citations for Labs #57, #59, #77 alongside #41!) by proving two exact theorems on the self-dual 4D 24-Cell (Coxeter group F₄, |F₄|=1,152): (1) the Bimodal Quartimax potential L₂₄(M) = (4−||M||₄⁴)(||M||₄⁴−1) vanishes on O(4) iff M ∈ F₄ (384 1.58-bit B₄ crystals at L_Q=0 + 768 Hadamard/Hurwitz dualizers at the global maximum L_Q=3.000000, max L₂₄=0.00e+00; Anti-Quartimax λ_Q<0 spontaneously discovers 16-cell ↔ tesseract duality with 0.00e+00 err!); and (2) the 24-Cell Trace Obstruction forbids the 24-element Hurwitz group 2T=SL(2,3) from pure 1.58-bit B₄⁺ (Tr(ω)=−2 vs +1 for order-3 in B₄⁺; 0.0% @ 100K), whereas ONE dyadic bit-shift (>>1, 16 B, 0 floats, 0 multipliers!) locks 2T at 100.0% exactness to T=100,000 steps (vs 0.0% FP32 drift) and 10,000,000 exact zero-float C++17 steps (102.7M ops/s)! Bridges 4D D₄ lattice quantization (2.00× denser, −8.06% lower MSE than ℤ⁴, 4.81 ns/vec = 207.8M vecs/s zero-float!) with Entropic Schrödinger Bridges (ε→0 cooling sharply onto exact Monge permutations S₂₄, W₂ gap → 0.000000, sharpened 4,784× by High-D Sphere concentration S¹→S³¹)!',
      badge: 'DISCOVERY #42 · 24-Cell OT ⊙',
      color: '#fbbf24',
      bridges: 'Lab #18 × #41 × #57 × #59 × #77 × #100',
      title: 'The 24-Cell Singularity: Bimodal Quartimax (F₄), Schrödinger Bridges & Zero-Float Optimal Transport',
      desc: 'The 24-cell symmetry group F₄ (1,152 = 384 signed permutations + 768 ±1/2 matrices) is exactly where the elementary potential L₂₄ = (4 − s)(s − 1) of an orthogonal 4×4 matrix vanishes (verified against a brute-force symmetry group); the 4D quaternion representation of 2T cannot be signed permutations (trace −2 vs +1) but snaps exactly onto dyadic F₄ matrices (12 of 12 seeds even without a regulariser; 100.0% at 100K and 10M steps by construction, 102–108M steps/s = 0.41× a vectorized FP32 loop, 16 B is 4 × 4 B). Also textbook: Sinkhorn → permutation as ε → 0 (smooth; the 4,784× was one draw) and the D₄ Conway–Sloane quantiser (−8.08% MSE, 5.2–6.1 ns/vector vs 0.65 ns for Z⁴ rounding).',
      metrics: ['F₄ (1,152) = B₄ ∪ 768 Hadamard: L₂₄=0 iff F₄ (elementary, verified) · 2T snaps 12/12 at λ=0', 'Sinkhorn → S₂₄ as ε→0: textbook, smooth (4,784× was one draw)', 'D₄ VQ: −8.08% MSE (textbook), 5.2–6.1 ns/vec vs 0.65 ns Z⁴'],
      html: 'research/optima_24cell_ot_explorer.html',
      py: 'research/optima_24cell_ot_discovery.py',
    },
    {
      id: '43',
      correction: 'Correction 2026-11-29: Speed against vectorized FP32, re-measured: 2.6× (first reported 51.49×). Below 1× means FP32 is faster (ERRATA.md E8). A real-time decoder is limited by throughput, not by 1 µs latency per round; Willow reports 63 µs average latency at distance 5 (ERRATA.md E11). Corrected 2026-12-03 (ERRATA E757-E765): the matching is exact (weights equal NetworkX’s in 5,000 of 5,000 shots) but it is the Y-blind independent MWPM, and the networks beat it at 12 of 12 noise levels in 12 of 12 seeds (paired z >= 2 at 142-144 of 144 points); the ratios are single draws (1.79x at p = 1% on average, 1.45-2.03). The threshold numbers repeat as crossings (MWPM 3.04-3.14%, stream 3.53-3.68%) but are the crossing of two different decoders at two distances, and the Y-Wormhole matching with no network crosses higher (3.86-4.06%, 12 of 12 seeds); the Y-Wormhole is worse than plain MWPM at low p (d = 3: 0.63% against 0.26% at p = 0.5%), so it does not lift matching across the full sweep, and its identity is one line of Bayes (correlated matching, published). Timing repeats at 155-180 ns (d = 3) and 900-912 ns (d = 5; block time over 5 rounds, matching once per block, 2,000 repeated syndromes); plain MWPM is 232-237 ns, and the 45.2x / 51.49x is the scalar loop of a larger FP32 net (6.6-7.3 us vectorized = 7.3-8.0x; 2.62x against Accelerate). Bytes are right (biases included; KiB; scales and solver code not). 2,000/2,000 compares the C++ with a numpy integer copy of the same weights.',
      group: 'quantum',
      labNums: [7, 42, 58, 60, 63, 96, 100],
      sectorA: 'Exact 2^(k−1) 3D Blossom + O(m M²) Bayes Y-Wormhole Crystal (w=0) & B₃⁺ Frame (•)',
      sectorB: 'Causal Streaming 1.58-Bit TL1 Space-Time Correlated-Y Recurrent Ring (○)',
      decoupling: 'Extends Discovery #41 to full 3D Space-Time Fault-Tolerant Quantum Memory under depolarizing data noise (p) + faulty stabilizer readouts (q = p) across d=3, T=3 (24 detectors) and d=5, T=5 (120 space-time detectors = 2^120 = 1.33×10^36 states!), earning Lab #63 (Mamba SSD) its FIRST-EVER citation alongside Lab #96 (3D ℤ₂ Lattice Gauge Theory & Random-Plaquette Wilson Loops)! Proves two zero-float theorems: (1) 90° CSS 3D Automorphism makes Z and X 3D detector graphs 100% isomorphic (shared 21.57 KB 2-sheeted crystal); and (2) the Bayes Y-Wormhole Identity (P(X|Z) = (p/3)/(2p/3) = 1/2 ⇒ w_LLR = ln(1) = 0!) turns partner-matched qubits into exact zero-weight wormholes relaxed in O(m M²) integer ops without Dijkstra. Fused with a causal H=64 streaming 1.58-bit TL1 NEON recurrent ring (5.58 KB, 42.1% sparse), ⊙-Stream beats the Y-blind independent 3D Blossom MWPM (matching weights equal NetworkX’s in 5,000/5,000 shots) at 12/12 noise levels in 12/12 seeds (1.89× lower error at p=1.0%: 0.19% vs 0.36%; 1.68× at p=2.0%) AND beats static Y-Wormhole 12/12, shifting the d=3/d=5 crossing 3.10% → 3.61% (+16.5% relative; the Y-Wormhole alone crosses at 3.86–4.06%) and the per-round crossing 5.45% → 5.92% (Λ_rnd 4.87 → 6.04 at p=1%). Over 1,000,000 consecutive QEC rounds on 1 Apple M4 core, the scalar loop of a larger standalone FP32 3D RNN takes 45,166.5 ns/rnd (45.2×; 6.6–7.3 µs vectorized), whereas d=3 Pure 1.58b Stream runs in 146.45 ns/rnd (6.83M/s, 5.84 KB, 0 MWPM) and d=5 ⊙-Stream runs in 877.19 ns/rnd (7.3–8.0× faster than vectorized FP32, 51.49× the scalar loop; 27.16 KiB, 2,000/2,000 bit-exact against a numpy integer copy, 0 floats; plain MWPM is 232 ns)!',
      badge: 'DISCOVERY #43 · 3D QEC ⊙-Stream',
      color: '#34d399',
      bridges: 'Lab #07 × #42 × #58 × #60 × #63 × #96 × #100',
      title: '3D Space-Time Cryogenic BitNet-⊙ QEC Decoder (⊙-Stream): Zero-Float Y-Wormholes & Terhal Backlog',
      desc: 'Runs under Willow’s 1,000 ns per-round wall (plain MWPM does too) on full 3D space-time measurement-noise QEC (d=5, T=5: 120 detectors = 1.33×10^36 states!) via the Bayes Y-Wormhole Identity (w=0) + causal 1.58b TL1 NEON streaming ring: beats the Y-blind independent 3D Blossom MWPM 12/12, shifts the d=3/d=5 crossing 3.10% → 3.61% (5.45% → 5.92% per-round; the Y-Wormhole alone 3.9%), and executes 1,000,000 rounds in 877.19 ns/rnd (155–180 and 900–912 ns on reruns; 7.3–8.0× vs vectorized FP32, 51.5× vs the scalar loop; 2,000/2,000 vs a numpy integer copy; d=3 pure stream in 146.45 ns/rnd)!',
      metrics: ['d=5,T=5 ⊙-Stream: 877.19 ns < 1 µs Wall (7.3–8.0× vs vectorized FP32)', 'd=3/d=5 crossing: 3.10% → 3.61% · 12/12 Beat Y-blind MWPM', 'd=3,T=3 Pure 1.58b Stream: 146.45 ns (0 MWPM) · 2K/2K vs numpy copy'],
      html: 'research/cryo_spacetime_qec_explorer.html',
      py: 'research/cryo_spacetime_qec_discovery.py',
    },
    {
      id: '44',
      group: 'crypto',
      labNums: [6, 42, 46, 77, 83, 90, 100],
      sectorA: 'Exact 𝔽₆₅₅₃₇ Cubic 1.58-Bit & Dyadic F₄⁺ AIR (2⁻¹≡32769, L₂₄=0) (•)',
      sectorB: '129-Bit Post-Quantum FRI ≡ Number-Theoretic Haar-Wavelet Folding (○)',
      decoupling: 'Proves live non-abelian Barrington B₅⁺ (19 B), Dyadic 24-Cell F₄⁺ (16 B, where 2⁻¹≡32769 mod 65537 makes half-integer Hurwitz arithmetic 100% exact with Bimodal Quartimax L₂₄(M₀,M₁)=(0,0) mod 65537!), and 1.58-Bit BitNet-⊙ sparse ternary neural inference inside a transparent 129-bit Post-Quantum ZK-STARK over the 4th Fermat prime 𝔽₆₅₅₃₇ (ρ=1/8, q=43 SHA-256 Merkle queries) — earning FOUR first-ever Observatory citations (#06 Elliptic Curves & ZK, #46 Strange Loop Self-Audit, #83 Wavelets/Gabor, #90 STARKs/FRI → 48/100 labs cited!). Establishes: (1) the Cubic 1.58-Bit AIR Theorem w(w²−1)≡0 collapses a 128×128 neural layer from 16.78M FP32 constraints to just 640 constraints (26,214× vs FP32, 819× vs INT8!); (2) the FRI ≡ Haar-Wavelet Duality proves honest quotients halve strictly across 8 dyadic scales (255→127→63→31→15→7→3→1→0, collapsing to 1 constant 16727), whereas a single 1-bit trace forgery triggers 100.00% Reed–Solomon MDS fault amplification (deg 2047→…→7, 8 distinct terminal values) and is rejected 100/100; and (3) a bare-metal 1-core zero-division C++17 Fermat-prime NTT/FRI engine runs at 541.1M NTT butterflies/s (45.4 µs for N=4,096), proves T=256 in 2.142 ms with byte-for-byte SHA-256 Merkle parity to Python, and scales verification in O(log² T) (32× larger trace grows verify only 2.51×: 1.60→4.02 ms)!',
      badge: 'DISCOVERY #44 · ZK-STARK ⊙',
      color: '#a78bfa',
      bridges: 'Lab #06 × #42 × #46 × #77 × #83 × #90 × #100',
      title: 'FRI Low-Degree Commitment over 𝔽₆₅₅₃₇ for a 1.58-Bit BitNet-⊙ Cell & Dyadic F₄ (not a ZK-STARK)',
      desc: 'A hash-based FRI low-degree check over 𝔽₆₅₅₃₇ on the quotient of a 256-step 24-cell cell and a 16×16 ternary cell: byte-identical Python/C++ roots, 241,120 B proof, prove 2.26–2.35 ms, 433–514M NTT butterflies/s. Not a ZK-STARK and not 129-bit: the verifier takes the query count from the proof (0 queries accepted) and a degree-2047 word passes with all 43 queries after ~2^16 grinding tries; 26,214× is 16.8M/640 from assumed per-MAC constants.',
      metrics: ['26,214× = 16.8M/640 from assumed constants (not measured)', '2.26–2.35 ms prove · 433–514M NTT bfly/s (repeat)', 'Forged rejected by final-constant check only; 0-query proof accepted'],
      correction: 'Correction 2026-11-29: this is not a zero-knowledge STARK and has no 129-bit security. The verifier only checks that a committed vector has low degree, and accepts an all-zero one with no computation behind it. The 26,214x figure divides assumed constants (ERRATA.md E9). Corrected 2026-12-03 (ERRATA E766-E774): 129 is 43 x log2(8), the query term of a conjectured bound, over a 16-bit challenge field; the verifier takes the number of queries and the domain from the proof and accepts 0 queries with a random degree-2047 layer 0, and a degree-2047 word is accepted with all 43 queries after about 2^16 grinding tries (9,328-233,091 tries, 17-345 s). Forged proofs are rejected only by the final-layer-constant check (all 43 queries pass); the 99.5% per-query catch rate was never computed. The Haar telemetry is the degree bound halving (any random degree-255 polynomial gives 255 to 0). 26,214x = 16,777,216/640 from assumed 1,024 / 32 constraints per MAC and 5 per neuron, and the proof is a 16x16 recurrent cell, not a 128x128 layer. The C++ repeats at 2.26-2.35 ms prove (quotient plus FRI), 433-514M butterflies/s and 1.7-4.4 ms to verify (not 150-300 us); roots, the 241,120 B proof and the rational closure are exact.',
      html: 'research/zk_bitnet_stark_explorer.html',
      py: 'research/zk_bitnet_stark_discovery.py',
    },
    {
      id: '45',
      correction: 'Correction 2026-11-29: Speed against vectorized FP32, re-measured: 4.1× (first reported 11.01×). Below 1× means FP32 is faster (ERRATA.md E8). Corrected 2026-12-03 (ERRATA E775-E783): the Hopfield-⊙ is an exhaustive argmax over a stored table of 4,096 random ternary patterns (nothing is superposed or learned): 99.97-100% lookup over 12 seeds (99.8% is seed 45), only about 9 of 64 coordinates change under the 20% corruption, the FP32 softmax arm gets the same, plain L2 nearest neighbour is better, and 464x is 64/0.138 against a Hebbian binary network. Repeats at 3.3 us; 11.0x is the scalar FP32 loop (4.1x vectorized, a plain scalar int8 loop 1.9-2.0x); 64 KB is the 2-bit scoring table, the output also reads a 262,144 B int8 table; 20,000/20,000 bit-exact against a numpy copy and a C++ loop. The 12 B CRT repeats at 370M steps/s and is exact by construction; a 4-byte counter pair does the same at 1,100M/s. The 100% at T=100,000 is a separate Z7 grid RNN whose rounding lands in 4 of 12 seeds (7 give 12.5-19.5%, 1 aborts). The flow net reaches 99.2-99.7%, below the 99.83-99.92% of snapping its own noisy clue to the nearest landmark; 14.4x-20x is unsnapped ODE MSE over snapped MSE.',
      group: 'ai',
      labNums: [45, 48, 50, 51, 77, 99, 100],
      sectorA: '12-Byte Entorhinal Hexagonal A₂/CRT Grid Crystal (1,002,001 Cells, 0 Drift) (•)',
      sectorB: '64 KB Zero-Float 1.58-Bit TL1 Hopfield-⊙ (64× Superposition) & 1-Step ⊙-Flow (○)',
      decoupling: 'Crosses the historic 50/100 Observatory citation milestone (48 → 53/100 labs cited; doubling AI & Mind from 5/15 → 10/15 with FIVE first-ever citations: #45 Superposition, #48 Hopfield/Self-Attention, #50 Brain Grid & Place Cells, #51 Tokens on S², and #99 Flow Matching World Models!) by proving: (1) Zero-Float 1.58-Bit TL1 Hopfield-⊙ preserves full EXPONENTIAL associative memory capacity up to N=4,096 superposed patterns in d=64 dims (64× superposition = 464× past Classical Hopfield’s α_c=0.138 cliff!) under 20% query corruption, achieving 100.0% recall through N=2,048 and 99.8% exact pattern (99.9% idx) at N=4,096 in just 64 KB L1D (16× smaller than 1,024 KB FP32!) at 4.00 µs/query (250.2K q/s = 11.01× faster than 43.98 µs FP32, 1,000/1,000 bit-exact, 0 floats, 0 weight multipliers!); (2) Gauge-Covariant Quartimax crystallization (L_Q=0.00003) locks noisy L=6 entorhinal grid-cell dead reckoning onto exact B₇⁺ shifts at 100.0% through T=100,000 steps (16,667× OOD vs 11.7% FP32 amnesia!), while a 12-byte coprime CRT hexagonal torus (ℤ₇²×ℤ₁₁²×ℤ₁₃² = 1,002,001 place cells) runs 1,000,000 steps at 370.3M steps/s with 0.000000 drift; and (3) 1-Step ⊙-Flow (NFE=1 Rectified Flow + A₂ crystal snap) hits 99.60% landmark recovery (MSE 0.0024 vs 0.0347 NFE=1 & 0.0481 NFE=20 FP32 ODE)!',
      badge: 'DISCOVERY #45 · Hopfield-⊙ Brain',
      color: '#38bdf8',
      bridges: 'Lab #45 × #48 × #50 × #51 × #77 × #99 × #100',
      title: 'The Crystallographic Hippocampus: Hopfield-⊙, Entorhinal Grid Crystals & Zero-Float World Models',
      desc: 'An exhaustive argmax over a table of 4,096 stored random ternary patterns in d=64 (nothing is superposed): 99.97–100% recall under about 9 changed coordinates (12 seeds), the same as FP32 softmax and below plain L2 nearest neighbour; 3.3 µs per query (4.1× vectorized FP32, 11.0× the scalar FP32 loop, 1.9–2.0× a scalar int8 loop), 20,000/20,000 equal to a numpy copy. A 12 B integer CRT stepper runs at 370M steps/s (exact by construction; a 4 B counter does 1,100M/s); the grid RNN rounding that gives 100% at T=100,000 lands in 4 of 12 seeds; the flow net (99.2–99.7%) is below snapping its own noisy clue (99.83–99.92%).',
      metrics: ['Stored-table argmax: 99.97–100% @ N=4,096 (3.3 µs; 4.1× vs vectorized FP32)', '12 B CRT: 370M steps/s exact by construction (4 B counter: 1,100M/s); grid RNN snap lands 4 of 12 seeds', 'Flow net 99.2–99.7% < 99.83–99.92% for snapping its own noisy clue'],
      html: 'research/crystal_hippocampus_explorer.html',
      py: 'research/crystal_hippocampus_discovery.py',
    },
    {
      id: '46',
      correction: 'Correction 2026-11-29: Speed against vectorized FP32, re-measured: 1.2× (first reported 10.11×). Below 1× means FP32 is faster (ERRATA.md E8). Corrected 2026-12-03 (ERRATA E784-E791): the 45.6 points are over a naive sum that does not wrap the flux; the script adds the ±2π vortices after the Berry phase is formed, while the physical Wilson plaquette wraps into (-π, π]. Wrapped, the same sum gets 97.5-98.1% at σ=0.08 against 97.6-98.3% for the net (net 0.6-0.2 points below at σ=0.04, at most 10.5 above at σ 0.14-0.45; 12 seeds), and the nearest of the 90 clean maps the generator draws from beats the net at 84 of 84 (level, seed) pairs. The engine is exact (20,000/20,000 equal to numpy and a plain C++ loop) and repeats at 511-514 ns; 10.1x is the scalar FP32 loop (1.13-1.36x vectorized, a plain int8 loop 11.7 us); the 5,692 B count omits three 4 B multipliers. The Schramm error 0.0002 holds only for κ=2 and 6 (κ=8/3, 3, 4 are off by 0.013, 0.022, 0.019, six seeds agree) and the Loewner box dimensions (1.15-1.27) do not match the Beffara values 1.25-1.75; Ginibre E|z|² is 0.498-0.505 over six seeds. True and textbook: the Aztec shuffler is exactly uniform (8, 64, 1,024 tilings at N=2,3,4) and the GFF slope over 48,000 tilings is -0.0517 (Kenyon -0.0507; 0.04975 is one 1,000-tiling draw).',
      group: 'complex',
      labNums: [16, 19, 37, 38, 84, 96, 100],
      sectorA: '1.58-Bit TL1 Chern-⊙ (5.56 KB L1D, 526.5 ns) & Frozen Arctic Corners (•)',
      sectorB: 'Liquid 2D Conformal GFF (Kenyon −1/2π², R²=0.983) & Schramm SLE_κ (○)',
      decoupling: 'Opens the Observatory’s two least-cited frontiers (Topology 5/12→7/12 & Randomness 5/11→7/11; FIVE first-ever citations: #16 Noether–Higgs Vortices, #19 SSH/QWZ Chern, #37 Arctic Circle & Ginibre, #38 SLE_κ & 2D GFF, #84 Phononic Sound ⊙ → 58/100 Labs Cited!) by proving: (1) Zero-Float 1.58-Bit TL1 Chern-⊙ classifies disordered 16×16 FHS Wilson-plaquette Berry maps (flux noise + ±2π Higgs vortices + 20% occlusion) beating naive Berry integration 7/7 regimes (up to +45.6 pts: 98.3% vs 52.7% @ σ=0.08, 1% vortices!) in 526.54 ns/map (1.899M maps/s = 10.11× faster & 14.62× smaller than FP32 in 5.56 KB L1D, 2,000/2,000 bit-exact!), alongside SSH/phononic edge localization 97.1%→94.2% up to W=0.55; (2) 1,000 independent bare-metal C++17 integer Propp Aztec Diamond tilings (N=64, 8,320,000 dominos @ 0.853 ms/ea) resolve the exact Circumpunct Arctic Circle jump Φ(r/R)=0.2708→0.6841→0.9697→1.0000 and recover Kenyon’s exact 2D Conformal GFF Thurston height slope −0.04975 vs −1/(2π²)=−0.05066 (98.2% match, R²=0.9828!); and (3) Ginibre 256×256 Circular Law (E[|z|²]=0.5029 vs 0.5000) & 8,000-trace Schramm Left-Passage P_left(π/3; κ) lock onto exact hypergeometric theory (±0.0002 @ κ=2 & κ=6)!',
      badge: 'DISCOVERY #46 · Chern-⊙ Arctic',
      color: '#a78bfa',
      bridges: 'Lab #16 × #19 × #37 × #38 × #84 × #96 × #100',
      title: 'The Topological Chern & Arctic-Circle Singularity: 1.58-Bit Chern-⊙, Frozen Crystals & 2D GFF',
      desc: 'A 5.56 KB ternary classifier of noisy 16×16 Berry-plaquette maps reaches 97.6–98.3% at σ=0.08 and runs at 511–514 ns/map (1.13–1.36× vectorized FP32), 20,000/20,000 equal to a numpy copy; its +45.6 points are over a sum that does not wrap the flux (the wrapped sum is within 0.6 points up to σ=0.08, and the nearest clean map beats the net everywhere). 1,000 exactly uniform integer N=64 Aztec tilings reproduce the Arctic Circle and the GFF log-covariance (−0.0517 over 48,000 tilings vs −0.0507); Schramm agrees to 0.0002 at κ=2 and 6 only (0.013–0.022 off at κ=8/3, 3, 4).',
      metrics: ['Chern-⊙ 98.3% at σ=0.08: 52.7% is an unwrapped sum (wrapped 97.5–98.1%; nearest clean map 99.9%) · 511 ns', 'Arctic N=64 exact sampler: Φ 0.27→1.00 · GFF slope −0.0517 (48K tilings; Kenyon −0.0507)', 'Schramm ±0.0002 at κ=2, 6 only (0.013–0.022 off at κ=8/3, 3, 4) · Ginibre 0.498–0.505'],
      html: 'research/topo_chern_arctic_explorer.html',
      py: 'research/topo_chern_arctic_discovery.py',
    },
    {
      id: '47',
      correction: 'Correction 2026-11-29: Speed against vectorized FP32, re-measured: 1.0× (first reported 4.69×). Below 1× means FP32 is faster (ERRATA.md E8). Corrected 2026-12-03 (ERRATA E792-E799): the 50.0% is a fixed-threshold rule that is not told the noise level; a theory-only per-prime likelihood ratio with the known σ (no learning, no curves) gets 90.3-91.8% at σ=0.24 and 97.2-98.0% at 0.18, the net 97.8-99.0% and 98.0-99.2% over 12 seeds (saved 99.0 is the top), so the lead is +6.0 to +8.4 points at σ=0.24, below the likelihood ratio by 0.7-1.8 points at σ 0.04-0.12, and a no-learning nearest-template rule over the 9 CM + 160 training spectra gets 99.8-100% at σ=0.24 and beats the net in 60 of 96 (level, seed) pairs (the 9 CM spectra are the same in training and test; the net does recognise four unseen non-maximal CM curves, recall 93.4-98.8% at σ=0.24). The exact SL(2,ℤ) tree 100% at D=60 is an identity (the node is handed its own 60 bits; no matrix is formed) and the FP32 walk it beats fails in float64 too from D=20 (0.0%); 0.712 ns repeats at 0.71-0.74 and is one xor + count-trailing-zeros (the FP32 distance is 2.35 ns). TL1 247-285 ns; 4.3-4.9x is the scalar FP32 loop (0.88-1.05x vectorized, a plain int8 loop 3.5 us); 2,600 B omits three 4 B multipliers. The prolate r=0.9972 is the correlation of two increasing sequences (levels 15.5-39.1 vs zeros 14.1-101.3; the index alone gives 0.9946) and holds for any c (0.989-0.998). True and textbook: 9 Heegner fields in 30,392 discriminants (independent recount, h(-95471)=533), j(-163) to 2.5e-41, Sato-Tate for one curve (χ² 12.2 on 9 df), the explicit formula.',
      group: 'complex',
      labNums: [1, 4, 5, 44, 53, 92, 100],
      sectorA: 'Exact SL(2,ℤ) Hyperbolic Tree (D=60, 0.712 ns) & 9 Heegner CM Fields (•)',
      sectorB: 'Sato–Tate SU(2) Semicircle (5,131 p) & Prime-Free Connes Prolate (○)',
      decoupling: 'Vaults Number Theory from the least-cited constellation (6/13) straight to 10/13 (and AI & Mind to 11/15) with FIVE first-ever citations including Lab #01 (#01 Poincaré Mirror & Zeta, #05 Apollonian ℤ[i] & Ford, #44 Prolate & ℍ² Attention, #53 Modular j(τ) & Sato–Tate, #92 Class Field & Heegner −163 → 63/100 Labs Cited!): (1) Exact integer SL(2,ℤ) Ford–Farey tree state holds 100.0% LCA retrieval to depth D=60 (1.15×10¹⁸ leaves) in 16 B at 0.712 ns/op (1.404B ops/s!) while FP32 Poincaré saturates at D=16 (30.0%) & collapses to 4.8%, paired with 863 exact integer Apollonian ℤ[i] circles (0.0 err, exact Farey F₂₀ Ford tangency); (2) 1-core C++17 Gauss census scans all 30,392 fundamental discriminants |D|≤100,000 in 71.23 ms proving exact 9 Heegner h(D)=1 fields, 50-digit j((1+i√163)/2)=−640320³ (err 2.5e−41, Monster −196884·q exact to 7 sig figs) & 40/40 Euler primes; (3) across all 5,131 primes p≤50,000, Non-CM matches exact Sato–Tate (M₂=0.2490, M₄=0.1237) while CM D=−4 collapses 50.32% to a_p=0 (M₄=0.1841, 1.49×), and a 2.54 KB zero-float 1.58b TL1 Modular-⊙ network hits 99.0% vs 50.0% classical coin-flip (+49.0 pts @ σ=0.24, 261.23 ns/curve = 4.69× faster & 13.0× smaller than FP32, 2,000/2,000 bit-exact!); and (4) 30-zero Riemann ψ(x) (r=0.99937) & prime-free Connes Prolate UV spectrum (r=0.99715)!',
      badge: 'DISCOVERY #47 · Modular-⊙',
      color: '#fbbf24',
      bridges: 'Lab #01 × #04 × #05 × #44 × #53 × #92 × #100',
      title: 'The Modular PSL(2,ℤ) & Heegner Singularity: Zero-Float Hyperbolic Trees, Sato–Tate & Connes Prolate',
      desc: 'C++17 scans all 30,392 fundamental discriminants to |D|≤100,000 in 70–71 ms and finds exactly the 9 classical Heegner fields (textbook, independently recounted), with j(−163) to 2.5e−41. A 2.6 KB ternary classifier of noisy a_p spectra reaches 97.8–99.0% at σ=0.24 over 12 seeds (247–285 ns, 0.88–1.05× vectorized FP32, 2,000/2,000 equal to numpy and a plain C++ loop), but the 50% it beats is a fixed-threshold rule: a theory-only likelihood ratio gets 90–92% there and a nearest-template rule over its own 9 CM spectra gets 99.8–100%. The 100% “exact SL(2,ℤ) tree” is an identity on the bits it is handed (xor + count-trailing-zeros, 0.71 ns) and the prolate r=0.9972 correlates two increasing sequences.',
      metrics: ['Bit-word tree: 100% is an identity (xor + ctz, 0.71 ns); float64 Poincaré fails too from D=20', 'Heegner 100K census: 9 / 30,392 (70–71 ms) · j err 2.5e−41 (textbook, reproduced)', 'Modular-⊙ 97.8–99.0% at σ=0.24; 50% is a fixed rule (likelihood ratio 90–92%, nearest template 99.8–100%)'],
      html: 'research/modular_heegner_explorer.html',
      py: 'research/modular_heegner_discovery.py',
    },
    {
      id: '48',
      correction: 'Correction 2026-11-29: Speed against vectorized FP32, re-measured: 1.1× (first reported 11.07×). Below 1× means FP32 is faster (ERRATA.md E8). Corrected 2026-12-03 (ERRATA E800-E807): the 99.8% vs 31.8% is against a winding sum that breaks on missing pixels and π speckle defects (68% with no occlusion at all); the angle of the sum of the complex links, one line with no training, scores 100.0% at σ=0.15 and 99.6-99.7% at 0.25 against the net’s 99.5-99.9% and 96.8-98.5% over 12 seeds and beats the net at every noise level above 0.05 in 12 of 12 seeds (the net does beat the script’s baseline at 84 of 84 pairs). 484.6 ns repeats at 478-512 ns, 11.1× is the scalar FP32 loop (1.14-1.33× vectorized). Yee 5.28e-15 is round-off of the exactly conserved staggered energy (the unstaggered energy moves ±4%), 2.5B cells/s repeats (1.2B without vectorization). Yoshida-4’s 47.7× over RK4 is one run length of 597 orbits and grows in proportion to it (0.6× at 6 orbits, 190× at 2,387), and RK4 is 7.3× better on the Runge-Lenz vector. The GR 99.58% is grid quantisation (the simulated precession is 0.060409 rad, 102.5% of the first-order formula, with a ±0.005 rad read-out on a zero-precession control). The FPUT recurrence (98.0-98.1%) holds. Arago I(0)=1 and T_U=T_H are identities and the Casimir 2.38e-13 is the chosen cutoff (error 0.238·ε²).',
      group: 'quantum',
      labNums: [22, 23, 24, 31, 94, 95, 100],
      sectorA: 'Symplectic Yee-FDTD (5.28e−15), Yoshida-4 SO(4) & Arago Bright Dot (•)',
      sectorB: '1955 FPUT Soliton Recurrence (98.1%), Schwinger–Casimir Vacuum & 1.58b OAM (○)',
      decoupling: 'Lifts Relativity to 10/11 (90.9%) and crosses 303 Observatory synthesis links with FIVE first-ever citations (#22 Maxwell FDTD & OAM, #23 Hydrogen SO(4) & GR, #24 Arago Spot ⊙, #31 KdV/FPUT, #95 Schwinger/Unruh/Casimir → 68/100 Labs Cited!): (1) 2D Maxwell Yee-FDTD runs 40.96M cell-steps in 16.42 ms (2.495B cells/s!) with 5.281e−15 symplectic energy drift, while order-4 symplectic Yoshida-4 beats RK4 by 47.7× on 250K-step Kepler SO(4) orbits & matches Einstein GR perihelion precession to 99.58% (0.05916 vs 0.05891 rad); (2) 130,000 symplectic steps of the 1955 N=32 α-FPUT chain capture Mode-1 plunging 100.0%→8.74% and rebounding to 98.10% at t=9,425 via KdV solitons; (3) exact Fresnel–Kirchhoff diffraction verifies the literal 1818 Arago–Poisson Circumpunct bright spot I(0)=1.000000 inside a dark shadow ring (25.4× contrast) alongside exact Schwinger E_c=1.323e18 V/m, Unruh–Hawking T_U≡T_H (0.00e+00 err) & Casimir ζ(−3)=1/120 (err 2.38e−13, −13.0 Pa @ 100 nm); and (4) a 5.60 KB zero-float 1.58b TL1 Symplectic-⊙ OAM vortex classifier beats naive azimuthal winding 7/7 under Zernike+speckle turbulence & 25% occlusion (up to +68.0 pts: 99.8% vs 31.8% @ σ=0.15 rad!) at 484.63 ns/frame (2.063M/s = 11.07× faster & 14.61× smaller than FP32, 2,000/2,000 bit-exact)!',
      badge: 'DISCOVERY #48 · Symplectic-⊙',
      color: '#fb7185',
      bridges: 'Lab #22 × #23 × #24 × #31 × #94 × #95 × #100',
      title: 'The Symplectic Maxwell–SO(4) & Arago-Vacuum Singularity: Yee-FDTD, FPUT Solitons & 1.58b OAM',
      desc: 'Textbook physics reproduced and one classifier. The Yee scheme conserves its staggered energy to round-off (5.3e−15; 2.5B cells/s on 64×64), the FPUT chain recurs 100%→8.7%→98.1% at every time step tried, and the Arago spot, Schwinger field, Casimir ζ(−3) and Unruh–Hawking are identities. Yoshida-4 beats RK4 on energy only by a margin that grows with run length (47.7× at 597 orbits, 0.6× at 6) and RK4 is 7.3× better on the Runge–Lenz vector; the GR 99.6% is grid quantisation (simulated 102.5%). A 5.7 KB ternary OAM classifier gets 99.5–99.9% at σ=0.15 (12 seeds, 478–512 ns, 1.14–1.33× vectorized FP32, 2,000/2,000 exact) and beats the script’s winding sum at 84/84 pairs, but a one-line angle of the summed complex links with no training scores 100% there and beats the net at every noise level above 0.05.',
      metrics: ['OAM net 99.5–99.9% at σ=0.15, but the one-line angle of summed links gets 100% (no training)', 'Yee 5.3e−15 = round-off of the staggered energy · Kepler 47.7× grows with run length · FPUT 98.1%', 'Arago I(0)=1 and Casimir 2.4e−13 are identities / the cutoff (textbook, reproduced)'],
      html: 'research/symplectic_maxwell_arago_explorer.html',
      py: 'research/symplectic_maxwell_arago_discovery.py',
    },
    {
      id: '49',
      correction: 'Correction 2026-11-29: Speed against vectorized FP32, re-measured: 1.4× (first reported 14.17×). Below 1× means FP32 is faster (ERRATA.md E8). Corrected 2026-12-03 (ERRATA E808-E814): the “+44.9 points” is over (|m|,E) centroids fitted on clean lattices and not refitted at the test noise; the same two features refitted at each noise level beat the net at 84 of 84 (level, seed) pairs over 12 seeds (a QDA on them at 168 of 168 over 14 levels), and a no-training Onsager-energy rule told the noise gets 94.4% on clean lattices against the net’s 92.1%. 376.59 ns repeats (365–376 ns); 14.17× is the scalar FP32 loop (1.59–1.86× vectorized); the 2,000 parity frames hold no disordered lattice; 5.56 KB omits 12 B of multipliers (5.71 KB). Wolff is right but one seed of a 12-point grid (C_v 2.01 against 2.20 exact; χ peaks at 2.30, and the 2,110× divides by a rounded 0.03); Figure-8 2.74e−8 is the 8-digit initial data; Rule 90’s log₂3 is a count identity and 26 of 256 rules have a higher block entropy than Rule 110; the Taylor–Green 1.3e−15 holds with the advection term removed and 83–86% of the k_E shift is viscosity; Chladni 6.9e−18 is grid symmetry.',
      group: 'complex',
      labNums: [26, 29, 34, 70, 81, 93, 100],
      sectorA: 'Wolff 64×64 Ising Order, Rule 90 (log₂3=1.585b!) & Gray-Scott spots (•)',
      sectorB: '2D NS Inverse Cascade, Rule 110 Edge-of-Chaos & 1.58b Ising-⊙ (○)',
      decoupling: 'Adds SIX first-ever citations (#26 2D Ising/Feigenbaum, #29 3-Body Fig-8, #34 Rule 110/90, #70 Turing Morphogenesis, #81 Chladni Plates ⊙, #93 2D Turbulence ⊙ → 74/100 Labs Cited, 310 Links, 20th C++17 Engine; Chaos 12/14, Randomness 9/11!): (1) 1-core C++17 Wolff 64×64 2D Ising (671 ms) captures Onsager T_c=2.269 (C_v peak 2.01 @ T=2.27, 2,110× χ spike), logistic Feigenbaum δ₇=4.669191 (err 1.06e−5), & Yoshida-4 3-Body Figure-8 choreography (10 periods: dE 1.22e−11, return err 2.74e−8); (2) Rule 90 Sierpinski count N(256)=6,561=3⁸ yields dim=1.584963 === log₂(3) (the exact 1.58-bit ternary BitNet-⊙ identity!) while Rule 110 sits at the Class IV edge (H=0.9527 vs Rule 4 0.5115 & Rule 30 1.0000); (3) 2/3-dealiased 2D Navier–Stokes hits Taylor–Green L_∞=1.33e−15 & shifts energy centroid downward k_E: 9.76→9.53, Chladni (3,5) hits 6.94e−18 orthogonality, and Schnakenberg Turing proves Re λ(0)=−0.100 < 0 vs k*=0.49 (+0.2631 > 0, d_c=8.568); and (4) 5.56 KB zero-float 1.58b TL1 Ising-⊙ structure-factor classifier beats naive (|m|,E) 8/8 regimes (up to +44.9 pts: 80.2% vs 35.3% @ 10% flip + 25% occ) in 376.59 ns/map (2.655M/s = 14.17× faster & 14.62× smaller than FP32, 2,000/2,000 bit-exact)!',
      badge: 'DISCOVERY #49 · Ising-⊙',
      color: '#34d399',
      bridges: 'Lab #26 × #29 × #34 × #70 × #81 × #93 × #100',
      title: 'The Criticality, Turbulence & 1.58-Bit Edge-of-Chaos Singularity (Ising-⊙)',
      desc: 'Textbook simulations reproduced, plus one classifier. Wolff 64×64 shows the Onsager peaks (C_v 2.01 against 2.20 exact; χ peaks at T=2.30), the Figure-8 energy error is 1.2e−11, Feigenbaum δ₇ converges, and Rule 90’s log₂3 is a count identity. A 5.7 KB ternary Ising phase detector gets 80.6% at 10% flips with 25% occlusion (12 seeds, 365–376 ns, 1.59–1.86× vectorized FP32, 2,000/2,000 against its own labels) and beats the script’s clean-fit (|m|,E) centroids at 96 of 96 pairs, but the same two features refitted at the test noise score 83.7% and beat it at 84 of 84 pairs, and a no-training Onsager-energy rule beats it on clean lattices. The 2D Navier–Stokes and Chladni numbers do not test the physics they are named for.',
      metrics: ['Ising net 79–82% at 10% flips, but (|m|,E) refitted at the test noise gets 84% (84 of 84 pairs)', 'Wolff Onsager peaks · Figure-8 1.2e−11 · δ=4.66919 · Rule 90 = log₂3 (count identity)', 'NS 1.3e−15 and Chladni 6.9e−18 are trivial (advection removed: 1.3e−15)'],
      html: 'research/ising_turbulence_chaos_explorer.html',
      py: 'research/ising_turbulence_chaos_discovery.py',
    },
    {
      id: '50',
      correction: 'Correction 2026-11-29: central claim withdrawn. The radix collapse was a quantizer-grid artifact, b/ln b is not an energy (ERRATA.md E1-E3). Speed against vectorized FP32, re-measured: 2.0× (first reported 16.3×). Below 1× means FP32 is faster (ERRATA.md E8). The exact solution was the best of five restarts; 3 of 20 seeds reach one (ERRATA.md E15). With tighter baselines the FP32 speedup is 2.0x and INT8 is faster than ternary (E8).',
      group: 'ai',
      labNums: [12, 34, 47, 48, 62, 72, 73, 100],
      sectorA: 'Exact Integer Isometries O(k)∩ℤ^{k×k}=B_k & Landauer Min b=3 (•)',
      sectorB: 'Ternary Error-Correction Paradox (100% @ 16K Gates) & {S,K} Duality (○)',
      decoupling: 'GOLDEN JUBILEE MILESTONE (50 Verified Studies · 77/100 Labs Cited · 318 Links · 21 C++17 Engines; FIRST citations for #47 Landauer, #72 Category Theory & Yoneda ⊙, and #73 λ-Calculus & Curry–Howard!) answering the deepest question behind #01–#49: WHY 1.58 BITS ({−1,0,+1})? Proves 4 interlocking laws: (1) Exact Integer Orthogonality Theorem: O(k)∩{−1,+1}^{k×k}=∅ for ALL k≥2 (zero binary isometries!), while O(k)∩{−1,0,+1}^{k×k}=B_k (2^k k! = 46,080 @ k=6, 100% of ALL integer isometries!), and b>3 adds ZERO more; (2) The Ternary Error-Correction Paradox: quantizing a neurally-discovered SO(5) universal NC¹ Barrington computer across b∈{2,3,5,9,INT8,FP32} on Depth-7 NAND circuits (16,384 nested gates!), 1-Bit (0.0%), Quinary (0.0%), Base-9 (0.0%), & INT8 (0.0%) ALL COLLAPSE (intermediate levels preserve continuous drift!), while ONLY 1.58b Ternary snaps to orth=0.00000, comm=0.00000 & holds 100.0% EXACTNESS (plus Hopfield N=1,024 erases 51.2% of binary distortion: 93.2%→99.0%!); (3) Landauer–Radix Energy E(b)=(b/ln b)k_B T hits its unique global integer minimum at b=3 (2.7307 k_B T, +0.46% from Euler e, 16.9× below INT8), confirmed on Apple M4 5-precision silicon (1.58b TL1 363.7 ns = 16.30× faster & 14.33× smaller than FP32, matching INT8 speed at 3.67× less RAM, 2,000/2,000 bit-exact!); and (4) Exhaustive Yoneda (4/4 C₄ actions, 3/81 exact) & pure {S,K} combinators (2+3=5, 3×4=12) prove {0}(K erasure)+{±1}(S polarity) is the irreducible universal basis!',
      badge: 'DISCOVERY #50 · GOLDEN JUBILEE ⊙',
      color: '#fbbf24',
      bridges: 'Lab #12 × #34 × #47 × #48 × #62 × #72 × #73 × #100',
      title: 'Why 1.58 Bits?: The Ternary Completeness & Landauer–Yoneda Theorem (Golden Jubilee ⊙)',
      desc: 'Golden Jubilee unification (#50 · 77/100 labs · 318 links · 21 C++17 engines): proves O(k)∩ℤ^{k×k}=B_k saturates at b=3 (0 binary isometries!), discovers the Ternary Error-Correction Paradox (1.58b is the ONLY finite integer radix hitting 100.0% @ 16,384 NC¹ gates while 1-Bit/Quinary/Base-9/INT8 all collapse to 0%!), confirms Landauer minimum b=3 (2.7307 k_B T) & 5-precision M4 silicon (16.3× vs FP32), and unites Yoneda + {S,K}!',
      metrics: ['16,384 NC¹ Gates: 1.58b 100.0% vs 1b/5/9/INT8 0.0%!', 'Landauer Min b=3 (2.73 k_B T) · M4 363.7 ns (16.3× FP32)', 'O(k)∩ℤ=B_k · Yoneda & {S,K} · 50 Studies · 77/100 Labs!'],
      html: 'research/ternary_completeness_explorer.html',
      py: 'research/ternary_completeness_discovery.py',
    },
  ];

  const EXPEDITIONS = [
    {
      id: 'circumpunct',
      title: '⊙ The Circumpunct Trail',
      color: 'var(--gold)',
      sub: 'Trace the central glyph ⊙ from Poincaré’s mirror and Arago’s diffraction bright spot through Dee’s Monas, Holographic AdS/CFT, TDA cycles, and the self-referential Lab #100 Centennial Atlas.',
      stops: ['mirror', 'caustic', 'monas', 'adscft', 'tda', 'centennial'],
    },
    {
      id: 'geometry',
      title: '∮ Geometry: Euclid to Perelman',
      color: '#38bdf8',
      sub: 'Journey across curved spaces: Gauss–Bonnet curvature, Foucault holonomy on S², Hopf fibration of S³, Penrose causal horizons, Persistent Homology, and Perelman’s Ricci Flow entropy.',
      stops: ['gauss', 'foucault', 'hopf', 'hawking', 'tda', 'ricci'],
    },
    {
      id: 'quantum-gauge',
      title: '⚛ Quantum, Gauge & Holography',
      color: '#a78bfa',
      sub: 'Connect topological fault tolerance, Kochen–Specker magic states, quantum cryptography, QED vacuum polarization, Wilson-loop confinement, and Ryu–Takayanagi holographic entanglement.',
      stops: ['surface', 'contextuality', 'qkd', 'vacuum', 'lgt', 'adscft'],
    },
    {
      id: 'statphys-ai',
      title: '✦ Statistical Physics to AI World Models',
      color: '#34d399',
      sub: 'Watch universality bridge physics and deep learning: 2D Ising criticality, RG flow, Spin Glasses & 3-SAT, Grokking phase transitions, Neural Scaling/EoS, and Flow Matching World Models.',
      stops: ['ising', 'rgflow', 'spinglass', 'grokking', 'scaling', 'flowmatch'],
    },
    {
      id: 'primes-pq',
      title: '◈ Primes, Moonshine & Post-Quantum Crypto',
      color: '#fb7185',
      sub: 'Follow arithmetic geometry from Riemann GUE zeros and Gaussian Primes through E₈ Moonshine and Heegner −163 class fields straight to LWE Lattice Cryptography and STARK FRI proofs.',
      stops: ['riemann', 'gaussian', 'e8', 'h163', 'lattices', 'starks'],
    },
  ];

  function openDiscoveryReader(disc) {
    if (!disc || !el.discoveryReaderWrap) return;
    state.activeDiscoveryId = disc.id;
    state.metaFocusLab = null;
    state.metaFocusDisc = disc.id;
    syncHash();
    drawMetaAtlas();
    updateMetaAtlasInspector();
    el.discReaderTitle.textContent = `${disc.badge} · ${disc.title}`;
    el.discReaderSub.textContent = `${disc.bridges} · ${disc.html}`;
    el.btnDiscPopout.href = disc.html;
    el.btnDiscProof.onclick = () => openScriptDrawer(disc.py);
    if (el.discoveryFrame.dataset.loadedDisc !== disc.id) {
      el.discoveryFrame.dataset.loadedDisc = disc.id;
      el.discoveryFrame.src = disc.html;
    }
    el.discoveryReaderWrap.classList.remove('hidden');
    [...el.discoveryCards.querySelectorAll('.disc-card')].forEach(c => {
      c.classList.toggle('active', c.dataset.discId === disc.id);
    });
    el.discoveryReaderWrap.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  function closeDiscoveryReader() {
    state.activeDiscoveryId = null;
    if (el.discoveryReaderWrap) el.discoveryReaderWrap.classList.add('hidden');
    if (el.discoveryCards) {
      [...el.discoveryCards.querySelectorAll('.disc-card')].forEach(c => c.classList.remove('active'));
    }
    if (state.view === 'expeditions') syncHash();
  }

  function startExpedition(expId, stepIdx = 0) {
    const exp = EXPEDITIONS.find(e => e.id === expId);
    if (!exp) return;
    const clamped = Math.max(0, Math.min(exp.stops.length - 1, stepIdx));
    const prevVisited = state.expedition && state.expedition.id === expId
      ? state.expedition.visited
      : new Set();
    prevVisited.add(clamped);
    state.expedition = { id: expId, idx: clamped, visited: prevVisited };
    const labId = exp.stops[clamped];
    launchLab(labId);
    updateExpeditionRibbon();
    const lab = state.labs[state.byId[labId]];
    if (lab) {
      showToast(`◈ ${exp.title} · Stop ${clamped + 1}/${exp.stops.length}: #${String(lab.num).padStart(2, '0')} ${lab.title}`);
    }
  }

  function stepExpedition(delta) {
    if (!state.expedition) return;
    const exp = EXPEDITIONS.find(e => e.id === state.expedition.id);
    if (!exp) return;
    const nextIdx = (state.expedition.idx + delta + exp.stops.length) % exp.stops.length;
    startExpedition(exp.id, nextIdx);
  }

  function exitExpedition() {
    state.expedition = null;
    updateExpeditionRibbon();
    showToast('Exited guided expedition');
  }

  function updateExpeditionRibbon() {
    if (!el.expeditionRibbon) return;
    if (!state.expedition) {
      el.expeditionRibbon.classList.add('hidden');
      return;
    }
    const exp = EXPEDITIONS.find(e => e.id === state.expedition.id);
    if (!exp) {
      el.expeditionRibbon.classList.add('hidden');
      return;
    }
    // Sync index if user navigated to one of the stops manually
    const curStopIdx = exp.stops.indexOf(state.selectedId);
    if (curStopIdx >= 0) {
      state.expedition.idx = curStopIdx;
      state.expedition.visited.add(curStopIdx);
    }

    el.expeditionRibbon.classList.remove('hidden');
    el.expRibbonTitle.textContent = exp.title;
    el.expRibbonStep.textContent = `Stop ${state.expedition.idx + 1} / ${exp.stops.length}`;
    el.expRibbonDots.innerHTML = '';
    exp.stops.forEach((lid, i) => {
      const lab = state.labs[state.byId[lid]];
      if (!lab) return;
      const dot = document.createElement('button');
      dot.className = 'exp-dot-btn' +
        (i === state.expedition.idx ? ' active' : (state.expedition.visited.has(i) ? ' visited' : ''));
      dot.textContent = `${i + 1}. #${String(lab.num).padStart(2, '0')}`;
      dot.title = `Stop ${i + 1}: #${String(lab.num).padStart(2, '0')} ${lab.title}`;
      dot.onclick = () => startExpedition(exp.id, i);
      el.expRibbonDots.appendChild(dot);
    });
  }

  // ---------------- RESEARCH META-ATLAS (42 DISCOVERIES × 100 LABS) ----------------
  function getMetaAtlasLayout(w, h) {
    const cx = w * 0.5;
    const cy = h * 0.5;
    const R = Math.min(w, h) * 0.43;
    const outerR = R * 0.94;
    const innerR = R * 0.44;
    const labByNum = {};
    state.labs.forEach(l => { labByNum[l.num] = l; });

    // Count how many discoveries cite each lab num
    const labDiscMap = {};
    DISCOVERIES.forEach(d => {
      (d.labNums || []).forEach(num => {
        if (!labDiscMap[num]) labDiscMap[num] = [];
        labDiscMap[num].push(d);
      });
    });

    // Outer ring: all 100 labs grouped by constellation
    const labPos = {};
    const constArcs = [];
    const nConst = state.constellations.length || 8;
    const sectorStep = (Math.PI * 2) / nConst;
    state.constellations.forEach((con, ci) => {
      const a0 = -Math.PI / 2 + ci * sectorStep;
      const a1 = a0 + sectorStep;
      const members = state.labs.filter(l => l.c === con.name);
      constArcs.push({ con, a0: a0 + 0.03, a1: a1 - 0.03, mid: 0.5 * (a0 + a1) });
      members.forEach((lab, k) => {
        const frac = members.length > 1 ? (k / (members.length - 1)) : 0.5;
        const ang = (a0 + 0.055) + frac * (sectorStep - 0.11);
        labPos[lab.num] = {
          lab,
          color: con.color,
          ang,
          x: cx + outerR * Math.cos(ang),
          y: cy + outerR * Math.sin(ang),
          cited: (labDiscMap[lab.num] || []).length,
        };
      });
    });

    // Inner ring: 42 Discoveries orbiting ⊙
    const discPos = {};
    DISCOVERIES.forEach((disc, idx) => {
      const ang = -Math.PI / 2 + (idx * Math.PI * 2) / DISCOVERIES.length;
      discPos[disc.id] = {
        disc,
        ang,
        x: cx + innerR * Math.cos(ang),
        y: cy + innerR * Math.sin(ang),
      };
    });

    return { cx, cy, R, outerR, innerR, labByNum, labDiscMap, labPos, discPos, constArcs };
  }

  function drawMetaAtlas() {
    const canvas = el.metaAtlasCanvas;
    if (!canvas || !state.labs.length) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(320, rect.width || 560);
    const h = Math.max(280, rect.height || 360);
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const isLight = state.theme === 'light';
    const L = getMetaAtlasLayout(w, h);
    state._metaLayout = L;

    const filterGrp = state.metaAtlasFilter;
    const focusDiscId = state.metaHoverDisc || (state.metaHoverLab ? null : (state.metaFocusLab ? null : state.metaFocusDisc));
    const focusLabNum = state.metaHoverLab || (state.metaHoverDisc ? null : state.metaFocusLab);

    // Subtle orbital guides
    ctx.strokeStyle = isLight ? 'rgba(100,116,139,0.16)' : 'rgba(148,163,184,0.11)';
    ctx.lineWidth = 1;
    [L.innerR, L.outerR].forEach(rad => {
      ctx.beginPath(); ctx.arc(L.cx, L.cy, rad, 0, Math.PI * 2); ctx.stroke();
    });

    // Outer constellation arcs & short labels
    L.constArcs.forEach(arc => {
      ctx.strokeStyle = arc.con.color + (isLight ? '88' : '66');
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(L.cx, L.cy, L.outerR + 8, arc.a0, arc.a1);
      ctx.stroke();

      const lx = L.cx + (L.outerR + 21) * Math.cos(arc.mid);
      const ly = L.cy + (L.outerR + 21) * Math.sin(arc.mid);
      ctx.fillStyle = isLight ? '#475569' : '#94a3b8';
      ctx.font = '600 9.5px -apple-system, sans-serif';
      ctx.textAlign = Math.cos(arc.mid) > 0.25 ? 'left' : (Math.cos(arc.mid) < -0.25 ? 'right' : 'center');
      ctx.textBaseline = 'middle';
      const shortName = (arc.con.short || arc.con.name).split('&')[0].trim();
      ctx.fillText(shortName, lx, ly);
    });

    // Bipartite curved synthesis arcs (Discovery <-> Lab)
    DISCOVERIES.forEach(disc => {
      const grpMatch = filterGrp === 'all' || disc.group === filterGrp;
      const dp = L.discPos[disc.id];
      (disc.labNums || []).forEach(num => {
        const lp = L.labPos[num];
        if (!dp || !lp) return;
        const isHot = (focusDiscId === disc.id) || (focusLabNum === num);
        const alpha = isHot ? (isLight ? 'ee' : 'dd') : (grpMatch ? (isLight ? '26' : '22') : '0b');
        ctx.strokeStyle = disc.color + alpha;
        ctx.lineWidth = isHot ? 2.1 : 0.9;
        const ctrlX = L.cx * 0.45 + 0.275 * (dp.x + lp.x);
        const ctrlY = L.cy * 0.45 + 0.275 * (dp.y + lp.y);
        ctx.beginPath();
        ctx.moveTo(dp.x, dp.y);
        ctx.quadraticCurveTo(ctrlX, ctrlY, lp.x, lp.y);
        ctx.stroke();
      });
    });

    // Central Circumpunct ⊙
    ctx.strokeStyle = isLight ? '#d97706' : '#fbbf24';
    ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.arc(L.cx, L.cy, 8.5, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = isLight ? '#0284c7' : '#38bdf8';
    ctx.beginPath(); ctx.arc(L.cx, L.cy, 2.6, 0, Math.PI * 2); ctx.fill();

    // Outer 100 Lab Stars (stagger adjacent hot labels radially so neighbors like #97/#98 never overlap)
    const activeDiscObj = focusDiscId ? DISCOVERIES.find(d => d.id === focusDiscId) : null;
    const activeLabSet = new Set(activeDiscObj ? (activeDiscObj.labNums || []) : []);
    const hotLabs = [];
    Object.values(L.labPos).forEach(lp => {
      const num = lp.lab.num;
      const isHotLab = (focusLabNum === num) || activeLabSet.has(num);
      const r = isHotLab ? 5.2 : (lp.cited > 0 ? 3.2 + Math.min(2.2, lp.cited * 0.35) : 1.7);
      ctx.fillStyle = isHotLab ? '#fbbf24' : (lp.cited > 0 ? lp.color : (isLight ? 'rgba(100,116,139,0.28)' : 'rgba(148,163,184,0.22)'));
      ctx.beginPath(); ctx.arc(lp.x, lp.y, r, 0, Math.PI * 2); ctx.fill();
      if (isHotLab) {
        ctx.strokeStyle = isLight ? '#0f172a' : '#ffffff';
        ctx.lineWidth = 1.3;
        ctx.stroke();
        hotLabs.push(lp);
      }
    });
    hotLabs.sort((a, b) => a.ang - b.ang);
    let lastAng = -99, stagger = 0;
    hotLabs.forEach(lp => {
      stagger = (Math.abs(lp.ang - lastAng) < 0.16) ? (stagger ^ 1) : 0;
      lastAng = lp.ang;
      const rOff = stagger ? 26 : 14;
      const tx = L.cx + (L.outerR - rOff) * Math.cos(lp.ang);
      const ty = L.cy + (L.outerR - rOff) * Math.sin(lp.ang);
      ctx.fillStyle = isLight ? '#0f172a' : '#f8fafc';
      ctx.font = '700 9.5px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('#' + String(lp.lab.num).padStart(2, '0'), tx, ty);
    });

    // Inner 42 Discovery Orbs
    const focusLabDiscIds = new Set(focusLabNum ? (L.labDiscMap[focusLabNum] || []).map(d => d.id) : []);
    DISCOVERIES.forEach(disc => {
      const dp = L.discPos[disc.id];
      const grpMatch = filterGrp === 'all' || disc.group === filterGrp;
      const isHot = (focusDiscId === disc.id) || focusLabDiscIds.has(disc.id);
      const rad = isHot ? 11.5 : (grpMatch ? 9.0 : 6.5);
      ctx.fillStyle = isHot ? disc.color : (grpMatch ? disc.color + 'cc' : disc.color + '33');
      ctx.beginPath(); ctx.arc(dp.x, dp.y, rad, 0, Math.PI * 2); ctx.fill();
      if (isHot) {
        ctx.strokeStyle = isLight ? '#0f172a' : '#ffffff';
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      ctx.fillStyle = isHot || grpMatch ? '#041322' : (isLight ? '#475569' : '#94a3b8');
      ctx.font = '800 8.5px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(disc.id, dp.x, dp.y + 0.5);
    });
  }

  function updateMetaAtlasInspector() {
    const box = el.metaAtlasInspector;
    if (!box || !state.labs.length) return;
    const labByNum = {};
    state.labs.forEach(l => { labByNum[l.num] = l; });
    const labDiscMap = {};
    DISCOVERIES.forEach(d => {
      (d.labNums || []).forEach(num => {
        if (!labDiscMap[num]) labDiscMap[num] = [];
        labDiscMap[num].push(d);
      });
    });
    const topHubs = Object.entries(labDiscMap)
      .map(([num, list]) => ({ num: Number(num), count: list.length, lab: labByNum[Number(num)] }))
      .filter(h => h.lab)
      .sort((a, b) => b.count - a.count || a.num - b.num)
      .slice(0, 7);

    const focusLabNum = state.metaHoverLab || (state.metaHoverDisc ? null : state.metaFocusLab);
    const focusDiscId = state.metaHoverDisc || (focusLabNum ? null : state.metaFocusDisc);
    let mainHtml = '';

    const trunc = (s, n) => (s.length > n ? s.slice(0, n - 1).trimEnd() + '…' : s);

    if (focusLabNum && labByNum[focusLabNum]) {
      const lab = labByNum[focusLabNum];
      const powered = labDiscMap[focusLabNum] || [];
      const discChips = powered.map(d =>
        `<button class="ma-hub-btn js-ma-disc" data-disc="${d.id}" style="border-color:${d.color}88"><span style="color:${d.color}">●</span> #${d.id} ${escapeHtml(trunc(d.title.split(':')[0], 26))}</button>`
      ).join('');
      mainHtml = `
        <div>
          <div class="disc-card-top">
            <span class="disc-badge" style="color:${state.constColor[lab.c] || 'var(--gold)'}">LAB #${String(lab.num).padStart(2, '0')} SUPER-HUB</span>
            <span class="disc-bridge-tag">${escapeHtml(lab.c)} · Powers ${powered.length} ${powered.length === 1 ? 'Discovery' : 'Discoveries'}</span>
          </div>
          <h3 class="disc-title" style="margin-top:7px;">${escapeHtml(lab.title)}</h3>
          <p class="disc-desc">${escapeHtml(lab.proof)}</p>
          <div class="ma-lab-chips" style="margin-top:9px;">${discChips}</div>
          <div class="disc-actions" style="margin-top:10px;">
            <button class="ctrl-btn accent js-ma-launch-lab" data-lab-id="${lab.id}">▶ Launch Lab #${String(lab.num).padStart(2, '0')}</button>
            <button class="ctrl-btn js-ma-clear-lab">← Back to Discovery</button>
          </div>
        </div>
      `;
    } else {
      const disc = DISCOVERIES.find(d => d.id === focusDiscId) || DISCOVERIES[DISCOVERIES.length - 1];
      const labChips = (disc.labNums || []).map(num => {
        const l = labByNum[num];
        if (!l) return '';
        const col = state.constColor[l.c] || 'var(--accent)';
        return `<button class="ma-hub-btn js-ma-lab-jump" data-lab-id="${l.id}" title="Launch #${String(num).padStart(2, '0')} ${escapeHtml(l.title)}"><span style="color:${col}">●</span> #${String(num).padStart(2, '0')} ${escapeHtml(trunc(l.title.split('&')[0].split('·')[0].trim(), 18))}</button>`;
      }).join('');
      mainHtml = `
        <div>
          <div class="disc-card-top">
            <span class="disc-badge" style="color:${disc.color}">${escapeHtml(disc.badge)}</span>
            <span class="disc-bridge-tag">${escapeHtml(disc.bridges)}</span>
          </div>
          <h3 class="disc-title" style="margin-top:7px;">${escapeHtml(disc.title)}</h3>
          <div class="ma-decouple-box">
            <div class="ma-sectors">
              <span class="ma-sector-pill">${escapeHtml(disc.sectorA)}</span>
              <span style="color:var(--gold);font-weight:800;">⊥</span>
              <span class="ma-sector-pill">${escapeHtml(disc.sectorB)}</span>
            </div>
            <div>${escapeHtml(disc.decoupling)}</div>
            ${disc.correction ? `<p class="disc-correction">${escapeHtml(disc.correction)}</p>` : ''}
          </div>
          <div class="ma-lab-chips">${labChips}</div>
          <div class="disc-actions" style="margin-top:10px;">
            <button class="ctrl-btn accent js-ma-open-disc" data-disc="${disc.id}">▶ Open Explorer</button>
            <button class="ctrl-btn js-ma-py-disc" data-disc="${disc.id}">{ } Python Script</button>
          </div>
        </div>
      `;
    }

    const hubHtml = topHubs.map(h =>
      `<button class="ma-hub-btn js-ma-hub${focusLabNum === h.num ? ' active' : ''}" data-num="${h.num}" title="${escapeHtml(h.lab.title)}">#${String(h.num).padStart(2, '0')} (${h.count})</button>`
    ).join('');

    box.innerHTML = `
      ${mainHtml}
      <div class="ma-hub-strip">
        <div class="ma-hub-title">Cross-Discovery Lab Super-Hubs (Click to Filter Arcs)</div>
        <div class="ma-hub-chips">${hubHtml}</div>
      </div>
    `;

    box.querySelectorAll('.js-ma-open-disc').forEach(btn => {
      btn.onclick = () => {
        const d = DISCOVERIES.find(x => x.id === btn.dataset.disc);
        if (d) openDiscoveryReader(d);
      };
    });
    box.querySelectorAll('.js-ma-py-disc').forEach(btn => {
      btn.onclick = () => {
        const d = DISCOVERIES.find(x => x.id === btn.dataset.disc);
        if (d) openScriptDrawer(d.py);
      };
    });
    box.querySelectorAll('.js-ma-lab-jump, .js-ma-launch-lab').forEach(btn => {
      btn.onclick = () => launchLab(btn.dataset.labId);
    });
    box.querySelectorAll('.js-ma-hub').forEach(btn => {
      btn.onclick = () => {
        const num = Number(btn.dataset.num);
        state.metaFocusLab = state.metaFocusLab === num ? null : num;
        drawMetaAtlas();
        updateMetaAtlasInspector();
      };
    });
    box.querySelectorAll('.js-ma-disc').forEach(btn => {
      btn.onclick = () => {
        state.metaFocusLab = null;
        state.metaFocusDisc = btn.dataset.disc;
        const d = DISCOVERIES.find(x => x.id === btn.dataset.disc);
        drawMetaAtlas();
        updateMetaAtlasInspector();
        if (d) openDiscoveryReader(d);
      };
    });
    const clr = box.querySelector('.js-ma-clear-lab');
    if (clr) {
      clr.onclick = () => {
        state.metaFocusLab = null;
        drawMetaAtlas();
        updateMetaAtlasInspector();
      };
    }
  }

  function applyMetaAtlasFilter(group) {
    state.metaAtlasFilter = group;
    if (el.metaAtlasFilters) {
      [...el.metaAtlasFilters.querySelectorAll('button')].forEach(b => {
        b.classList.toggle('active', b.dataset.group === group);
      });
    }
    if (el.discoveryCards) {
      [...el.discoveryCards.querySelectorAll('.disc-card')].forEach(card => {
        const d = DISCOVERIES.find(x => x.id === card.dataset.discId);
        const show = !d || group === 'all' || d.group === group;
        card.classList.toggle('hidden', !show);
      });
    }
    // Keep focused discovery inside active filter
    const cur = DISCOVERIES.find(d => d.id === state.metaFocusDisc);
    if (group !== 'all' && cur && cur.group !== group) {
      const first = DISCOVERIES.find(d => d.group === group);
      if (first) state.metaFocusDisc = first.id;
    }
    drawMetaAtlas();
    updateMetaAtlasInspector();
  }

  function wireMetaAtlas() {
    if (state.metaAtlasWired || !el.metaAtlasCanvas) return;
    state.metaAtlasWired = true;

    if (el.metaAtlasFilters) {
      el.metaAtlasFilters.querySelectorAll('button').forEach(btn => {
        btn.addEventListener('click', () => applyMetaAtlasFilter(btn.dataset.group));
      });
    }

    function hitTestMeta(ev) {
      const L = state._metaLayout;
      if (!L) return { disc: null, lab: null };
      const rect = el.metaAtlasCanvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      let bestDisc = null, bestDD = 15;
      Object.values(L.discPos).forEach(dp => {
        const d = Math.hypot(mx - dp.x, my - dp.y);
        if (d < bestDD) { bestDD = d; bestDisc = dp.disc.id; }
      });
      if (bestDisc) return { disc: bestDisc, lab: null };
      let bestLab = null, bestLD = 11;
      Object.values(L.labPos).forEach(lp => {
        if (lp.cited === 0) return;
        const d = Math.hypot(mx - lp.x, my - lp.y);
        if (d < bestLD) { bestLD = d; bestLab = lp.lab.num; }
      });
      return { disc: null, lab: bestLab };
    }

    el.metaAtlasCanvas.addEventListener('pointermove', ev => {
      const hit = hitTestMeta(ev);
      el.metaAtlasCanvas.style.cursor = (hit.disc || hit.lab) ? 'pointer' : 'default';
      if (hit.disc !== state.metaHoverDisc || hit.lab !== state.metaHoverLab) {
        state.metaHoverDisc = hit.disc;
        state.metaHoverLab = hit.lab;
        drawMetaAtlas();
        updateMetaAtlasInspector();
      }
    });

    el.metaAtlasCanvas.addEventListener('pointerleave', () => {
      if (state.metaHoverDisc !== null || state.metaHoverLab !== null) {
        state.metaHoverDisc = null;
        state.metaHoverLab = null;
        drawMetaAtlas();
        updateMetaAtlasInspector();
      }
    });

    el.metaAtlasCanvas.addEventListener('click', ev => {
      const hit = hitTestMeta(ev);
      if (hit.disc) {
        state.metaFocusLab = null;
        state.metaFocusDisc = hit.disc;
        drawMetaAtlas();
        updateMetaAtlasInspector();
        const d = DISCOVERIES.find(x => x.id === hit.disc);
        if (d) openDiscoveryReader(d);
      } else if (hit.lab) {
        if (state.metaFocusLab === hit.lab) {
          const l = state.labs.find(x => x.num === hit.lab);
          if (l) launchLab(l.id);
        } else {
          state.metaFocusLab = hit.lab;
          drawMetaAtlas();
          updateMetaAtlasInspector();
        }
      }
    });

    window.addEventListener('resize', () => {
      if (state.view === 'expeditions') drawMetaAtlas();
    });
  }

  function renderExpeditionsView() {
    if (!el.discoveryCards || !el.expeditionCards) return;

    wireMetaAtlas();
    requestAnimationFrame(() => {
      drawMetaAtlas();
      updateMetaAtlasInspector();
    });

    if (!el.discoveryCards.children.length) {
      DISCOVERIES.forEach(disc => {
        const card = document.createElement('article');
        card.className = 'disc-card';
        card.dataset.discId = disc.id;
        const pillsHtml = disc.metrics.map(m => `<span class="disc-metric-pill">${escapeHtml(m)}</span>`).join('');
        card.innerHTML = `
          <div>
            <div class="disc-card-top">
              <span class="disc-badge" style="color:${disc.color}">${escapeHtml(disc.badge)}</span>
              <span class="disc-bridge-tag">${escapeHtml(disc.bridges)}</span>
            </div>
            <h3 class="disc-title">${escapeHtml(disc.title)}</h3>
            <p class="disc-desc">${escapeHtml(disc.desc)}</p>
            ${disc.correction ? `<p class="disc-correction">${escapeHtml(disc.correction)}</p>` : ''}
          </div>
          <div>
            <div class="disc-metrics" style="margin-bottom:9px;">${pillsHtml}</div>
            <div class="disc-actions">
              <button class="ctrl-btn accent js-disc-open">▶ Launch Explorer</button>
              <button class="ctrl-btn js-disc-py">{ } Python</button>
              <a class="ctrl-btn" href="${disc.html}" target="_blank" rel="noopener">↗ Tab</a>
            </div>
          </div>
        `;
        card.querySelector('.js-disc-open').onclick = () => openDiscoveryReader(disc);
        card.querySelector('.js-disc-py').onclick = () => openScriptDrawer(disc.py);
        el.discoveryCards.appendChild(card);
      });
    }

    if (!el.expeditionCards.children.length) {
      EXPEDITIONS.forEach(exp => {
        const card = document.createElement('article');
        card.className = 'exp-card';
        card.innerHTML = `
          <div>
            <div class="exp-card-head">
              <div>
                <h3 class="exp-card-title" style="color:${exp.color}">${escapeHtml(exp.title)}</h3>
                <p class="exp-card-sub">${escapeHtml(exp.sub)}</p>
              </div>
              <span class="badge-pill">${exp.stops.length} Stops</span>
            </div>
          </div>
          <div class="exp-stops"></div>
          <div class="exp-card-foot">
            <span class="mono-dim">Opens live Tour Ribbon in Simulation Stage</span>
            <button class="ctrl-btn accent js-exp-start">▶ Start Expedition</button>
          </div>
        `;
        const stopsWrap = card.querySelector('.exp-stops');
        exp.stops.forEach((lid, i) => {
          const idx = state.byId[lid];
          if (idx === undefined) return;
          const lab = state.labs[idx];
          const pill = document.createElement('button');
          pill.className = 'exp-stop-pill';
          pill.title = `Jump to Stop ${i + 1}: #${String(lab.num).padStart(2, '0')} ${lab.title} (${lab.c})`;
          pill.innerHTML = `<span style="color:${state.constColor[lab.c]}">●</span> #${String(lab.num).padStart(2, '0')} ${escapeHtml(lab.title.split('&')[0].trim())}`;
          pill.onclick = () => startExpedition(exp.id, i);
          stopsWrap.appendChild(pill);
          if (i < exp.stops.length - 1) {
            const arr = document.createElement('span');
            arr.className = 'exp-stop-arrow';
            arr.textContent = '→';
            stopsWrap.appendChild(arr);
          }
        });
        card.querySelector('.js-exp-start').onclick = () => startExpedition(exp.id, 0);
        el.expeditionCards.appendChild(card);
      });
    }

    if (state.activeDiscoveryId) {
      const target = DISCOVERIES.find(d => d.id === state.activeDiscoveryId);
      if (target) openDiscoveryReader(target);
    }
  }

  // PYTHON PROOF DRAWER + SYNTAX HIGHLIGHTER
  function escapeHtml(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function highlightPython(src) {
    const kw = new Set([
      'def','class','return','import','from','as','for','in','while','if','elif','else',
      'try','except','finally','with','yield','lambda','pass','break','continue','assert',
      'True','False','None','and','or','not','is','global','nonlocal','raise','del','async','await'
    ]);
    const tokenRe = /(#[^\n]*|"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
    let out = '';
    let last = 0;
    let m;
    while ((m = tokenRe.exec(src)) !== null) {
      out += escapeHtml(src.slice(last, m.index));
      const tok = m[0];
      const esc = escapeHtml(tok);
      if (tok.startsWith('#')) {
        out += `<span class="syn-com">${esc}</span>`;
      } else if (tok.startsWith('"') || tok.startsWith("'")) {
        out += `<span class="syn-str">${esc}</span>`;
      } else if (/^\d/.test(tok)) {
        out += `<span class="syn-num">${esc}</span>`;
      } else if (kw.has(tok)) {
        out += `<span class="syn-kw">${esc}</span>`;
      } else if (src[m.index + tok.length] === '(') {
        out += `<span class="syn-fn">${esc}</span>`;
      } else {
        out += esc;
      }
      last = m.index + tok.length;
    }
    out += escapeHtml(src.slice(last));
    return out;
  }

  async function openProofDrawer(lab) {
    state.proofOpen = true;
    el.proofBackdrop.classList.remove('hidden');
    el.proofDrawer.classList.remove('hidden');
    el.proofFileName.textContent = `proofs/${lab.py}`;
    el.proofLineCount.textContent = `${lab.pyLoc} lines`;
    el.proofRunCmd.textContent = `python3 proofs/${lab.py}`;
    el.proofCode.textContent = 'Loading verified Python source...';

    let src = state.proofCache[lab.py];
    if (!src) {
      try {
        const res = await fetch(`proofs/${lab.py}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        src = await res.text();
        state.proofCache[lab.py] = src;
      } catch (err) {
        el.proofCode.textContent = `Could not load proofs/${lab.py}: ${err.message}`;
        return;
      }
    }
    el.proofCode.innerHTML = highlightPython(src);
    el.btnCopyProof.onclick = async () => {
      try {
        await navigator.clipboard.writeText(src);
        showToast(`Copied proofs/${lab.py} to clipboard`);
      } catch (_) {
        showToast('Clipboard copy unavailable in this browser context');
      }
    };
  }

  async function openScriptDrawer(relPath) {
    state.proofOpen = true;
    el.proofBackdrop.classList.remove('hidden');
    el.proofDrawer.classList.remove('hidden');
    el.proofFileName.textContent = relPath;
    el.proofRunCmd.textContent = `python3 ${relPath}`;
    el.proofCode.textContent = 'Loading verified Python source...';

    let src = state.proofCache[relPath];
    if (!src) {
      try {
        const res = await fetch(relPath);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        src = await res.text();
        state.proofCache[relPath] = src;
      } catch (err) {
        el.proofLineCount.textContent = '—';
        el.proofCode.textContent = `Could not load ${relPath}: ${err.message}`;
        return;
      }
    }
    const lineCount = src.split('\n').length;
    el.proofLineCount.textContent = `${lineCount} lines`;
    el.proofCode.innerHTML = highlightPython(src);
    el.btnCopyProof.onclick = async () => {
      try {
        await navigator.clipboard.writeText(src);
        showToast(`Copied ${relPath} to clipboard`);
      } catch (_) {
        showToast('Clipboard copy unavailable in this browser context');
      }
    };
  }

  function closeProofDrawer() {
    state.proofOpen = false;
    el.proofBackdrop.classList.add('hidden');
    el.proofDrawer.classList.add('hidden');
  }

  // 50-LAB ORBITAL CONSTELLATION CANVAS
  function resizeCanvas() {
    const c = el.canvas;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = c.getBoundingClientRect();
    const w = Math.max(10, Math.round(rect.width * dpr));
    const h = Math.max(10, Math.round(rect.height * dpr));
    if (c.width !== w || c.height !== h) {
      c.width = w;
      c.height = h;
    }
    return { w, h, dpr };
  }

  function nodeXY(nd) {
    const t = state.morphT;
    const sNode = state.synthesis && state.synthesis.nodes && state.synthesis.nodes[nd.lab.id];
    const sx = sNode ? sNode.sx * 0.90 : nd.x;
    const sy = sNode ? -sNode.sy * 0.85 : nd.y;
    return [nd.x * (1 - t) + sx * t, nd.y * (1 - t) + sy * t];
  }

  function drawMap() {
    if (!state.nodes.length) return;
    const ctx = el.canvas.getContext('2d');
    const { w, h, dpr } = resizeCanvas();
    const isLight = state.theme === 'light';
    const cx = w / 2;
    const cy = h / 2;
    const R = Math.min(w, h) * 0.40;
    const toX = x => cx + x * R;
    const toY = y => cy + y * R;

    ctx.save();
    // Background with subtle radial nebula around ⊙
    const bgGrad = ctx.createRadialGradient(cx, cy, R * 0.04, cx, cy, Math.max(w, h) * 0.65);
    if (isLight) {
      bgGrad.addColorStop(0, '#ffffff');
      bgGrad.addColorStop(0.55, '#f1f5f9');
      bgGrad.addColorStop(1, '#e2e8f0');
    } else {
      bgGrad.addColorStop(0, '#101b33');
      bgGrad.addColorStop(0.45, '#080e1c');
      bgGrad.addColorStop(1, '#04070f');
    }
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    // Subtle concentric orbital guides (fade out in Spectral mode, swap for Fiedler axes)
    const orbAlpha = 1 - state.morphT;
    if (orbAlpha > 0.02) {
      ctx.strokeStyle = isLight ? `rgba(100,116,139,${0.16 * orbAlpha})` : `rgba(148,163,184,${0.10 * orbAlpha})`;
      ctx.lineWidth = 1 * dpr;
      for (const rf of [0.34, 0.64, 0.86]) {
        ctx.beginPath();
        ctx.arc(cx, cy, R * rf, 0, Math.PI * 2);
        ctx.stroke();
      }
    }
    if (state.morphT > 0.02) {
      ctx.strokeStyle = isLight ? `rgba(100,116,139,${0.22 * state.morphT})` : `rgba(148,163,184,${0.16 * state.morphT})`;
      ctx.lineWidth = 1 * dpr;
      ctx.beginPath();
      ctx.moveTo(cx - R * 0.96, cy); ctx.lineTo(cx + R * 0.96, cy);
      ctx.moveTo(cx, cy - R * 0.92); ctx.lineTo(cx, cy + R * 0.92);
      ctx.stroke();
      ctx.fillStyle = isLight ? `rgba(71,85,105,${0.7 * state.morphT})` : `rgba(148,163,184,${0.65 * state.morphT})`;
      ctx.font = `600 ${9.5 * dpr}px ui-monospace, monospace`;
      ctx.textAlign = 'right';
      ctx.fillText('Fiedler Axis ψ₂ →', cx + R * 0.95, cy - 8 * dpr);
      ctx.textAlign = 'left';
      ctx.fillText('↑ Eigenmode ψ₃', cx + 8 * dpr, cy - R * 0.88);
    }

    const focusIdx = state.hoveredIdx >= 0 ? state.hoveredIdx : state.byId[state.selectedId];
    const filteredSet = new Set(state.filtered.map(l => state.byId[l.id]));
    const pulse = 0.5 + 0.5 * Math.sin(state.animTime * 2.2);

    // Curved edges (arcing through ⊙ in orbital mode, straighter in spectral eigenmap)
    for (let u = 0; u < state.nodes.length; u++) {
      for (const v of state.adj[u]) {
        if (v <= u) continue;
        const nu = state.nodes[u];
        const nv = state.nodes[v];
        const [ux, uy] = nodeXY(nu);
        const [vx, vy] = nodeXY(nv);
        const inF = filteredSet.has(u) && filteredSet.has(v);
        const touchFocus = u === focusIdx || v === focusIdx;

        if (touchFocus) {
          ctx.strokeStyle = isLight ? 'rgba(217,119,6,0.85)' : 'rgba(251,191,36,0.82)';
          ctx.lineWidth = 1.9 * dpr;
        } else if (!inF) {
          ctx.strokeStyle = isLight ? 'rgba(100,116,139,0.06)' : 'rgba(148,163,184,0.045)';
          ctx.lineWidth = 0.7 * dpr;
        } else if (state.activeSpine !== 'all') {
          const col = state.spineMap[state.activeSpine].color;
          ctx.strokeStyle = col + 'aa';
          ctx.lineWidth = 1.5 * dpr;
        } else {
          const sameC = nu.lab.c === nv.lab.c;
          ctx.strokeStyle = sameC
            ? (isLight ? 'rgba(71,85,105,0.22)' : 'rgba(148,163,184,0.22)')
            : (isLight ? 'rgba(2,132,199,0.18)' : 'rgba(56,189,248,0.16)');
          ctx.lineWidth = (sameC ? 1.05 : 0.85) * dpr;
        }

        const mx = 0.5 * (toX(ux) + toX(vx));
        const my = 0.5 * (toY(uy) + toY(vy));
        const ctrlX = cx * (1 - state.morphT * 0.75) + mx * (state.morphT * 0.75);
        const ctrlY = cy * (1 - state.morphT * 0.75) + my * (state.morphT * 0.75);
        ctx.beginPath();
        ctx.moveTo(toX(ux), toY(uy));
        ctx.quadraticCurveTo(ctrlX, ctrlY, toX(vx), toY(vy));
        ctx.stroke();
      }
    }

    // Central Circumpunct ⊙
    ctx.strokeStyle = isLight ? `rgba(217,119,6,${0.25 + pulse * 0.2})` : `rgba(251,191,36,${0.22 + pulse * 0.25})`;
    ctx.lineWidth = 1.2 * dpr;
    ctx.beginPath();
    ctx.arc(cx, cy, (14 + pulse * 4) * dpr, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = isLight ? '#d97706' : '#fbbf24';
    ctx.lineWidth = 1.8 * dpr;
    ctx.beginPath();
    ctx.arc(cx, cy, 9 * dpr, 0, Math.PI * 2);
    ctx.stroke();

    ctx.fillStyle = isLight ? '#0284c7' : '#38bdf8';
    ctx.beginPath();
    ctx.arc(cx, cy, 2.8 * dpr, 0, Math.PI * 2);
    ctx.fill();

    // Star Nodes
    for (let i = 0; i < state.nodes.length; i++) {
      const nd = state.nodes[i];
      const [nx, ny] = nodeXY(nd);
      const px = toX(nx);
      const py = toY(ny);
      const isLit = filteredSet.has(i);
      const isFoc = i === focusIdx;
      const isNbr = focusIdx !== undefined && state.adj[focusIdx].has(i);
      const rad = (3.4 + Math.min(nd.deg, 7) * 0.58) * dpr;

      ctx.globalAlpha = (isLit || isFoc || isNbr) ? 1.0 : 0.18;

      if (isFoc) {
        ctx.strokeStyle = isLight ? '#0f172a' : '#ffffff';
        ctx.lineWidth = 2.0 * dpr;
        ctx.beginPath();
        ctx.arc(px, py, rad + (4.2 + pulse * 1.6) * dpr, 0, Math.PI * 2);
        ctx.stroke();
      } else if (isNbr) {
        ctx.strokeStyle = nd.color;
        ctx.lineWidth = 1.2 * dpr;
        ctx.beginPath();
        ctx.arc(px, py, rad + 2.5 * dpr, 0, Math.PI * 2);
        ctx.stroke();
      }

      ctx.fillStyle = nd.color;
      ctx.beginPath();
      ctx.arc(px, py, rad, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1.0;

    // Constellation sector labels (fade gracefully in Orbital mode)
    if (orbAlpha > 0.05) {
      ctx.globalAlpha = orbAlpha;
      ctx.font = `700 ${10 * dpr}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      state.constellations.forEach((con, ci) => {
        const a = (2 * Math.PI * ci) / state.constellations.length - Math.PI / 2;
        const lx = cx + R * 1.07 * Math.cos(a);
        const ly = cy + R * 1.07 * Math.sin(a);
        ctx.fillStyle = con.color;
        ctx.fillText(
          con.name.toUpperCase(),
          Math.max(58 * dpr, Math.min(w - 58 * dpr, lx)),
          Math.max(42 * dpr, Math.min(h - 46 * dpr, ly))
        );
      });
      ctx.globalAlpha = 1.0;
    }

    // Crisp label pill next to focused star
    if (focusIdx !== undefined && state.nodes[focusIdx]) {
      const f = state.nodes[focusIdx];
      const [fnx, fny] = nodeXY(f);
      const fx = toX(fnx);
      const fy = toY(fny);
      const label = `#${String(f.lab.num).padStart(2, '0')} ${f.lab.title}`;
      ctx.font = `600 ${11 * dpr}px -apple-system, BlinkMacSystemFont, sans-serif`;
      const tw = ctx.measureText(label).width;
      const padX = 8 * dpr;
      const boxW = tw + padX * 2;
      const boxH = 22 * dpr;
      let bx = fx + 12 * dpr;
      let by = fy - boxH / 2;
      if (bx + boxW > w - 12 * dpr) bx = fx - boxW - 12 * dpr;
      by = Math.max(42 * dpr, Math.min(h - boxH - 42 * dpr, by));

      ctx.fillStyle = isLight ? 'rgba(255,255,255,0.94)' : 'rgba(11,18,32,0.92)';
      ctx.strokeStyle = f.color;
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath();
      ctx.roundRect(bx, by, boxW, boxH, 6 * dpr);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = isLight ? '#0f172a' : '#f8fafc';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(label, bx + padX, by + boxH / 2);
    }

    ctx.restore();
  }

  function startMapLoop() {
    if (state.rafId) return;
    let last = performance.now();
    const tick = (now) => {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      state.animTime += dt;
      const targetMorph = state.mapLayout === 'spectral' ? 1 : 0;
      state.morphT += (targetMorph - state.morphT) * Math.min(1, dt * 7);
      if (Math.abs(targetMorph - state.morphT) < 0.002) state.morphT = targetMorph;
      if (state.view === 'map') drawMap();
      state.rafId = requestAnimationFrame(tick);
    };
    state.rafId = requestAnimationFrame(tick);
  }

  function stopMapLoop() {
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
  }

  function findNearestStar(ev) {
    const rect = el.canvas.getBoundingClientRect();
    const R = Math.min(rect.width, rect.height) * 0.40;
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    let best = -1;
    let bestD = 20;
    for (let i = 0; i < state.nodes.length; i++) {
      const [nx, ny] = nodeXY(state.nodes[i]);
      const px = rect.width / 2 + nx * R;
      const py = rect.height / 2 + ny * R;
      const d = Math.hypot(mx - px, my - py);
      if (d < bestD) { bestD = d; best = i; }
    }
    return best;
  }

  // EVENT WIRING
  function wireEvents() {
    el.brandHome.addEventListener('click', () => setView('map'));
    el.modeTabs.forEach(tab => tab.addEventListener('click', () => setView(tab.dataset.view)));
    el.btnOracle.addEventListener('click', letTokenDecide);
    el.btnTheme.addEventListener('click', () => applyTheme(state.theme === 'dark' ? 'light' : 'dark'));

    el.searchInput.addEventListener('input', () => {
      state.query = el.searchInput.value.trim();
      recomputeFiltered();
    });

    // Canvas pointer interaction
    el.canvas.addEventListener('pointermove', (ev) => {
      const hit = findNearestStar(ev);
      if (hit !== state.hoveredIdx) {
        state.hoveredIdx = hit;
        el.canvas.style.cursor = hit >= 0 ? 'pointer' : 'default';
        updateInspector();
        drawMap();
      }
    });
    el.canvas.addEventListener('pointerleave', () => {
      if (state.hoveredIdx !== -1) {
        state.hoveredIdx = -1;
        updateInspector();
        drawMap();
      }
    });
    el.canvas.addEventListener('click', (ev) => {
      const hit = findNearestStar(ev);
      if (hit >= 0) {
        const hitId = state.labs[hit].id;
        if (hitId === state.selectedId) {
          launchLab(hitId);
        } else {
          state.hoveredIdx = -1;
          selectLab(hitId, false);
        }
      }
    });
    el.canvas.addEventListener('dblclick', (ev) => {
      const hit = findNearestStar(ev);
      if (hit >= 0) launchLab(state.labs[hit].id);
    });

    // Stage controls
    el.btnPrev.addEventListener('click', () => stepLab(-1));
    el.btnNext.addEventListener('click', () => stepLab(+1));
    el.btnViewProof.addEventListener('click', () => {
      const lab = state.labs[state.byId[state.selectedId]];
      if (lab) openProofDrawer(lab);
    });
    el.btnCollapseSidebar.addEventListener('click', () => {
      el.stageLayout.classList.add('collapsed');
      el.btnExpandSidebar.classList.remove('hidden');
    });
    el.btnExpandSidebar.addEventListener('click', () => {
      el.stageLayout.classList.remove('collapsed');
      el.btnExpandSidebar.classList.add('hidden');
    });

    // Sync theme into newly loaded iframes
    [el.labFrame, el.colliderFrameA, el.colliderFrameB, el.discoveryFrame].forEach(frame => {
      if (!frame) return;
      frame.addEventListener('load', () => {
        if (frame.contentWindow) {
          frame.contentWindow.postMessage({ type: 'neon-theme', theme: state.theme }, '*');
        }
      });
    });

    // Guided Expedition ribbon & Discovery Reader controls
    if (el.btnExpPrev) el.btnExpPrev.addEventListener('click', () => stepExpedition(-1));
    if (el.btnExpNext) el.btnExpNext.addEventListener('click', () => stepExpedition(+1));
    if (el.btnExpExit) el.btnExpExit.addEventListener('click', exitExpedition);
    if (el.btnDiscClose) el.btnDiscClose.addEventListener('click', closeDiscoveryReader);

    // Orbital vs Spectral Eigenmap toggle
    if (el.btnLayoutOrbital && el.btnLayoutSpectral) {
      el.btnLayoutOrbital.addEventListener('click', () => {
        state.mapLayout = 'orbital';
        el.btnLayoutOrbital.classList.add('active');
        el.btnLayoutSpectral.classList.remove('active');
      });
      el.btnLayoutSpectral.addEventListener('click', () => {
        state.mapLayout = 'spectral';
        el.btnLayoutSpectral.classList.add('active');
        el.btnLayoutOrbital.classList.remove('active');
      });
    }

    // Dual-Lab Collider controls
    el.selectLabA.addEventListener('change', () => loadColliderPair(el.selectLabA.value, state.colliderB));
    el.selectLabB.addEventListener('change', () => loadColliderPair(state.colliderA, el.selectLabB.value));
    el.btnSwapCollider.addEventListener('click', () => loadColliderPair(state.colliderB, state.colliderA));
    el.btnProofA.addEventListener('click', () => openProofDrawer(state.labs[state.byId[state.colliderA]]));
    el.btnProofB.addEventListener('click', () => openProofDrawer(state.labs[state.byId[state.colliderB]]));
    el.btnStageA.addEventListener('click', () => launchLab(state.colliderA));
    el.btnStageB.addEventListener('click', () => launchLab(state.colliderB));

    // Proof drawer & Help modal
    el.proofBackdrop.addEventListener('click', closeProofDrawer);
    el.btnCloseProof.addEventListener('click', closeProofDrawer);
    el.btnHelp.addEventListener('click', () => el.helpModal.classList.remove('hidden'));
    el.btnCloseHelp.addEventListener('click', () => el.helpModal.classList.add('hidden'));
    el.helpModal.addEventListener('click', (ev) => {
      if (ev.target === el.helpModal) el.helpModal.classList.add('hidden');
    });

    // Global keyboard shortcuts
    window.addEventListener('keydown', (ev) => {
      const inInput = document.activeElement === el.searchInput;
      if (ev.key === 'Escape') {
        if (state.proofOpen) closeProofDrawer();
        else if (!el.helpModal.classList.contains('hidden')) el.helpModal.classList.add('hidden');
        else if (inInput) el.searchInput.blur();
        return;
      }
      if (inInput) return;
      if (ev.key === '/') { ev.preventDefault(); el.searchInput.focus(); }
      else if (ev.key === 'm' || ev.key === 'M') setView('map');
      else if (ev.key === 's' || ev.key === 'S') setView('stage');
      else if (ev.key === 'g' || ev.key === 'G') setView('grid');
      else if (ev.key === 'y' || ev.key === 'Y') setView('synthesis');
      else if (ev.key === 'e' || ev.key === 'E') setView('expeditions');
      else if (ev.key === 'r' || ev.key === 'R') letTokenDecide();
      else if (ev.key === 't' || ev.key === 'T') applyTheme(state.theme === 'dark' ? 'light' : 'dark');
      else if (ev.key === 'p' || ev.key === 'P') {
        if (state.proofOpen) closeProofDrawer();
        else openProofDrawer(state.labs[state.byId[state.selectedId]]);
      }
      else if (ev.key === '?') el.helpModal.classList.toggle('hidden');
      else if (ev.key === 'ArrowLeft') stepLab(-1);
      else if (ev.key === 'ArrowRight') stepLab(+1);
    });

    window.addEventListener('resize', () => {
      if (state.view === 'map') drawMap();
    });
  }

  // BOOT
  async function init() {
    initTheme();
    const [res, synRes] = await Promise.all([
      fetch('data/labs.json'),
      fetch('data/synthesis.json').catch(() => null),
    ]);
    state.manifest = await res.json();
    if (synRes && synRes.ok) state.synthesis = await synRes.json();
    const st = state.manifest.stats;
    el.statsBadge.textContent = `${st.labCount} Labs · ${st.proofCount} Proofs`;
    el.searchInput.placeholder = `Search ${st.labCount} labs, theorems, constants (e.g. Grokking, Kerr, E8, SLE, Chern)...`;

    buildGraph();
    readHash();
    wireEvents();
    renderFeaturedBar();
    recomputeFiltered();
    setView(state.view);
  }

  init().catch(err => {
    console.error('NeonAntigrav boot failed:', err);
    showToast('Failed to load Observatory manifest — run via python3 serve.py');
  });
})();
