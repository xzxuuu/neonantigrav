// On-screen reproductions. Serve the project root, open the named page, paste the matching block into the console (reload between blocks).
const $ = i => document.getElementById(i), tab = t => document.querySelector(`[data-tab=${t}]`).click(),
      set = (i, v) => { $(i).value = v; $(i).dispatchEvent(new Event('input')) };
// 63 mamba_ssd_viz: fresh load
tab('ssd'); [$('lblSsdNoise').textContent, $('valSsdRecall').textContent, $('valSsdGain').textContent];      // 0.003, 2.15 / 2.75, 3.8x
// 64 script_compression_viz
tab('spaces'); $('segWaysBadge').textContent;                                                               // 119,168
document.querySelector('[data-seg=sonnet]').click(); $('manuscriptDisplay').textContent; $('btnToggleCase').click(); $('manuscriptDisplay').textContent;  // words change
tab('bpe'); set('slBpeM', 150); [$('valBpeComp').textContent, $('valBpeDrop').textContent];                 // 2.30x, -31.5%
// 65 gematria_greek_viz
$('btnModeGrk').click(); [$('lblMetric2').textContent, $('valEncGadol').textContent, $('valEncKatan').textContent];  // Digital Root = 28, residue 1
tab('collision'); [$('valCollProbM').textContent];                                                          // 48.4%
// 66 lang_evolution_viz: tab 'shakespeare' - Zipf canvas footer reads "the (r=1, f=35)"; tab 'gvs', year 1400 shows 1600 OP rhymes
// 67 llm_semantic_viz: tab 'niqqud' reads 94.4% erased; tab 'zipfscale' badge "Analogy Cosine = 0.991" is static markup
// 68 hodgkin_huxley_viz
tab('fhn'); document.querySelector('[data-fi="1.15"]').click(); $('fhnBadge').textContent;                    // HOPF LIMIT CYCLE
tab('cable'); /* let the first spike run, then: */ $('btnResetCable').click(); $('btnFireCollide').click();    // after ~3 ms of sim: 122.2 m/s
// 69 protein_folding_viz
tab('funnel'); set('slThermoT', 0.29); [$('valThermoP').textContent, $('valThermoCv').textContent];          // 41.3%, 6.26 (true 48.1%, 7.29)
$('btnShowGlass').click(); [$('valThermoP').textContent, $('dosTable').innerText.slice(0, 40)];              // unchanged: still the designable protein
tab('levinthal'); set('slLevEps', 0); [$('valLevGolf').textContent, $('valLevFunnel').textContent, $('levSpeedBadge').textContent];  // 1.63e27, 8.21e24, 10^2.3x
