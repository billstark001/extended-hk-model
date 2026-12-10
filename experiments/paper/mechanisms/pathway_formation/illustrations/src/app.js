(function () {
  'use strict';
  const defaults = {
    version: 1, seed: 202603, nodes: 24, edges: 46, crossLinks: 18, sbpMiddleLinks: 4, nodeRadius: 5, fontScale: 1, lineWidth: 1, bridgeGap: .36, postOpinion: .75, stateSeeds: { 1: 0, 2: 5, 3: 0, 4: 0, 5: 0 }, nodePositions: {},
    points: { 1: { x: 10, y: 10 }, 2: { x: 29, y: 65 }, 3: { x: 60, y: 26 }, 4: { x: 53, y: 85 }, 5: { x: 95, y: 85 } },
    tangents: { 12: { out: { angle: 80, length: 100 }, in: { angle: 220, length: 65 } }, 13: { out: { angle: 0, length: 120 }, in: { angle: 210, length: 80 } }, 24: { out: { angle: 45, length: 50 }, in: { angle: 195, length: 50 } }, 25: { out: { angle: 30, length: 120 }, in: { angle: 180, length: 100 } }, 34: { out: { angle: 50, length: 80 }, in: { angle: -20, length: 50 } }, 35: { out: { angle: 40, length: 70 }, in: { angle: 260, length: 70 } }, 45: { out: { angle: 0, length: 40 }, in: { angle: 180, length: 40 } } }
  };
  const clone = value => JSON.parse(JSON.stringify(value));
  let config = clone(defaults), selected = 'figure2';
  const numberFields = { seed: [0, 4294967295], nodes: [12, 40], edges: [24, 100], crossLinks: [2, 40], sbpMiddleLinks: [0, 16], nodeRadius: [3, 9], fontScale: [.8, 1.15], lineWidth: [.6, 1.8], bridgeGap: [.25, .4], postOpinion: [.65, .95] };
  const status = text => document.getElementById('status').textContent = text;
  function validate(value) {
    const next = { ...clone(defaults), ...value };
    for (const [key, [min, max]] of Object.entries(numberFields)) if (typeof next[key] !== 'number' || !Number.isFinite(next[key]) || next[key] < min || next[key] > max) throw new Error(`${key} must be between ${min} and ${max}`);
    for (const key of ['seed', 'nodes', 'edges', 'crossLinks', 'sbpMiddleLinks']) if (!Number.isInteger(next[key])) throw new Error(`${key} must be an integer`);
    if (next.edges < next.nodes) throw new Error('The edge count must not be smaller than the node count');
    for (const point of Object.values(next.points)) { if (!Number.isFinite(point.x) || !Number.isFinite(point.y) || point.x < 0 || point.x > 100 || point.y < 0 || point.y > 100) throw new Error('Index point coordinates must be between 0 and 100'); }
    for (const key of Object.keys(defaults.tangents)) for (const end of ['out', 'in']) { const t = next.tangents[key][end]; if (!Number.isFinite(t.angle) || !Number.isFinite(t.length) || t.length < 0 || t.length > 300) throw new Error('Invalid Bezier tangent parameters'); }
    for (const key of Object.keys(defaults.stateSeeds)) if (!Number.isInteger(next.stateSeeds[key])) throw new Error('Sub-seeds must be integers');
    for (const [key, p] of Object.entries(next.nodePositions)) if (!/^([1-5]):\d+$/.test(key) || !Number.isFinite(p.x) || !Number.isFinite(p.y)) throw new Error('Invalid node position');
    return next;
  }
  const fontsReady = new FontFace('DejaVu Serif', `url(data:font/ttf;base64,${window.FONT_DATA.normal})`, { style: 'normal', weight: '400' }).load().then(font => document.fonts.add(font));
  const app = {
    figures: {}, ready: null, getConfig: () => clone(config), setConfig(value) { config = validate(clone(value)); sync(); render(); }, render,
    exportPDF: key => window.FigureExport.pdf(app.figures[key || selected]), exportSVG: key => window.FigureExport.svgString(app.figures[key || selected])
  };
  window.figureApp = app;
  function sync() { for (const key of Object.keys(numberFields)) document.getElementById(key).value = config[key]; document.querySelectorAll('[data-point-input]').forEach(input => { input.value = config.points[input.dataset.pointInput][input.dataset.axis]; }); document.querySelectorAll('[data-tangent]').forEach(input => { input.value = config.tangents[input.dataset.tangent][input.dataset.end][input.dataset.field]; }); document.getElementById('config-json').value = JSON.stringify(config, null, 2); }
  function render() {
    const networks = window.drawNetworks(config), pathway = window.drawPathway(config);
    app.figures = { networks, pathway, figure2: window.combineFigure2(networks, pathway), figure4: window.drawBridgeMechanism(config) };
    const store = document.getElementById('vector-store'); store.replaceChildren();
    for (const [key, svg] of Object.entries(app.figures)) {
      svg.dataset.figure = key; const meta = window.Schematic.el(svg, 'metadata'); meta.textContent = JSON.stringify({ renderer: 'SVG paper schematics v1', configuration: config });
      store.appendChild(svg); attachDrag(svg, key);
    }
    show(); document.getElementById('config-json').value = JSON.stringify(config, null, 2); status(`Seed ${config.seed} · 180 fixed layout iterations · SVG vector preview`);
  }
  function show() { const preview = document.getElementById('preview'), store = document.getElementById('vector-store'); if (preview.firstChild) store.appendChild(preview.firstChild); preview.replaceChildren(app.figures[selected]); }
  function attachDrag(svg, key) {
    svg.addEventListener('pointerdown', event => {
      const target = event.target.closest('[data-drag]'); if (!target) return; event.preventDefault(); svg.setPointerCapture(event.pointerId);
      const kind = target.dataset.drag, state = target.dataset.state, node = target.dataset.node, point = target.dataset.point;
      const move = e => {
        const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
        if (kind === 'node') { const cx = Math.max(12, Math.min(888, p.x)), cy = Math.max(44, Math.min(530, p.y)); config.nodePositions[`${state}:${node}`] = { x: cx, y: cy }; target.setAttribute('cx', cx); target.setAttribute('cy', cy); }
        else { const x = p.x - (key === 'figure2' ? 900 : 0); config.points[point] = { x: Math.max(2, Math.min(98, (x - 94) / 5.25)), y: Math.max(2, Math.min(92, (500 - p.y) / 4.8)) }; target.setAttribute('cx', x); target.setAttribute('cy', p.y); }
      };
      const end = () => { svg.removeEventListener('pointermove', move); svg.removeEventListener('pointerup', end); svg.removeEventListener('pointercancel', end); sync(); render(); };
      svg.addEventListener('pointermove', move); svg.addEventListener('pointerup', end, { once: true }); svg.addEventListener('pointercancel', end, { once: true });
    });
  }
  function guard(fn) { return async () => { try { await fn(); } catch (error) { status(`Failed: ${error.message}`); console.error(error); } }; }
  document.getElementById('figure-select').addEventListener('change', e => { selected = e.target.value; show(); });
  for (const key of Object.keys(numberFields)) { document.getElementById(key).addEventListener('input', () => { const value = Number(document.getElementById(key).value), [min, max] = numberFields[key]; if (!Number.isFinite(value) || value < min || value > max) return; const next = { ...config, [key]: value }; try { config = validate(next); render(); } catch (error) { status(error.message); } }); }
  document.getElementById('next-seed').addEventListener('click', () => { config.seed = (config.seed + 1) >>> 0; config.nodePositions = {}; sync(); render(); });
  document.querySelectorAll('[data-regenerate]').forEach(button => button.addEventListener('click', () => { const k = button.dataset.regenerate; config.stateSeeds[k]++; Object.keys(config.nodePositions).filter(n => n.startsWith(k + ':')).forEach(n => delete config.nodePositions[n]); render(); }));
  document.getElementById('reset').addEventListener('click', () => { config = clone(defaults); sync(); render(); });
  document.getElementById('reset-layout').addEventListener('click', () => { config.nodePositions = {}; config.points = clone(defaults.points); config.tangents = clone(defaults.tangents); sync(); render(); });
  const stems = { figure2: 'figure2', figure4: 'figure4_bridge_mechanism', networks: 'example_networks', pathway: 'grad_index_illust' };
  document.getElementById('export-svg').addEventListener('click', guard(() => window.FigureExport.saveSVG(app.figures[selected], stems[selected] + '.svg')));
  document.getElementById('export-pdf').addEventListener('click', guard(async () => { const button = document.getElementById('export-pdf'); button.disabled = true; status('Generating vector PDF…'); try { await window.FigureExport.savePDF(app.figures[selected], stems[selected] + '.pdf'); status('Vector PDF exported'); } finally { button.disabled = false; } }));
  document.getElementById('save-config').addEventListener('click', () => window.FigureExport.download(JSON.stringify(config, null, 2), 'schematic-config.json', 'application/json'));
  document.getElementById('apply-config').addEventListener('click', guard(() => app.setConfig(JSON.parse(document.getElementById('config-json').value))));
  const pointTable = document.getElementById('point-controls');
  for (const key of Object.keys(defaults.points)) { const row = document.createElement('label'); row.textContent = `Point ${key} `; for (const axis of ['x', 'y']) { const input = document.createElement('input'); input.type = 'number'; input.min = 2; input.max = 98; input.step = 1; input.setAttribute('aria-label', `Point ${key} ${axis}`); input.dataset.pointInput = key; input.dataset.axis = axis; input.addEventListener('input', () => { const n = Number(input.value); if (n >= 2 && n <= 98) { config.points[key][axis] = n; render(); } }); row.append(`${axis} `, input); } pointTable.appendChild(row); }
  const tangents = document.getElementById('tangent-controls');
  for (const key of Object.keys(defaults.tangents)) { const row = document.createElement('label'); row.textContent = `${key[0]}→${key[1]} `; for (const end of ['out', 'in']) for (const field of ['angle', 'length']) { const input = document.createElement('input'); input.type = 'number'; input.step = 1; input.setAttribute('aria-label', `${key} ${end} ${field}`); Object.assign(input.dataset, { tangent: key, end, field }); input.addEventListener('input', () => { const n = Number(input.value); if (Number.isFinite(n) && Math.abs(n) <= 300 && (field === 'angle' || n >= 0)) { config.tangents[key][end][field] = n; render(); } }); row.append(`${end} ${field === 'angle' ? '°' : 'L'} `, input); } tangents.appendChild(row); }
  const querySeed = new URL(location.href).searchParams.get('seed'); if (querySeed !== null && Number.isInteger(Number(querySeed)) && Number(querySeed) >= 0) config.seed = Number(querySeed) >>> 0;
  sync(); app.ready = fontsReady.then(() => { render(); return true; });
})();
