/* Deterministic schematic graphs and I_p–I_h pathways. All layout is SVG. */
(function () {
  'use strict';
  const S = window.Schematic;
  const sbpLayout = { opinionSpan: 60, xStrength: .035, yStrength: .025 };
  const positions = { 1: [105, 280], 2: [407, 146], 3: [407, 416], 4: [750, 146], 5: [750, 416] };
  const names = ['', 'Random', 'SbP pathway', 'PbS pathway', 'Consensus', 'Segregated'];
  const colors = { ink: '#303640', rewire: '#a94d46', opinion: '#3b6fba', muted: '#737b86' };
  function graphData(config, state) {
    const rand = S.rng(`${config.seed}:${state}:${config.stateSeeds[state] || 0}`);
    const n = config.nodes, half = Math.floor(n / 2), clustered = [3, 5].includes(state);
    let nodes = Array.from({ length: n }, (_, i) => {
      const sign = i < half ? -1 : 1, angle = rand() * 2 * Math.PI, r = 14 + rand() * 38;
      const value = state === 4 ? (rand() - .5) * .08 : state === 2 ? -.9 + 1.8 * i / (n - 1) : [3, 5].includes(state) ? sign * .82 : (rand() * 2 - 1);
      return { id: i, x: state === 2 ? -sbpLayout.opinionSpan * value + (rand() - .5) * 12 : (clustered ? sign * 40 : 0) + Math.cos(angle) * r, y: state === 2 ? (rand() - .5) * 60 : Math.sin(angle) * r, value };
    });
    const links = [], seen = new Set();
    function add(a, b) { const key = a + ':' + b; if (a === b || seen.has(key)) return false; seen.add(key); links.push([a, b]); return true; }
    // SbP remains one network: an opinion-local spanning chain connects the
    // continuous range of opinions, including intermediate bridge agents.
    // PbS/segregated states retain two internally homogeneous communities.
    if (state === 2) { for (let i = 0; i < n - 1; i++)rand() < .5 ? add(i, i + 1) : add(i + 1, i); }
    else for (let i = 0; i < n; i++) { const start = clustered && i >= half ? half : 0, end = clustered && i < half ? half : n; add(i, i + 1 < end ? i + 1 : start); }
    let tries = 0; const target = Math.min(config.edges, n * (n - 1));
    const localSpan = Math.max(3, Math.ceil(n / 6));
    const sbpCrossLimit = Math.max(1, Math.min(6, config.crossLinks, half - 1, n - half - 1));
    let sbpCrossCount = state === 2 ? 1 : 0;
    while (links.length < target && tries++ < 20000) { const a = Math.floor(rand() * n), b = Math.floor(rand() * n), cross = (a < half) !== (b < half); if (clustered && cross) continue; if (state === 2 && (Math.abs(a - b) > localSpan || (cross && sbpCrossCount >= sbpCrossLimit))) continue; if (add(a, b) && state === 2 && cross) sbpCrossCount++; }
    if (state === 2) {
      // Add visible middle-region ties across the gradual opinion transition.
      // A degree penalty spreads these ties over several intermediate agents.
      const candidates = [], extraDegree = Array(n).fill(0);
      for (let a = 0; a < n; a++)for (let b = 0; b < n; b++) {
        if (a === b || seen.has(`${a}:${b}`)) continue;
        const va = nodes[a].value, vb = nodes[b].value;
        candidates.push({ a, b, score: Math.abs(va) + Math.abs(vb) + (va * vb < 0 ? 0 : .16) + (Math.abs(va - vb) <= .95 ? 0 : 2) + rand() * .2 });
      }
      const count = config.sbpMiddleLinks ?? 4;
      for (let i = 0; i < count && candidates.length; i++) {
        const score = p => p.score + .38 * (extraDegree[p.a] + extraDegree[p.b]) + (seen.has(`${p.b}:${p.a}`) ? 2 : 0);
        candidates.sort((p, q) => score(p) - score(q));
        const index = candidates.findIndex(({ a, b }) => (a < half) === (b < half) || sbpCrossCount < sbpCrossLimit);
        if (index < 0) break;
        const { a, b } = candidates.splice(index, 1)[0]; add(a, b); extraDegree[a]++; extraDegree[b]++; if ((a < half) !== (b < half)) sbpCrossCount++;
      }
    }
    if (state === 3) {
      // Sample without replacement so increasing the control adds genuinely
      // distinct cross-group ties, rather than repeating a short modular loop.
      const pairs = []; for (let a = 0; a < half; a++)for (let b = half; b < n; b++)pairs.push(rand() < .5 ? [a, b] : [b, a]);
      for (let i = pairs.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1));[pairs[i], pairs[j]] = [pairs[j], pairs[i]]; }
      const candidates = [...pairs, ...pairs.map(([a, b]) => [b, a])];
      candidates.slice(0, config.crossLinks).forEach(([a, b]) => add(a, b));
    }
    // Fixed iteration count, no wall-clock animation or browser-dependent settling.
    for (let step = 0; step < 180; step++) {
      const force = nodes.map(p => ({ x: -(state === 2 ? sbpLayout.xStrength : .014) * (p.x - (state === 2 ? -sbpLayout.opinionSpan * p.value : clustered ? (p.id < half ? -43 : 43) : 0)), y: -(state === 2 ? sbpLayout.yStrength : .018) * p.y }));
      for (let i = 0; i < n; i++)for (let j = i + 1; j < n; j++) {
        const dx = nodes[i].x - nodes[j].x, dy = nodes[i].y - nodes[j].y, d2 = Math.max(24, dx * dx + dy * dy), f = 85 / d2;
        force[i].x += dx * f; force[i].y += dy * f; force[j].x -= dx * f; force[j].y -= dy * f;
      }
      for (const [a, b] of links) { const dx = nodes[b].x - nodes[a].x, dy = nodes[b].y - nodes[a].y, d = Math.hypot(dx, dy) || 1, rest = state === 3 && (a < half) !== (b < half) ? 85 : 31, f = (d - rest) * .013; force[a].x += dx / d * f; force[a].y += dy / d * f; force[b].x -= dx / d * f; force[b].y -= dy / d * f; }
      nodes.forEach((p, i) => { p.x += Math.max(-3, Math.min(3, force[i].x)); p.y += Math.max(-3, Math.min(3, force[i].y)); });
    }
    const extent = Math.max(...nodes.map(p => Math.max(Math.abs(p.x) / 89, Math.abs(p.y) / 76)), 1);
    nodes.forEach(p => { p.x = p.x / extent + positions[state][0]; p.y = p.y / extent + positions[state][1]; const saved = config.nodePositions[`${state}:${p.id}`]; if (saved) { p.x = saved.x; p.y = saved.y; } });
    return { nodes, links };
  }
  function label(g, x, y, str, size = 16, attrs = {}) { return S.text(g, x, y, str, size, { 'text-anchor': 'middle', ...attrs }); }
  function boxLabel(g, x, y, str, size = 16, attrs = {}) { S.el(g, 'rect', { x: x - str.length * size * .29 - 4, y: y - size + 2, width: str.length * size * .58 + 8, height: size + 5, fill: 'white', 'fill-opacity': .94 }); return label(g, x, y, str, size, attrs); }
  function activityLabel(g, x, y, key, size, fill) { label(g, x - 12, y, 'larger', size, { 'text-anchor': 'end', fill }); S.formula(g, x - 4, y, key, size, { fill }); }
  function curved(g, points, attrs = {}) {
    const [a, b, c, d] = points; S.el(g, 'path', { d: `M${a} C${b} ${c} ${d}`, fill: 'none', stroke: colors.ink, 'stroke-width': 1.8, ...attrs });
    const angle = Math.atan2(d[1] - c[1], d[0] - c[0]), len = 9, side = 4;
    const back = [d[0] - len * Math.cos(angle), d[1] - len * Math.sin(angle)];
    S.el(g, 'polygon', { points: `${d} ${back[0] - side * Math.sin(angle)},${back[1] + side * Math.cos(angle)} ${back[0] + side * Math.sin(angle)},${back[1] - side * Math.cos(angle)}`, fill: attrs.stroke || colors.ink });
  }
  window.drawNetworks = function (config) {
    const svg = S.svg(900, 550, 'Schematic network states and evolutionary pathways');
    const fs = config.fontScale, lw = config.lineWidth;
    label(svg, 22, 30, '(a)', 23 * fs, { 'text-anchor': 'start' });
    curved(svg, [[195, 245], [227, 225], [271, 178], [307, 167]], { stroke: colors.rewire, 'stroke-width': 2 * lw });
    curved(svg, [[195, 316], [236, 339], [271, 386], [307, 395]], { stroke: colors.opinion, 'stroke-width': 2 * lw });
    activityLabel(svg, 230, 175, 'R/V', 18 * fs, colors.rewire);
    activityLabel(svg, 228, 411, 'V/R', 18 * fs, colors.opinion);
    curved(svg, [[508, 139], [555, 139], [600, 139], [650, 139]], { 'stroke-width': 1.8 * lw });
    S.formula(svg, 578, 126, 'p=0', 19 * fs, { 'text-anchor': 'middle' });
    curved(svg, [[507, 190], [548, 233], [599, 329], [651, 378]], { 'stroke-width': 1.8 * lw, 'stroke-dasharray': '6 5' });
    S.el(svg, 'rect', { x: 589, y: 309, width: 58, height: 26, fill: 'white' }); S.formula(svg, 618, 328, 'p>0', 19 * fs, { 'text-anchor': 'middle' });
    curved(svg, [[508, 378], [554, 327], [607, 236], [650, 190]], { 'stroke-width': 1.8 * lw, 'stroke-dasharray': '6 5', stroke: '#8d929a' });
    curved(svg, [[508, 412], [557, 412], [604, 412], [650, 412]], { 'stroke-width': 1.8 * lw });
    boxLabel(svg, 579, 450, 'mostly', 15 * fs); boxLabel(svg, 579, 471, 'segregated', 15 * fs);
    for (let state = 1; state <= 5; state++) {
      const graph = graphData(config, state), g = S.group(svg, { 'data-network': state });
      graph.links.forEach(([a, b]) => {
        const p = graph.nodes[a], q = graph.nodes[b], d = Math.hypot(q.x - p.x, q.y - p.y) || 1, r = config.nodeRadius + 1;
        const edge = S.arrow(g, p.x + (q.x - p.x) * r / d, p.y + (q.y - p.y) * r / d, q.x - (q.x - p.x) * (r + 2) / d, q.y - (q.y - p.y) * (r + 2) / d, { stroke: '#a2a8b0', 'stroke-width': .8 * lw, 'fill-opacity': .72 }); edge.setAttribute('data-source', a); edge.setAttribute('data-target', b);
      });
      graph.nodes.forEach(p => S.circle(g, p.x, p.y, config.nodeRadius, { fill: S.color(p.value), stroke: 'white', 'stroke-width': 1, 'data-node': p.id, 'data-state': state, 'data-opinion': p.value, 'data-drag': 'node', cursor: 'move' }));
      const [x, y] = positions[state]; label(svg, x, y + 105, `${state}. ${names[state]}`, 19 * fs);
    }
    return svg;
  };
  window.drawPathway = function (config) {
    const svg = S.svg(680, 550, 'Schematic pathways in the polarization–concordance plane');
    const fs = config.fontScale, lw = config.lineWidth;
    label(svg, 20, 30, '(b)', 23 * fs, { 'text-anchor': 'start' });
    const trans = p => [94 + p.x * 5.25, 500 - p.y * 4.8];
    const pts = Object.fromEntries(Object.entries(config.points).map(([k, p]) => [k, trans(p)]));
    const paths = {};
    for (const key of ['12', '13', '24', '25', '34', '35', '45']) {
      const a = pts[key[0]], d = pts[key[1]], t = config.tangents[key];
      const ctrl = (p, v) => [p[0] + Math.cos(v.angle * Math.PI / 180) * v.length, p[1] - Math.sin(v.angle * Math.PI / 180) * v.length];
      paths[key] = [a, ctrl(a, t.out), ctrl(d, t.in), d];
    }
    const area = (keys, color) => { const end = pts['5']; let d = `M${pts['1'][0]},500 L${pts['1']}`; keys.forEach(k => { const p = paths[k]; d += ` C${p[1]} ${p[2]} ${p[3]}`; }); d += ` L${end[0]},500 Z`; S.el(svg, 'path', { d, fill: color, 'fill-opacity': .17, stroke: 'none' }); };
    area(['12', '24', '45'], colors.rewire); area(['13', '35'], colors.opinion);
    for (const [key, p] of Object.entries(pts)) {
      S.line(svg, p[0], 500, p[0], p[1], { stroke: '#b4bbc4', 'stroke-width': .7, 'stroke-dasharray': '3 4' });
      S.line(svg, 94, p[1], p[0], p[1], { stroke: '#b4bbc4', 'stroke-width': .7, 'stroke-dasharray': '3 4' });
    }
    for (const key of ['12', '13', '24', '25', '34', '35']) curved(svg, paths[key], { stroke: ['12', '24'].includes(key) ? colors.rewire : ['13', '35'].includes(key) ? colors.opinion : '#747d8a', 'stroke-width': 1.8 * lw, ...(['25', '34'].includes(key) ? { 'stroke-dasharray': '6 5' } : {}) });
    S.arrow(svg, 94, 500, 639, 500, { stroke: colors.ink, 'stroke-width': 1.6 * lw }); S.arrow(svg, 94, 500, 94, 54, { stroke: colors.ink, 'stroke-width': 1.6 * lw });
    S.math(svg, 649, 506, 'I', 'p', 24 * fs); S.math(svg, 74, 43, 'I', 'h', 24 * fs);
    label(svg, pts['1'][0], 526, 'random', 15 * fs); label(svg, pts['4'][0], 526, 'consensual', 15 * fs); label(svg, pts['5'][0], 526, 'segregated', 15 * fs);
    label(svg, 83, pts['1'][1] + 5, 'rand.', 15 * fs, { 'text-anchor': 'end' }); label(svg, 83, pts['5'][1] + 5, 'max.', 15 * fs, { 'text-anchor': 'end' });
    for (const [key, p] of Object.entries(pts)) { S.circle(svg, ...p, 6.5, { fill: '#754a35', stroke: 'white', 'stroke-width': 1.5, 'data-point': key, 'data-drag': 'point', cursor: 'move' }); label(svg, p[0] - 11, p[1] - 13, key, 21 * fs); }
    // Matplotlib-style in-axes legend; captions define the pathway names.
    const legend = S.group(svg, { 'data-role': 'pathway-legend' });
    S.el(legend, 'rect', { x: 112, y: 67, width: 127, height: 66, rx: 3, fill: 'white', 'fill-opacity': .8, stroke: '#cccccc', 'stroke-width': .8 });
    [[89, colors.rewire, 'SbP'], [116, colors.opinion, 'PbS']].forEach(([y, color, name]) => { S.el(legend, 'rect', { x: 124, y: y - 10, width: 29, height: 12, fill: color, 'fill-opacity': .17 }); S.line(legend, 124, y - 4, 153, y - 4, { stroke: color, 'stroke-width': 1.8 * lw }); label(legend, 167, y, name, 17 * fs, { 'text-anchor': 'start' }); });
    return svg;
  };
  window.combineFigure2 = function (networks, pathway) {
    const svg = S.svg(1580, 550, 'Figure 2: schematic networks and pathway index');
    for (const [panel, x] of [[networks, 0], [pathway, 900]]) { const g = S.group(svg, { transform: `translate(${x},0)` }); Array.from(panel.children).filter(el => el.tagName !== 'title').forEach(el => g.appendChild(el.cloneNode(true))); }
    return svg;
  };
})();
