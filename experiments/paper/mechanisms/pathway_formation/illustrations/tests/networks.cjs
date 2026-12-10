#!/usr/bin/env node
/* Inspect actual SVG networks in offline Chromium across seed and size changes. */
'use strict';
const assert = require('node:assert/strict');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { launchBrowser } = require('../scripts/browser.cjs');
const root = path.resolve(__dirname, '..');
const report = { passed: false, cases: [], errors: [], externalRequests: [] };

function correlation(xs, ys) {
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length, my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let xy = 0, xx = 0, yy = 0; for (let i = 0; i < xs.length; i++) { const x = xs[i] - mx, y = ys[i] - my; xy += x * y; xx += x * x; yy += y * y; }
  return xy / Math.sqrt(xx * yy);
}
function inspect(graph, n) {
  assert.equal(graph.nodes.length, n, 'all nodes must survive layout');
  const ids = new Set(graph.nodes.map(p => p.id)); assert.equal(ids.size, n, 'node IDs must be unique');
  const pairs = new Set(), adj = new Map([...ids].map(id => [id, new Set()]));
  for (const [a, b] of graph.links) { assert.ok(ids.has(a) && ids.has(b), 'edge endpoints must exist'); assert.notEqual(a, b, 'no self edges'); const key = `${a}:${b}`; assert.ok(!pairs.has(key), 'no duplicate directed edge'); pairs.add(key); adj.get(a).add(b); adj.get(b).add(a); }
  const visited = new Set(); let components = 0;
  for (const id of ids) { if (visited.has(id)) continue; components++; const queue = [id]; visited.add(id); while (queue.length) { const current = queue.pop(); for (const next of adj.get(current)) if (!visited.has(next)) { visited.add(next); queue.push(next); } } }
  for (const p of graph.nodes) assert.ok(Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.opinion), 'finite SVG coordinates and opinion');
  return { components, edgeCount: graph.links.length };
}
async function main() {
  const browser = await launchBrowser();
  report.browserVersion = browser.version();
  try {
    const page = await browser.newPage({ viewport: { width: 1600, height: 1100 } });
    await page.route(/^https?:\/\//, route => { report.externalRequests.push(route.request().url()); return route.abort(); });
    page.on('pageerror', error => report.errors.push(error.message));
    await page.goto(pathToFileURL(path.join(root, 'mechanism_figures.html')).href, { waitUntil: 'load' });
    await page.evaluate(() => window.figureApp.ready);
    const baseline = await page.evaluate(() => window.figureApp.getConfig());
    assert.equal(baseline.crossLinks, 18, 'default PbS cross-group tie count must be increased to 18');
    assert.equal(baseline.sbpMiddleLinks, 4, 'default SbP must keep middle-region additions sparse');
    for (const seed of [0, 1, 202603, 202604]) for (const nodes of [12, 24, 40]) for (const crossLinks of [2, 18, 40]) {
      const config = { ...baseline, seed, nodes, edges: 46, crossLinks, nodePositions: {} };
      const result = await page.evaluate(config => {
        window.figureApp.setConfig(config);
        const svg = window.figureApp.figures.networks;
        const graphs = {};
        for (const state of [2, 3, 5]) {
          const group = svg.querySelector(`[data-network="${state}"]`);
          graphs[state] = {
            nodes: [...group.querySelectorAll('circle[data-node]')].map(el => ({ id: Number(el.dataset.node), opinion: Number(el.dataset.opinion), x: Number(el.getAttribute('cx')), y: Number(el.getAttribute('cy')), fill: el.getAttribute('fill') })),
            links: [...group.querySelectorAll('g[data-source][data-target]')].map(el => [Number(el.dataset.source), Number(el.dataset.target)])
          };
        }
        const original = new XMLSerializer().serializeToString(svg); window.figureApp.render();
        return { graphs, repeated: new XMLSerializer().serializeToString(window.figureApp.figures.networks) === original };
      }, config);
      assert.ok(result.repeated, 'complete configuration must reproduce the exact SVG');
      const sbp = result.graphs[2], pbs = result.graphs[3], seg = result.graphs[5];
      const sbpStructure = inspect(sbp, nodes), pbsStructure = inspect(pbs, nodes), segStructure = inspect(seg, nodes);
      assert.equal(sbpStructure.components, 1, 'SbP must remain one connected network');
      assert.equal(sbpStructure.edgeCount, 46 + config.sbpMiddleLinks, 'SbP must honor base and added middle-region edge counts');
      const opinions = sbp.nodes.map(p => p.opinion).sort((a, b) => a - b), delta = 1.8 / (nodes - 1);
      assert.equal(new Set(opinions).size, nodes, 'SbP must have continuously varying agent opinions');
      assert.ok(opinions.some(v => Math.abs(v) < .2), 'SbP must include intermediate opinions near neutral');
      for (let i = 1; i < opinions.length; i++)assert.ok(Math.abs(opinions[i] - opinions[i - 1] - delta) < 1e-12, 'SbP opinion scale must vary smoothly');
      const gradientCorrelation = correlation(sbp.nodes.map(p => p.x), sbp.nodes.map(p => p.opinion));
      assert.ok(gradientCorrelation < -.85, `SbP force layout must progress red-left to blue-right (r=${gradientCorrelation})`);
      assert.equal(new Set(pbs.nodes.map(p => p.opinion)).size, 2, 'PbS keeps two internally homogeneous opinion groups');
      const half = Math.floor(nodes / 2), cross = pbs.links.filter(([a, b]) => (a < half) !== (b < half));
      assert.equal(cross.length, crossLinks, 'PbS must honor even large cross-group tie counts without duplicates');
      const sbpCross = sbp.links.filter(([a, b]) => (a < half) !== (b < half)).length;
      const sbpLeftInternal = sbp.links.filter(([a, b]) => a < half && b < half).length;
      const sbpRightInternal = sbp.links.filter(([a, b]) => a >= half && b >= half).length;
      assert.ok(sbpCross <= sbpLeftInternal && sbpCross <= sbpRightInternal, 'SbP transition ties must remain fewer than either side’s internal ties');
      assert.ok(sbpCross <= cross.length, 'SbP transition ties must not exceed the PbS cross-group tie count');
      assert.equal(segStructure.components, 2, 'the final segregated schematic must remain separate');
      report.cases.push({ seed, nodes, crossLinks, sbp: { ...sbpStructure, opinionLevels: opinions.length, gradientCorrelation, crossGroupEdges: sbpCross, leftInternalEdges: sbpLeftInternal, rightInternalEdges: sbpRightInternal }, pbs: { ...pbsStructure, crossGroupEdges: cross.length, leftToRight: cross.filter(([a]) => a < half).length, rightToLeft: cross.filter(([a]) => a >= half).length }, segregatedComponents: segStructure.components, deterministic: true });
    }
    // The middle-region control adds unique ties to the same underlying graph.
    const middleVariants = [];
    for (const count of [...new Set([0, baseline.sbpMiddleLinks, 10, 16])]) {
      const config = { ...baseline, nodes: 24, edges: 46, sbpMiddleLinks: count, nodePositions: {} };
      const graph = await page.evaluate(config => {
        window.figureApp.setConfig(config);
        const group = window.figureApp.figures.networks.querySelector('[data-network="2"]');
        return {
          nodes: [...group.querySelectorAll('circle[data-node]')].map(el => ({ id: Number(el.dataset.node), opinion: Number(el.dataset.opinion), x: Number(el.getAttribute('cx')), y: Number(el.getAttribute('cy')) })),
          links: [...group.querySelectorAll('g[data-source][data-target]')].map(el => [Number(el.dataset.source), Number(el.dataset.target)])
        };
      }, config);
      const structure = inspect(graph, 24); assert.equal(structure.components, 1); assert.equal(structure.edgeCount, 46 + count);
      middleVariants.push({ count, graph, ...structure });
    }
    const zero = middleVariants[0], basePairs = new Set(zero.graph.links.map(pair => pair.join(':')));
    const middleCount = graph => graph.links.filter(([a, b]) => Math.abs(graph.nodes[a].opinion) <= .6 && Math.abs(graph.nodes[b].opinion) <= .6).length;
    report.middleControl = middleVariants.map(({ count, graph, ...structure }) => {
      const pairs = new Set(graph.links.map(pair => pair.join(':')));
      for (const key of basePairs) assert.ok(pairs.has(key), 'middle-region additions must preserve the base topology');
      const additions = graph.links.filter(pair => !basePairs.has(pair.join(':')));
      assert.equal(additions.length, count, 'the middle control must add exactly the requested number of unique ties');
      if (count > 0) assert.ok(middleCount(graph) > middleCount(zero.graph), 'additional ties must increase connectivity within the middle opinion region');
      return { count, ...structure, uniqueAdditions: additions.length, middleRegionEdges: middleCount(graph) };
    });
    await page.evaluate(config => window.figureApp.setConfig(config), baseline);
    const typography = await page.evaluate(() => {
      const bad = [];
      for (const [key, svg] of Object.entries(window.figureApp.figures)) for (const text of svg.querySelectorAll('text')) {
        const weight = getComputedStyle(text).fontWeight; if (weight === 'bold' || Number(weight) >= 600) bad.push({ key, text: text.textContent, weight });
      }
      const headings = [...window.figureApp.figures.figure4.querySelectorAll('[data-panel]')].map(panel => {
        const text = [...panel.querySelectorAll(':scope > text')]; const label = text.find(el => /^\(a[1-4]\)$/.test(el.textContent));
        const title = text.find(el => label && el !== label && el.getAttribute('y') === label.getAttribute('y'));
        return { id: panel.dataset.panel, label: label?.textContent, labelY: label?.getAttribute('y'), title: title?.textContent, titleY: title?.getAttribute('y'), labelX: Number(label?.getAttribute('x')), titleX: Number(title?.getAttribute('x')), labelAnchor: label?.getAttribute('text-anchor') || 'start', titleAnchor: title?.getAttribute('text-anchor') || 'start' };
      });
      return { bad, headings };
    });
    assert.deepEqual(typography.bad, [], 'figure numbering and all labels must be regular weight');
    assert.equal(typography.headings.length, 4, 'four mechanism headings');
    typography.headings.forEach((h, i) => { assert.equal(h.label, `(a${i + 1})`); assert.ok(h.title, `missing same-row title for ${h.id}`); assert.equal(h.titleY, h.labelY); assert.ok(h.titleX > h.labelX, 'title to right of label'); assert.equal(h.labelAnchor, 'start'); assert.equal(h.titleAnchor, 'start'); });
    report.typography = typography; assert.deepEqual(report.errors, []); assert.deepEqual(report.externalRequests, []); report.passed = true;
    console.log(JSON.stringify({ passed: true, cases: report.cases.length, minimumGradientCorrelation: Math.min(...report.cases.map(c => c.sbp.gradientCorrelation)), maximumGradientCorrelation: Math.max(...report.cases.map(c => c.sbp.gradientCorrelation)), defaultCrossLinks: baseline.crossLinks, typography: 'all regular; (a1)–(a4) with same-row titles' }, null, 2));
  } finally { await browser.close(); }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
