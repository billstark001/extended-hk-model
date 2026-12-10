#!/usr/bin/env node
/* Offline browser, editor and vector PDF regressions. Temporary downloads are
 * removed after the run; the HTTP-equivalence check serves its own local page.
 */
'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const os = require('node:os');
const http = require('node:http');
const { launchBrowser } = require('../scripts/browser.cjs');

const root = path.resolve(__dirname, '..');
const htmlPath = path.join(root, 'mechanism_figures.html');
const report = { browser: 'Playwright Chromium', file: {}, http: {}, exports: [] };

async function main() {
  const temporary = await fs.mkdtemp(path.join(os.tmpdir(), 'ehk-svg-tests-'));
  let browser, server;
  try {
    const html = await fs.readFile(htmlPath);
    assert.doesNotMatch(html.toString('utf8'), /\p{Script=Han}/u, 'generated HTML must use English UI text');
    browser = await launchBrowser();
    report.browserVersion = browser.version();
    const offline = await browser.newContext({ viewport: { width: 1600, height: 1100 }, acceptDownloads: true, serviceWorkers: 'block' });
    const externalRequests = [], errors = [], consoleErrors = [];
    await offline.route(/^https?:\/\//, route => {
      externalRequests.push(route.request().url());
      return route.abort('internetdisconnected');
    });
    const page = await offline.newPage();
    page.on('pageerror', error => errors.push(error.message));
    page.on('console', message => { if (message.type() === 'error') consoleErrors.push(message.text()); });
    await page.goto(pathToFileURL(htmlPath).href, { waitUntil: 'load' });
    await page.waitForFunction(() => !!window.figureApp);
    await page.evaluate(() => window.figureApp.ready);

    const baselineConfig = await page.evaluate(() => window.figureApp.getConfig());
    assert.ok(Number.isInteger(baselineConfig.seed) && baselineConfig.seed >= 0 && baselineConfig.seed <= 4294967295, 'default seed must be an explicit valid integer');
    const baseline = await page.evaluate(() => new XMLSerializer().serializeToString(window.figureApp.figures.figure2));
    await page.evaluate(() => window.figureApp.render());
    const repeat = await page.evaluate(() => new XMLSerializer().serializeToString(window.figureApp.figures.figure2));
    assert.equal(repeat, baseline, 'same configuration must produce byte-identical SVG after re-render');

    await page.locator('#next-seed').click();
    const nextConfig = await page.evaluate(() => window.figureApp.getConfig());
    assert.notEqual(Number(nextConfig.seed), Number(baselineConfig.seed), 'next seed control must change the seed');
    assert.equal(Number(await page.locator('#seed').inputValue()), Number(nextConfig.seed), 'displayed seed must match actual seed');
    const changed = await page.evaluate(() => new XMLSerializer().serializeToString(window.figureApp.figures.figure2));
    assert.notEqual(changed, baseline, 'seed switch must visibly change the generated graph');

    await page.locator('#seed').fill(String(baselineConfig.seed));
    await page.locator('#seed').dispatchEvent('input');
    await page.locator('#seed').dispatchEvent('change');
    const restoredFromInput = await page.evaluate(() => new XMLSerializer().serializeToString(window.figureApp.figures.figure2));
    assert.equal(restoredFromInput, baseline, 'restoring seed in browser control must reproduce the original SVG');

    // Round-trip both scalar settings and any editable node positions in JSON.
    const serializedConfig = JSON.stringify(baselineConfig);
    await page.evaluate(config => window.figureApp.setConfig({ ...config, lineWidth: Number(config.lineWidth || 1) + 0.2 }), baselineConfig);
    const widthChanged = await page.evaluate(() => new XMLSerializer().serializeToString(window.figureApp.figures.figure2));
    assert.notEqual(widthChanged, baseline, 'line width setting must affect the vector drawing');
    await page.evaluate(json => window.figureApp.setConfig(JSON.parse(json)), serializedConfig);
    assert.equal(await page.evaluate(() => new XMLSerializer().serializeToString(window.figureApp.figures.figure2)), baseline,
      'JSON configuration round-trip must restore the complete figure');

    // Regenerating one network must not perturb the other four networks.
    const networkMarkup = () => page.evaluate(() => Object.fromEntries(
      [...window.figureApp.figures.figure2.querySelectorAll('[data-network]')].map(g => [g.dataset.network, g.outerHTML])));
    const networksBefore = await networkMarkup();
    await page.locator('[data-regenerate="2"]').evaluate(el => { el.closest('details').open = true; });
    await page.locator('[data-regenerate="2"]').click();
    const networksAfter = await networkMarkup();
    assert.notEqual(networksAfter['2'], networksBefore['2'], 'network 2 sub-seed control must regenerate its graph');
    for (const key of ['1', '3', '4', '5']) assert.equal(networksAfter[key], networksBefore[key], `network 2 sub-seed must preserve network ${key}`);
    await page.evaluate(config => window.figureApp.setConfig(config), baselineConfig);

    // Use real pointer events to verify node edits, point edits and saved state.
    async function drag(selector, dx, dy) {
      const locator = page.locator(`#preview ${selector}`).first();
      await locator.scrollIntoViewIfNeeded();
      const box = await locator.boundingBox();
      assert.ok(box, 'draggable SVG element must have browser geometry');
      await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
      await page.mouse.down();
      await page.mouse.move(box.x + box.width / 2 + dx, box.y + box.height / 2 + dy, { steps: 6 });
      await page.mouse.up();
    }
    await drag('[data-drag="node"][data-state="1"]', 16, 10);
    const draggedNodeConfig = await page.evaluate(() => window.figureApp.getConfig());
    assert.ok(Object.keys(draggedNodeConfig.nodePositions).some(key => key.startsWith('1:')), 'node drag must persist node coordinates');
    await drag('[data-drag="point"][data-point="2"]', 15, 8);
    const draggedConfig = await page.evaluate(() => window.figureApp.getConfig());
    assert.notDeepEqual(draggedConfig.points['2'], baselineConfig.points['2'], 'index point drag must update its data coordinates');
    const draggedSVG = await page.evaluate(() => new XMLSerializer().serializeToString(window.figureApp.figures.figure2));
    const draggedJSON = await page.locator('#config-json').inputValue();
    assert.deepEqual(JSON.parse(draggedJSON), draggedConfig, 'JSON editor must contain the dragged positions');
    await page.evaluate(config => window.figureApp.setConfig(config), baselineConfig);
    await page.locator('#config-json').evaluate(el => { el.closest('details').open = true; });
    await page.locator('#config-json').fill(draggedJSON);
    await page.locator('#apply-config').click();
    assert.equal(await page.evaluate(() => new XMLSerializer().serializeToString(window.figureApp.figures.figure2)), draggedSVG,
      'applying saved JSON through the UI must exactly reproduce dragged positions');
    await page.locator('#config-json').fill(serializedConfig);
    await page.locator('#apply-config').click();
    assert.equal(await page.evaluate(() => new XMLSerializer().serializeToString(window.figureApp.figures.figure2)), baseline,
      'applying baseline JSON through the UI must restore the original figure');

    const structure = await page.evaluate(() => {
      const app = window.figureApp;
      const result = {};
      for (const [key, svg] of Object.entries(app.figures)) {
        if (!(svg instanceof SVGSVGElement)) throw new Error(`${key}: root is not SVG`);
        result[key] = {
          viewBox: svg.getAttribute('viewBox'),
          elements: svg.querySelectorAll('*').length,
          forbidden: svg.querySelectorAll('foreignObject,image,canvas,div').length,
          nonSvg: [...svg.querySelectorAll('*')].filter(el => el.namespaceURI !== 'http://www.w3.org/2000/svg').map(el => el.tagName)
        };
      }
      result.bridgePanels = ['a1', 'a2', 'a3', 'a4'].map(id => {
        const panel = app.figures.figure4.querySelector(`[data-panel="${id}"]`);
        if (!panel) throw new Error(`Missing bridge panel ${id}`);
        return {
          id,
          holder: Number(panel.querySelector('[data-role="bridge-holder"]').getAttribute('data-opinion')),
          post: Number(panel.querySelector('[data-role="bridge-post"]').getAttribute('data-opinion')),
          opinionQualified: panel.getAttribute('data-opinion-qualified') === 'true',
          postQualified: panel.getAttribute('data-post-qualified') === 'true',
          possibleUnfollow: panel.querySelectorAll('[data-role="possible-unfollow"]').length,
          possibleFollow: panel.querySelectorAll('g[data-role="possible-follow"]').length,
          currentFollow: panel.querySelectorAll('g[data-role="bridge-follow"]').length,
          possibleFollowCompatible: [...panel.querySelectorAll('[data-role="group-agent"]')]
            .filter((_, index) => index === 1 || index === 3)
            .every(node => Math.abs(Number(node.getAttribute('data-opinion')) - Number(panel.querySelector('[data-role="bridge-post"]').getAttribute('data-opinion'))) <= .45),
          classification: panel.querySelector('[data-role="holder-classification"]').textContent,
          agents: panel.querySelectorAll('[data-role="group-agent"]').length
        };
      });
      return result;
    });
    for (const key of ['figure2', 'figure4', 'networks', 'pathway']) {
      assert.ok(structure[key], `missing SVG ${key}`);
      assert.equal(structure[key].forbidden, 0, `${key}: figure must contain no raster/HTML elements`);
      assert.deepEqual(structure[key].nonSvg, [], `${key}: all figure layout must be SVG`);
    }
    for (const p of structure.bridgePanels) {
      assert.equal(p.agents, 8, `${p.id}: expected four agents in each camp`);
      assert.equal(p.holder, p.id === 'a4' ? .55 : 0, `${p.id}: holder opinion must match the example`);
      assert.equal(p.holder === p.post, ['a1', 'a2'].includes(p.id), `${p.id}: post must be distinguished from holder opinion`);
      assert.ok(Math.abs(p.holder - p.post) <= .45, `${p.id}: repost must be within the holder's confidence radius`);
      assert.equal(p.opinionQualified, p.id !== 'a4', `${p.id}: opinion qualification must match the example`);
      assert.equal(p.postQualified, p.id !== 'a3', `${p.id}: post qualification must match the example`);
      assert.equal(p.classification, p.id === 'a3' ? 'O only' : p.id === 'a4' ? 'P only' : 'O/P', `${p.id}: classification must match current qualification`);
      assert.equal(p.possibleFollow, p.id === 'a4' ? 2 : 0, `${p.id}: only a4 has potential follow ties`);
    }
    assert.ok(structure.bridgePanels[2].possibleUnfollow >= 1, 'a3 must mark potentially removed follow ties');
    assert.equal(structure.bridgePanels[3].currentFollow, 2, 'a4 potential follow ties must not count as current followers');
    assert.ok(structure.bridgePanels[3].possibleFollowCompatible, 'a4 potential followers must find the repost compatible');

    // Generate actual PDFs through svg2pdf/jsPDF drawing commands.
    for (const key of ['figure2', 'figure4', 'networks', 'pathway']) {
      const svg = await page.evaluate(key => window.figureApp.exportSVG(key), key);
      assert.match(svg, /<svg\b/, `${key}: SVG export must serialize vector markup`);
      assert.doesNotMatch(svg, /<foreignObject\b|<image\b/, `${key}: export must remain vector`);
      const pdfBase64 = await page.evaluate(async key => {
        const pdf = await window.figureApp.exportPDF(key);
        const bytes = new Uint8Array(pdf.output('arraybuffer'));
        let text = '';
        for (let i = 0; i < bytes.length; i += 32768) text += String.fromCharCode(...bytes.subarray(i, i + 32768));
        return btoa(text);
      }, key);
      const pdfBytes = Buffer.from(pdfBase64, 'base64');
      assert.equal(pdfBytes.subarray(0, 5).toString(), '%PDF-', `${key}: generated file must be PDF`);
      assert.ok(pdfBytes.length > 1000, `${key}: generated PDF is unexpectedly empty`);
      const pdfText = pdfBytes.toString('latin1');
      assert.doesNotMatch(pdfText, /\/Subtype\s*\/Image\b/, `${key}: PDF must contain no raster image objects`);
      assert.match(pdfText, /\/FontFile2\b/, `${key}: PDF must embed its text font`);
      report.exports.push({ figure: key, bytes: pdfBytes.length });
    }

    // Switching views must preserve usable SVG geometry at wide and narrow widths.
    for (const width of [760, 1600]) {
      await page.setViewportSize({ width, height: 1100 });
      for (const key of ['figure2', 'figure4']) {
        await page.locator('#figure-select').selectOption(key);
        const geometry = await page.locator('#preview > svg').evaluate(svg => ({
          key: svg.dataset.figure, width: svg.getBoundingClientRect().width, height: svg.getBoundingClientRect().height
        }));
        assert.equal(geometry.key, key, 'view selector must display the requested figure');
        assert.ok(geometry.width > 0 && geometry.height > 0, 'SVG preview must retain browser geometry');
      }
    }

    // Exercise the visible export button, in addition to the export API above.
    await page.locator('#figure-select').selectOption('figure4');
    const [download] = await Promise.all([
      page.waitForEvent('download', { timeout: 30000 }),
      page.locator('#export-pdf').click()
    ]);
    const downloadedPath = path.join(temporary, 'export-button.pdf');
    await download.saveAs(downloadedPath);
    const downloadedBytes = await fs.readFile(downloadedPath);
    assert.equal(downloadedBytes.subarray(0, 5).toString(), '%PDF-', 'UI download must be a PDF');
    assert.equal(await download.failure(), null, 'PDF export button download failed');
    assert.equal(externalRequests.length, 0, 'self-contained file must not request external libraries or fonts');
    assert.deepEqual(errors, [], 'file:// preview raised JavaScript errors');
    assert.deepEqual(consoleErrors, [], 'file:// preview logged console errors');
    report.file = {
      url: page.url(), offline: true, deterministic: true, seedSwitch: true, seedRestore: true,
      jsonRoundTrip: true, subSeedIsolation: true, nodeDrag: true, pointDrag: true, savedDragRoundTrip: true, vectorStructure: structure, exportButton: true,
      seed: baselineConfig.seed, externalRequests, errors, consoleErrors
    };
    await offline.close();

    // A fresh context and a private ephemeral server prove HTTP/file equivalence.
    server = http.createServer((request, response) => {
      const url = new URL(request.url, 'http://127.0.0.1');
      if (url.pathname !== '/mechanism_figures.html') { response.writeHead(404); response.end(); return; }
      response.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); response.end(html);
    });
    await new Promise((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
    const httpURL = `http://127.0.0.1:${server.address().port}/mechanism_figures.html`;
    const online = await browser.newContext({ viewport: { width: 1600, height: 1100 } });
    const httpErrors = [], httpExternalRequests = [];
    await online.route(/^https?:\/\//, route => {
      const host = new URL(route.request().url()).hostname;
      if (host === '127.0.0.1' || host === 'localhost') return route.continue();
      httpExternalRequests.push(route.request().url());
      return route.abort('internetdisconnected');
    });
    const httpPage = await online.newPage();
    httpPage.on('pageerror', error => httpErrors.push(error.message));
    const response = await httpPage.goto(httpURL, { waitUntil: 'load' });
    assert.ok(response && response.ok(), 'HTTP preview server must serve the canonical HTML');
    await httpPage.waitForFunction(() => !!window.figureApp);
    await httpPage.evaluate(() => window.figureApp.ready);
    const httpSVG = await httpPage.evaluate(() => new XMLSerializer().serializeToString(window.figureApp.figures.figure2));
    assert.equal(httpSVG, baseline, 'HTTP and file previews must produce identical SVG');
    assert.deepEqual(httpErrors, [], 'HTTP preview raised JavaScript errors');
    assert.deepEqual(httpExternalRequests, [], 'HTTP preview requested external dependencies');
    report.http = { url: httpPage.url(), status: response.status(), matchesFile: true, errors: httpErrors, externalRequests: httpExternalRequests };
    await online.close();
    report.passed = true;
    console.log(JSON.stringify({
      passed: true, browser: report.browserVersion, vectorPDFs: report.exports.length,
      checks: ['file:// offline', 'seed reproducibility', 'browser controls', 'sub-seed isolation', 'node and point dragging', 'saved drag JSON round-trip', 'pure SVG', 'bridge opinions and posts', 'vector PDF export button', 'HTTP equivalence']
    }, null, 2));
  } finally {
    try {
      if (browser) await browser.close();
    } finally {
      try {
        if (server?.listening) await new Promise((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
      } finally {
        await fs.rm(temporary, { recursive: true, force: true });
      }
    }
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
