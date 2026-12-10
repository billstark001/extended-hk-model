/* Export the same SVG used by the offline editor through svg2pdf drawing calls. */
const fs = require('node:fs/promises'); const path = require('node:path'); const { pathToFileURL } = require('node:url'); const { launchBrowser } = require('./browser.cjs');
const root = path.resolve(__dirname, '..');
async function main() {
  const args = process.argv.slice(2); let output = path.join(root, 'exports'), configPath;
  for (let i = 0; i < args.length; i++) { if (args[i] === '--output') output = path.resolve(args[++i]); else if (args[i] === '--config') configPath = path.resolve(args[++i]); else throw new Error(`Unknown option: ${args[i]}`); }
  const config = configPath ? JSON.parse(await fs.readFile(configPath, 'utf8')) : null;
  const browser = await launchBrowser();
  try {
    const page = await browser.newPage(); await page.route(/^https?:\/\//, r => r.abort()); await page.goto(pathToFileURL(path.join(root, 'mechanism_figures.html')).href); await page.evaluate(() => figureApp.ready);
    if (config) await page.evaluate(value => figureApp.setConfig(value), config);
    await fs.mkdir(output, { recursive: true });
    const stems = { figure2: 'figure2', figure4: 'figure4_bridge_mechanism', networks: 'example_networks', pathway: 'grad_index_illust' };
    for (const [key, stem] of Object.entries(stems)) {
      const svg = await page.evaluate(key => figureApp.exportSVG(key), key); await fs.writeFile(path.join(output, stem + '.svg'), svg);
      const base64 = await page.evaluate(async key => (await figureApp.exportPDF(key)).output('datauristring').split(',')[1], key); await fs.writeFile(path.join(output, stem + '.pdf'), Buffer.from(base64, 'base64'));
    }
    const actual = await page.evaluate(() => figureApp.getConfig()); await fs.writeFile(path.join(output, 'schematic-config.json'), JSON.stringify(actual, null, 2) + '\n');
    console.log(`Exported four SVG/PDF pairs (seed ${actual.seed}) to ${output}`);
  } finally { await browser.close(); }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
