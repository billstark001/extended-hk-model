/* Build a single, offline-capable HTML; no CDN, fetch or JS module loader. */
const fs = require('node:fs'); const path = require('node:path'); const root = path.resolve(__dirname, '..');
const read = p => fs.readFileSync(path.join(root, p), 'utf8');
const fontNames = { normal: 'DejaVuSerif.ttf' };
const fonts = Object.fromEntries(Object.entries(fontNames).map(([key, file]) => [key, fs.readFileSync(path.join(root, 'vendor', file)).toString('base64')]));
const sources = ['node_modules/jspdf/dist/jspdf.umd.min.js', 'node_modules/svg2pdf.js/dist/svg2pdf.umd.min.js', 'src/toolkit.js', 'src/pathways.js', 'src/bridge.js', 'src/export.js', 'src/app.js'];
const script = source => '<script>\n' + source.replace(/<\/script/gi, '<\\/script') + '\n</script>';
const bundle = script('window.FONT_DATA=' + JSON.stringify(fonts) + ';window.MATH_DATA=' + read('src/math-data.json') + ';') + sources.map(file => script(read(file).replace(/\/\/# sourceMappingURL=.*$/gm, ''))).join('\n');
fs.writeFileSync(path.join(root, 'mechanism_figures.html'), read('src/page.html').replace('<!-- BUNDLED_SCRIPTS -->', bundle));
console.log('Built mechanism_figures.html (standalone offline editor).');
