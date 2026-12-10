/* Pure-vector SVG -> PDF export. jsPDF and svg2pdf.js are bundled locally.
 * The build embeds the same DejaVu TTFs for browser, SVG and PDF output.
 */
(function () {
  'use strict';
  const FONT = 'DejaVu Serif';
  const NS = 'http://www.w3.org/2000/svg';

  function fontData() {
    if (!window.FONT_DATA || !window.FONT_DATA.normal) {
      throw new Error('Embedded DejaVu Serif fonts are missing. Rebuild the standalone HTML.');
    }
    return window.FONT_DATA;
  }

  function svgString(svg) {
    const data = fontData();
    const copy = svg.cloneNode(true);
    copy.setAttribute('xmlns', NS);
    copy.setAttribute('font-family', FONT);
    let defs = copy.querySelector('defs');
    if (!defs) {
      defs = document.createElementNS(NS, 'defs');
      copy.insertBefore(defs, copy.firstChild);
    }
    const style = document.createElementNS(NS, 'style');
    style.textContent = `@font-face{font-family:'${FONT}';font-style:normal;font-weight:400;src:url(data:font/ttf;base64,${data.normal}) format('truetype');}`;
    defs.insertBefore(style, defs.firstChild);
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(copy);
  }

  function download(textOrBlob, filename, mime = 'application/octet-stream') {
    const blob = textOrBlob instanceof Blob ? textOrBlob : new Blob([textOrBlob], { type: mime });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function pdf(svg) {
    const data = fontData();
    if (!window.jspdf || !window.jspdf.jsPDF) throw new Error('The bundled jsPDF library is unavailable.');
    const viewBox = svg.getAttribute('viewBox').split(/[ ,]+/).map(Number);
    const width = viewBox[2], height = viewBox[3];
    if (!(width > 0 && height > 0)) throw new Error('The SVG must have a positive viewBox.');
    const doc = new window.jspdf.jsPDF({
      unit: 'pt', format: [width, height], orientation: width > height ? 'landscape' : 'portrait',
      compress: true, putOnlyUsedFonts: true, floatPrecision: 16
    });
    doc.addFileToVFS('DejaVuSerif.ttf', data.normal);
    doc.addFont('DejaVuSerif.ttf', FONT, 'normal');
    doc.setFont(FONT, 'normal');
    doc.setProperties({ title: svg.querySelector('title')?.textContent || 'Paper schematic', creator: 'SVG schematics / svg2pdf.js' });
    if (document.fonts) await document.fonts.ready;
    if (typeof doc.svg !== 'function') throw new Error('The bundled svg2pdf.js library is unavailable.');
    await doc.svg(svg, { x: 0, y: 0, width, height });
    return doc;
  }

  function saveSVG(svg, filename = 'schematic.svg') {
    download(svgString(svg), filename, 'image/svg+xml;charset=utf-8');
  }
  async function savePDF(svg, filename = 'schematic.pdf') {
    const doc = await pdf(svg);
    doc.save(filename);
    return doc;
  }

  window.FigureExport = { svgString, download, pdf, saveSVG, savePDF };
})();
