/* Small, deterministic SVG drawing primitives shared by the paper schematics.
 * Geometry is specified in SVG user units; no HTML layout is measured.
 */
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const FONT = 'DejaVu Serif';

  function el(parent, tag, attrs = {}) {
    const element = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([name, value]) => {
      if (value !== undefined && value !== null) element.setAttribute(name, String(value));
    });
    if (parent) parent.appendChild(element);
    return element;
  }

  function svg(width, height, title = '') {
    const root = el(null, 'svg', {
      xmlns: NS, width, height, viewBox: `0 0 ${width} ${height}`,
      'font-family': FONT, 'font-size': 16, fill: '#252b34',
      'stroke-linecap': 'round', 'stroke-linejoin': 'round',
      role: 'img', 'aria-label': title
    });
    if (title) el(root, 'title').textContent = title;
    el(root, 'rect', { x: 0, y: 0, width, height, fill: '#fff', stroke: 'none', 'data-role': 'background' });
    return root;
  }

  const group = (parent, attrs = {}) => el(parent, 'g', attrs);
  function text(parent, x, y, value, size = 16, attrs = {}) {
    const node = el(parent, 'text', {
      x, y, 'font-family': FONT, 'font-size': size,
      'font-style': 'normal', 'font-weight': 'normal', fill: '#252b34', stroke: 'none', ...attrs
    });
    node.textContent = String(value);
    return node;
  }
  const line = (parent, x1, y1, x2, y2, attrs = {}) => el(parent, 'line', {
    x1, y1, x2, y2, fill: 'none', stroke: '#252b34', 'stroke-width': 1.2, ...attrs
  });
  const circle = (parent, cx, cy, r, attrs = {}) => el(parent, 'circle', {
    cx, cy, r, fill: '#ddd', stroke: '#fff', 'stroke-width': 1, ...attrs
  });

  // Polygon arrowheads avoid marker transforms and preserve exact PDF geometry.
  function arrow(parent, x1, y1, x2, y2, attrs = {}) {
    const { headSize, ...drawingAttrs } = attrs;
    const g = group(parent, { 'data-role': attrs['data-role'] || 'arrow' });
    const length = Math.hypot(x2 - x1, y2 - y1);
    if (length === 0) return g;
    const ux = (x2 - x1) / length, uy = (y2 - y1) / length;
    const width = Number(attrs['stroke-width'] || 1.2);
    const head = Math.min(length, Number(headSize || 4.5 + width * 1.3));
    const bx = x2 - head * ux, by = y2 - head * uy;
    const half = head * 0.43;
    line(g, x1, y1, bx + ux * 0.5, by + uy * 0.5, drawingAttrs);
    el(g, 'polygon', {
      points: `${x2},${y2} ${bx - uy * half},${by + ux * half} ${bx + uy * half},${by - ux * half}`,
      fill: attrs.stroke || '#252b34', stroke: 'none',
      ...(attrs.opacity !== undefined ? { opacity: attrs.opacity } : {})
    });
    return g;
  }

  // MathText outlines use the same Computer Modern glyphs and layout as the
  // manuscript's Matplotlib figures. Their baseline is y=0 in font coordinates.
  function formula(parent, x, y, key, size = 18, attrs = {}) {
    const entry = window.MATH_DATA && window.MATH_DATA[key];
    if (!entry || !entry.d) throw new Error(`Missing Computer Modern formula: ${key}`);
    const { 'text-anchor': anchor = 'start', ...drawingAttrs } = attrs;
    const scale = size / 100;
    const offset = entry.width * scale * (anchor === 'middle' ? 0.5 : anchor === 'end' ? 1 : 0);
    const fill = drawingAttrs.fill || '#252b34';
    const g = group(parent, {
      fill, stroke: 'none', role: 'img',
      'aria-label': entry.label || key, 'data-formula': key, ...drawingAttrs
    });
    el(g, 'path', {
      d: entry.d, transform: `translate(${x - offset},${y}) scale(${scale},${-scale})`,
      fill, stroke: 'none'
    });
    return g;
  }

  function math(parent, x, y, base, sub, size = 18, attrs = {}) {
    const key = sub === undefined || sub === null || sub === '' ? String(base) : `${base}_${sub}`;
    return formula(parent, x, y, key, size, attrs);
  }

  function color(value) {
    const v = Math.max(-1, Math.min(1, Number(value)));
    const ends = v < 0 ? [[59, 111, 186], [221, 221, 221]] : [[221, 221, 221], [198, 79, 70]];
    const fraction = v < 0 ? v + 1 : v;
    return '#' + ends[0].map((c, i) => Math.round(c + (ends[1][i] - c) * fraction).toString(16).padStart(2, '0')).join('');
  }

  function rng(seed) {
    let state = 2166136261;
    for (const ch of String(seed)) state = Math.imul(state ^ ch.charCodeAt(0), 16777619) >>> 0;
    return function () {
      let z = state += 0x6D2B79F5;
      z = Math.imul(z ^ z >>> 15, z | 1);
      z ^= z + Math.imul(z ^ z >>> 7, z | 61);
      return ((z ^ z >>> 14) >>> 0) / 4294967296;
    };
  }

  function trimLine(x1, y1, x2, y2, start = 0, end = start) {
    const distance = Math.hypot(x2 - x1, y2 - y1);
    if (!distance) return [x1, y1, x2, y2];
    const ux = (x2 - x1) / distance, uy = (y2 - y1) / distance;
    return [x1 + start * ux, y1 + start * uy, x2 - end * ux, y2 - end * uy];
  }

  window.Schematic = { svg, el, group, text, line, circle, arrow, math, formula, color, rng, trimLine };
})();
