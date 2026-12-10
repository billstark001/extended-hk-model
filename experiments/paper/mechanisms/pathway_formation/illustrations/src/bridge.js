/* Figure 4: a schematic of compatible inputs through a bridge holder.
 * All coordinates, text and legends are SVG elements. No DOM measurements,
 * animation, force simulation or unseeded random choices enter the drawing.
 * Arrow direction is follower -> followee, as in the model's directed graph.
 */
(function () {
  'use strict';

  window.drawBridgeMechanism = function (config) {
    const S = window.Schematic;
    const width = 1200, height = 370;
    const svg = S.svg(width, height, 'Bridge mechanism: undifferentiated network, bridge formation, convergence without reposting and loss of post compatibility with reposting');
    const fs = Number(config.fontScale || 1);
    const lw = Number(config.lineWidth || 1);
    const radius = Number(config.nodeRadius || 6) + 2;
    const gap = Number(config.bridgeGap === undefined ? 0.36 : config.bridgeGap);
    const postValue = Number(config.postOpinion === undefined ? 0.75 : config.postOpinion);
    const random = S.rng(Number(config.seed ?? 202603) + 4104);
    const jitter = Array.from({ length: 9 }, () => [(random() - 0.5) * 10, (random() - 0.5) * 10]);
    const ink = '#252b34', muted = '#67717e', edge = '#87919b', lost = '#aa563e';
    const text = (g, x, y, value, size = 15, attrs = {}) => S.text(g, x, y, value, size * fs, { fill: ink, ...attrs });
    const line = (g, a, b, attrs = {}) => S.line(g, a[0], a[1], b[0], b[1], { 'stroke-width': 1.2 * lw, stroke: edge, ...attrs });

    function node(g, p, opinion, attrs = {}) {
      return S.circle(g, p[0], p[1], radius, { fill: S.color(opinion), stroke: '#fff', 'stroke-width': 1.6 * lw, 'data-opinion': opinion, ...attrs });
    }

    function follow(g, a, b, attrs = {}) {
      const dx = b[0] - a[0], dy = b[1] - a[1], length = Math.hypot(dx, dy);
      const ux = dx / length, uy = dy / length;
      S.arrow(g, a[0] + ux * (radius + 1), a[1] + uy * (radius + 1),
        b[0] - ux * (radius + 3), b[1] - uy * (radius + 3),
        { stroke: edge, 'stroke-width': 1.25 * lw, ...attrs });
    }

    const headings = [
      ['a1', 'Undifferentiated network'],
      ['a2', 'Two groups + bridge'],
      ['a3', 'No reposting'],
      ['a4', 'With reposting']
    ];

    function panel(index) {
      const g = S.group(svg, { transform: `translate(${index * 300},0)`, 'data-panel': headings[index][0] });
      text(g, 18, 29, `(${headings[index][0]})`, 17, { 'text-anchor': 'start', 'data-role': 'panel-label' });
      text(g, 63, 29, headings[index][1], 15, { 'text-anchor': 'start', 'data-role': 'panel-title' });
      if (index >= 2) S.formula(g, 63, 55, index === 2 ? 'p=0' : 'p>0', 16 * fs, { 'text-anchor': 'start' });
      return g;
    }

    // a1: interleaved opinions, without a distinguished intermediate holder.
    const g1 = panel(0);
    const initial = Array.from({ length: 9 }, (_, i) => {
      const angle = i * 2 * Math.PI / 9 - Math.PI / 2;
      const r = i === 8 ? 24 : 85;
      return [150 + r * Math.cos(angle) + jitter[i][0], 180 + r * Math.sin(angle) + jitter[i][1]];
    });
    [[0, 2], [0, 4], [1, 3], [1, 7], [2, 5], [2, 8], [3, 6], [4, 7], [4, 8], [5, 0], [5, 7], [6, 1], [6, 8], [7, 2], [8, 3]].forEach(([a, b]) => follow(g1, initial[a], initial[b]));
    [-0.78, 0.32, -0.24, 0.85, -0.58, 0.04, 0.61, -0.07, 0.48].forEach((v, i) => node(g1, initial[i], v));
    text(g1, 150, 303, 'Dispersed opinions', 15, { 'text-anchor': 'middle' });
    text(g1, 150, 327, 'mixed follow ties', 15, { 'text-anchor': 'middle', fill: muted });

    function drawGrouped(index, converged, reposted) {
      const g = panel(index);
      const campOffset = converged ? 14 : 0;
      const positions = [
        [48 + campOffset, 148], [87 + campOffset, 179], [49 + campOffset, 220], [90 + campOffset, 247],
        [212 - campOffset, 148], [251 - campOffset, 179], [210 - campOffset, 220], [252 - campOffset, 247],
        [150, 194]
      ].map((p, i) => [p[0] + jitter[i][0], p[1] + jitter[i][1]]);
      const holder = positions[8];
      const currentGap = converged ? gap * 0.32 : gap;
      const post = reposted ? postValue : 0;
      const spread = converged ? 0.02 : 0.035;
      const opinions = [-currentGap - spread, -currentGap + spread, -currentGap, -currentGap + spread,
      currentGap - spread, currentGap + spread, currentGap, currentGap - spread, 0];

      // Small group envelopes clarify topology; their boundaries encode no data.
      S.el(g, 'ellipse', { cx: 69 + campOffset, cy: 198, rx: 49, ry: 73, fill: S.color(-currentGap), 'fill-opacity': 0.07, stroke: 'none' });
      S.el(g, 'ellipse', { cx: 231 - campOffset, cy: 198, rx: 49, ry: 73, fill: S.color(currentGap), 'fill-opacity': 0.07, stroke: 'none' });
      [[0, 1], [1, 2], [2, 0], [2, 3], [3, 1], [4, 5], [5, 6], [6, 4], [6, 7], [7, 5]].forEach(([a, b]) => follow(g, positions[a], positions[b]));
      [1, 3, 4, 6].forEach(i => {
        const incompatible = reposted && Math.abs(opinions[i] - post) > 0.45;
        follow(g, positions[i], holder, {
          stroke: incompatible ? lost : ink,
          'stroke-width': 1.65 * lw,
          ...(incompatible ? { 'stroke-dasharray': '5 4', 'data-role': 'possible-unfollow' } : { 'data-role': 'bridge-follow' })
        });
      });
      positions.forEach((p, i) => node(g, p, opinions[i], i === 8 ? { stroke: ink, 'stroke-width': 1.8 * lw, 'data-role': 'bridge-holder' } : { 'data-role': 'group-agent' }));

      // The post is a separate glyph, attached to but never conflated with x_j.
      const cardX = 104, cardY = 103, cardW = 92, cardH = 48;
      line(g, [holder[0], holder[1] - radius - 3], [150, cardY + cardH], { stroke: muted, 'stroke-width': 0.9 * lw });
      const card = S.group(g, { 'data-role': 'bridge-post', 'data-opinion': post });
      S.el(card, 'rect', { x: cardX, y: cardY, width: cardW, height: cardH, rx: 3, fill: '#fff', stroke: ink, 'stroke-width': 1.2 * lw });
      S.el(card, 'rect', { x: cardX + 5, y: cardY + 5, width: cardW - 10, height: 15, fill: S.color(post), stroke: 'none' });
      S.formula(card, 150, cardY + 36, post === 0 ? 'tau=0' : `tau=${post.toFixed(2)}`, 13.5 * fs, { 'text-anchor': 'middle' });
      text(g, 150, 96, reposted ? 'reposted content' : 'own post', 12.5, { 'text-anchor': 'middle', fill: muted });
      text(g, holder[0], holder[1] + 32, 'bridge', 12, { 'text-anchor': 'middle' });
      S.formula(g, 150, 280, 'x_j=0', 15 * fs, { 'text-anchor': 'middle' });

      if (converged) {
        S.arrow(g, 49, 292, 103, 292, { stroke: ink, 'stroke-width': 1.3 * lw });
        S.arrow(g, 251, 292, 197, 292, { stroke: ink, 'stroke-width': 1.3 * lw });
        text(g, 150, 313, 'Groups move closer', 15, { 'text-anchor': 'middle' });
        text(g, 150, 336, 'compatible bridge inputs', 13.5, { 'text-anchor': 'middle', fill: muted });
      } else if (reposted) {
        const leftLost = [1, 3].every(i => Math.abs(opinions[i] - post) > 0.45);
        const rightLost = [4, 6].every(i => Math.abs(opinions[i] - post) > 0.45);
        const affected = leftLost && rightLost ? 'Both groups:' : leftLost ? 'Left group:' : rightLost ? 'Right group:' : 'Both groups:';
        const state = leftLost || rightLost ? 'post compatibility lost' : 'post remains compatible';
        text(g, 150, 307, affected, 14, { 'text-anchor': 'middle' });
        text(g, 150, 329, state, 13.5, { 'text-anchor': 'middle', fill: leftLost || rightLost ? lost : muted });
        if (leftLost || rightLost) text(g, 150, 351, 'dashed ties: may unfollow', 12.8, { 'text-anchor': 'middle', fill: muted });
      } else {
        text(g, 150, 306, 'Bridge opinion and post', 14, { 'text-anchor': 'middle' });
        text(g, 150, 329, 'compatible with both groups', 13.5, { 'text-anchor': 'middle', fill: muted });
      }
      return g;
    }
    drawGrouped(1, false, false);
    drawGrouped(2, true, false);
    drawGrouped(3, false, true);

    return svg;
  };
})();
