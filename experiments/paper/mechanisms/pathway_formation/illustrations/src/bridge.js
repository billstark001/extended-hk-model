/* Figure 4: a schematic of compatible inputs through a bridge holder.
 * All coordinates, text and legends are SVG elements. No DOM measurements,
 * animation, force simulation or unseeded random choices enter the drawing.
 * Arrow direction is follower -> followee, as in the model's directed graph.
 */
(function () {
  'use strict';

  window.drawBridgeMechanism = function (config) {
    const S = window.Schematic;
    const width = 1200, height = 250;
    const svg = S.svg(width, height, 'Bridge mechanism: compatible input, groups moving closer, and loss or gain of post qualification with reposting');
    const fs = Number(config.fontScale || 1);
    const lw = Number(config.lineWidth || 1);
    const radius = Number(config.nodeRadius || 6) + 2;
    const gap = Number(config.bridgeGap === undefined ? 0.36 : config.bridgeGap);
    const postValue = Number(config.postOpinion === undefined ? 0.36 : config.postOpinion);
    const random = S.rng(Number(config.seed ?? 202603) + 4104);
    const jitter = Array.from({ length: 9 }, () => [(random() - 0.5) * 10, (random() - 0.5) * 10]);
    const ink = '#252b34', muted = '#67717e', edge = '#87919b', lost = '#aa563e', gainedEdge = '#3f8b64';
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
      ['a1', 'Compatible bridge'],
      ['a2', 'Groups move closer'],
      ['a3', 'Post qualification lost'],
      ['a4', 'Post qualification gained']
    ];

    function panel(index) {
      const g = S.group(svg, { transform: `translate(${index * 300},0)`, 'data-panel': headings[index][0] });
      text(g, 18, 29, `(${headings[index][0]})`, 17, { 'text-anchor': 'start', 'data-role': 'panel-label' });
      text(g, 63, 29, headings[index][1], 15, { 'text-anchor': 'start', 'data-role': 'panel-title' });
      return g;
    }

    function drawGrouped(index, converged, reposted, gained = false) {
      const g = panel(index);
      const campOffset = converged ? 14 : 0;
      const positions = [
        [48 + campOffset, 125], [87 + campOffset, 150], [49 + campOffset, 187], [90 + campOffset, 212],
        [212 - campOffset, 125], [251 - campOffset, 150], [210 - campOffset, 187], [252 - campOffset, 212],
        [150, 165]
      ].map((p, i) => [p[0] + jitter[i][0], p[1] + jitter[i][1]]);
      const holder = positions[8];
      const currentGap = converged ? gap * 0.32 : gap;
      const post = gained ? 0.11 : reposted ? postValue : 0;
      const holderOpinion = gained ? 0.55 : 0;
      const spread = converged ? 0.02 : 0.035;
      const opinions = [-currentGap - spread, -currentGap + spread, -currentGap, -currentGap + spread,
      currentGap - spread, currentGap + spread, currentGap, currentGap - spread, holderOpinion];
      const middle = value => value > -currentGap + spread && value < currentGap - spread;
      // The holder is outside both cores. For the core repost, only the left
      // audience receives opposite-core provenance; right-side acceptance alone
      // does not give this within-core signal a bridge role.
      const source = gained ? 'outside' : reposted ? 'right' : 'holder';
      const recipients = gained ? [4, 6] : [1, 3, 4, 6];
      const opinionQualified = recipients.some(i => middle(holderOpinion) && Math.abs(opinions[i] - holderOpinion) <= 0.45);
      const postQualified = recipients.some(i => (middle(post) || (source === 'right' && i < 4)) && Math.abs(opinions[i] - post) <= 0.45);
      g.setAttribute('data-opinion-qualified', opinionQualified);
      g.setAttribute('data-post-qualified', postQualified);
      g.setAttribute('data-source', source);
      text(g, 58, 110, 'Left core', 11.5, { 'text-anchor': 'middle', fill: muted });
      text(g, 239, 110, 'Right core', 11.5, { 'text-anchor': 'middle', fill: muted });

      // Small group envelopes clarify topology; their boundaries encode no data.
      S.el(g, 'ellipse', { cx: 69 + campOffset, cy: 169, rx: 49, ry: 61, fill: S.color(-currentGap), 'fill-opacity': 0.07, stroke: 'none' });
      S.el(g, 'ellipse', { cx: 231 - campOffset, cy: 169, rx: 49, ry: 61, fill: S.color(currentGap), 'fill-opacity': 0.07, stroke: 'none' });
      [[0, 1], [1, 2], [2, 0], [2, 3], [3, 1], [4, 5], [5, 6], [6, 4], [6, 7], [7, 5]].forEach(([a, b]) => follow(g, positions[a], positions[b]));
      recipients.forEach(i => {
        const incompatible = reposted && Math.abs(opinions[i] - post) > 0.45;
        const bridgeRole = middle(post) || (source === 'right' && i < 4);
        follow(g, positions[i], holder, {
          stroke: incompatible ? lost : bridgeRole ? ink : edge,
          'stroke-width': 1.65 * lw,
          ...(incompatible ? { 'stroke-dasharray': '5 4', 'data-role': 'possible-unfollow' } : { 'data-role': 'bridge-follow' })
        });
      });
      // These green arrows are possible future follow ties, not members of
      // the current recipient set used to determine O/P qualification above.
      if (gained) [1, 3].forEach(i => follow(g, positions[i], holder, {
        stroke: gainedEdge, 'stroke-width': 1.65 * lw, 'stroke-dasharray': '5 4',
        'data-role': 'possible-follow'
      }));
      positions.forEach((p, i) => node(g, p, opinions[i], i === 8 ? { stroke: ink, 'stroke-width': 1.8 * lw, 'data-role': 'bridge-holder' } : { 'data-role': 'group-agent' }));

      // The post is a separate glyph, attached to but never conflated with x_j.
      const cardX = 104, cardY = 70, cardW = 92, cardH = 43;
      line(g, [holder[0], holder[1] - radius - 3], [150, cardY + cardH], { stroke: muted, 'stroke-width': 0.9 * lw });
      const card = S.group(g, { 'data-role': 'bridge-post', 'data-opinion': post });
      S.el(card, 'rect', { x: cardX, y: cardY, width: cardW, height: cardH, rx: 3, fill: '#fff', stroke: ink, 'stroke-width': 1.2 * lw });
      S.el(card, 'rect', { x: cardX + 5, y: cardY + 5, width: cardW - 10, height: 15, fill: S.color(post), stroke: 'none' });
      S.formula(card, 150, cardY + 34, post === 0 ? 'tau=0' : `tau=${post.toFixed(2)}`, 13.5 * fs, { 'text-anchor': 'middle' });
      text(g, 150, 62, gained ? 'repost: outside cores' : reposted ? 'repost: right core' : 'own post', 12, { 'text-anchor': 'middle', fill: muted });
      const labelX = holder[0] + 15;
      S.formula(g, labelX, holder[1] + 30, gained ? 'x_j=0.55' : 'x_j=0', 15 * fs, { 'text-anchor': 'middle', 'data-role': 'holder-opinion' });
      const qualification = opinionQualified && postQualified ? 'O/P' : opinionQualified ? 'O only' : 'P only';
      text(g, labelX, holder[1] + 48, qualification, 12.5, { 'text-anchor': 'middle', 'data-role': 'holder-classification' });

      if (converged) {
        S.arrow(g, 49, 236, 103, 236, { stroke: ink, 'stroke-width': 1.3 * lw });
        S.arrow(g, 251, 236, 197, 236, { stroke: ink, 'stroke-width': 1.3 * lw });
      }
      return g;
    }
    drawGrouped(0, false, false);
    drawGrouped(1, true, false);
    drawGrouped(2, false, true);
    drawGrouped(3, false, true, true);

    return svg;
  };
})();
