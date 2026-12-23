/* The hub vision's chart kit (2026-12-03, after the owner's critique «Очень мало визуализаций и графики. Перегруз
   текстом»). Shared by concept.html and board.html, injected at build time in place of the VIZ marker.

   Rules it keeps (the dataviz method and the project's report format):
   - every chart lays out at its container's real width (1 unit = 1 px), so text stays readable on a phone;
   - a value drawn as a mark also gets a direct label; descriptions live in the tip, which opens on hover, on keyboard
     focus and on tap (a phone has no hover);
   - status colours mean status only (good, warn, bad) and always come with a shape; roles use three group colours
     (owner, lead, agents) that pass the colour-vision check on every pair, and every role is also named in text;
   - thin marks, 4 px rounded data ends, hairline solid grids, 2 px surface gaps. */
const V = (function(){
  "use strict";
  const NS = "http://www.w3.org/2000/svg";
  const K = {ink: "#eaf0fb", ink2: "#c3cee4", mute: "#8a99b8", grid: "#22305a", surf: "#0f1730", track: "#1a2346",
    good: "#0aac23", goodT: "#9ff0ae", warn: "#fbb315", warnT: "#ffd27a", bad: "#dc3c3d", badT: "#ffb0b0",
    run: "#7b8cff", queue: "#4d5888", off: "#6c7aa8", owner: "#d28e05", ownerT: "#ffd27a", lead: "#338ced", agent: "#00a888",
    brand: "#8ab6ff"};
  // item states: colour, shape, word
  const ST = {done: [K.good, "✓", "готово"], run: [K.run, "■", "в работе"], queue: [K.queue, "○", "в очереди"],
    stop: [K.bad, "▲", "стоит"], off: [K.off, "◇", "вне плана"], owner: [K.owner, "●", "ждёт владельца"]};
  const GROUP = {owner: K.owner, lead: K.lead, agent: K.agent, sys: K.off};

  function s(tag, a, p, t){ const e = document.createElementNS(NS, tag); if (a) for (const k in a) e.setAttribute(k, a[k]);
    if (t != null) e.textContent = t; if (p) p.appendChild(e); return e; }
  function h(tag, a, p, html){ const e = document.createElement(tag); if (a) for (const k in a) e.setAttribute(k, a[k]);
    if (html != null) e.innerHTML = html; if (p) p.appendChild(e); return e; }
  const esc = x => String(x == null ? "" : x).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  const num = (v, d) => Number(v).toFixed(d == null ? 0 : d).replace(".", ",");

  // ---- the svg at the container's width; height is set by the caller with fit()
  function svg(el, hgt, label){ el.innerHTML = ""; const W = Math.max(240, Math.round(el.getBoundingClientRect().width || el.clientWidth || 640));
    const v = s("svg", {viewBox: `0 0 ${W} ${hgt}`, width: "100%", class: "vz", role: "img"}, el);
    if (label) v.setAttribute("aria-label", label); v.W = W; v.H = hgt; return v; }
  function fit(v, hgt){ v.H = hgt; v.setAttribute("viewBox", `0 0 ${v.W} ${hgt}`); }
  // inline style, because a host stylesheet rule such as "svg text {fill; font}" outranks presentation attributes
  const FONT = '"Segoe UI",system-ui,-apple-system,Roboto,Arial,sans-serif';
  function T(p, x, y, str, o){ o = o || {}; const e = s("text", {x, y, "text-anchor": o.a || "start",
    style: `fill:${o.c || K.ink2};font-size:${o.fs || 12.5}px;font-weight:${o.fw || 400};font-family:${FONT}`}, p, str); if (o.cls) e.setAttribute("class", o.cls); return e; }
  // cut a label to a pixel width (an estimate: Cyrillic at about 0.55 em per character); the tip keeps the full text
  function cut(str, px, fs){ str = String(str); const n = Math.max(3, Math.floor(px / ((fs || 12.5) * 0.55))); return str.length <= n ? str : str.slice(0, n - 1).trimEnd() + "…"; }
  // a bar with a 4 px rounded data end and a square base
  function bar(p, x, y, w, hh, color){ w = Math.max(0, w); const r = Math.min(4, w / 2, hh / 2);
    return s("path", {d: `M${x},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + hh - r} Q${x + w},${y + hh} ${x + w - r},${y + hh} H${x} Z`, fill: color}, p); }
  function rrect(p, x, y, w, hh, r, a){ return s("rect", Object.assign({x, y, width: Math.max(0, w), height: Math.max(0, hh), rx: r}, a), p); }

  // ---- the tip: hover, focus and tap show the same text
  const tipEl = () => document.getElementById("tip");
  function place(t, x, y){ const w = t.offsetWidth, hh = t.offsetHeight; let X = x + 14, Y = y + 14;
    if (X + w > innerWidth - 8) X = Math.max(8, x - w - 14); if (Y + hh > innerHeight - 8) Y = Math.max(8, y - hh - 14);
    t.style.left = X + "px"; t.style.top = Y + "px"; }
  function tip(node, html){ if (!html) return node;
    const show = (x, y) => { const t = tipEl(); if (!t) return; t.innerHTML = typeof html === "function" ? html() : html; t.style.display = "block"; place(t, x, y); };
    const hide = () => { const t = tipEl(); if (t) t.style.display = "none"; };
    node.addEventListener("mousemove", e => show(e.clientX, e.clientY));
    node.addEventListener("mouseleave", hide);
    node.setAttribute("tabindex", "0");
    node.addEventListener("focus", () => { const r = node.getBoundingClientRect(); show(r.left + Math.min(40, r.width / 2), r.bottom - 6); });
    node.addEventListener("blur", hide);
    node.addEventListener("click", e => { if (e.target.closest && e.target.closest("a")) return; e.stopPropagation(); show(e.clientX, e.clientY); });
    node.style.cursor = "help"; return node; }
  document.addEventListener("click", () => { const t = tipEl(); if (t) t.style.display = "none"; });

  // ---- an HTML legend: shape and word for every colour
  function legend(el, items, cls){ const d = h("div", {class: "vz-leg" + (cls ? " " + cls : "")}, el);
    items.forEach(([word, color, shape]) => h("span", null, d, `<i style="color:${color}">${shape || "■"}</i>${esc(word)}`)); return d; }

  // ---- horizontal bars: one row per thing, a badge, a label, a bar from one baseline, a direct value label
  function bars(el, rows, o){ o = o || {}; const rh = o.rowH || 30, top = o.top == null ? 6 : o.top;
    const v = svg(el, top + rows.length * rh + (o.target != null ? 20 : 6), o.aria); const W = v.W;
    const bw = rows.some(r => r.badge) ? (o.badgeW || 42) : 0;
    const lw = Math.min(o.labelW || 200, Math.round(W * (W < 420 ? 0.44 : 0.36))), vw = o.valW || 74;
    const x0 = lw + 8, x1 = W - vw, max = o.max || Math.max(1e-9, ...rows.map(r => r.value));
    const X = val => x0 + (x1 - x0) * Math.max(0, Math.min(val, max)) / max;
    if (o.target != null){ const tx = X(o.target); s("line", {x1: tx, x2: tx, y1: top - 2, y2: top + rows.length * rh + 2, stroke: K.mute, "stroke-dasharray": "4 3"}, v);
      T(v, Math.min(tx, W - 4), top + rows.length * rh + 15, o.targetText || "", {a: tx > W - 80 ? "end" : "middle", fs: 11.5, c: K.mute}); }
    rows.forEach((r, i) => { const y = top + i * rh, cy = y + rh / 2, g = s("g", {class: "vz-row"}, v);
      s("rect", {x: 0, y, width: W, height: rh, fill: "transparent"}, g);
      if (r.badge){ rrect(g, 0, cy - 10, bw - 6, 20, 5, {fill: r.badgeColor || "#2b3f9a"}); T(g, (bw - 6) / 2, cy + 4, r.badge, {a: "middle", fs: 11.5, fw: 700, c: "#fff"}); }
      T(g, bw, cy + 4.5, cut(r.label, lw - bw - 6, 12.5), {c: K.ink, fs: 12.5});
      rrect(g, x0, cy - 4, x1 - x0, 8, 4, {fill: K.track});
      const w = r.value > 0 ? Math.max(4, X(r.value) - x0) : 0;
      if (w) bar(g, x0, cy - 4, w, 8, r.color || K.run);
      T(g, x0 + w + 7, cy + 4.5, r.text != null ? r.text : num(r.value, o.d), {fw: 600, c: r.textColor || K.ink, fs: 12.5});
      tip(g, r.tip); });
    return v; }

  // ---- a waffle: one square per thing, coloured by state, shape inside
  function waffle(el, cells, o){ o = o || {}; const sz = o.size || 18, gap = 4; const v = svg(el, 10, o.aria), W = v.W;
    const cols = Math.max(1, Math.min(o.cols || 99, Math.floor((W + gap) / (sz + gap))));
    cells.forEach((c, i) => { const x = (i % cols) * (sz + gap), y = Math.floor(i / cols) * (sz + gap), g = s("g", null, v);
      const fillc = c.hollow ? "none" : c.color; rrect(g, x, y, sz, sz, 4, {fill: fillc, stroke: c.color, "stroke-width": c.hollow ? 1.5 : 0, "stroke-dasharray": c.dash ? "3 2" : null});
      if (c.sym) T(g, x + sz / 2, y + sz / 2 + 4, c.sym, {a: "middle", fs: 10.5, fw: 700, c: c.hollow ? c.color : "#0b1020"});
      tip(g, c.tip); });
    fit(v, Math.ceil(cells.length / cols) * (sz + gap)); return v; }

  // ---- a forest plot: estimate, interval, the minimum effect fixed in advance, the verdict
  function forest(el, rows, o){ o = o || {}; const rh = o.rowH || 44, top = 8, bot = 30; const v = svg(el, top + rows.length * rh + bot, o.aria), W = v.W;
    const lw = Math.min(o.labelW || 170, Math.round(W * 0.34)), vw = o.verdW || (W < 420 ? 26 : 128);
    const lo = Math.min(0, ...rows.map(r => Math.min(r.lo, r.min == null ? r.lo : r.min))), hi = Math.max(...rows.map(r => Math.max(r.hi, r.min || 0)));
    const pad = (hi - lo) * 0.08, d0 = lo - (lo < 0 ? pad : 0), d1 = hi + pad, x0 = lw + 10, x1 = W - vw - 8;
    const X = val => x0 + (val - d0) / (d1 - d0) * (x1 - x0), yb = top + rows.length * rh;
    const ticks = o.ticks || niceTicks(d0, d1, W < 420 ? 3 : 5);
    ticks.forEach(t => { s("line", {x1: X(t), x2: X(t), y1: top, y2: yb, stroke: K.grid}, v); T(v, X(t), yb + 16, o.fmt ? o.fmt(t) : num(t, 2), {a: "middle", fs: 11, c: K.mute}); });
    if (d0 < 0 && d1 > 0) s("line", {x1: X(0), x2: X(0), y1: top, y2: yb, stroke: K.mute, "stroke-width": 1.2}, v);
    rows.forEach((r, i) => { const cy = top + i * rh + rh / 2, g = s("g", null, v), col = r.ok ? K.good : (r.bad ? K.bad : K.warn);
      s("rect", {x: 0, y: cy - rh / 2, width: W, height: rh, fill: "transparent"}, g);
      T(g, 0, cy - 2, cut(r.label, lw, 12.5), {c: K.ink, fs: 12.5, fw: 600}); if (r.sub) T(g, 0, cy + 13, cut(r.sub, lw, 11), {fs: 11, c: K.mute});
      if (r.min != null){ const mx = X(r.min); s("line", {x1: mx, x2: mx, y1: cy - 13, y2: cy + 13, stroke: K.ink2, "stroke-width": 1.5, "stroke-dasharray": "3 2"}, g);
        T(g, mx, cy - 16, o.minText || "порог", {a: "middle", fs: 10.5, c: K.mute}); }
      s("line", {x1: X(r.lo), x2: X(r.hi), y1: cy, y2: cy, stroke: col, "stroke-width": 2.5, "stroke-linecap": "round"}, g);
      s("circle", {cx: X(r.est), cy, r: 6, fill: col, stroke: K.surf, "stroke-width": 2}, g);
      T(g, X(r.est), cy + 19, (r.est > 0 ? "+" : "") + num(r.est, o.d == null ? 3 : o.d), {a: "middle", fs: 11.5, fw: 600, c: K.ink});
      if (vw > 40) T(g, W, cy + 4.5, r.verdict || "", {a: "end", fs: 12, fw: 600, c: r.ok ? K.goodT : (r.bad ? K.badT : K.warnT)});
      else T(g, W - 4, cy + 4.5, r.ok ? "✓" : (r.bad ? "▲" : "○"), {a: "end", fs: 14, fw: 700, c: r.ok ? K.goodT : (r.bad ? K.badT : K.warnT)});
      tip(g, r.tip); });
    return v; }
  function niceTicks(a, b, n){ const span = b - a, step0 = span / Math.max(1, n), mag = Math.pow(10, Math.floor(Math.log10(step0))), f = step0 / mag;
    const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag, out = []; for (let t = Math.ceil(a / step) * step; t <= b + 1e-12; t += step) out.push(+t.toFixed(10)); return out; }

  // ---- a bullet: what is spent against a limit
  function bullet(el, o){ const v = svg(el, 58, o.aria), W = v.W, x0 = 0, x1 = W - 6, max = o.max * 1.12, X = val => x0 + (x1 - x0) * Math.min(val, max) / max, g = s("g", null, v);
    rrect(g, x0, 22, x1 - x0, 12, 6, {fill: K.track}); bar(g, x0, 22, X(o.value) - x0, 12, o.color || K.warn);
    s("line", {x1: X(o.max), x2: X(o.max), y1: 14, y2: 42, stroke: K.ink, "stroke-width": 2}, g);
    T(g, 0, 13, o.valueText, {fs: 12.5, fw: 700, c: K.ink}); T(g, X(o.max), 56, o.maxText, {a: "end", fs: 11.5, c: K.mute});
    tip(g, o.tip); return v; }

  // ---- a strip of states: one dot per event, oldest left
  function strip(el, items, o){ o = o || {}; const v = svg(el, o.h || 34, o.aria), W = v.W, n = items.length, step = Math.min(30, (W - 24) / Math.max(1, n - 1));
    s("line", {x1: 12, x2: 12 + step * (n - 1), y1: 14, y2: 14, stroke: K.grid, "stroke-width": 1.5}, v);
    items.forEach((it, i) => { const x = 12 + i * step, g = s("g", null, v), c = it.ok ? K.good : K.bad, last = i === n - 1;
      s("circle", {cx: x, cy: 14, r: last ? 9 : 7, fill: c, stroke: K.surf, "stroke-width": 2}, g);
      T(g, x, 18, it.ok ? "✓" : "!", {a: "middle", fs: last ? 11 : 9.5, fw: 800, c: "#0b1020"}); tip(g, it.tip); });
    if (o.lastText) T(v, Math.min(W - 2, 12 + step * (n - 1) + 14), 18.5, o.lastText, {fs: 11.5, c: K.mute});
    return v; }

  // ---- small bars over time (tiles)
  function spark(el, vals, o){ o = o || {}; const v = svg(el, o.h || 40, o.aria), W = v.W, n = vals.length, gw = (W - 2) / n, bw = Math.max(3, Math.min(14, gw - 3)),
    max = Math.max(1, ...vals.map(x => x.v)); vals.forEach((x, i) => { const hh = x.v ? Math.max(3, (v.H - 14) * x.v / max) : 1.5, g = s("g", null, v);
      s("rect", {x: i * gw, y: 0, width: gw, height: v.H, fill: "transparent"}, g);
      rrect(g, i * gw + (gw - bw) / 2, v.H - 12 - hh, bw, hh, Math.min(2, bw / 2), {fill: x.v ? (o.color || K.good) : K.grid}); tip(g, x.tip); });
    if (o.first) T(v, 0, v.H - 1, o.first, {fs: 10.5, c: K.mute}); if (o.last) T(v, W, v.H - 1, o.last, {a: "end", fs: 10.5, c: K.mute}); return v; }

  // ---- columns over a time axis, with gaps shown as gaps
  function columns(el, rows, o){ o = o || {}; const v = svg(el, o.h || 150, o.aria), W = v.W, top = 18, bot = 22, n = rows.length, gw = W / n,
    bw = Math.max(4, Math.min(24, gw - 4)), max = Math.max(1, ...rows.map(r => r.v)), Y = val => v.H - bot - (v.H - bot - top) * val / max;
    s("line", {x1: 0, x2: W, y1: v.H - bot, y2: v.H - bot, stroke: K.grid}, v);
    const lab = new Set([0, n - 1].concat(rows.map((r, i) => [r.v, i]).sort((a, b) => b[0] - a[0]).slice(0, 1).map(x => x[1])));
    rows.forEach((r, i) => { const x = i * gw + (gw - bw) / 2, g = s("g", null, v); s("rect", {x: i * gw, y: 0, width: gw, height: v.H, fill: "transparent"}, g);
      if (r.v){ const y = Y(r.v); s("path", {d: `M${x},${v.H - bot} V${y + 4} Q${x},${y} ${x + 4},${y} H${x + bw - 4} Q${x + bw},${y} ${x + bw},${y + 4} V${v.H - bot} Z`, fill: o.color || K.run}, g);
        if (lab.has(i)) T(g, x + bw / 2, y - 5, String(r.v), {a: "middle", fs: 11.5, fw: 600, c: K.ink}); }
      else s("line", {x1: x, x2: x + bw, y1: v.H - bot - 1, y2: v.H - bot - 1, stroke: K.mute, "stroke-width": 2}, g);
      if (r.tick) T(g, x + bw / 2, v.H - 6, r.tick, {a: "middle", fs: 10.5, c: K.mute}); tip(g, r.tip); });
    return v; }

  // ---- a timeline: dots on dated lanes, stacked when a day has several
  function timeline(el, items, o){ const lanes = o.lanes, laneH = o.laneH || 58, top = 10, bot = 22, lw = Math.min(110, 0.24 * (el.clientWidth || 600));
    const v = svg(el, top + lanes.length * laneH + bot, o.aria), W = v.W, t0 = +new Date(o.from + "T00:00:00"), t1 = +new Date(o.to + "T23:59:59");
    const X = d => lw + 8 + (W - lw - 18) * (+new Date(d + "T12:00:00") - t0) / (t1 - t0), seen = {};
    lanes.forEach((ln, li) => { const yb = top + (li + 1) * laneH - 6; s("line", {x1: lw + 4, x2: W, y1: yb, y2: yb, stroke: K.grid}, v);
      T(v, 0, yb - 4, ln.name, {fs: 12, fw: 600, c: ln.color || K.ink}); if (ln.sub) T(v, 0, yb + 10, ln.sub, {fs: 10.5, c: K.mute}); });
    let lastX = -1e9; (o.ticks || []).forEach(([d, txt]) => { const x = X(d); s("line", {x1: x, x2: x, y1: top, y2: top + lanes.length * laneH, stroke: K.grid}, v);
      if (x - lastX >= 52){ T(v, x, v.H - 6, txt, {a: "middle", fs: 10.5, c: K.mute}); lastX = x; } });
    const tot = {}; items.forEach(it => { const k = it.lane + it.date; tot[k] = (tot[k] || 0) + 1; });
    const step = Math.min(9, (laneH - 20) / Math.max(1, ...Object.values(tot))), r0 = Math.min(4.5, step * 0.6 + 0.8);
    items.forEach(it => { const li = lanes.findIndex(l => l.key === it.lane); if (li < 0) return; const k = it.lane + it.date; seen[k] = (seen[k] || 0) + 1;
      const yb = top + (li + 1) * laneH - 6, y = yb - 6 - (seen[k] - 1) * step, g = s("g", null, v);
      s("circle", {cx: X(it.date), cy: y, r: it.big ? 6.5 : r0, fill: it.color || lanes[li].color, stroke: K.surf, "stroke-width": 1.2}, g);
      if (it.label){ const x = X(it.date), over = x + 9 + 7.5 * it.label.length > W;   // no room on the right: the label goes to the left of its dot
        T(g, over ? x - 10 : x + 9, y + 4, it.label, {a: over ? "end" : "start", fs: 11.5, fw: 700, c: K.ink}); }
      tip(g, it.tip); });
    return v; }

  // ---- a likelihood x impact grid with numbered markers
  function heat(el, items, o){ const lw = 74, top = 6, bot = 34; const v = svg(el, 10, o.aria), W = v.W, cw = (W - lw) / 3;
    // dots that share a cell wrap into rows that fit the cell; the cell grows to hold its rows
    const tot = {}, cnt = {}; items.forEach(it => { const k = it.x + "," + it.y; tot[k] = (tot[k] || 0) + 1; });
    const per = Math.max(1, Math.floor((cw - 6) / 27)), nrows = k => Math.ceil(tot[k] / per);
    const ch = Math.max(o.ch || Math.min(64, Math.max(46, cw * 0.42)), Math.max(1, ...Object.keys(tot).map(nrows)) * 25 + 8);
    fit(v, top + 3 * ch + bot);
    for (let x = 0; x < 3; x++) for (let y = 0; y < 3; y++){ const sev = x + (2 - y);   // 0..4
      rrect(v, lw + x * cw + 2, top + y * ch + 2, cw - 4, ch - 4, 6, {fill: K.bad, "fill-opacity": 0.06 + sev * 0.07}); }
    (o.y || ["высокое", "среднее", "низкое"]).forEach((t, i) => T(v, lw - 8, top + i * ch + ch / 2 + 4, t, {a: "end", fs: 11.5, c: K.ink2}));
    (o.x || ["низкая", "средняя", "высокая"]).forEach((t, i) => T(v, lw + i * cw + cw / 2, top + 3 * ch + 15, t, {a: "middle", fs: 11.5, c: K.ink2}));
    T(v, lw + 1.5 * cw, top + 3 * ch + 30, o.xTitle || "вероятность →", {a: "middle", fs: 11, c: K.mute});
    T(v, 0, top + 10, o.yTitle || "влияние", {fs: 11, c: K.mute});
    items.forEach(it => { const k = it.x + "," + it.y, j = (cnt[k] = (cnt[k] || 0) + 1) - 1, nr = nrows(k), r = Math.floor(j / per), c = j % per;
      const inRow = r < nr - 1 ? per : tot[k] - r * per;
      const cx = lw + it.x * cw + cw / 2 + (c - (inRow - 1) / 2) * 27, cy = top + (2 - it.y) * ch + ch / 2 + (r - (nr - 1) / 2) * 25, g = s("g", null, v);
      s("circle", {cx, cy, r: 12, fill: it.color || K.warn, stroke: K.surf, "stroke-width": 2}, g);
      T(g, cx, cy + 4.5, String(it.n), {a: "middle", fs: 12, fw: 800, c: "#0b1020"}); tip(g, it.tip); });
    return v; }

  // ---- a relay: chevrons, coloured by who holds the step; wraps on a narrow screen
  function chevrons(el, steps, o){ o = o || {}; const v = svg(el, 10, o.aria), W = v.W, per = Math.max(2, Math.min(steps.length, Math.floor(W / 118))),
    rows = Math.ceil(steps.length / per), cw = W / per, hh = o.hh || 50, rg = o.rec ? 22 : 8; fit(v, rows * (hh + rg));
    steps.forEach((st, i) => { const r = Math.floor(i / per), c = i % per, x = c * cw, y = r * (hh + rg), tip0 = 12, g = s("g", null, v);
      const col = st.color || GROUP[st.group] || K.off, first = c === 0;
      s("path", {d: `M${x + 1},${y} H${x + cw - tip0 - 2} L${x + cw - 2},${y + hh / 2} L${x + cw - tip0 - 2},${y + hh} H${x + 1} ${first ? "" : `L${x + tip0 + 1},${y + hh / 2} `}Z`,
        fill: col, "fill-opacity": st.me ? 0.42 : 0.2, stroke: col, "stroke-width": st.me ? 2 : 1.2}, g);
      const tx = x + (first ? 10 : tip0 + 8), tw = cw - (first ? 10 : tip0 + 8) - tip0 - 4;
      T(g, tx, y + hh / 2 - 4, cut(st.name, tw, 12.5), {fs: 12.5, fw: 700, c: K.ink}); T(g, tx, y + hh / 2 + 12, cut(st.role, tw, 11), {fs: 11, c: st.me ? K.ownerT : K.ink2});
      if (o.rec && st.rec) T(g, tx, y + hh + 15, cut("→ " + st.rec, tw + tip0, 10.5), {fs: 10.5, c: K.mute});
      tip(g, st.tip); });
    return v; }

  // ---- boxes and arrows at fractional positions
  function graph(el, nodes, edges, o){ o = o || {}; const v = svg(el, o.h || 260, o.aria), W = v.W, H = v.H, nb = {};
    const defs = s("defs", null, v), mk = s("marker", {id: "vzarr" + (graph.n = (graph.n || 0) + 1), viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse"}, defs);
    s("path", {d: "M0,0 L10,5 L0,10 z", fill: K.mute}, mk); const mid = mk.getAttribute("id");
    nodes.forEach(n => { const w = Math.min(n.w || 150, W * (o.maxW || 0.3)), hh = n.h || 52, x = Math.max(1, Math.min(W - w - 1, n.x * W - w / 2)),
      y = Math.max(10, Math.min(H - hh - 1, n.y * H - hh / 2)); nb[n.id] = {x, y, w, h: hh, cx: x + w / 2, cy: y + hh / 2}; });
    const edgeP = (a, b) => { const A = nb[a], B = nb[b]; const dx = B.cx - A.cx, dy = B.cy - A.cy;
      const clip = (N, ux, uy) => { const tx = ux ? (N.w / 2) / Math.abs(ux) : 1e9, ty = uy ? (N.h / 2) / Math.abs(uy) : 1e9, t = Math.min(tx, ty); return [N.cx + ux * t, N.cy + uy * t]; };
      const L = Math.hypot(dx, dy) || 1, ux = dx / L, uy = dy / L; return [clip(A, ux, uy), clip(B, -ux, -uy)]; };
    edges.forEach(e => { const [[x1, y1], [x2, y2]] = edgeP(e.a, e.b), g = s("g", null, v);
      const bend = e.bend || 0, mx = (x1 + x2) / 2 - (y2 - y1) * bend, my = (y1 + y2) / 2 + (x2 - x1) * bend;
      s("path", {d: `M${x1},${y1} Q${mx},${my} ${x2},${y2}`, fill: "none", stroke: e.color || K.mute, "stroke-width": e.w || 1.6, "stroke-dasharray": e.dash ? "5 4" : null,
        "marker-end": e.both === "none" ? null : `url(#${mid})`, "marker-start": e.both ? `url(#${mid})` : null}, g);
      if (e.label && W > 420) T(g, (x1 + 2 * mx + x2) / 4, (y1 + 2 * my + y2) / 4 - 6, e.label, {a: "middle", fs: 11, c: K.mute}); tip(g, e.tip); });
    nodes.forEach(n => { const b = nb[n.id], col = GROUP[n.group] || n.color || K.off, g = s("g", null, v);
      rrect(g, b.x, b.y, b.w, b.h, 10, {fill: col, "fill-opacity": n.me ? 0.4 : 0.18, stroke: col, "stroke-width": n.me ? 2.2 : 1.4, "stroke-dasharray": n.dash ? "5 4" : null});
      T(g, b.cx, b.cy + (n.s ? -3 : 4.5), cut(n.t, b.w - 12, 13), {a: "middle", fs: 13, fw: 700, c: K.ink});
      if (n.s) T(g, b.cx, b.cy + 13, cut(n.s, b.w - 12, 11), {a: "middle", fs: 11, c: K.ink2});
      if (n.badge) { const bw = Math.min(b.w - 8, 12 + n.badge.length * 6.2); rrect(g, b.cx - bw / 2, b.y - 9, bw, 17, 8, {fill: "#0b1020", stroke: col}); T(g, b.cx, b.y + 3.5, n.badge, {a: "middle", fs: 10.5, fw: 700, c: K.ink}); }
      if (n.href){ g.addEventListener("click", ev => { if (ev.ctrlKey || ev.metaKey || !n.tip) window.open(n.href, "_blank", "noopener"); }); }
      tip(g, n.tip); });
    return v; }

  // ---- a dot matrix: rows x columns, full / hollow / a letter
  function matrix(el, rowL, colL, cell, o){ o = o || {}; const lw = Math.min(o.labelW || 130, 0.32 * (el.clientWidth || 600)), ch = o.colH || 46, rh = o.rowH || 30;
    const v = svg(el, ch + rowL.length * rh + 4, o.aria), W = v.W, cw = (W - lw - (o.extraW || 0)) / colL.length;
    colL.forEach((c, j) => { const x = lw + j * cw + cw / 2; if (cw < 70) { const t = T(v, x, ch - 6, c, {fs: 11, c: K.ink2}); t.setAttribute("transform", `rotate(-32 ${x} ${ch - 6})`); }
      else T(v, x, ch - 8, cut(c, cw - 4, 11.5), {a: "middle", fs: 11.5, c: K.ink2}); });
    rowL.forEach((r, i) => { const y = ch + i * rh, cy = y + rh / 2; s("line", {x1: 0, x2: W, y1: y + rh, y2: y + rh, stroke: K.grid}, v);
      T(v, 0, cy + 4.5, cut(r, lw - 6, 12.5), {fs: 12.5, fw: 600, c: K.ink});
      colL.forEach((c, j) => { const x = lw + j * cw + cw / 2, d = cell(i, j); if (!d) return; const g = s("g", null, v);
        s("rect", {x: x - cw / 2, y, width: cw, height: rh, fill: "transparent"}, g);
        if (d.letter){ rrect(g, x - 13, cy - 10, 26, 20, 5, {fill: d.color || K.lead, "fill-opacity": d.solid ? 0.95 : 0.3}); T(g, x, cy + 4.5, d.letter, {a: "middle", fs: 12, fw: 800, c: d.solid ? "#fff" : K.ink}); }
        else s("circle", {cx: x, cy, r: 6.5, fill: d.hollow ? "none" : (d.color || K.agent), stroke: d.color || K.agent, "stroke-width": 1.8, "stroke-dasharray": d.hollow ? "2.5 2" : null}, g);
        tip(g, d.tip); }); });
    return v; }

  // ---- 100% bars: one whole split into parts, 2 px gaps, direct share labels where they fit
  function stack100(el, rows, o){ o = o || {}; const rh = o.rowH || 40, v = svg(el, rows.length * rh + 4, o.aria), W = v.W, lw = Math.min(o.labelW || 150, W * 0.36), x0 = lw + 6;
    rows.forEach((r, i) => { const y = i * rh, tot = r.parts.reduce((a, p) => a + p.v, 0) || 1; let x = x0; T(v, 0, y + rh / 2 + 1, cut(r.label, lw - 4, 12.5), {fs: 12.5, fw: 600, c: K.ink});
      if (r.sub) T(v, 0, y + rh / 2 + 15, cut(r.sub, lw - 4, 10.5), {fs: 10.5, c: K.mute});
      r.parts.forEach((p, k) => { const w = (W - x0) * p.v / tot - (k < r.parts.length - 1 ? 2 : 0), g = s("g", null, v);
        rrect(g, x, y + rh / 2 - 9, Math.max(1, w), 18, 4, {fill: p.color}); const lab = p.label || `${p.v}`;
        if (w > lab.length * 7 + 10) T(g, x + 6, y + rh / 2 + 4.5, lab, {fs: 11.5, fw: 700, c: "#0b1020"});
        tip(g, p.tip); x += w + 2; }); });
    return v; }

  // ---- token columns: a header per column, rounded tokens inside, optional funnel walls
  function columns2(el, cols, o){ o = o || {}; const v = svg(el, 10, o.aria), W = v.W, n = cols.length, gap = 8, cw = (W - gap * (n - 1)) / n, th = o.tokH || 30, hd = o.headH || 42;
    const maxN = Math.max(1, ...cols.map(c => c.items.length)), hgt = hd + maxN * (th + 6) + 12 + (o.funnel ? 16 : 0); fit(v, Math.max(o.minH || 0, hgt));
    cols.forEach((c, i) => { const x = i * (cw + gap);
      if (o.funnel){ const sh = 1 - i * 0.16, top = (v.H - hd) * (1 - sh) / 2 + hd - 4, bot2 = v.H - (v.H - hd) * (1 - sh) / 2;
        const sh2 = 1 - (i + 1) * 0.16, top2 = (v.H - hd) * (1 - sh2) / 2 + hd - 4, bt2 = v.H - (v.H - hd) * (1 - sh2) / 2;
        s("path", {d: `M${x},${top} L${x + cw},${top2} L${x + cw},${bt2} L${x},${bot2} Z`, fill: K.run, "fill-opacity": 0.07, stroke: K.grid}, v); }
      else rrect(v, x, hd - 6, cw, v.H - hd + 6, 10, {fill: "#0d1533", stroke: K.grid});
      T(v, x + 2, 15, cut(c.name, cw - 4, 13), {fs: 13, fw: 700, c: c.color || K.ink}); if (c.sub) T(v, x + 2, 31, cut(c.sub, cw - 4, 11), {fs: 11, c: K.mute});
      c.items.forEach((it, k) => { const y = hd + 4 + k * (th + 6) + (o.funnel ? (v.H - hd - c.items.length * (th + 6)) / 2 - 8 : 0), g = s("g", null, v), col = it.color || K.run;
        rrect(g, x + 6, y, cw - 12, th, 8, {fill: col, "fill-opacity": it.sel ? 0.45 : 0.22, stroke: col, "stroke-width": it.sel ? 2.2 : 1.2, "stroke-dasharray": it.dash ? "4 3" : null});
        T(g, x + 14, y + th / 2 + 4.5, cut((it.sym ? it.sym + " " : "") + it.label, cw - 30, 12), {fs: 12, fw: 600, c: K.ink});
        if (it.href) g.addEventListener("dblclick", () => window.open(it.href, "_blank", "noopener")); tip(g, it.tip); });
      if (!c.items.length && c.empty) T(v, x + cw / 2, hd + 30, c.empty, {a: "middle", fs: 11.5, c: K.mute}); });
    return v; }

  // ---- a path in proportional steps (minutes)
  function segments(el, segs, o){ o = o || {}; const v = svg(el, 84, o.aria), W = v.W, tot = segs.reduce((a, x) => a + x.v, 0); let x = 0;
    segs.forEach((sg, i) => { const w = W * sg.v / tot - (i < segs.length - 1 ? 3 : 0), g = s("g", null, v);
      rrect(g, x, 6, w, 44, 8, {fill: sg.color || K.run, "fill-opacity": 0.5, stroke: sg.color || K.run, "stroke-width": 1.4}); T(g, x + 10, 33, cut(`${i + 1} · ${sg.label}`, w - 16, 14), {fs: 14, fw: 700, c: "#fff"});
      T(g, x + 2, 72, cut(sg.sub || "", w - 4, 12), {fs: 12, c: K.ink2}); tip(g, sg.tip); x += w + 3; });
    return v; }

  // ---- a scatter: each point is a named thing on two measured axes
  function scatter(el, pts, o){ const v = svg(el, o.h || 230, o.aria), W = v.W, H = v.H, l = 40, r = 16, t = 12, b = 40;
    const X = x => l + (W - l - r) * x / o.xMax, Y = y => H - b - (H - b - t) * y / o.yMax;
    (o.xTicks || []).forEach(x => { s("line", {x1: X(x), x2: X(x), y1: t, y2: H - b, stroke: K.grid}, v); T(v, X(x), H - b + 15, String(x), {a: "middle", fs: 11, c: K.mute}); });
    (o.yTicks || []).forEach(y => { s("line", {x1: l, x2: W - r, y1: Y(y), y2: Y(y), stroke: K.grid}, v); T(v, l - 7, Y(y) + 4, String(y), {a: "end", fs: 11, c: K.mute}); });
    T(v, (l + W - r) / 2, H - 6, o.xTitle || "", {a: "middle", fs: 11.5, c: K.ink2}); const yt = T(v, 12, (t + H - b) / 2, o.yTitle || "", {a: "middle", fs: 11.5, c: K.ink2});
    yt.setAttribute("transform", `rotate(-90 12 ${(t + H - b) / 2})`);
    pts.forEach(p => { const g = s("g", null, v), cx = X(p.x), cy = Y(p.y), right = cx < W - 150;
      s("circle", {cx, cy, r: p.r || 8, fill: p.hollow ? "none" : p.color, stroke: p.hollow ? p.color : K.surf, "stroke-width": 2, "stroke-dasharray": p.hollow ? "3 2" : null}, g);
      T(g, right ? cx + 13 : cx - 13, cy + 4.5, cut(p.label, 140, 12), {a: right ? "start" : "end", fs: 12, fw: 600, c: K.ink});
      if (p.mark){ const mx = cx - 36; rrect(g, mx, cy - 9, 22, 18, 5, {fill: p.markColor || "#24357a", stroke: K.brand}); T(g, mx + 11, cy + 4, p.mark, {a: "middle", fs: 11.5, fw: 800, c: "#fff"}); }
      tip(g, p.tip); });
    return v; }

  return {K, ST, GROUP, scatter, s, h, T, svg, fit, cut, bar, rrect, tip, legend, bars, waffle, forest, bullet, strip, spark, columns, timeline, heat,
    chevrons, graph, matrix, stack100, columns2, segments, num, esc};
})();
