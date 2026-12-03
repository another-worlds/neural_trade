/* The vision board's chapters (round 6, 2026-12-03: graphics first, after the owner's critique «Очень мало
   визуализаций и графики. Перегруз текстом»). Injected into board.html by build_board.py after DATA and viz.js. Every
   chapter leads with a chart; descriptions open in the tip (hover, focus or tap); every number comes from DATA. */
(function(){
"use strict";
const $ = (q, r) => (r || document).querySelector(q), $$ = (q, r) => Array.from((r || document).querySelectorAll(q));
const H = (tag, attrs, parent, html) => { const e = document.createElement(tag); if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]); if (html != null) e.innerHTML = html; if (parent) parent.appendChild(e); return e; };
const esc = V.esc, K = V.K;
const ru = (v, d) => Number(v).toFixed(d == null ? 1 : d).replace(".", ",");
const plural = (n, a, b, c) => { const x = n % 10, y = n % 100; return x === 1 && y !== 11 ? a : (x >= 2 && x <= 4 && (y < 12 || y > 14) ? b : c); };
const D = DATA, C = D.content, P = D.project, W = D.owner, R = D.review, VZ = D.visual || {};
const NOW = new Date(D.now + "T12:00:00");
const fmt = d => d.toLocaleDateString("ru-RU", {day: "numeric", month: "short"});
const IMG = k => D.imgs[k] || "";
function lb(key, title){ $("#lbi").src = IMG(key + "-full") || IMG(key); $("#lbt").textContent = title; $("#lb").hidden = false; }
$("#lbx").onclick = () => { $("#lb").hidden = true; };
addEventListener("keydown", e => { if (e.key === "Escape") $("#lb").hidden = true; });
const chips = (el, items) => items.forEach(([i, t, tp]) => { const c = H("span", {class: "rule"}, el, `<i>${esc(i)}</i>${esc(t)}`); if (tp) V.tip(c, tp); });
const DRAW = [];   // charts re-draw at the new width when the window changes
const draw = f => { DRAW.push(f); f(); };

// ---- numbers used across chapters, all from the data files
const nt = (W.projects || {}).neural_trade || {};
const live = P.questions.filter(q => q.state === "live").length, parked = P.questions.filter(q => q.state === "parked").length;
const rv = R ? Object.fromEntries(R.screens.map(s => [s.id, s])) : {};
const sum = (o, k) => Object.values(o || {}).reduce((a, v) => a + v[k], 0);
const w5 = sum(VZ.round5, "words"), w6 = sum(VZ.now, "words"), c5 = sum(VZ.round5, "charts"), c6 = sum(VZ.now, "charts");
const GRP = r => /Владелец|Соавтор/.test(r) ? "owner" : (/Ведущий/.test(r) ? "lead" : "agent");

// ---- chapter 1: the decision
$("#eyebrow").textContent = `Ворота G0 · доска видения хаба · ${NOW.toLocaleDateString("ru-RU", {day: "numeric", month: "long", year: "numeric"})} · приватно`;
$("#reco").innerHTML = "<b>Моя рекомендация: утвердить.</b> По вашей критике экраны переделаны: графика вместо текста.";
[[`${C.screens.length}`, "экранов на данных проекта", "c", "концепт"],
 [VZ.round5 ? `${w5} → ${w6}` : "—", "слов на всех экранах", "m", "измерено"],
 [VZ.round5 ? `${c5} → ${c6}` : "—", "графиков на экранах", "m", "измерено"],
 [`${live}`, `вопросов ждут вас, ${parked} отложены`, "m", "измерено"]]
 .forEach(([b, w, t, tt]) => H("div", {class: "tile"}, $("#tiles"), `<div class="big">${b}</div><div class="what">${w}</div><div class="ft"><span class="tag ${t}">${tt}</span></div>`));
draw(() => V.chevrons($("#pathv"), [{name: "G0 · вы решаете", role: "эта доска", group: "owner", me: true, rec: "сейчас", tip: "<b>G0</b>: вы утверждаете видение"}]
  .concat(C.phases.map((p, i) => { const g = C.gates.find(q => q.after === p.id);
    return {name: `${p.id} · ${p.name}`, role: i < 2 ? "входит в одно «да»" : "своё «да» на воротах", group: i < 2 ? "lead" : "sys",
      rec: g ? `${g.id}: ${g.t.replace(/^Вы /, "")}` : "", tip: `<b>${p.id} · ${esc(p.name)}</b> · ${p.sessions[0]}–${p.sessions[1]} сессии (оценка)<br>${esc(p.see)}<br>${p.builds.map(esc).join("<br>")}`}; })), {rec: true, hh: 60}));
chips($("#yes"), [["✎", "ответ в чате: «G0 утверждено»", "Ответы главы 8 можно дать сразу; где ответа нет, действует умолчание."],
  ["⊘", "без отдельного «да» не начнётся", "Трата GPU сверх лимитов, публикация наружу, перенос задач в другие системы, правка хабов других проектов."],
  ["≈", "даты — оценка, глава 6", "Даты считаются из плана главы 6 и темпа, который вы выбираете."],
  ["↺", "не утверждаете — назовите, что менять", "Идею (глава 2), работу ролей (глава 3), экран (глава 4) или план (глава 6)."]]);
if (VZ.round5 && VZ.now) draw(() => { const el = $("#vload"), S5 = VZ.round5, S6 = VZ.now, ids = C.screens.map(s => s.id).filter(i => S5[i] && S6[i]);
  const mx = Math.max(...ids.map(i => S5[i].words)), rh = 26, v = V.svg(el, ids.length * rh + 26), Wv = v.W, lw = Math.min(150, Wv * 0.34), x0 = lw + 8, x1 = Wv - 74;
  const X = n => x0 + (x1 - x0) * n / mx;
  [0, 100, 200, 300, 400].filter(t => t <= mx).forEach(t => { V.s("line", {x1: X(t), x2: X(t), y1: 0, y2: ids.length * rh, stroke: K.grid}, v);
    V.T(v, X(t), ids.length * rh + 16, String(t), {a: "middle", fs: 11, c: K.mute}); });
  V.s("line", {x1: X(150), x2: X(150), y1: 0, y2: ids.length * rh, stroke: K.good, "stroke-dasharray": "4 3"}, v);
  ids.forEach((i, k) => { const cy = k * rh + rh / 2, g = V.s("g", null, v), a = S5[i], b = S6[i], sc = C.screens.find(s => s.id === i);
    V.s("rect", {x: 0, y: cy - rh / 2, width: Wv, height: rh, fill: "transparent"}, g);
    V.T(g, 0, cy + 4.5, V.cut(sc.name, lw - 4, 12.5), {fs: 12.5, c: K.ink});
    V.s("line", {x1: X(b.words), x2: X(a.words), y1: cy, y2: cy, stroke: K.mute, "stroke-width": 2}, g);
    V.s("circle", {cx: X(a.words), cy, r: 5.5, fill: "none", stroke: K.mute, "stroke-width": 2}, g);
    V.s("circle", {cx: X(b.words), cy, r: 6, fill: K.good, stroke: K.surf, "stroke-width": 2}, g);
    V.T(g, Wv, cy + 4.5, `${a.charts} → ${b.charts} гр.`, {a: "end", fs: 12, fw: 600, c: K.ink2});
    V.tip(g, `<b>${esc(sc.name)}</b><br>слов: ${a.words} → ${b.words}<br>графиков: ${a.charts} → ${b.charts}<br>доля графики: ${ru(a.share, 2)} → ${ru(b.share, 2)}`); }); });
V.legend($("#vleg"), [["раунд 5, до критики", K.mute, "○"], ["сейчас", K.good, "●"], ["норма — не больше 150 слов", K.good, "┆"], ["гр. — графиков на экране", K.ink2, "→"]]);
(function(){ const b = $("#hero"); b.style.backgroundImage = `url(${IMG("s1")})`; b.onclick = () => lb("s1", "Стол владельца · концепт"); })();
[["m", "измерено", "число посчитано из файла или журнала"], ["e", "оценка", "суждение ведущего"], ["v", "видение", "цель"],
 ["c", "концепт", "картинка видения; ничего из неё не построено"], ["u", "не проверено", "источник не открыт"]]
  .forEach(([c, t, tp]) => V.tip(H("span", {class: "tag " + c}, $("#tags"), t), tp));

// ---- chapter 2: the idea
$("#thesis").innerHTML = esc(C.thesis_short) + ' <span class="tag v">видение</span>';
draw(() => { const M = C.map, el = $("#flow2"), cols = [M.sources.map(s => s[0]), M.modules.map(m => m[0]), M.roles], tipsS = Object.fromEntries(M.sources);
  const roleOf = mod => { const sid = (M.modules.find(m => m[0] === mod) || [])[1], sc = C.screens.find(s => s.id === sid);
    return Array.from(new Set(C.roles.filter(r => r.home === sid).map(r => r.r).concat(sc ? [sc.role] : []))); };
  const links = []; M.modules.forEach(([mod]) => { (M.reads[mod] || []).forEach(src => links.push([0, src, 1, mod])); roleOf(mod).forEach(r => links.push([1, mod, 2, r])); });
  const nh = 25, gap = 6, top = 26, n = Math.max(...cols.map(c => c.length)), v = V.svg(el, top + n * (nh + gap)), Wv = v.W;
  const cw = Math.min(190, Wv * 0.28), xs = [0, (Wv - cw) / 2, Wv - cw], pos = {};
  ["Источники правды", "Модули — виды, не копии", "Роли"].forEach((t, j) => V.T(v, xs[j] + (j === 2 ? cw : 0), 14, t, {a: j === 2 ? "end" : "start", fs: 11.5, fw: 700, c: K.mute}));
  cols.forEach((c, j) => { const off = (n - c.length) * (nh + gap) / 2; c.forEach((name, k) => { pos[j + name] = {x: xs[j], y: top + off + k * (nh + gap)}; }); });
  const lk = V.s("g", null, v), lines = links.map(([a, an, b, bn]) => { const A = pos[a + an], B = pos[b + bn]; if (!A || !B) return null;
    const x1 = A.x + cw, y1 = A.y + nh / 2, x2 = B.x, y2 = B.y + nh / 2, mx = (x1 + x2) / 2;
    const e = V.s("path", {d: `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`, fill: "none", stroke: K.brand, "stroke-opacity": 0.28, "stroke-width": 1.4}, lk);
    e.k = [a + an, b + bn]; return e; }).filter(Boolean);
  cols.forEach((c, j) => c.forEach(name => { const p = pos[j + name], g = V.s("g", null, v), col = j === 2 ? (V.GROUP[GRP(name)] || K.agent) : (j === 1 ? K.lead : K.off);
    V.rrect(g, p.x, p.y, cw, nh, 7, {fill: col, "fill-opacity": 0.2, stroke: col, "stroke-width": 1.2});
    V.T(g, p.x + 9, p.y + nh / 2 + 4.5, V.cut(name, cw - 14, 12.5), {fs: 12.5, fw: 600, c: K.ink});
    const on = b => lines.forEach(e => { const hit = e.k.includes(j + name); e.setAttribute("stroke-opacity", b ? (hit ? 0.95 : 0.08) : 0.28); e.setAttribute("stroke-width", b && hit ? 2.2 : 1.4); });
    g.addEventListener("mouseenter", () => on(true)); g.addEventListener("mouseleave", () => on(false));
    g.addEventListener("focus", () => on(true)); g.addEventListener("blur", () => on(false));
    const sid = j === 1 ? (M.modules.find(m => m[0] === name) || [])[1] : null, scr = sid ? C.screens.find(s => s.id === sid) : null;
    V.tip(g, j === 0 ? `<b>${esc(name)}</b><br>${esc(tipsS[name] || "")}` : (j === 1 ? `<b>${esc(name)}</b><br>${esc(scr ? scr.one : "")}<br>читает: ${(M.reads[name] || []).map(esc).join(", ")}` : `<b>${esc(name)}</b>`)); })); });
V.legend($("#leg2"), [["люди", K.owner, "■"], ["ведущий и модули", K.lead, "■"], ["агенты", K.agent, "■"], ["источники", K.off, "■"], ["наведите на блок — видны его связи", K.brand, "↔"]]);
(function(){ const X = D.standards, el = $("#inputs"), bc = P.backlog.counts;
  const tile = (title, big, what, tag, tagt, id) => H("div", {class: "tile"}, el, `<div class="what">${title}</div><div class="big">${big}</div><div class="what">${what}</div><div id="${id}"></div><div class="ft"><span class="tag ${tag}">${tagt}</span></div>`);
  tile("Стандарты индустрии", X ? String(X.items.length) : "—", X ? `элементов из ${X.areas} областей` : "исследование идёт", X ? "m" : "u", X ? "проверено" : "не проверено", "in1");
  tile("Специфика проекта", `${bc.done || 0} / ${P.backlog.total}`, "задач готово", "m", "измерено", "in2");
  tile("Ваша работа", `${nt.last_30_days_active || "—"} из 30`, "дней с вашими сообщениями", "m", "измерено", "in3");
  if (X) draw(() => V.stack100($("#in1"), [{label: "", parts: [{v: X.confirmed, color: K.good, label: `✓ ${X.confirmed}`, tip: `подтверждены проверкой: ${X.confirmed}`},
    {v: X.items.length - X.confirmed - X.refuted, color: K.queue, label: String(X.items.length - X.confirmed - X.refuted), tip: "из сборщика, без отдельной проверки"}]
    .concat(X.refuted ? [{v: X.refuted, color: K.bad, label: `▲ ${X.refuted}`, tip: `опровергнуты и убраны: ${X.refuted}`}] : [])}], {labelW: 1, rowH: 26}));
  draw(() => V.stack100($("#in2"), [{label: "", parts: [["done", K.good, "готово"], ["in-progress", K.run, "в работе"], ["blocked", K.bad, "стоят"], ["todo", K.queue, "в очереди"]]
    .filter(([k]) => bc[k]).map(([k, c, w]) => ({v: bc[k], color: c, label: k === "done" || k === "todo" ? String(bc[k]) : " ", tip: `${w}: ${bc[k]}`}))}], {labelW: 1, rowH: 26}));
  const ad = new Set(nt.active_dates || []);
  draw(() => V.spark($("#in3"), Array.from({length: 30}, (_, i) => { const d = new Date(NOW.getTime() - (29 - i) * 864e5).toISOString().slice(0, 10);
    return {v: ad.has(d) ? 1 : 0, tip: `${fmt(new Date(d + "T12:00:00"))}: ${ad.has(d) ? "вы писали" : "—"}`}; }), {h: 30, color: K.owner, first: "30 дн назад", last: "сегодня"})); })();
draw(() => { const STD = Array.from(new Set(C.principles.flatMap(p => p.std)));
  V.matrix($("#princ"), C.principles.map((p, i) => `${i + 1}. ${p.t}`), STD, (i, j) => C.principles[i].std.includes(STD[j])
    ? {color: K.lead, tip: `<b>${i + 1}. ${esc(C.principles[i].t)}</b><br>${esc(C.principles[i].d)}<br>опирается на: ${esc(STD[j])}`} : null, {labelW: 320, rowH: 28, colH: 100}); });
chips($("#take"), C.std_take.map(p => [p.k, p.t, `<b>${esc(p.k)}: ${esc(p.t)}</b><br>${esc(p.d)}`]));
(function(){ const X = D.standards, el = $("#cross");
  if (!X){ el.innerHTML = '<p class="small">Исследование стандартов ещё идёт.</p>'; return; }
  el.innerHTML = `<p class="small">Элемент стандарта → модуль хаба → что берём → что лишнее. Тексты — по исследованию, на английском, как в источниках.</p>
    <div class="tscroll"><table class="tb"><tr><th>стандарт</th><th>модуль</th><th>что берём</th><th>лишнее</th><th></th></tr>${X.items.map(x =>
    `<tr><td>${esc(x.standard)}<br><span class="src">${esc(x.element)}</span></td><td>${esc(x.module_ru)}</td><td>${esc(x.minimal_artifact)}</td><td>${esc(x.overkill_here)}</td>
    <td>${x.verified ? '<span class="tag m">проверено</span>' : (x.refuted ? '<span class="tag u">опровергнуто</span>' : '<span class="tag e">из сборщика</span>')}</td></tr>`).join("")}</table></div>`; })();

// ---- chapter 3: the work
const RINFO = Object.fromEntries(C.roles.map(r => [r.r, `<b>${esc(r.r)}</b> · ${esc(r.who)}<br>принимает: ${esc(r.takes)}<br>отдаёт: ${esc(r.gives)}<br>никогда: ${esc(r.never)}`]));
draw(() => V.graph($("#roles3"), [
  {id: "o", x: 0.12, y: 0.15, t: "Владелец", s: "решения", group: "owner", badge: "человек", tip: RINFO["Владелец"]},
  {id: "l", x: 0.4, y: 0.52, t: "Ведущий", s: "критерии, слияние", group: "lead", tip: RINFO["Ведущий"]},
  {id: "i", x: 0.69, y: 0.15, t: "Исполнитель", s: "код и тесты", group: "agent", tip: RINFO["Исполнитель"]},
  {id: "e", x: 0.69, y: 0.89, t: "Экспериментатор", s: "прогоны GPU", group: "agent", tip: RINFO["Экспериментатор"]},
  {id: "q", x: 0.9, y: 0.52, t: "Проверка", s: "PASS / FAIL", group: "agent", tip: RINFO["Проверка"]},
  {id: "w", x: 0.12, y: 0.89, t: "Наблюдатель", s: "CI, прогоны", group: "sys", dash: true, tip: RINFO["Наблюдатель"]},
  {id: "n", x: 0.12, y: 0.52, t: "Соавтор, новичок", s: "ветка, отзыв", group: "owner", dash: true, badge: "человек", tip: RINFO["Соавтор и новичок"]}],
  [{a: "o", b: "l", label: "решения", bend: 0.2}, {a: "l", b: "o", label: "вопросы", bend: 0.2}, {a: "l", b: "i", label: "критерии"}, {a: "l", b: "e", label: "план"},
   {a: "i", b: "q", label: "коммит"}, {a: "e", b: "q", label: "отчёт"}, {a: "q", b: "l", label: "вердикт", color: K.good}, {a: "w", b: "l", label: "статус", dash: true},
   {a: "n", b: "l", label: "ветка", dash: true}], {h: 330, maxW: 0.21}));
V.legend($("#leg3"), [["люди", K.owner, "■"], ["ведущий", K.lead, "■"], ["агенты", K.agent, "■"], ["наблюдатель", K.off, "▭"], ["наведите — что принимает и отдаёт", K.brand, "↔"]]);
chips($("#rules"), C.rules_short.map(([i, t], k) => [i, t, esc(C.rules[k] || "")]));
C.relays.forEach(rl => { const el = H("div", {class: "relay"}, $("#relays"), `<header><b>${rl.id}</b><h4>${esc(rl.t)}</h4><span class="src">станция: ${esc((C.screens.find(s => s.id === rl.screen) || {}).name || "")}</span></header><div class="vzbox"></div>`);
  const box = el.querySelector(".vzbox");
  draw(() => V.chevrons(box, rl.steps.map(([n, role, i, o, ck, rec]) => ({name: n, role, group: GRP(role), me: /Владелец/.test(role), rec: rec !== "—" ? rec : "",
    tip: `<b>${esc(n)}</b> · ${esc(role)}<br>вход: ${esc(i)}<br>выход: <b>${esc(o)}</b>${ck !== "—" ? `<br>проверка: ${esc(ck)}` : ""}${rec !== "—" ? `<br>запись: ${esc(rec)}` : ""}`})), {rec: true, hh: 60})); });

// ---- chapter 4: the screens
$("#scrh").textContent = `${C.screens.length} экранов: графика вместо текста`;
$("#grh").textContent = R ? `Рецензент, раунд ${R.round} — до вашей критики` : "Оценка рецензента";
draw(() => { const el = $("#grades"); if (!R){ el.innerHTML = '<p class="small">Оценки ещё нет.</p>'; return; }
  const rh = 26, v = V.svg(el, C.screens.length * rh + 26), Wv = v.W, lw = Math.min(170, Wv * 0.36), x = t => lw + 8 + t / 5 * (Wv - lw - 20);
  [0, 1, 2, 3, 4, 5].forEach(t => { V.s("line", {x1: x(t), x2: x(t), y1: 0, y2: C.screens.length * rh, stroke: K.grid}, v); V.T(v, x(t), C.screens.length * rh + 16, String(t), {a: "middle", fs: 11, c: K.mute}); });
  V.s("line", {x1: x(4), x2: x(4), y1: 0, y2: C.screens.length * rh, stroke: K.good, "stroke-width": 2, "stroke-dasharray": "5 4"}, v);
  C.screens.forEach((s, i) => { const cy = i * rh + rh / 2, g = V.s("g", null, v), t = s.today ? rv["today:" + s.today] : null, vv = rv[s.id];
    V.s("rect", {x: 0, y: cy - rh / 2, width: Wv, height: rh, fill: "transparent"}, g);
    V.T(g, 0, cy + 4.5, V.cut(s.name, lw - 4, 12.5), {fs: 12.5, c: K.ink}); if (t && vv) V.s("line", {x1: x(t.avg), x2: x(vv.avg), y1: cy, y2: cy, stroke: K.mute, "stroke-width": 2}, g);
    if (t) V.s("circle", {cx: x(t.avg), cy, r: 5.5, fill: K.mute, stroke: K.surf, "stroke-width": 2}, g);
    if (vv) V.s("circle", {cx: x(vv.avg), cy, r: 6, fill: "none", stroke: K.brand, "stroke-width": 2.5}, g);
    V.tip(g, `<b>${esc(s.name)}</b><br>сегодня: ${t ? ru(t.avg, 2) : "экрана нет"}<br>концепт раунда ${R.round}: ${vv ? ru(vv.avg, 2) : "—"}`); }); });
draw(() => { const el = $("#rounds"), Hh = D.review_history || []; if (Hh.length < 2) return;
  const v = V.svg(el, 190), Wv = v.W, l = 30, r = 92, t = 10, b = 26, X = i => l + (Wv - l - r) * i / (Hh.length - 1), Y = g => t + (190 - t - b) * (5 - g) / 3;
  [2, 3, 4, 5].forEach(g => { V.s("line", {x1: l, x2: Wv - r, y1: Y(g), y2: Y(g), stroke: g === 4 ? K.good : K.grid, "stroke-dasharray": g === 4 ? "5 4" : null}, v); V.T(v, l - 6, Y(g) + 4, String(g), {a: "end", fs: 11, c: K.mute}); });
  [["vision", K.brand, "концепт"], ["today", K.mute, "сегодня"]].forEach(([k, c, nm]) => { V.s("path", {d: Hh.map((h, i) => `${i ? "L" : "M"}${X(i)},${Y(h[k])}`).join(" "), fill: "none", stroke: c, "stroke-width": 2}, v);
    Hh.forEach((h, i) => { const g = V.s("g", null, v); V.s("circle", {cx: X(i), cy: Y(h[k]), r: 4.5, fill: c, stroke: K.surf, "stroke-width": 1.5}, g);
      V.tip(g, `раунд ${h.round}: ${nm} ${ru(h[k], 2)}${k === "vision" ? `, на цели ${h.at} из ${h.n}` : ""}`); });
    const last = Hh[Hh.length - 1]; V.T(v, X(Hh.length - 1) + 9, Y(last[k]) + 4, `${nm} ${ru(last[k], 2)}`, {fs: 12, fw: 600, c}); });
  Hh.forEach((h, i) => V.T(v, X(i), 190 - 8, `р.${h.round}`, {a: "middle", fs: 11, c: K.mute})); });
$("#roundsn").textContent = "Раунд 5 — последний по правилу остановки. Раунд 6 рецензент не оценивал: его проверяет замер текста и графики (глава 1).";
const CR = ["работа роли", "главное", "источник", "честность", "решение", "поток", "след", "ясность", "телефон", "сопровождение"];
C.screens.forEach((s, i) => { const v = rv[s.id], t = s.today ? rv["today:" + s.today] : null, a = (VZ.round5 || {})[s.id], b = (VZ.now || {})[s.id];
  const d = H("details", {class: "scr", id: "s-" + s.id}, $("#rows"));
  d.innerHTML = `<summary><span class="thumb" style="background-image:url(${IMG(s.id)})"></span><div class="sm"><div class="sn"><span class="n">${String(i + 1).padStart(2, "0")}</span><strong>${esc(s.name)}</strong></div>
    <span class="bi">${esc(s.role)} · ${s.phase}${a && b ? ` · слов ${a.words} → ${b.words} · графиков ${a.charts} → ${b.charts}` : ""}</span></div>
    <div class="sg">${t ? `<span class="gr">${ru(t.avg, 1)} <small>сегодня</small></span>` : '<span class="gr"><small>сегодня нет</small></span>'}</div></summary>
    <div class="sb"><p class="small">${esc(s.one)}</p><div class="pair${IMG("phone:" + s.id) ? " p3" : ""}"><figure><figcaption><b>СЕГОДНЯ</b></figcaption>${s.today ? `<button class="shot" data-k="today:${s.today}" style="background-image:url(${IMG("today:" + s.today)})" aria-label="Открыть снимок"></button>` : '<div class="none"><b>Такого экрана нет</b>сегодня это знание живёт только в файлах</div>'}</figure>
      <figure><figcaption><b>ВИДЕНИЕ</b><span class="tag c">концепт</span></figcaption><button class="shot" data-k="${s.id}" style="background-image:url(${IMG(s.id)})" aria-label="Открыть концепт"></button></figure>${IMG("phone:" + s.id) ? `
      <figure><figcaption><b>ТЕЛЕФОН</b></figcaption><button class="shot ph" data-k="phone:${s.id}" style="background-image:url(${IMG("phone:" + s.id)})" aria-label="Открыть вид на телефоне"></button></figure>` : ""}</div>
      <div><h4>Что меняется</h4><ul class="changes">${s.changes.map(c => `<li>${esc(c)}</li>`).join("")}</ul></div>
      ${v ? `<div><h4>Рецензент, раунд ${R.round}, по критериям</h4><div class="crit">${CR.map(c => `<div class="h">${c}</div>`).join("")}${v.scores.map(x => `<div class="${x === "n/a" ? "" : (x < 3 ? "lo" : (x >= 4 ? "hi" : ""))}">${x === "n/a" ? "—" : x}</div>`).join("")}</div></div>` : ""}</div>`; });
$$(".shot").forEach(b => b.addEventListener("click", () => lb(b.dataset.k, b.getAttribute("aria-label"))));

// ---- chapter 5: the journeys
(function(){ const WHO = {o: "●", a: "◆", s: "◌"};
  C.journeys.forEach(j => { const el = H("div", {class: "jr"}, $("#jrs"), `<header><b style="font:700 13px var(--mono);color:var(--brand)">${j.id}</b><h3>${esc(j.t)}</h3><span class="src">кто: ${esc(j.who)}</span></header>`);
    const st = H("div", {class: "strip"}, el);
    j.frames.forEach(([img, x, y, z, w, cap], i) => { const fr = H("div", {class: "fr"}, st);
      const b = H("button", {class: "crop", type: "button", "aria-label": "Открыть кадр целиком"}, fr);
      b.style.backgroundImage = `url(${IMG(img)})`; b.style.backgroundSize = `${z}% auto`; b.style.backgroundPosition = `${x}% ${y}%`;
      b.onclick = () => lb(img, cap);
      H("div", {class: "cap"}, fr, `<b>${i + 1}</b>${WHO[w]} ${esc(cap)}`); }); }); })();

// ---- chapter 6: the plan
(function(){ const PH = C.phases, G = C.gates;
  const measured = Math.max(1, Math.round((nt.last_30_days_active || 4) / 30 * 7));
  let pace = Math.min(3, measured);
  const seg = $("#pace");
  [1, 2, 3].forEach(p => { const b = H("button", {type: "button", role: "radio", "aria-checked": String(p === pace)}, seg, `${p} ${plural(p, "сессия", "сессии", "сессий")} в неделю<small>${p === measured ? "ваш темп за месяц" : (p < measured ? "медленнее" : "быстрее")}</small>`);
    b.onclick = () => { pace = p; $$("button", seg).forEach(x => x.setAttribute("aria-checked", String(x === b))); gantt(); }; });
  $("#pacenote").innerHTML = `<span class="tag m">измерено</span> ваш темп: ${nt.last_30_days_active} ${plural(nt.last_30_days_active || 0, "день", "дня", "дней")} с сообщениями за 30 — около ${measured} в неделю · <span class="tag e">оценка</span> сессии каждой фазы`;
  function gantt(){ const el = $("#tl"), day = 864e5; let t0 = 0; const rows = [];
    PH.forEach(p => { const a = p.sessions[0] / pace * 7, b = p.sessions[1] / pace * 7; rows.push({p, s: t0, e1: t0 + a, e2: t0 + b}); t0 += b; });
    const total = t0 + 5, v = V.svg(el, 34 + PH.length * 46), Wv = v.W, lw = Math.min(190, Wv * 0.3), x = d => lw + (Wv - lw - 110) * d / total;
    for (let d = 0; d <= total; d += 7){ V.s("line", {x1: x(d), x2: x(d), y1: 20, y2: v.H, stroke: K.grid}, v);
      if (Wv > 560 || d % 14 === 0) V.T(v, x(d), 13, fmt(new Date(NOW.getTime() + d * day)), {a: "middle", fs: 11, c: K.mute}); }
    rows.forEach((r, i) => { const y = 28 + i * 46, g = V.s("g", null, v); V.T(g, 0, y + 17, V.cut(`${r.p.id} · ${r.p.name}`, lw - 8, 13), {fs: 13, fw: 600, c: K.ink});
      V.rrect(g, x(r.s), y + 2, Math.max(4, x(r.e1) - x(r.s)), 24, 6, {fill: K.lead});
      V.rrect(g, x(r.e1), y + 2, Math.max(2, x(r.e2) - x(r.e1)), 24, 6, {fill: "none", stroke: K.lead, "stroke-dasharray": "4 3"});
      const gt = G.find(q => q.after === r.p.id); if (gt){ const gx = x(r.e2) + 10;
        V.s("rect", {x: gx - 7, y: y + 7, width: 14, height: 14, transform: `rotate(45 ${gx} ${y + 14})`, fill: K.surf, stroke: K.ink, "stroke-width": 2}, g);
        V.T(g, gx + 13, y + 18.5, `${gt.id} · ${fmt(new Date(NOW.getTime() + r.e2 * day))}`, {fs: 12, fw: 600, c: K.ink}); }
      V.tip(g, `<b>${r.p.id} · ${esc(r.p.name)}</b> · ${r.p.sessions[0]}–${r.p.sessions[1]} сессии (оценка)<br>${esc(r.p.see)}${gt ? `<br>ворота ${gt.id}: ${esc(gt.t)}` : ""}`); }); }
  draw(gantt);
  PH.forEach(p => { const g = G.find(q => q.after === p.id), c = H("div", {class: "pt"}, $("#phases"), `<b class="n">${p.id}</b><h4>${esc(p.name)}</h4><p class="src">${p.sessions[0]}–${p.sessions[1]} сессии · ${g ? g.id : ""}</p>`);
    V.tip(c, `<b>${p.id} · ${esc(p.name)}</b><br>${esc(p.see)}<br>строим: ${p.builds.map(esc).join("; ")}${g ? `<br>ворота ${g.id}: ${esc(g.t)}` : ""}`); }); })();

// ---- chapter 7: the risks
$("#riskh").textContent = `${C.risks.length} ${plural(C.risks.length, "риск", "риска", "рисков")}, ${C.risks.filter(r => r.lv === "h").length} высоких`;
draw(() => { const el = $("#riskmap"), PHS = ["P0", "P1", "P2", "P3"], LV = [["h", "высокий"], ["md", "средний"]], v = V.svg(el, 2 * 74 + 30), Wv = v.W, lw = 86, cw = (Wv - lw) / 4;
  LV.forEach(([k, t], yi) => { V.T(v, lw - 10, yi * 74 + 42, t, {a: "end", fs: 12, fw: 600, c: k === "h" ? K.badT : K.warnT});
    PHS.forEach((p, xi) => V.rrect(v, lw + xi * cw + 2, yi * 74 + 2, cw - 4, 70, 8, {fill: k === "h" ? K.bad : K.warn, "fill-opacity": k === "h" ? 0.16 : 0.09})); });
  PHS.forEach((p, xi) => V.T(v, lw + xi * cw + cw / 2, 2 * 74 + 18, V.cut(`${p} · ${(C.phases.find(q => q.id === p) || {}).name || ""}`, cw - 6, 11.5), {a: "middle", fs: 11.5, c: K.ink2}));
  const cnt = {}; C.risks.forEach(r => { const k = PHS.indexOf(r.at) + "," + (r.lv === "h" ? 0 : 1); cnt[k] = (cnt[k] || 0) + 1; });
  const seen = {}; C.risks.forEach(r => { const xi = PHS.indexOf(r.at), yi = r.lv === "h" ? 0 : 1, k = xi + "," + yi, j = (seen[k] = (seen[k] || 0) + 1) - 1;
    const cx = lw + xi * cw + cw / 2 + (j - (cnt[k] - 1) / 2) * 30, cy = yi * 74 + 37, g = V.s("g", null, v);
    V.s("circle", {cx, cy, r: 13, fill: r.lv === "h" ? K.bad : K.warn, stroke: K.surf, "stroke-width": 2}, g); V.T(g, cx, cy + 4.5, String(r.n), {a: "middle", fs: 12.5, fw: 800, c: "#0b1020"});
    V.tip(g, `<b>${r.n}. ${esc(r.t)}</b><br>${esc(r.d)}<br><b>что делаем:</b> ${esc(r.fix)}`); }); });
chips($("#risklist"), C.risks.map(r => [String(r.n), r.t, `<b>${r.n}. ${esc(r.t)}</b><br>${esc(r.d)}<br><b>что делаем:</b> ${esc(r.fix)}`]));

// ---- chapter 8: the owner's decisions
$("#dech").textContent = `${C.decisions.length} вопросов к вам; у каждого есть умолчание`;
draw(() => { const SL = ["G0", "P0", "P1", "P2", "P3"], el = $("#decm"), rh = 36, top = 30, v = V.svg(el, top + C.decisions.length * rh + 6), Wv = v.W;
  const narrow = Wv < 520, lw = narrow ? Wv * 0.5 : Math.min(270, Wv * 0.38), rw = narrow ? Wv * 0.2 : Math.min(230, Wv * 0.27), cw = (Wv - lw - rw) / SL.length, X = i => lw + cw * i + cw / 2;
  SL.forEach((s, i) => { V.T(v, X(i), 16, s, {a: "middle", fs: 12.5, fw: 700, c: i === 0 ? K.ownerT : K.ink2});
    V.s("line", {x1: X(i), x2: X(i), y1: top - 4, y2: top + C.decisions.length * rh, stroke: K.grid}, v); });
  V.T(v, Wv, 16, "рекомендую", {a: "end", fs: 12, fw: 700, c: K.ink2});
  C.decisions.forEach((q, k) => { const y = top + k * rh, cy = y + rh / 2, g = V.s("g", null, v), i = SL.indexOf(q.when), col = q.when === "G0" ? K.owner : K.lead;
    V.s("rect", {x: 0, y, width: Wv, height: rh, fill: k % 2 ? "transparent" : "rgba(255,255,255,.025)"}, g);
    V.rrect(g, 0, cy - 11, 24, 22, 6, {fill: col}); V.T(g, 12, cy + 4.5, String(q.n), {a: "middle", fs: 12, fw: 800, c: "#0b1020"});
    V.T(g, 32, cy + 4.5, V.cut(q.short, lw - 38, narrow ? 12 : 13), {fs: narrow ? 12 : 13, fw: 600, c: K.ink});
    V.s("line", {x1: X(0), x2: X(i), y1: cy, y2: cy, stroke: col, "stroke-width": 2, "stroke-opacity": 0.5}, g);
    V.s("circle", {cx: X(i), cy, r: 8, fill: col, stroke: K.surf, "stroke-width": 2}, g);
    V.T(g, Wv, cy + 4.5, V.cut(q.rec_short, rw - 8, 12.5), {a: "end", fs: 12.5, fw: 600, c: K.goodT});
    V.tip(g, `<b>${q.n}. ${esc(q.q)}</b><br>нужен ответ: ${q.when}<br>рекомендую: ${esc(q.rec)}<br>без ответа: ${esc(q.default)}`); }); });
V.legend($("#decleg"), [["ответ нужен на воротах G0", K.owner, "●"], ["ответ нужен в фазе", K.lead, "●"], ["наведите или коснитесь — вопрос целиком и умолчание", K.brand, "↔"]]);
$("#foot").innerHTML = `<p>Сделано ${NOW.toLocaleDateString("ru-RU")} ведущим по вашему запросу, в формате ваших досок Infospace. Числа посчитаны при сборке из файлов проекта и
  журналов на этой машине; личные данные не попадают в репозиторий, он публичный. Концепты — картинки нового хаба; ничего ещё не построено. Текст и графику каждой
  главы и экрана проверяет docs/presentation/text_budget.py.</p>${D.standards ? `<details class="fold"><summary>Источники стандартов: ${Object.keys(D.standards.links).length}</summary><div class="fb"><ol>${Object.entries(D.standards.links).map(([k, u]) => `<li>${esc(k)} — <a href="${esc(u)}" target="_blank" rel="noopener">${esc(u)}</a></li>`).join("")}</ol></div></details>` : ""}`;

// the chapter bar follows the reader; the charts re-draw at a new width
const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting){ $$("#chapters a").forEach(a => a.setAttribute("aria-current", String(a.getAttribute("href") === "#" + e.target.id))); } }), {rootMargin: "-40% 0px -55% 0px"});
$$(".chapter[id]").forEach(c => io.observe(c));
let rz = 0, lastW = innerWidth;
addEventListener("resize", () => { if (Math.abs(innerWidth - lastW) < 8) return; lastW = innerWidth; clearTimeout(rz); rz = setTimeout(() => DRAW.forEach(f => f()), 200); });
})();
