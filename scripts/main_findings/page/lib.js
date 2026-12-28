"use strict";
const J = id => JSON.parse(document.getElementById("d-" + id).textContent);
const $ = (s, r = document) => r.querySelector(s), NS = "http://www.w3.org/2000/svg";
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const COL = {penk: "var(--penk)", nonpenk: "var(--non)", penkpos: "var(--penk)", penkneg: "var(--neg)"};
const NAME = {penk: "Penk+", nonpenk: "Penk⁻CamKII+", penkpos: "Penk+", penkneg: "Penk− neighbour"};
const med = a => { a = a.filter(x => x != null && isFinite(x)).sort((p, q) => p - q); const n = a.length; return n ? (n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2) : null; };
const fmt = (x, n = 2) => x == null || !isFinite(x) ? "–" : (+x).toFixed(n).replace(/^-/, "−");
const pf = p => p == null ? "–" : p < 0.001 ? "p < 0.001" : "p = " + (+p).toFixed(p < 0.1 ? 3 : 2);
function E(tag, at = {}, ...kids) {
  const svg = ["svg", "g", "path", "line", "circle", "rect", "text", "polygon", "polyline", "title"].includes(tag), e = svg ? document.createElementNS(NS, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(at)) { if (v == null) continue; if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else if (k === "html") e.innerHTML = v; else e.setAttribute(k, v); }
  for (const c of kids.flat()) if (c != null) e.append(c.nodeType ? c : document.createTextNode(c));
  return e;
}
const tip = E("div", {id: "tip", role: "status"}); document.body.append(tip);
function showTip(ev, txt) {
  tip.textContent = ""; const [h, ...r] = txt.split("\n"); tip.append(E("b", {}, h)); if (r.length) tip.append("\n" + r.join("\n")); tip.style.display = "block";
  const b = tip.getBoundingClientRect(), x = ev.clientX ?? ev.target.getBoundingClientRect().right, y = ev.clientY ?? ev.target.getBoundingClientRect().top;
  tip.style.left = Math.max(6, Math.min(innerWidth - b.width - 8, x + 14)) + "px"; tip.style.top = Math.max(6, y + 14 + b.height > innerHeight ? y - b.height - 10 : y + 14) + "px";
}
const hideTip = () => { tip.style.display = "none"; };
function hov(e, txt) { const f = ev => showTip(ev, typeof txt === "function" ? txt() : txt); e.addEventListener("pointermove", f); e.addEventListener("pointerleave", hideTip); e.addEventListener("focus", f); e.addEventListener("blur", hideTip); return e; }
const lin = (d0, d1, r0, r1) => { const f = x => r0 + (x - d0) / (d1 - d0 || 1) * (r1 - r0); f.inv = y => d0 + (y - r0) / (r1 - r0) * (d1 - d0); return f; };
function ticks(a, b, n = 5) { const s = (b - a) / n, m = 10 ** Math.floor(Math.log10(s)), k = [1, 2, 2.5, 5, 10].find(q => q * m >= s) * m, o = []; for (let x = Math.ceil(a / k - 1e-9) * k; x <= b + k * 1e-6; x += k) o.push(+x.toFixed(10)); return o; }
const tl = x => (Math.abs(x) >= 1000 ? x.toLocaleString("en") : String(+x.toFixed(4))).replace(/^-/, "−");
/* plot frame: returns svg and the two scales */
function frame({w = 520, h = 280, l = 52, r = 14, t = 12, b = 40, xd, yd, xt, yt, xl, yl, xf = tl, yf = tl, xgrid = false, label}) {
  const s = E("svg", {viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": label || yl || ""}), X = lin(xd[0], xd[1], l, w - r), Y = lin(yd[0], yd[1], h - b, t);
  for (const v of (yt || ticks(yd[0], yd[1]))) { s.append(E("line", {x1: l, x2: w - r, y1: Y(v), y2: Y(v), class: "gr"})); s.append(E("text", {x: l - 7, y: Y(v) + 4, "text-anchor": "end"}, yf(v))); }
  for (const v of (xt || ticks(xd[0], xd[1], 6))) { if (xgrid) s.append(E("line", {x1: X(v), x2: X(v), y1: t, y2: h - b, class: "gr"})); s.append(E("text", {x: X(v), y: h - b + 17, "text-anchor": "middle"}, xf(v))); }
  s.append(E("line", {x1: l, x2: w - r, y1: h - b, y2: h - b, class: "ax"}));
  if (xl) s.append(E("text", {x: (l + w - r) / 2, y: h - 5, "text-anchor": "middle"}, xl));
  if (yl) s.append(E("text", {transform: `translate(13 ${(t + h - b) / 2}) rotate(-90)`, "text-anchor": "middle"}, yl));
  return {s, X, Y, w, h, l, r, t, b};
}
const pathOf = (xs, ys, X, Y) => { let d = "", up = true; for (let i = 0; i < xs.length; i++) { if (ys[i] == null || !isFinite(ys[i])) { up = true; continue; } d += (up ? "M" : "L") + X(xs[i]).toFixed(1) + " " + Y(ys[i]).toFixed(1); up = false; } return d; };
const line = (xs, ys, X, Y, a = {}) => E("path", {d: pathOf(xs, ys, X, Y), fill: "none", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round", ...a});
const dot = (x, y, c, a = {}) => E("circle", {cx: x, cy: y, r: 4.5, fill: c, stroke: "var(--card)", "stroke-width": 1.5, tabindex: 0, ...a});
const ref = (f, v, txt, horiz = true) => { const g = E("g"); if (horiz) { g.append(E("line", {x1: f.l, x2: f.w - f.r, y1: f.Y(v), y2: f.Y(v), class: "rf"})); if (txt) g.append(E("text", {x: f.w - f.r, y: f.Y(v) - 5, "text-anchor": "end"}, txt)); } else { g.append(E("line", {x1: f.X(v), x2: f.X(v), y1: f.t, y2: f.h - f.b, class: "rf"})); if (txt) g.append(E("text", {x: f.X(v) + 5, y: f.t + 9}, txt)); } return g; };
function legend(items) { return E("div", {class: "leg"}, items.map(([c, t, k]) => E("span", {}, E("i", {class: k || "", style: `background:${c}`}), t))); }
/* deterministic sideways spread so that dots do not cover each other */
function swarm(ys, Y, gap = 9) { const o = ys.map((y, i) => ({i, y: Y(y)})).sort((a, b) => a.y - b.y), pos = [], out = Array(ys.length); for (const p of o) { let k = 0, dx = 0; for (;;) { dx = (k % 2 ? 1 : -1) * Math.ceil(k / 2) * gap; if (!pos.some(q => Math.hypot(q.x - dx, q.y - p.y) < gap)) break; k++; } pos.push({x: dx, y: p.y}); out[p.i] = dx; } return out; }
/* groups of dots with a median bar. groups: [{name, col, pts:[{v, tip, hollow}]}] */
function strips(host, groups, o = {}) {
  const all = groups.flatMap(g => g.pts.map(p => p.v)).filter(v => v != null); let lo = o.lo ?? Math.min(...all), hi = o.hi ?? Math.max(...all); const pad = (hi - lo || 1) * .08; if (o.lo == null) lo = lo >= 0 && lo - pad < 0 ? 0 : lo - pad; if (o.hi == null) hi += pad;
  const n = groups.length, f = frame({w: o.w || 360, h: o.h || 250, l: 54, b: 34, xd: [0, n], yd: [lo, hi], xt: groups.map((_, i) => i + .5), xf: x => groups[Math.floor(x)].name, yl: o.yl, yf: o.yf || tl, label: o.label});
  if (o.zero != null) f.s.append(ref(f, o.zero, o.zeroText || ""));
  groups.forEach((g, i) => { const P = g.pts.filter(p => p.v != null), m = med(P.map(p => p.v)), cx = f.X(i + .5), dx = swarm(P.map(p => p.v), f.Y); if (m != null) f.s.append(hov(E("line", {x1: cx - 34, x2: cx + 34, y1: f.Y(m), y2: f.Y(m), stroke: "var(--ink)", "stroke-width": 2}), `${g.name}: median ${(o.vf || tl)(m)}\n${P.length} ${o.what || "values"}`)); P.forEach((p, j) => f.s.append(hov(dot(cx + dx[j], f.Y(p.v), p.hollow ? "var(--card)" : p.col || g.col, p.hollow ? {stroke: p.col || g.col, "stroke-width": 2} : {}), p.tip))); });
  host.replaceChildren(f.s);
}
/* paired values: one line per unit between k conditions. rows: [{vals:[..], col, tip}] */
function slopes(host, names, rows, o = {}) {
  const all = rows.flatMap(r => r.vals).filter(v => v != null); let lo = o.lo ?? Math.min(...all), hi = o.hi ?? Math.max(...all); const pad = (hi - lo || 1) * .07; if (o.lo == null) lo = lo >= 0 && lo - pad * 3 < 0 ? 0 : lo - pad; if (o.hi == null) hi += pad;
  const n = names.length, f = frame({w: o.w || 420, h: o.h || 270, l: 54, b: 34, xd: [0, n], yd: [lo, hi], xt: names.map((_, i) => i + .5), xf: x => names[Math.floor(x)], yl: o.yl, yf: o.yf || tl, label: o.label}), xs = names.map((_, i) => i + .5);
  if (o.ref != null) f.s.append(ref(f, o.ref, o.refText));
  for (const r of rows) f.s.append(hov(line(xs, r.vals, f.X, f.Y, {stroke: r.col, "stroke-width": 1.5, opacity: .55}), r.tip));
  for (const r of rows) r.vals.forEach((v, i) => { if (v != null) f.s.append(hov(dot(f.X(xs[i]), f.Y(v), r.col, {r: 4}), r.tip)); });
  const M = names.map((_, i) => med(rows.map(r => r.vals[i]))); f.s.append(line(xs, M, f.X, f.Y, {stroke: "var(--ink)", "stroke-width": 3}));
  M.forEach((m, i) => { if (m != null) { f.s.append(hov(dot(f.X(xs[i]), f.Y(m), "var(--ink)", {r: 5.5}), `${names[i]}: median ${(o.vf || tl)(m)}\n${rows.length} ${o.what || "units"}`)); } });
  host.replaceChildren(f.s);
}
function seg(host, opts, cur, fn, label) { const w = E("span", {class: "seg", role: "group", "aria-label": label || ""}); for (const [v, t] of opts) w.append(E("button", {type: "button", "aria-pressed": v === cur, onclick: e => { for (const b of w.children) b.setAttribute("aria-pressed", b === e.currentTarget); fn(v); }}, t)); host.append(w); return w; }
function select(host, opts, cur, fn, label) { const s = E("select", {"aria-label": label || "", onchange: e => fn(e.target.value)}, opts.map(([v, t]) => { const o = E("option", {value: v}, t); if (String(v) === String(cur)) o.selected = true; return o; })); host.append(label ? E("label", {}, label + " ", s) : s); return s; }
function table(host, head, rows, num = []) { host.replaceChildren(E("table", {}, E("thead", {}, E("tr", {}, head.map((h, i) => E("th", {class: num.includes(i) ? "n" : ""}, h)))), E("tbody", {}, rows.map(r => E("tr", {}, r.map((c, i) => E("td", {class: num.includes(i) ? "n" : ""}, c == null ? "–" : c))))))); }
const cv = (w, h) => { const c = E("canvas", {}), k = Math.min(2, devicePixelRatio || 1); c.width = w * k; c.height = h * k; c.style.width = w + "px"; c.style.aspectRatio = `${w}/${h}`; const g = c.getContext("2d"); g.scale(k, k); return [c, g]; };
const repaint = []; const onTheme = f => { repaint.push(f); };
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => repaint.forEach(f => f()));
