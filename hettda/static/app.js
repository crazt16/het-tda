"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const KIND = { points: "점구름", distance: "거리행렬", timeseries: "시계열", graph: "그래프" };
const DIMVAR = ["--h0", "--h1", "--h2", "--h3", "--h4", "--h5", "--h6", "--h7"];
const NV = DIMVAR.length;
const WHAT = ["연결 성분", "고리", "빈 공간"];
// 차수마다 다른 모양 (색만으로 구분하지 않도록): 원, 삼각형, 사각형, 마름모, 역삼각형, 오각형, 육각형, 십자
function shapePts(k) {
  const poly = (n, rot, sc = 1) => Array.from({ length: n }, (_, i) => { const a = rot + (i * 2 * Math.PI) / n; return [Math.cos(a) * sc, Math.sin(a) * sc]; });
  switch (Math.min(k, NV - 1)) {
    case 0: return null;
    case 1: return poly(3, -Math.PI / 2, 1.2);
    case 2: return poly(4, Math.PI / 4, 1.25);
    case 3: return poly(4, 0, 1.25);
    case 4: return poly(3, Math.PI / 2, 1.2);
    case 5: return poly(5, -Math.PI / 2, 1.15);
    case 6: return poly(6, 0, 1.1);
    default: return [[-0.35, -1.15], [0.35, -1.15], [0.35, -0.35], [1.15, -0.35], [1.15, 0.35], [0.35, 0.35], [0.35, 1.15], [-0.35, 1.15], [-0.35, 0.35], [-1.15, 0.35], [-1.15, -0.35], [-0.35, -0.35]];
  }
}
const MAXBARS = 150;

const S = { list: [], cur: null, data: {}, view: "diagram", hidden: new Set(), sel: null, cycle: null, tab: "explore",
            rot: { yaw: 0.6, pitch: 0.35 }, hover: null };

// ---------- helpers
async function api(path, opt) {
  const r = await fetch(path, opt);
  let j = null;
  try { j = await r.json(); } catch (e) { /* not json */ }
  if (!r.ok) throw new Error((j && j.error) || `요청이 실패했습니다 (${r.status}).`);
  return j;
}
const post = (path, body) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const dimColor = (k) => css(DIMVAR[Math.min(k, NV - 1)]);
function fmt(x) {
  if (x === null || x === undefined || !isFinite(x)) return "∞";
  const a = Math.abs(x);
  if (a === 0) return "0";
  if (a >= 1e5 || a < 1e-3) return x.toExponential(2);
  return x.toPrecision(4).replace(/\.?0+$/, "");
}
const num = (x) => Number(x).toLocaleString("ko-KR");
function rgba(hex, a) {
  const h = hex.replace("#", "");
  const n = parseInt(h.length === 3 ? h.split("").map((c) => c + c).join("") : h, 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}
function mix(h1, h2, t) {
  const p = (h) => { const n = parseInt(h.replace("#", ""), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
  const a = p(h1), b = p(h2);
  return `rgb(${a.map((x, i) => Math.round(x + (b[i] - x) * t)).join(",")})`;
}
function ticks(lo, hi, n = 5) {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / n, p = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}
function setup(cv) {
  // 논리 높이는 처음 한 번만 읽어 둔다: cv.height 를 바꾸면 height 속성도 바뀌므로, 매번 속성을 읽으면
  // 화면 배율이 100%가 아닐 때 다시 그릴 때마다 캔버스가 커진다
  if (!cv.dataset.h) cv.dataset.h = cv.getAttribute("height");
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = +cv.dataset.h;
  cv.style.height = h + "px";
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const c = cv.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, w, h);
  c.font = "12px " + getComputedStyle(document.body).fontFamily;
  return { c, w, h };
}
function glyph(c, k, x, y, r) {
  c.beginPath();
  const P = shapePts(k);
  if (!P) { c.arc(x, y, r, 0, 6.2832); return; }
  P.forEach(([px, py], i) => (i ? c.lineTo(x + px * r, y + py * r) : c.moveTo(x + px * r, y + py * r)));
  c.closePath();
}
function glyphSvg(k) {
  const col = `var(${DIMVAR[Math.min(k, NV - 1)]})`, P = shapePts(k);
  const sh = P ? `<polygon points="${P.map(([x, y]) => `${(6 + x * 4.4).toFixed(2)},${(6 + y * 4.4).toFixed(2)}`).join(" ")}" fill="${col}"/>` : `<circle cx="6" cy="6" r="4.5" fill="${col}"/>`;
  return `<svg class="glyph" viewBox="0 0 12 12" aria-hidden="true">${sh}</svg>`;
}
const tip = $("#tip");
function showTip(ev, text) { tip.textContent = text; tip.hidden = false; const x = Math.min(ev.clientX + 14, innerWidth - 270), y = ev.clientY + 14; tip.style.left = x + "px"; tip.style.top = y + "px"; }
function hideTip() { tip.hidden = true; }
const cur = () => S.list.find((d) => d.id === S.cur);
const res = () => (S.data[S.cur] || {}).result;

// ---------- state / list
async function refresh() {
  const st = await api("/api/state");
  S.list = st.datasets;
  if (!$("#sample").dataset.filled) {
    for (const s of st.samples) $("#sample").insertAdjacentHTML("beforeend", `<option value="${s.key}">${s.label}</option>`);
    $("#sample").dataset.filled = 1;
  }
  if (S.cur && !cur()) S.cur = null;
  renderList();
  const d = cur();
  if (d) {
    const have = S.data[d.id];
    if (!have || have.rev !== d.rev) await loadCurrent();
    else { Object.assign(have, { status: d.status, error: d.error, sig_status: d.sig_status, sig_error: d.sig_error, st_status: d.st_status, st_error: d.st_error, st_tool: d.st_tool, elapsed: d.elapsed, progress: d.progress }); renderRun(); renderSig(); if (S.tab === "struct") renderStruct(); }
  }
  renderShell();
}
function renderList() {
  const ul = $("#dsList");
  ul.innerHTML = "";
  $("#dsEmpty").hidden = S.list.length > 0;
  for (const d of S.list) {
    const li = document.createElement("li"), b = document.createElement("button");
    b.setAttribute("aria-current", d.id === S.cur);
    const st = d.status === "running" ? "계산 중…" : d.status === "error" ? "오류" : d.status === "done" ? "완료" : "";
    b.innerHTML = `<span class="nm"></span><span class="st">${st}</span><span class="sub">${KIND[d.kind]} · ${d.kind === "graph" ? `꼭짓점 ${num(d.n)}, 변 ${num(d.edges)}` : d.kind === "timeseries" ? `길이 ${num(d.n)}` : `${num(d.n)}점` + (d.shape && d.kind === "points" ? `, ${d.shape[1]}차원` : "")}</span>`;
    $(".nm", b).textContent = d.name;
    b.onclick = () => select(d.id);
    li.append(b); ul.append(li);
  }
}
function renderShell() {
  const d = cur();
  $("#welcome").hidden = !!d;
  $("#work").hidden = !d;
}
async function select(id) {
  if (S.cur === id) return;
  S.cur = id; S.sel = null; S.cycle = null; S.hidden = new Set();
  const d = cur();
  $("#dsName").value = d.name;
  fillParams(d);
  renderList(); renderShell();
  await loadCurrent();
}
async function loadCurrent() {
  const d = cur();
  if (!d) return;
  const have = S.data[d.id];
  const j = await api(`/api/dataset?id=${d.id}` + (have && have.result ? `&rev=${have.rev}` : ""));
  if (j.result || !have) { S.data[d.id] = j; if (have && have.result && j.result && have.result.res_rev !== j.result.res_rev) { S.sel = null; S.cycle = null; } }
  else Object.assign(have, j);
  renderAll();
}

// ---------- params
function stopText(c, kept) {
  if (!c || c.radius == null) return "";
  const names = { stars: "별 덮개", cone: "원뿔", degree: "차수", radial: "중심 순서", dismantle: "지배 정점", abm: "ABM", lew: "Lew" };
  const prefix = kept === c.prefix_edges ? "" : ` · 종료 전 간선 ${num(c.prefix_edges)}개`;
  return ` · ${names[c.method] || c.method} 조기 종료 r=${fmt(c.radius)}${prefix}`;
}
function fillParams(d) {
  const p = d.params, f = $("#params");
  for (const el of $$("[name]", f)) {
    const v = p[el.name];
    el.value = v === null || v === undefined ? "" : v;
  }
  if (!f.early_stop.value) f.early_stop.value = "auto";
  if (!f.graph_mode.value) f.graph_mode.value = "shortest";
  $("#thrMode").value = p.threshold != null ? "value" : p.threshold_quantile != null ? "quantile" : "auto";
  $("#thrVal").value = p.threshold != null ? p.threshold : p.threshold_quantile != null ? p.threshold_quantile : "";
  syncParams();
  $("#dsMeta").textContent = KIND[d.kind] + " · " + (d.kind === "graph" ? `꼭짓점 ${num(d.n)}개, 변 ${num(d.edges)}개${d.weighted ? " (가중치 있음)" : ""}`
    : d.kind === "timeseries" ? `길이 ${num(d.n)}` + (d.shape[1] > 1 ? `, 채널 ${d.shape[1]}개` : "")
    : d.kind === "distance" ? `${num(d.n)} × ${num(d.n)}` : `점 ${num(d.n)}개, ${d.shape[1]}차원 (${d.cols.slice(0, 6).join(", ")}${d.cols.length > 6 ? ", …" : ""})`);
}
function syncParams() {
  const d = cur(), f = $("#params");
  if (!d) return;
  const flag = d.kind === "graph" && f.graph_mode.value === "flag";
  for (const el of $$("[data-for]", f)) {
    const want = el.dataset.for.split(" ");
    el.hidden = !(want.includes(d.kind) || (want.includes("graph-shortest") && d.kind === "graph" && !flag));
  }
  const m = $("#thrMode").value;
  $("#thrValWrap").hidden = m === "auto";
  $("#thrValLabel").textContent = m === "quantile" ? "분위수 (0–1)" : "값";
  const sub = f.subsample.value;
  $("#subSizeWrap").hidden = !(sub === "maxmin" || sub === "random") || flag;
}
function readParams() {
  const f = $("#params"), p = {};
  for (const el of $$("[name]", f)) p[el.name] = el.value === "" ? null : el.value;
  const m = $("#thrMode").value, v = $("#thrVal").value;
  p.threshold = m === "value" && v !== "" ? +v : null;
  p.threshold_quantile = m === "quantile" && v !== "" ? +v : null;
  if (cur().kind !== "graph") p.graph_mode = null;
  return p;
}

// ---------- render
function renderAll() {
  renderRun();
  const r = res();
  $("#results").hidden = !r;
  const notes = $("#notes");
  notes.innerHTML = "";
  if (!r) return;
  for (const n of r.notes) { const li = document.createElement("li"); li.textContent = n; notes.append(li); }
  renderTiles(); renderLegend(); fillDimSelects(); drawMain(); drawData(); drawBetti(); renderTable(); renderSig();
  if (S.tab === "vector") loadVector();
  if (S.tab === "compare") renderCmpPick();
  if (S.tab === "struct") renderStruct();
  for (const a of $$("[data-export]")) a.href = `/api/export?id=${S.cur}&what=${a.dataset.export}&res=${$("#vecRes").value}`;
}
function renderRun() {
  const d = S.data[S.cur] || cur();
  if (!d) return;
  const running = d.status === "running";
  $("#run").disabled = running || d.sig_status === "running" || d.st_status === "running";
  $("#cancel").hidden = !running;
  const r = d.result;
  $("#runState").textContent = running ? `계산 중… ${Math.round(d.elapsed || 0)}초`
    : r ? `점 ${num(r.n)}개 · 변 ${num(r.info.edges ?? 0)}개${r.info.trimmed ? ` → 다듬은 뒤 ${num(r.info.kept)}개` : ""} · 스케일 상한 ${fmt(r.threshold)} · ${fmt(r.info.t_total)}초${stopText(r.info.early_stop, r.info.trimmed ? r.info.kept : null)}` : "";
  $("#runErr").hidden = !d.error;
  $("#runErr").textContent = d.error || "";
}
function renderTiles() {
  const r = res(), el = $("#tiles");
  el.innerHTML = "";
  r.dgms.forEach((g, k) => {
    const s = r.summary[k], sg = r.sig ? r.sig.significant[k].reduce((a, b) => a + b, 0) : null;
    el.insertAdjacentHTML("beforeend", `<div class="tile"><div class="k">${glyphSvg(k)}H${k} · ${WHAT[k] || k + "차원 구멍"}</div>
      <div class="v">${sg !== null ? num(sg) : num(s.bars)}</div>
      <div class="s">${sg !== null ? `유의한 막대 (전체 ${num(s.bars)}개)` : "막대"} · 가장 긴 유한 막대 ${fmt(s.max_persistence)}${s.essential ? ` · 죽지 않는 막대 ${s.essential}` : ""}</div></div>`);
  });
}
function renderLegend() {
  const r = res(), el = $("#legend");
  el.innerHTML = "";
  r.dgms.forEach((g, k) => {
    const b = document.createElement("button");
    b.setAttribute("aria-pressed", !S.hidden.has(k));
    b.title = "눌러서 숨기기/보이기";
    b.innerHTML = `${glyphSvg(k)}H${k}`;
    b.onclick = () => { S.hidden.has(k) ? S.hidden.delete(k) : S.hidden.add(k); renderLegend(); drawMain(); drawBetti(); };
    el.append(b);
  });
}
function fillDimSelects() {
  const r = res();
  for (const id of ["tblDim", "vecDim"]) {
    const s = $("#" + id), old = s.value;
    s.innerHTML = r.dgms.map((_, k) => `<option value="${k}">H${k}</option>`).join("");
    s.value = old !== "" && +old < r.dgms.length ? old : String(Math.min(1, r.dgms.length - 1));
  }
}

// ---------- main plot (diagram / barcode)
let mainHit = [];
function drawMain() {
  const r = res();
  if (!r) return;
  S.view === "diagram" ? drawDiagram(r) : drawBarcode(r);
}
function axisMax(r) {
  let m = 0;
  r.dgms.forEach((g) => g.forEach(([b, d]) => { m = Math.max(m, b, d === null ? 0 : d); }));
  const ess = r.dgms.some((g, k) => !S.hidden.has(k) && g.some((x) => x[1] === null));
  return Math.max(ess ? r.cap : 0, m) || 1;
}
function drawDiagram(r) {
  const { c, w, h } = setup($("#cvMain"));
  const L = 52, R = 14, T = 26, B = 36, mx = axisMax(r) * 1.03;
  const X = (v) => L + (v / mx) * (w - L - R), Y = (v) => h - B - (v / mx) * (h - T - B), yInf = T - 12;
  const ink2 = css("--ink2"), rule = css("--rule");
  c.strokeStyle = rule; c.fillStyle = ink2; c.lineWidth = 1;
  for (const t of ticks(0, mx)) {
    c.beginPath(); c.moveTo(X(t), T); c.lineTo(X(t), h - B); c.moveTo(L, Y(t)); c.lineTo(w - R, Y(t)); c.stroke();
    c.textAlign = "center"; c.fillText(fmt(t), X(t), h - B + 16);
    c.textAlign = "right"; c.fillText(fmt(t), L - 7, Y(t) + 4);
  }
  c.textAlign = "right"; c.fillText("∞", L - 7, yInf + 4);
  c.setLineDash([2, 3]); c.beginPath(); c.moveTo(L, yInf); c.lineTo(w - R, yInf); c.stroke(); c.setLineDash([]);
  c.textAlign = "center"; c.fillText("birth (태어나는 스케일)", (L + w - R) / 2, h - 6);
  c.save(); c.translate(13, (T + h - B) / 2); c.rotate(-Math.PI / 2); c.fillText("death (사라지는 스케일)", 0, 0); c.restore();
  c.save(); c.beginPath(); c.rect(L, T, w - L - R, h - T - B); c.clip();
  if (r.sig) r.dgms.forEach((g, k) => {
    if (S.hidden.has(k) || !(r.sig.c[k] > 0)) return;
    const cc = 2 * r.sig.c[k], col = dimColor(k);
    c.fillStyle = rgba(col, 0.09);
    c.beginPath(); c.moveTo(X(0), Y(0)); c.lineTo(X(mx), Y(mx)); c.lineTo(X(mx), Y(mx + cc)); c.lineTo(X(0), Y(cc)); c.closePath(); c.fill();
    c.strokeStyle = rgba(col, 0.8); c.setLineDash([5, 4]); c.beginPath(); c.moveTo(X(0), Y(cc)); c.lineTo(X(mx), Y(mx + cc)); c.stroke(); c.setLineDash([]);
  });
  c.strokeStyle = ink2; c.beginPath(); c.moveTo(X(0), Y(0)); c.lineTo(X(mx), Y(mx)); c.stroke();
  c.restore();
  mainHit = [];
  const surf = css("--surface");
  r.dgms.forEach((g, k) => {
    if (S.hidden.has(k)) return;
    const col = dimColor(k), rad = g.length > 1500 ? 3 : g.length > 300 ? 4 : 5;
    for (let i = g.length - 1; i >= 0; i--) {
      const [b, d] = g[i], x = X(b), y = d === null ? yInf : Y(d);
      const sig = !r.sig || r.sig.significant[k][i];
      c.fillStyle = rgba(col, sig ? 0.85 : 0.3);
      glyph(c, k, x, y, rad); c.fill();
      if (g.length <= 300) { c.strokeStyle = surf; c.lineWidth = 1; c.stroke(); }
      mainHit.push({ k, i, x, y });
    }
  });
  markSel(c, mainHit);
  $("#mainCap").textContent = "대각선에서 멀수록 오래 사는 특징입니다." + (r.sig ? " 점선 아래의 흐린 점은 표본 잡음과 구분되지 않습니다." : "") + " 점을 누르면 그 특징의 대표(성분, 고리, 곡면…)를 데이터 위에 그립니다.";
}
function markSel(c, hits) {
  for (const s of [S.hover, S.sel]) {
    if (!s) continue;
    const p = hits.find((q) => q.k === s.k && q.i === s.i);
    if (!p) continue;
    c.strokeStyle = css("--ink"); c.lineWidth = s === S.sel ? 2 : 1;
    if (p.x2 !== undefined) c.strokeRect(p.x - 2, p.y - 4, p.x2 - p.x + 4, 8);
    else { c.beginPath(); c.arc(p.x, p.y, 9, 0, 6.2832); c.stroke(); }
  }
}
function drawBarcode(r) {
  const { c, w, h } = setup($("#cvMain"));
  const L = 52, R = 18, T = 12, B = 36, mx = axisMax(r);
  const X = (v) => L + (v / mx) * (w - L - R);
  const ink2 = css("--ink2"), rule = css("--rule");
  const groups = [];
  const gap = 14, nvis = r.dgms.filter((g, k) => !S.hidden.has(k) && g.length).length;
  const per = Math.max(10, Math.min(MAXBARS, Math.floor((h - T - B - gap * (nvis - 1)) / 2.2 / Math.max(nvis, 1))));
  r.dgms.forEach((g, k) => { if (!S.hidden.has(k) && g.length) groups.push({ k, n: Math.min(g.length, per) }); });
  const total = groups.reduce((a, g) => a + g.n, 0);
  const rowH = Math.max(1.6, Math.min(12, (h - T - B - gap * (groups.length - 1)) / Math.max(total, 1)));
  c.strokeStyle = rule; c.fillStyle = ink2; c.lineWidth = 1;
  for (const t of ticks(0, mx)) { c.beginPath(); c.moveTo(X(t), T); c.lineTo(X(t), h - B); c.stroke(); c.textAlign = "center"; c.fillText(fmt(t), X(t), h - B + 16); }
  c.fillText("스케일", (L + w - R) / 2, h - 6);
  mainHit = [];
  let y = T;
  let cut = false;
  for (const { k, n } of groups) {
    const g = r.dgms[k], col = dimColor(k), th = Math.max(1.2, Math.min(rowH - 1, 6));
    if (g.length > n) cut = true;
    c.fillStyle = ink2; c.textAlign = "right"; c.fillText("H" + k, L - 10, y + Math.min(n * rowH, 14));
    for (let i = 0; i < n; i++) {
      const [b, d] = g[i], x1 = X(b), x2 = d === null ? w - R + 8 : Math.max(X(d), x1 + 1.5), yy = y + i * rowH + rowH / 2;
      const sig = !r.sig || r.sig.significant[k][i];
      c.fillStyle = rgba(col, sig ? 0.95 : 0.35);
      c.fillRect(x1, yy - th / 2, x2 - x1, th);
      if (d === null) { c.beginPath(); c.moveTo(x2, yy - th / 2 - 2); c.lineTo(x2 + 6, yy); c.lineTo(x2, yy + th / 2 + 2); c.fill(); }
      mainHit.push({ k, i, x: x1, x2, y: yy });
    }
    y += n * rowH + gap;
  }
  markSel(c, mainHit);
  $("#mainCap").textContent = (cut ? `차수마다 긴 막대 ${per}개까지만 그립니다 (전체는 막대 표와 CSV에). ` : "") + (r.sig ? "흐린 막대는 표본 잡음과 구분되지 않습니다. " : "") + "막대를 누르면 그 특징의 대표를 데이터 위에 그립니다.";
}
function hitMain(ev) {
  const cv = $("#cvMain"), b = cv.getBoundingClientRect(), x = ev.clientX - b.left, y = ev.clientY - b.top;
  let best = null, bd = 1e9;
  for (const p of mainHit) {
    let d;
    if (p.x2 !== undefined) d = (x >= p.x - 3 && x <= p.x2 + 3) ? Math.abs(y - p.y) : 1e9;
    else d = Math.hypot(x - p.x, y - p.y);
    if (d < bd) { bd = d; best = p; }
  }
  return bd <= (best && best.x2 !== undefined ? 7 : 12) ? best : null;
}
function barText(k, i) {
  const r = res(), [b, d] = r.dgms[k][i];
  let t = `H${k}  #${i + 1}\nbirth ${fmt(b)}\ndeath ${fmt(d)}\npersistence ${d === null ? "∞" : fmt(d - b)}`;
  if (r.sig) t += r.sig.significant[k][i] ? "\n유의" : "\n잡음과 구분 안 됨";
  return t;
}
$("#cvMain").addEventListener("mousemove", (ev) => {
  const p = hitMain(ev), old = S.hover;
  S.hover = p ? { k: p.k, i: p.i } : null;
  $("#cvMain").style.cursor = p ? "pointer" : "default";
  if ((old && old.k) !== (S.hover && S.hover.k) || (old && old.i) !== (S.hover && S.hover.i)) drawMain();
  p ? showTip(ev, barText(p.k, p.i)) : hideTip();
});
$("#cvMain").addEventListener("mouseleave", () => { S.hover = null; hideTip(); drawMain(); });
$("#cvMain").addEventListener("click", (ev) => { const p = hitMain(ev); if (p) pick(p.k, p.i); });

async function pick(k, i) {
  S.sel = { k, i }; S.cycle = null;
  drawMain(); renderTable(); drawData();
  const cap = $("#dataCap"), r = res(), [b, d] = r.dgms[k][i];
  const head = `H${k} #${i + 1} (birth ${fmt(b)}, death ${fmt(d)})`;
  cap.textContent = `${head}: 대표를 구하는 중…`;
  try {
    const id = S.cur, cy = await api(`/api/cycle?id=${id}&dim=${k}&bar=${i}`);
    if (S.cur !== id || !S.sel || S.sel.k !== k || S.sel.i !== i) return;
    S.cycle = cy;
    const desc = !cy.kind ? "" : k === 0 ? "" : k === 1 ? `변 ${cy.edges.length}개, 길이 ${fmt(cy.length)}의 ${cy.kind === "loop" ? "닫힌 길" : "사이클"}. `
      : `${k === 2 ? "삼각형" : k + "차원 단체"} ${num(cy.simplices.length)}개로 된 ${k}차원 사이클 (꼭짓점 ${num(cy.vertices.length)}개). `;
    cap.textContent = `${head}: ${desc}${cy.note}`;
  } catch (e) { cap.textContent = `${head}: ${e.message}`; }
  drawData();
}

// ---------- data view
function project(r) {
  const P = r.view.xyz, d = r.view.dims;
  const cy = Math.cos(S.rot.yaw), sy = Math.sin(S.rot.yaw), cp = Math.cos(S.rot.pitch), sp = Math.sin(S.rot.pitch);
  if (!r.view._c) {
    const c0 = [0, 0, 0]; let rad = 0;
    for (const p of P) for (let j = 0; j < d; j++) c0[j] += p[j] / P.length;
    for (const p of P) { let s = 0; for (let j = 0; j < d; j++) s += (p[j] - c0[j]) ** 2; rad = Math.max(rad, Math.sqrt(s)); }
    r.view._c = c0; r.view._r = rad || 1;
  }
  const c0 = r.view._c;
  return P.map((p) => {
    const x = p[0] - c0[0], y = p[1] - c0[1], z = d > 2 ? p[2] - c0[2] : 0;
    if (d < 3) return [x, y, 0];
    const x1 = cy * x + sy * z, z1 = -sy * x + cy * z;
    return [x1, cp * y - sp * z1, sp * y + cp * z1];
  });
}
function drawData() {
  const r = res();
  if (!r) return;
  const cv = $("#cvData"), { c, w, h } = setup(cv);
  const ink2 = css("--ink2");
  $("#viewHint").textContent = r.view.dims === 3 ? "끌어서 돌리기" : "";
  if (!r.view.xyz) {
    c.fillStyle = ink2; c.textAlign = "center";
    c.fillText("이 데이터는 좌표가 없고 펼쳐 그리기에는 너무 큽니다 (3000점 초과).", w / 2, h / 2);
    drawSeries(r); return;
  }
  const Q = project(r), sc = (Math.min(w, h) / 2 - 16) / r.view._r;
  const X = (q) => w / 2 + q[0] * sc, Y = (q) => h / 2 - q[1] * sc;
  const n = Q.length, ps = n > 8000 ? 1.5 : n > 1500 ? 2.2 : 3;
  if (r.graph_edges) {
    c.strokeStyle = css("--rule"); c.lineWidth = 1; c.beginPath();
    for (const [a, b] of r.graph_edges) { c.moveTo(X(Q[a]), Y(Q[a])); c.lineTo(X(Q[b]), Y(Q[b])); }
    c.stroke();
  }
  c.fillStyle = rgba(css("--ink"), n > 3000 ? 0.35 : 0.5);
  for (const q of Q) c.fillRect(X(q) - ps / 2, Y(q) - ps / 2, ps, ps);
  const cy = S.cycle;
  if (cy && cy.kind) {
    const k = cy.dim || 0, col = dimColor(k), vs = cycVerts(cy);
    c.lineJoin = "round"; c.lineCap = "round";
    if (k === 2) {
      c.fillStyle = rgba(col, 0.22);
      for (const [a, b, d] of cy.simplices) { c.beginPath(); c.moveTo(X(Q[a]), Y(Q[a])); c.lineTo(X(Q[b]), Y(Q[b])); c.lineTo(X(Q[d]), Y(Q[d])); c.closePath(); c.fill(); }
    }
    const path = () => { c.beginPath(); for (const [a, b] of cy.edges) { c.moveTo(X(Q[a]), Y(Q[a])); c.lineTo(X(Q[b]), Y(Q[b])); } c.stroke(); };
    if (k <= 1) { c.strokeStyle = css("--surface"); c.lineWidth = 5; path(); }
    c.strokeStyle = k <= 1 ? col : rgba(col, 0.75); c.lineWidth = k <= 1 ? 2.5 : 1; path();
    c.fillStyle = col;
    const pr = k === 0 ? (vs.length > 400 ? 2 : 3.2) : k === 1 ? 3 : 1.8;
    for (const v of vs) { c.beginPath(); c.arc(X(Q[v]), Y(Q[v]), pr, 0, 6.2832); c.fill(); }
    if (k === 0) for (const v of cy.edges.flat()) { c.strokeStyle = col; c.lineWidth = 1.5; c.beginPath(); c.arc(X(Q[v]), Y(Q[v]), 6, 0, 6.2832); c.stroke(); }
  }
  if (r.view.note) { c.fillStyle = ink2; c.textAlign = "left"; c.fillText(r.view.note, 8, h - 8); }
  drawSeries(r);
}
function cycVerts(cy) { return cy.vertices && cy.vertices.length ? cy.vertices : [...new Set(cy.edges.flat())]; }
function drawSeries(r) {
  const cv = $("#cvSeries");
  cv.hidden = !r.series;
  if (!r.series) return;
  const { c, w, h } = setup(cv), s = r.series, n = s.length;
  let lo = Infinity, hi = -Infinity;
  for (const v of s) if (v !== null) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const X = (i) => 4 + (i / (n - 1)) * (w - 8), Y = (v) => h - 6 - ((v - lo) / (hi - lo || 1)) * (h - 12);
  c.strokeStyle = rgba(css("--ink"), 0.7); c.lineWidth = 1; c.beginPath();
  s.forEach((v, i) => { if (v !== null) i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v)); });
  c.stroke();
  if (S.cycle && S.cycle.kind && r.index) {
    c.fillStyle = dimColor(S.cycle.dim || 0);
    const step = r.series_step || 1;
    for (const v of cycVerts(S.cycle)) {
      const i = Math.min(n - 1, Math.round(r.index[v] / step));
      if (s[i] !== null) { c.beginPath(); c.arc(X(i), Y(s[i]), 2.5, 0, 6.2832); c.fill(); }
    }
  }
}
(function dragRotate() {
  const cv = $("#cvData");
  let last = null;
  cv.addEventListener("pointerdown", (e) => { last = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); cv.style.cursor = "grabbing"; });
  cv.addEventListener("pointermove", (e) => {
    if (!last || !res() || res().view.dims !== 3) return;
    S.rot.yaw += (e.clientX - last[0]) * 0.01; S.rot.pitch = Math.max(-1.55, Math.min(1.55, S.rot.pitch + (e.clientY - last[1]) * 0.01));
    last = [e.clientX, e.clientY]; drawData();
  });
  const up = () => { last = null; cv.style.cursor = "grab"; };
  cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);
})();

// ---------- betti curves (차수마다 한 줄: 세로 눈금이 서로 다름)
let bettiGeom = null;
function bettiAt(g, t) { let n = 0; for (const [b, d] of g) if (b <= t && (d === null || t < d)) n++; return n; }
function drawBetti() {
  const r = res();
  if (!r) return;
  const { c, w, h } = setup($("#cvBetti"));
  const dims = r.dgms.map((_, k) => k).filter((k) => !S.hidden.has(k));
  const L = 52, R = 14, T = 8, B = 30, mx = r.cap, N = 240, ink2 = css("--ink2"), rule = css("--rule");
  const X = (v) => L + (v / mx) * (w - L - R);
  if (!r._betti) r._betti = r.dgms.map((g) => { const a = new Array(N + 1); for (let i = 0; i <= N; i++) a[i] = bettiAt(g, (mx * i) / N); return a; });
  const ph = (h - T - B) / Math.max(dims.length, 1);
  c.strokeStyle = rule; c.fillStyle = ink2; c.lineWidth = 1;
  for (const t of ticks(0, mx)) { c.beginPath(); c.moveTo(X(t), T); c.lineTo(X(t), h - B); c.stroke(); c.textAlign = "center"; c.fillText(fmt(t), X(t), h - B + 16); }
  dims.forEach((k, j) => {
    const a = r._betti[k], top = T + j * ph + 6, bot = T + (j + 1) * ph - 4, m = Math.max(1, ...a);
    const Y = (v) => bot - (v / m) * (bot - top);
    c.strokeStyle = rule; c.beginPath(); c.moveTo(L, bot); c.lineTo(w - R, bot); c.stroke();
    c.fillStyle = ink2; c.textAlign = "right"; c.fillText(num(m), L - 7, top + 8); c.fillText("0", L - 7, bot);
    c.textAlign = "right"; c.fillText("β" + "₀₁₂₃₄₅₆₇₈"[Math.min(k, 8)], w - R - 4, top + 8);
    c.strokeStyle = dimColor(k); c.lineWidth = 2; c.beginPath();
    for (let i = 0; i <= N; i++) { const x = X((mx * i) / N), y = Y(a[i]); if (i) { c.lineTo(x, Y(a[i - 1])); c.lineTo(x, y); } else c.moveTo(x, y); }
    c.stroke(); c.lineWidth = 1;
  });
  bettiGeom = { L, R, w, mx, N, dims, T, B, h };
}
$("#cvBetti").addEventListener("mousemove", (ev) => {
  const r = res(), g = bettiGeom;
  if (!r || !g) return;
  const b = ev.target.getBoundingClientRect(), x = ev.clientX - b.left;
  if (x < g.L || x > g.w - g.R) { hideTip(); drawBetti(); return; }
  const t = ((x - g.L) / (g.w - g.L - g.R)) * g.mx, i = Math.round((t / g.mx) * g.N);
  drawBetti();
  const c = ev.target.getContext("2d");
  c.strokeStyle = css("--ink2"); c.beginPath(); c.moveTo(x, g.T); c.lineTo(x, g.h - g.B); c.stroke();
  showTip(ev, `스케일 ${fmt(t)}\n` + g.dims.map((k) => `β${k} = ${num(r._betti[k][i])}`).join("\n"));
});
$("#cvBetti").addEventListener("mouseleave", () => { hideTip(); drawBetti(); });

// ---------- table
function renderTable() {
  const r = res();
  if (!r) return;
  const k = +$("#tblDim").value || 0, g = r.dgms[k] || [], tb = $("#bars tbody"), lim = 200;
  tb.innerHTML = "";
  g.slice(0, lim).forEach(([b, d], i) => {
    const tr = document.createElement("tr");
    tr.setAttribute("aria-selected", !!(S.sel && S.sel.k === k && S.sel.i === i));
    tr.innerHTML = `<td>${i + 1}</td><td>${fmt(b)}</td><td>${fmt(d)}</td><td>${d === null ? "∞" : fmt(d - b)}</td><td>${r.sig ? (r.sig.significant[k][i] ? "예" : "–") : ""}</td>`;
    tr.onclick = () => pick(k, i);
    tb.append(tr);
  });
  $("#tblCap").textContent = `H${k} 막대 ${num(g.length)}개` + (g.length > lim ? ` 중 긴 것 ${lim}개. 전체는 다이어그램 CSV로 받을 수 있습니다.` : ". persistence가 긴 순서입니다.");
}

// ---------- significance
function renderSig() {
  const d = S.data[S.cur];
  if (!d || !d.result) return;
  const running = d.sig_status === "running", r = d.result;
  $("#sigRun").disabled = running || d.status === "running" || d.st_status === "running";
  $("#sigCancel").hidden = !running;
  $("#sigState").textContent = running ? `다시 뽑아 계산하는 중… ${d.progress ? `${d.progress[0]} / ${d.progress[1]}` : ""}` : d.sig_error ? "⚠ " + d.sig_error : "";
  const out = $("#sigOut");
  if (!r.sig) { out.innerHTML = ""; return; }
  out.innerHTML = `<table><thead><tr><th>차수</th><th>기준 길이 2c</th><th>유의한 막대</th><th>전체</th></tr></thead><tbody>` +
    r.dgms.map((g, k) => `<tr style="cursor:default"><td>H${k}</td><td>${fmt(2 * r.sig.c[k])}</td><td>${num(r.sig.significant[k].reduce((a, b) => a + b, 0))}</td><td>${num(g.length)}</td></tr>`).join("") +
    `</tbody></table><p class="cap">반복 ${r.sig.B}회, α = ${r.sig.alpha}. persistence가 2c보다 긴 막대를 유의하다고 표시했습니다.</p>`;
}

// ---------- structure: 곱, cup-length, Steenrod, Massey, 국소 호몰로지, 방향성
const TOOLS = [
  { key: "cup", name: "cup 곱", desc: "H¹ 고리 둘을 곱해 H² 빈 공간이 생기는지 봅니다. 토러스는 생기고, 고리 둘 달린 구면(S² ∨ S¹ ∨ S¹)은 베티 수가 같아도 안 생깁니다.",
    opts: [["min_persistence", "최소 지속", 0, "이보다 긴 H¹ 막대끼리만 곱합니다 (0: 전부, 정확)"]] },
  { key: "cuplength", name: "cup-length", desc: "곱을 몇 번까지 이어 붙여도 0이 아닌지를 스케일 구간마다 잽니다. 토러스 2, 3차원 토러스 3, SO(3)는 스케일에 따라 1, 2, 3.",
    opts: [["maxdeg", "최고 차수", 3, "곱이 떨어질 가장 높은 차수"], ["threshold", "스케일 상한", "", "비우면 PH와 같음"]] },
  { key: "steenrod", name: "Steenrod Sqᵏ", desc: "Sq¹: H¹→H²가 0이 아니면 방향을 줄 수 없는 곡면(클라인 병, 사영평면)입니다. 베티 수로는 토러스와 클라인 병을 못 가립니다.",
    opts: [["k", "k", 1, "Sqᵏ"], ["n", "n (Hⁿ에서)", 1, "Hⁿ → Hⁿ⁺ᵏ"], ["threshold", "스케일 상한", "", "비우면 PH와 같음. n+k ≥ 3이면 낮춰야 할 수 있음"]] },
  { key: "massey", name: "삼중 Massey 곱", desc: "고리 셋이 둘씩은 곱이 0인데 셋이 함께 얽힌 경우를 찾습니다 (보로메오 고리 꼴). cup 곱이 못 보는 구조입니다.",
    opts: [["min_persistence", "최소 지속", 0, "이보다 긴 H¹ 막대만 씁니다"], ["threshold", "스케일 상한", "", "비우면 PH와 같음"], ["max_alive", "동시 H¹ 상한", 14, "한 스케일에 살아 있는 H¹ 막대가 이보다 많으면 멈춥니다"]] },
  { key: "torsion", name: "비틀림 · 교집합", desc: "정수 호몰로지의 비틀림을 모든 소수에서 추적합니다. p를 입력하면 L만큼 전의 비틀림과 ℓ만큼 전의 p로 소멸하는 원소들이 현재 어디서 만나는지 막대로 보여줍니다.",
    opts: [["maxdim", "최고 차수", "", "비우면 PH와 같음"], ["threshold", "스케일 상한", "", "비우면 PH와 같음"],
           ["prime", "교집합 소수 p", "", "비우면 정수 비틀림만 계산. 교집합 X와 Y 예제는 5를 사용합니다."],
           ["long_lag", "긴 지연 L", 2, "스케일 단위, L ≥ ℓ"], ["short_lag", "짧은 지연 ℓ", 1, "스케일 단위, ℓ ≥ 0"]] },
  { key: "rational", name: "유리수 호몰로지", desc: "H₁부터 유리수 계수 바코드를 계산합니다. 스펙트럼 조건은 종료 반경만 정하며 정수 비틀림에는 적용하지 않습니다.",
    opts: [["maxdim", "최고 차수", "", "1–6, 비우면 PH와 같음"], ["rule", "종료 조건", "lew", "ABM과 Lew는 꼭짓점 1,200개 이하에서만 시도합니다."]] },
  { key: "local", name: "국소 호몰로지", desc: "점마다 둘레가 몇 차원 다양체처럼 생겼는지 봅니다. 갈라지는 곳, 두 판이 엇갈리는 곳(특이점), 경계를 찾습니다.", needs: "geom",
    opts: [["r", "반지름 r", "", "비우면 자동 제안값"], ["eps", "스케일 eps", "", "비우면 r"], ["window", "창 (0–1)", 0.5, "창 [window·eps, eps] 내내 사는 막대만 셉니다"], ["centers", "중심점 수", "", "비우면 2000점 이하는 전부, 아니면 1000개"]] },
  { key: "orientation", name: "방향성 (w1)", desc: "점구름이 곡면 같은 다양체일 때, 접틀을 따라 돌다 방향이 뒤집히는 고리를 찾습니다 (뫼비우스 띠, 클라인 병). 특이점이 섞이면 판정하지 않습니다.", needs: "points",
    opts: [["d", "내재 차원 d", "", "비우면 국소 PCA로 추정"], ["gamma", "γ (접공간 가중)", 0, "0보다 크면 접공간이 많이 다른 점끼리 늦게 잇습니다"], ["threshold", "스케일 상한", "", "비우면 H1이 다 죽는 스케일까지"]] },
];
const sup = (n) => String(n).split("").map((ch) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+ch] || ch).join("");
const sub = (n) => String(n).split("").map((ch) => "₀₁₂₃₄₅₆₇₈₉"[+ch] || ch).join("");
const zq = (q) => "Z/" + (q.length > 14 ? `${q.slice(0, 5)}…(${q.length}자리)` : q);
// into: 직합 성분이기를 그친 뒤 다른 류의 몇 배로 남는지 [정말 사라지는 때, 배수, 그 류의 위수]
const torInto = (into) => (into[1] === null ? "다른 류의 배수" : `${zq(into[2])}의 ${into[1].length > 14 ? "배수" : into[1] + "배"}`);
const torName = (steps, into) => steps.map((s) => zq(s[0])).concat(into ? [torInto(into)] : []).join(" → ");
const TYPE_NAME = { "0": "고립점", "1": "곡선", "2": "곡면", "3": "3차원", boundary: "경계", singular: "특이점" };
const typeName = (k) => TYPE_NAME[k] || `${k}차원`;
const typeColor = (k) => (k === "singular" ? css("--bad") : k === "boundary" ? css("--h4") : dimColor(+k || 0));
S.stTool = "cup"; S.stOpts = {};
let stHit = [];

function toolOk(t) {
  const d = cur(), r = res();
  if (!d || !r) return false;
  const flag = d.kind === "graph" && r.used && r.used.graph_mode === "flag";
  if (t.needs === "points") return d.kind === "points" || d.kind === "timeseries";
  if (t.needs === "geom") return !flag;
  return true;
}
function stVerdict(t, x) {
  if (!x) return "";
  const n = x.bars ? x.bars.length : 0, top = n ? ` · 가장 긴 막대 [${fmt(x.bars[0][0])}, ${fmt(x.bars[0][1])})` : "";
  switch (t) {
    case "cup": return n ? `0이 아닌 곱 막대 ${n}개${top}` : "곱이 모두 0 (H¹ 고리 둘이 면을 만들지 않음)";
    case "cuplength": return `최대 cup-length ${x.max}`;
    case "steenrod": return n ? `Sq${sup(x.k)}: H${sup(x.n)}→H${sup(x.n + x.k)} 막대 ${n}개${top}` : `Sq${sup(x.k)}: H${sup(x.n)}→H${sup(x.n + x.k)} = 0`;
    case "massey": return n ? `Massey 곱 막대 ${n}개${top}` : "삼중 Massey 곱 없음";
    case "rational": return `H₁–H${sub(x.maxdim)}(ℚ) · 막대 ${num(x.dims.reduce((s, d) => s + d.count, 0))}개`;
    case "torsion": {
      const have = x.dims.filter((d) => d.count);
      const part = (x.overlap ? ` · 교집합 ${num(x.dims.reduce((n, d) => n + d.noverlap, 0))}개` : "") +
        (x.reached !== null ? ` (스케일 ${fmt(x.reached)}까지만 계산)` : "");
      if (!have.length) return (x.free ? `모든 소수에서 비틀림 없음 (H${sub(1)}${x.maxdim > 1 ? "–H" + sub(x.maxdim) : ""})` :
        x.dims.some((d) => d.relative.length) ? "군의 비틀림 없음, 상대군에 비틀림 있음" : "관측한 범위에서 군의 비틀림 없음") + part;
      return have.map((d) => {
        const qs = [...new Set(d.classes.map((c) => torName(c[2], c[3])))];
        return `H${sub(d.dim)}: ${qs.slice(0, 5).join(", ")}${qs.length > 5 ? " …" : ""}`;
      }).join(" · ") + part;
    }
    case "local": return Object.entries(x.counts).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${typeName(k)} ${num(v)}`).join(" · ") + ` (r = ${fmt(x.r)})`;
    case "orientation": return x.w1 ? `w1 ≠ 0: 스케일 ${fmt(x.w1[0])}부터 방향을 줄 수 없음` : x.orientable ? `w1 = 0: 스케일 ${fmt(x.valid_until === null ? x.checked_until : x.valid_until)}까지 방향을 줄 수 있음` : "판정 못 함 (특이점이 섞였거나 차원이 틀렸을 수 있음)";
    default: return "";
  }
}
function renderStruct() {
  const d = S.data[S.cur], r = res();
  if (!d || !r) return;
  const st = r.structure || {}, running = d.st_status === "running";
  const box = $("#stTools");
  box.innerHTML = "";
  for (const t of TOOLS) {
    const b = document.createElement("button"), ok = toolOk(t);
    b.setAttribute("role", "radio"); b.setAttribute("aria-checked", t.key === S.stTool);
    b.disabled = !ok;
    b.innerHTML = `<span class="nm"></span><span class="ds"></span>${st[t.key] ? `<span class="done">✓ ${stVerdict(t.key, st[t.key])}</span>` : ""}`;
    $(".nm", b).textContent = t.name;
    $(".ds", b).textContent = ok ? t.desc : t.desc + (t.needs === "points" ? " (점 좌표가 있는 데이터에서만)" : " (flag 그래프에서는 못 씀)");
    b.onclick = () => { S.stTool = t.key; renderStruct(); };
    box.append(b);
  }
  const t = TOOLS.find((x) => x.key === S.stTool), o = (S.stOpts[t.key] = S.stOpts[t.key] || {});
  const opts = $("#stOpts");
  if (opts.dataset.tool !== t.key) {   // 계산 중 새로 그릴 때 입력하던 칸을 지우지 않도록, 도구가 바뀔 때만 다시 만듭니다
  opts.dataset.tool = t.key;
  opts.innerHTML = "";
  for (const [name, label, def, title] of t.opts) {
    const l = document.createElement("label");
    l.className = "field sm";
    l.innerHTML = name === "rule" ? `<span></span><select>
      <option value="lew">Lew</option><option value="abm">ABM</option><option value="best">여러 조건 비교</option>
      <option value="none">끄기</option></select>` : `<span></span><input type="number" step="any">`;
    $("span", l).textContent = label;
    const inp = $("input,select", l);
    inp.value = o[name] !== undefined ? o[name] : def;
    inp.placeholder = name === "prime" ? "끄기" : def === "" ? "자동" : "";
    if (title) inp.title = title;
    inp.oninput = () => { o[name] = inp.value; };
    opts.append(l);
  }
  }
  $("#stRun").disabled = running || d.status === "running" || d.sig_status === "running" || !toolOk(t);
  $("#stCancel").hidden = !running;
  const busy = running ? (TOOLS.find((x) => x.key === d.st_tool) || {}).name : null;
  $("#stState").textContent = running ? `${busy} 계산 중… ${Math.round(d.elapsed || 0)}초` : d.st_error ? "⚠ " + d.st_error : "";
  drawStruct();
  const sum = $("#stSummary"), done = TOOLS.filter((x) => st[x.key]);
  sum.innerHTML = done.length ? `<table><thead><tr><th>도구</th><th>결과</th><th>시간</th></tr></thead><tbody>${done.map((x) =>
    `<tr data-k="${x.key}"><td>${x.name}</td><td>${stVerdict(x.key, st[x.key])}</td><td>${fmt(st[x.key].t)}초</td></tr>`).join("")}</tbody></table>`
    : `<p class="hint">아직 계산한 도구가 없습니다. 위에서 도구를 고르고 계산을 누르세요.</p>`;
  for (const tr of $$("tr[data-k]", sum)) tr.onclick = () => { S.stTool = tr.dataset.k; renderStruct(); };
}
function drawStruct() {
  const r = res(), x = (r.structure || {})[S.stTool], t = TOOLS.find((q) => q.key === S.stTool);
  $("#stTitle").textContent = t.name;
  $("#stMeta").textContent = x ? `${fmt(x.t)}초` + (x.kept !== undefined ? ` · 변 ${num(x.edges)} → ${num(x.kept)}` : "") + stopText(x.early_stop, x.kept) : "";
  const side = $("#cvStructSide"), table = $("#stTable");
  side.hidden = false; table.hidden = true; $("#stHint").textContent = ""; $("#stCap2").textContent = "";
  stHit = [];
  if (!x) {
    const { c, w, h } = setup($("#cvStruct"));
    c.fillStyle = css("--ink2"); c.textAlign = "center"; c.fillText("아직 계산하지 않았습니다.", w / 2, h / 2);
    setup(side); $("#stCap").textContent = t.desc; $("#stTitle2").textContent = "자세히";
    return;
  }
  const mx = x.threshold || r.cap, faint = (k) => ({ label: "H" + sup(k), bars: r.dgms[k] || [], col: dimColor(k), faint: true, missing: k >= r.dgms.length });
  if (S.stTool === "cup") {
    drawGroups($("#cvStruct"), [faint(2), { label: "H¹∪H¹", bars: x.bars, col: dimColor(2) }], mx);
    $("#stCap").textContent = "흐린 막대는 H²(빈 공간), 진한 막대는 그 가운데 H¹ 고리 둘의 곱으로 생기는 부분입니다. 진한 막대가 있는 스케일에서는 고리 둘이 면을 이룹니다 (토러스형).";
    barTable(x, (s) => `${s[0][0] === s[1][0] && s[0][1] === s[1][1] ? "a ∪ a" : "a ∪ b"}: [${fmt(s[0][0])}, ${fmt(s[0][1])}) × [${fmt(s[1][0])}, ${fmt(s[1][1])})`, "곱하는 두 H¹ 막대");
  } else if (S.stTool === "steenrod") {
    const N = x.n + x.k;
    drawGroups($("#cvStruct"), [faint(N), { label: `Sq${sup(x.k)}`, bars: x.bars, col: dimColor(N) }], mx);
    $("#stCap").textContent = `흐린 막대는 H${sup(N)}, 진한 막대는 Sq${sup(x.k)}: H${sup(x.n)} → H${sup(N)}의 상입니다.` + (x.k === 1 && x.n === 1 ? " 곡면에서 Sq¹ ≠ 0이면 방향을 줄 수 없습니다 (Wu 공식: Sq¹ = w1과의 곱)." : "")
      + (N >= r.dgms.length ? ` PH를 최고 차수 ${N} 이상으로 계산하면 H${sup(N)} 막대도 함께 보입니다.` : "");
    barTable(x, (s) => `H${sup(x.n)} 막대 [${fmt(s[0][0])}, ${fmt(s[0][1])})`, "Sq를 취한 막대");
  } else if (S.stTool === "massey") {
    drawGroups($("#cvStruct"), [faint(2), { label: "cup", bars: x.cup, col: dimColor(2), faint: true }, { label: "⟨a,b,c⟩", bars: x.bars, col: dimColor(2) }], mx);
    $("#stCap").textContent = `흐린 막대는 H²와 cup 곱의 상, 진한 막대는 cup 곱으로 설명되지 않는 H² 부분 가운데 삼중 Massey 곱이 만드는 것입니다 (H¹ 막대 ${x.h1}개 사용).`;
    barTable(x, null, null);
  } else if (S.stTool === "cuplength") {
    const groups = [];
    for (const im of [...x.images].sort((a, b) => a.N - b.N || a.k - b.k)) groups.push({ label: `I${sup(im.k)}H${sup(im.N)}`, bars: im.bars, col: dimColor(im.N), faint: im.k === 1 });
    drawGroups($("#cvStruct"), groups.filter((g) => g.bars.length || !g.faint), mx);
    $("#stCap").textContent = "Iᵏ Hᴺ는 Hᴺ 가운데 곱 k개로 만들어지는 부분입니다 (I¹은 Hᴺ 자체, 흐리게). 가장 큰 k가 cup-length입니다.";
    drawClMap(x);
  } else if (S.stTool === "rational") {
    const groups = x.dims.flatMap((d) => [{ ...faint(d.dim), label: `H${sub(d.dim)}(F₂)` }, { label: `H${sub(d.dim)}(ℚ)`, bars: d.bars, col: dimColor(d.dim) }]);
    drawGroups($("#cvStruct"), groups, mx);
    $("#stCap").textContent = "흐린 막대는 기존 F₂ 계산, 진한 막대는 유리수 계수의 결과입니다. " +
      (x.early_stop.radius == null ? "조기 종료를 적용하지 않았습니다." : `종료 반경 전에 단체 ${num(x.simplices)}개를 처리했습니다.`);
    table.hidden = false;
    side.hidden = true;
    $("#stTitle2").textContent = "유리수 바코드";
    table.innerHTML = fieldTable(x.dims, "bars", "count");
    fieldExport(x, "bars", "count");
  } else if (S.stTool === "torsion") {
    const groups = [];
    for (const d of x.dims) {
      groups.push({ label: `H${sub(d.dim)}`, bars: r.dgms[d.dim] || [], col: dimColor(d.dim), faint: true, missing: d.dim >= r.dgms.length });
      if (d.classes.length) groups.push({ label: "비틀림", bars: d.classes.map(([a, b, st, into]) => [a, into ? into[0] : b, st, into, b]), col: dimColor(d.dim) });
      if (d.overlap?.length) groups.push({ label: `교집합 H${sub(d.dim)}`, bars: d.overlap, col: css("--ink") });
    }
    drawGroups($("#cvStruct"), groups, mx);
    const rel = x.dims.filter((d) => d.relative.length), uns = x.dims.reduce((s, d) => s + d.unsure.length, 0);
    $("#stCap").textContent = (x.free ? "비틀림이 전혀 없습니다. 모든 소수에 대한 증명이므로, 이 바코드는 어떤 체로 계산해도 같습니다."
      : "흐린 막대는 F2 바코드, 진한 막대 하나는 정수 호몰로지의 비틀림 류 하나입니다. Z/9 → Z/3처럼 위수가 줄면 막대가 그 스케일부터 옅어지고, 다른 류의 배수로 들어가면 정말 사라질 때까지 가는 선으로 이어집니다.")
      + (rel.length ? ` 계수 체에 따라 바코드가 달라질 수 있는 구간: ${rel.map((d) => `H${sub(d.dim)} ` + d.relative.slice(0, 3).map(([a, b]) => `[${fmt(a)}, ${fmt(b)})`).join(", ") + (d.relative.length > 3 ? " …" : "")).join("; ")}.` : "")
      + (uns ? ` 수가 너무 커서 그런지 가리지 못한 곳이 ${uns}군데 있습니다.` : "")
      + (x.reached !== null ? ` 수가 너무 커져 계산량 한도에서 멈췄습니다: 스케일 ${fmt(x.reached)}까지만 압니다.` : "");
    torsionTable(x);
    if (x.overlap) {
      const o = x.overlap, total = x.dims.reduce((n, d) => n + d.noverlap, 0);
      $("#stCap").textContent += ` 교집합 p=${o.p}, L=${o.long_lag}, ℓ=${o.short_lag}에서 막대 ${num(total)}개가 나왔습니다. 중복된 구간도 각각 셉니다.`;
      $("#stTitle2").textContent = "교집합과 비틀림 류";
      table.insertAdjacentHTML("afterbegin", `<h3 style="padding:12px">교집합 · F${sub(o.p)}</h3>` +
        fieldTable(x.dims, "overlap", "noverlap") + '<h3 style="padding:12px">비틀림 류</h3>');
      fieldExport(x, "overlap", "noverlap");
    }
  } else if (S.stTool === "local") {
    drawCounts($("#cvStruct"), x);
    $("#stCap").textContent = `중심점 ${num(x.centers.length)}개의 판정입니다. 반지름 r = ${fmt(x.r)}, 창 [${fmt(x.window * x.eps)}, ${fmt(x.eps)}], 공 하나에 점 ${num(x.ball[0])}개(중앙값). 판정이 대부분 '경계'면 r이 표본 간격에 비해 작고, 대부분 '특이점'이면 너무 큽니다.`;
    drawStructData(x);
  } else if (S.stTool === "orientation") {
    drawOrientAxis($("#cvStruct"), x, r);
    $("#stCap").textContent = `내재 차원 d = ${x.dim}, 국소 평면성 ${fmt(x.quality)} (작을수록 좋음). w1 판정은 접틀 부호가 일관된(w가 코사이클인) 범위 안에서만 유효합니다.`;
    drawStructData(x);
  }
}
function drawGroups(cv, groups, mx) {
  const { c, w, h } = setup(cv);
  const L = 70, R = 18, T = 10, B = 34, gap = 12, ink2 = css("--ink2"), rule = css("--rule");
  const X = (v) => L + (Math.min(v, mx) / mx) * (w - L - R);
  c.strokeStyle = rule; c.fillStyle = ink2; c.lineWidth = 1;
  for (const t of ticks(0, mx)) { c.beginPath(); c.moveTo(X(t), T); c.lineTo(X(t), h - B); c.stroke(); c.textAlign = "center"; c.fillText(fmt(t), X(t), h - B + 16); }
  c.fillText("스케일", (L + w - R) / 2, h - 6);
  // 흐린 참고 막대(Hⁿ 전체)는 조금만, 진한 결과 막대는 넉넉히
  const per = Math.max(3, Math.floor((h - T - B - gap * (groups.length - 1)) / 2 / Math.max(groups.length, 1)));
  const rows = groups.map((g) => g.oneRow ? 1 : Math.max(1, Math.min(g.bars.length, g.faint ? Math.min(per, 10) : per)));
  const rowH = Math.max(1.6, Math.min(12, (h - T - B - gap * (groups.length - 1)) / Math.max(rows.reduce((a, b) => a + b, 0), 1)));
  let y = T, cut = false;
  groups.forEach((g, gi) => {
    const n = rows[gi], th = Math.max(1.2, Math.min(rowH - 1, 6));
    c.fillStyle = ink2; c.textAlign = "right"; c.fillText(g.label, L - 8, y + Math.min(n * rowH, 14));
    if (!g.bars.length) { c.textAlign = "left"; c.fillText(g.missing ? "PH에서 이 차수를 계산하지 않음" : "없음", L + 4, y + Math.min(n * rowH, 14)); }
    if (g.bars.length > n && !g.oneRow) cut = true;
    for (let i = 0; i < (g.oneRow ? g.bars.length : Math.min(n, g.bars.length)); i++) {
      const [b, d, st, into, b1] = g.bars[i], x1 = X(b), x2 = d === null ? w - R + 8 : Math.max(X(d), x1 + 1.5), yy = y + (g.oneRow ? 0 : i * rowH) + rowH / 2;
      c.fillStyle = rgba(g.col, g.faint ? 0.3 : 0.95);
      if (st) {                                        // 비틀림 류: 위수가 줄 때마다 옅어지고, 자리가 있으면 막대 옆에 위수를 적는다
        st.forEach(([, a, e], j) => {
          const s1 = X(a), s2 = e === null ? x2 : Math.max(X(e), s1 + 1.5);
          c.globalAlpha = Math.max(0.35, 1 - 0.4 * j); c.fillRect(s1, yy - th / 2, s2 - s1, th); c.globalAlpha = 1;
        });
        if (into) c.fillRect(X(b1), yy - 1, Math.max(x2 - X(b1), 1.5), 2);
        const tx = torName(st, into), tw = c.measureText(tx).width + 6;
        if (rowH >= 11) {
          const right = d !== null && x2 + tw < w - R;
          if (right || x1 - tw > L) { c.fillStyle = ink2; c.textAlign = right ? "left" : "right"; c.fillText(tx, right ? x2 + 6 : x1 - 6, yy + 4); c.fillStyle = rgba(g.col, 0.95); }
        }
      }
      else c.fillRect(x1, yy - th / 2, x2 - x1, th);
      if (d === null) { c.beginPath(); c.moveTo(x2, yy - th / 2 - 2); c.lineTo(x2 + 6, yy); c.lineTo(x2, yy + th / 2 + 2); c.fill(); }
      stHit.push({ x1, x2, y: yy, text: st ? st.map(([q, a, e]) => `${zq(q)}  [${fmt(a)}, ${fmt(e)})`).concat(into ? [`${torInto(into)}  [${fmt(b1)}, ${fmt(d)})`] : []).join("\n") : `${g.label} #${i + 1}\n[${fmt(b)}, ${fmt(d)})\npersistence ${d === null ? "∞" : fmt(d - b)}` });
    }
    y += n * rowH + gap;
  });
  if (cut) { c.fillStyle = ink2; c.textAlign = "right"; c.fillText("긴 막대만 그림", w - R, T + 10); }
}
function barTable(x, srcText, srcHead) {
  $("#cvStructSide").hidden = true;
  const tb = $("#stTable");
  tb.hidden = false;
  $("#stTitle2").textContent = "막대";
  const lim = 200, rows = x.bars.slice(0, lim);
  tb.innerHTML = rows.length ? `<table><thead><tr><th>#</th><th>birth</th><th>death</th><th>persistence</th>${srcHead ? `<th>${srcHead}</th>` : ""}</tr></thead><tbody>${rows.map(([b, d], i) =>
    `<tr style="cursor:default"><td>${i + 1}</td><td>${fmt(b)}</td><td>${fmt(d)}</td><td>${d === null ? "∞" : fmt(d - b)}</td>${srcHead ? `<td>${x.sources && x.sources[i] ? srcText(x.sources[i]) : ""}</td>` : ""}</tr>`).join("")}</tbody></table>`
    : `<p class="hint">막대가 없습니다.</p>`;
  $("#stCap2").textContent = x.bars.length > lim ? `막대 ${num(x.bars.length)}개 중 긴 것 ${lim}개.` : "";
}
function fieldExport(x, key, countKey) {
  const cap = $("#stCap2"), o = x.overlap;
  const total = x.dims.reduce((n, d) => n + d[countKey], 0);
  if (key === "overlap") cap.textContent = "교집합 표는 중복 구간을 별개로 표시합니다.";
  if (!total) return;
  if (x.dims.some((d) => d[key].length < d[countKey])) {
    cap.textContent += " 화면에는 차수별 최대 3,000개를 보냅니다. 전체 CSV는 명령줄로 저장하세요.";
    return;
  }
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = o ? "교집합 CSV" : "유리수 CSV";
  button.onclick = () => {
    const header = o ? "dim,p,long_lag,short_lag,birth,death" : "dim,birth,death,persistence";
    const rows = x.dims.flatMap((d) => d[key].map(([b, e]) => o
      ? [d.dim, o.p, o.long_lag, o.short_lag, b, e ?? "inf"]
      : [d.dim, b, e ?? "inf", e === null ? "inf" : e - b]));
    const file = new Blob([[header, ...rows.map((r) => r.join(",")), ""].join("\r\n")], {type:"text/csv;charset=utf-8"});
    const link = document.createElement("a");
    link.href = URL.createObjectURL(file);
    link.download = o ? "torsion_overlap.csv" : "rational.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };
  cap.append(" ", button);
}
function fieldTable(dims, key, countKey) {
  const rows = dims.flatMap((d) => d[key].map(([b, e]) => [d.dim, b, e]));
  const count = dims.reduce((n, d) => n + d[countKey], 0);
  if (!count) return '<p class="hint">이 조건에서 막대가 없습니다.</p>';
  const caption = count > 200 ? `<caption>전체 ${num(count)}개 중 200개 표시</caption>` : "";
  return `<table>${caption}<thead><tr><th>차수</th><th>시작</th><th>끝</th><th>길이</th></tr></thead><tbody>` +
    rows.slice(0, 200).map(([k, b, e]) => `<tr style="cursor:default"><td>H${sub(k)}</td><td>${fmt(b)}</td><td>${fmt(e)}</td><td>${e === null ? "∞" : fmt(e - b)}</td></tr>`).join("") +
    "</tbody></table>";
}
function torsionTable(x) {
  $("#cvStructSide").hidden = true;
  const tb = $("#stTable"), lim = 200, cl = x.dims.flatMap((d) => d.classes.map((v) => [d.dim, ...v])), rows = x.dims.flatMap((d) => d.intervals.map((v) => [d.dim, ...v]));
  const all = x.dims.reduce((s, d) => s + d.nclasses, 0), td = (v) => `<td>${v}</td>`, long = (g) => g.replace(/\d{15,}/g, (q) => `${q.slice(0, 5)}…(${q.length}자리)`);
  tb.hidden = false;
  $("#stTitle2").textContent = cl.length ? "비틀림 류" : "비틀림";
  tb.innerHTML = !cl.length ? `<p class="hint">${x.free ? "모든 소수에서 비틀림이 없습니다." : "정수 호몰로지 군에는 비틀림이 없습니다."}</p>`
    : `<table><thead><tr><th>차수</th><th>위수</th><th>birth</th><th>death</th><th>길이</th></tr></thead><tbody>${cl.slice(0, lim).map(([k, a, b0, st, into]) => [k, a, into ? into[0] : b0, st, into, b0]).map(([k, a, b, st, into, b0]) =>
      `<tr style="cursor:default">${td("H" + sub(k))}${td(st.map(([q, s], j) => zq(q) + (j ? ` (${fmt(s)}부터)` : "")).concat(into ? [`${torInto(into)} (${fmt(b0)}부터)`] : []).join("<br>→ "))}${td(fmt(a))}${td(fmt(b))}${td(b === null ? "∞" : fmt(b - a))}</tr>`).join("")}</tbody></table>
      <h3 style="padding:16px 12px 8px">스케일마다의 군</h3><table><thead><tr><th>차수</th><th>시작</th><th>끝</th><th>비틀림</th></tr></thead><tbody>${rows.slice(0, lim).map(([k, a, b, g]) =>
      `<tr style="cursor:default">${td("H" + sub(k))}${td(fmt(a))}${td(fmt(b))}${td(long(g))}</tr>`).join("")}</tbody></table>`;
  $("#stCap2").textContent = (all > lim ? `류 ${num(all)}개 중 긴 것 ${lim}개. ` : "") + (rows.length ? "여기 없는 스케일에서는 비틀림이 없습니다" + (x.reached !== null ? " (계산한 범위 안에서)." : ".") : "");
}
function drawClMap(x) {
  $("#stTitle2").textContent = "구간마다 cup-length";
  const cv = $("#cvStructSide"), { c, w, h } = setup(cv);
  if (!x.cl) { c.fillStyle = css("--ink2"); c.textAlign = "center"; c.fillText("격자가 너무 커서 표를 만들지 않았습니다.", w / 2, h / 2); return; }
  const g = x.grid, m = g.length, mx = g[m - 1] || 1, L = 52, R = 14, T = 10, B = 36, lo = css("--seq-lo"), hi = css("--seq-hi"), ink2 = css("--ink2");
  const X = (v) => L + (v / mx) * (w - L - R), Y = (v) => h - B - (v / mx) * (h - T - B);
  let top = 1;
  for (const row of x.cl) for (const v of row) top = Math.max(top, v);
  for (let a = 0; a < m; a++) for (let b = a; b < m; b++) {
    const v = x.cl[a][b];
    if (!v) continue;
    const x1 = X(g[a]), x2 = X(a + 1 < m ? g[a + 1] : mx), y1 = Y(b + 1 < m ? g[b + 1] : mx), y2 = Y(g[b]);
    c.fillStyle = mix(lo, hi, v / top);
    c.fillRect(x1, Math.min(y1, y2) - 0.5, Math.max(x2 - x1, 1) + 0.5, Math.max(Math.abs(y2 - y1), 1) + 0.5);
  }
  c.strokeStyle = ink2; c.beginPath(); c.moveTo(X(0), Y(0)); c.lineTo(X(mx), Y(mx)); c.stroke();
  c.fillStyle = ink2;
  for (const t of ticks(0, mx)) { c.textAlign = "center"; c.fillText(fmt(t), X(t), h - B + 16); c.textAlign = "right"; c.fillText(fmt(t), L - 7, Y(t) + 4); }
  c.textAlign = "center"; c.fillText("구간 시작 a", (L + w - R) / 2, h - 6);
  c.save(); c.translate(13, (T + h - B) / 2); c.rotate(-Math.PI / 2); c.fillText("구간 끝 b", 0, 0); c.restore();
  cv._cl = { X, Y, g, mx, L, R, T, B, w, h, x };
  $("#stCap2").textContent = `칸 (a, b)의 색은 스케일 구간 [a, b] 내내 살아 있는 곱의 최대 길이입니다 (진할수록 큼, 최대 ${top}). 대각선 위 빈칸은 0입니다.`;
}
function drawCounts(cv, x) {
  const { c, w, h } = setup(cv), ent = Object.entries(x.counts).sort((a, b) => b[1] - a[1]), ink2 = css("--ink2");
  const L = 90, R = 100, T = 16, rowH = Math.min(34, (h - T - 20) / Math.max(ent.length, 1)), top = Math.max(1, ...ent.map((e) => e[1]));
  ent.forEach(([k, v], i) => {
    const y = T + i * rowH, bw = ((w - L - R) * v) / top;
    c.fillStyle = typeColor(k); c.fillRect(L, y + 4, Math.max(bw, 1.5), rowH - 10);
    c.fillStyle = ink2; c.textAlign = "right"; c.fillText(typeName(k), L - 8, y + rowH / 2 + 3);
    c.textAlign = "left"; c.fillText(`${num(v)} (${Math.round((100 * v) / x.centers.length)}%)`, L + bw + 6, y + rowH / 2 + 3);
  });
}
function drawOrientAxis(cv, x, r) {
  const { c, w, h } = setup(cv), ink2 = css("--ink2"), rule = css("--rule");
  const ends = [x.connected_at, x.valid_until, x.checked_until, x.w1 && x.w1[0], x.w1 && x.w1[1], x.threshold].filter((v) => v !== null && v !== undefined && isFinite(v));
  const mx = Math.max(...ends, 1e-9) * 1.08, L = 20, R = 20, X = (v) => L + (Math.min(v, mx) / mx) * (w - L - R);
  c.strokeStyle = rule; c.fillStyle = ink2; c.lineWidth = 1;
  for (const t of ticks(0, mx)) { c.beginPath(); c.moveTo(X(t), 40); c.lineTo(X(t), h - 40); c.stroke(); c.textAlign = "center"; c.fillText(fmt(t), X(t), h - 24); }
  c.fillText("스케일", w / 2, h - 6);
  const band = (y, a, b, col, label) => {
    const x2 = b === null || b === undefined || !isFinite(b) ? w - R : X(b);
    c.fillStyle = rgba(col, 0.85); c.fillRect(X(a), y, Math.max(x2 - X(a), 2), 14);
    c.fillStyle = css("--ink"); c.textAlign = "left"; c.fillText(label, L, y - 6);
  };
  band(60, 0, x.connected_at, css("--h0"), `그래프가 다 이어짐: ${fmt(x.connected_at)}`);
  band(120, 0, x.valid_until, css("--good"), `접틀 부호가 일관된 범위 (w가 코사이클): ${x.valid_until === null ? "확인한 끝까지" : fmt(x.valid_until)}`);
  if (x.w1) band(180, x.w1[0], x.w1[1], css("--bad"), `w1 ≠ 0 (방향 없음): [${fmt(x.w1[0])}, ${fmt(x.w1[1])})`);
  else { c.fillStyle = css("--ink"); c.textAlign = "left"; c.fillText(x.orientable ? "w1 = 0: 확인한 범위에서 방향을 줄 수 있음" : "판정 못 함: 그래프가 이어지기 전에 접틀이 어긋남", L, 174); }
  c.fillStyle = ink2; c.textAlign = "left"; c.fillText(`확인한 스케일: ${fmt(x.checked_until)}`, L, 240);
}
function drawStructData(x) {
  const r = res(), cv = $("#cvStructSide"), { c, w, h } = setup(cv), ink2 = css("--ink2");
  $("#stTitle2").textContent = "데이터 위에서";
  if (!r.view.xyz) { c.fillStyle = ink2; c.textAlign = "center"; c.fillText("이 데이터는 그릴 좌표가 없습니다.", w / 2, h / 2); return; }
  $("#stHint").textContent = r.view.dims === 3 ? "끌어서 돌리기" : "";
  const Q = project(r), sc = (Math.min(w, h) / 2 - 16) / r.view._r, X = (q) => w / 2 + q[0] * sc, Y = (q) => h / 2 - q[1] * sc;
  const n = Q.length, ps = n > 8000 ? 1.5 : n > 1500 ? 2.2 : 3;
  if (x.tool === "local") {
    const has = new Uint8Array(n);
    for (const i of x.centers) has[i] = 1;
    c.fillStyle = rgba(css("--ink"), 0.15);
    for (let i = 0; i < n; i++) if (!has[i]) c.fillRect(X(Q[i]) - ps / 2, Y(Q[i]) - ps / 2, ps, ps);
    const order = x.centers.map((p, j) => j).sort((a, b) => (x.types[a] === "singular") - (x.types[b] === "singular"));
    const big = ps + (x.centers.length < n ? 1.5 : 0);
    for (const j of order) { const q = Q[x.centers[j]]; c.fillStyle = typeColor(x.types[j]); c.fillRect(X(q) - big / 2, Y(q) - big / 2, big, big); }
    $("#stCap2").innerHTML = Object.entries(x.counts).sort((a, b) => b[1] - a[1]).map(([k, v]) => `<span class="swatch" style="background:${typeColor(k)}"></span>${typeName(k)} ${num(v)}`).join(" &nbsp; ")
      + (x.centers.length < n ? " &nbsp; (회색: 계산하지 않은 점)" : "");
  } else {
    c.fillStyle = rgba(css("--ink"), n > 3000 ? 0.3 : 0.45);
    for (const q of Q) c.fillRect(X(q) - ps / 2, Y(q) - ps / 2, ps, ps);
    if (x.cycle && x.cycle.length) {
      const col = css("--bad"), P = x.cycle.map((i) => Q[i]);
      c.lineJoin = "round"; c.lineCap = "round";
      const path = () => { c.beginPath(); P.forEach((q, i) => (i ? c.lineTo(X(q), Y(q)) : c.moveTo(X(q), Y(q)))); c.closePath(); c.stroke(); };
      c.strokeStyle = css("--surface"); c.lineWidth = 5; path();
      c.strokeStyle = col; c.lineWidth = 2.5; path();
      c.fillStyle = col;
      for (const q of P) { c.beginPath(); c.arc(X(q), Y(q), 2.6, 0, 6.2832); c.fill(); }
      $("#stCap2").textContent = `빨간 고리(점 ${x.cycle.length}개)를 따라 접틀을 옮기면 방향이 뒤집혀 돌아옵니다.`;
    } else $("#stCap2").textContent = x.orientable ? "방향이 뒤집히는 고리를 찾지 못했습니다." : "";
  }
  if (r.view.note) { c.fillStyle = ink2; c.textAlign = "left"; c.fillText(r.view.note, 8, h - 8); }
}
$("#cvStruct").addEventListener("mousemove", (ev) => {
  const b = ev.target.getBoundingClientRect(), x = ev.clientX - b.left, y = ev.clientY - b.top;
  const p = stHit.find((q) => x >= q.x1 - 3 && x <= q.x2 + 3 && Math.abs(y - q.y) <= 5);
  p ? showTip(ev, p.text) : hideTip();
});
$("#cvStruct").addEventListener("mouseleave", hideTip);
$("#cvStructSide").addEventListener("mousemove", (ev) => {
  const k = ev.target._cl;
  if (S.stTool !== "cuplength" || !k) return;
  const b = ev.target.getBoundingClientRect(), px = ev.clientX - b.left, py = ev.clientY - b.top;
  const a = ((px - k.L) / (k.w - k.L - k.R)) * k.mx, e = ((k.h - k.B - py) / (k.h - k.T - k.B)) * k.mx;
  if (a < 0 || e < 0 || a > k.mx || e > k.mx || a > e) return hideTip();
  const ia = Math.max(0, k.g.findIndex((v, i) => i + 1 === k.g.length || k.g[i + 1] > a)), ib = Math.max(0, k.g.findIndex((v, i) => i + 1 === k.g.length || k.g[i + 1] > e));
  showTip(ev, `구간 [${fmt(a)}, ${fmt(e)}]\ncup-length ${k.x.cl[ia][ib]}`);
});
$("#cvStructSide").addEventListener("mouseleave", hideTip);
(function dragRotateStruct() {
  const cv = $("#cvStructSide");
  let last = null;
  cv.addEventListener("pointerdown", (e) => { if (S.stTool !== "local" && S.stTool !== "orientation") return; last = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener("pointermove", (e) => {
    if (!last || !res() || res().view.dims !== 3) return;
    S.rot.yaw += (e.clientX - last[0]) * 0.01; S.rot.pitch = Math.max(-1.55, Math.min(1.55, S.rot.pitch + (e.clientY - last[1]) * 0.01));
    last = [e.clientX, e.clientY]; drawStruct();
  });
  const up = () => { last = null; };
  cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);
})();
$("#stRun").onclick = async () => {
  const t = TOOLS.find((x) => x.key === S.stTool), o = S.stOpts[t.key] || {}, opts = {};
  for (const [name, , def] of t.opts) { const v = o[name] !== undefined ? o[name] : def; if (v !== "" && v !== null && v !== undefined) opts[name] = ["rule", "prime", "long_lag", "short_lag"].includes(name) ? String(v) : +v; }
  try { await post("/api/structure", { id: S.cur, tool: t.key, opts }); await refresh(); }
  catch (e) { $("#stState").textContent = "⚠ " + e.message; }
};
$("#stCancel").onclick = () => post("/api/cancel", { id: S.cur }).then(refresh);

// ---------- vectorization
async function loadVector() {
  const id = S.cur, k = $("#vecDim").value || 0;
  try {
    const v = await api(`/api/vector?id=${id}&dim=${k}&res=${$("#vecRes").value}`);
    if (S.cur !== id) return;
    drawImage(v); drawLandscape(v, +k);
  } catch (e) { /* 결과 없음 */ }
}
let imgGeom = null;
function drawImage(v) {
  const { c, w, h } = setup($("#cvImg"));
  const L = 52, R = 14, T = 10, B = 36, n = v.image.length, lo = css("--seq-lo"), hi = css("--seq-hi"), ink2 = css("--ink2");
  let m = 0;
  for (const row of v.image) for (const x of row) m = Math.max(m, x);
  const cw = (w - L - R) / n, ch = (h - T - B) / n;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    c.fillStyle = mix(lo, hi, m ? v.image[y][x] / m : 0);
    c.fillRect(L + x * cw, h - B - (y + 1) * ch, cw + 0.5, ch + 0.5);
  }
  c.fillStyle = ink2; c.textAlign = "center";
  const [b0, b1] = v.birth_range, [p0, p1] = v.pers_range;
  c.fillText(fmt(b0), L, h - B + 16); c.fillText(fmt(b1), w - R, h - B + 16); c.fillText("birth", (L + w - R) / 2, h - 6);
  c.textAlign = "right"; c.fillText(fmt(p0), L - 7, h - B); c.fillText(fmt(p1), L - 7, T + 10);
  c.save(); c.translate(13, (T + h - B) / 2); c.rotate(-Math.PI / 2); c.textAlign = "center"; c.fillText("persistence", 0, 0); c.restore();
  imgGeom = { L, R, T, B, w, h, n, v, m };
  if (!m) { c.textAlign = "center"; c.fillText("이 차수에는 유한한 막대가 없습니다.", (L + w - R) / 2, h / 2); }
}
$("#cvImg").addEventListener("mousemove", (ev) => {
  const g = imgGeom;
  if (!g) return;
  const b = ev.target.getBoundingClientRect(), x = Math.floor(((ev.clientX - b.left - g.L) / (g.w - g.L - g.R)) * g.n), y = Math.floor(((g.h - g.B - (ev.clientY - b.top)) / (g.h - g.T - g.B)) * g.n);
  if (x < 0 || y < 0 || x >= g.n || y >= g.n) return hideTip();
  const bx = g.v.birth_range[0] + ((g.v.birth_range[1] - g.v.birth_range[0]) * x) / (g.n - 1), py = g.v.pers_range[0] + ((g.v.pers_range[1] - g.v.pers_range[0]) * y) / (g.n - 1);
  showTip(ev, `birth ${fmt(bx)}\npersistence ${fmt(py)}\n값 ${fmt(g.v.image[y][x])}`);
});
$("#cvImg").addEventListener("mouseleave", hideTip);
function drawLandscape(v, k) {
  const { c, w, h } = setup($("#cvLand"));
  const L = 52, R = 14, T = 10, B = 36, g = v.grid, mx = g[g.length - 1], ink2 = css("--ink2"), rule = css("--rule"), col = dimColor(k);
  let m = 0;
  for (const row of v.landscape) for (const x of row) m = Math.max(m, x);
  m = m || 1;
  const X = (t) => L + (t / mx) * (w - L - R), Y = (y) => h - B - (y / (m * 1.05)) * (h - T - B);
  c.strokeStyle = rule; c.fillStyle = ink2; c.lineWidth = 1;
  for (const t of ticks(0, mx)) { c.beginPath(); c.moveTo(X(t), T); c.lineTo(X(t), h - B); c.stroke(); c.textAlign = "center"; c.fillText(fmt(t), X(t), h - B + 16); }
  for (const t of ticks(0, m, 4)) { c.beginPath(); c.moveTo(L, Y(t)); c.lineTo(w - R, Y(t)); c.stroke(); c.textAlign = "right"; c.fillText(fmt(t), L - 7, Y(t) + 4); }
  c.textAlign = "center"; c.fillText("스케일", (L + w - R) / 2, h - 6);
  for (let j = v.landscape.length - 1; j >= 0; j--) {
    const row = v.landscape[j];
    c.strokeStyle = rgba(col, [1, 0.7, 0.5, 0.36, 0.26][j] || 0.2); c.lineWidth = 2; c.beginPath();
    row.forEach((y, i) => (i ? c.lineTo(X(g[i]), Y(y)) : c.moveTo(X(g[i]), Y(y))));
    c.stroke();
    if (j < 2) { let bi = 0; row.forEach((y, i) => { if (y > row[bi]) bi = i; }); if (row[bi] > 0) { c.fillStyle = css("--ink"); c.textAlign = "left"; c.fillText("λ" + "₁₂"[j], X(g[bi]) + 6, Y(row[bi]) + 2); } }
  }
}

// ---------- compare
function renderCmpPick() {
  const el = $("#cmpPick"), keep = new Set($$("input:checked", el).map((x) => x.value)), first = !el.children.length;
  el.innerHTML = "";
  const done = S.list.filter((d) => d.status === "done");
  for (const d of done) {
    const l = document.createElement("label");
    l.innerHTML = `<input type="checkbox" value="${d.id}" ${first || keep.has(d.id) ? "checked" : ""}><span></span>`;
    $("span", l).textContent = d.name;
    el.append(l);
  }
  if (done.length < 2) el.insertAdjacentHTML("beforeend", `<p class="hint">비교하려면 계산을 마친 데이터가 두 개 이상 있어야 합니다. 왼쪽에서 데이터를 더 추가해 계산하세요.</p>`);
}
$("#cmpRun").onclick = async () => {
  const ids = $$("#cmpPick input:checked").map((x) => x.value), out = $("#cmpOut"), st = $("#cmpState");
  if (ids.length < 2) { st.textContent = "두 개 이상 고르세요."; return; }
  st.textContent = "거리 계산 중…"; out.innerHTML = "";
  try {
    const r = await post("/api/compare", { ids, metric: $("#cmpMetric").value });
    st.textContent = "";
    const lo = css("--seq-lo"), hi = css("--seq-hi");
    for (const D of r.dims) {
      let m = 0;
      for (const row of D.matrix) for (const x of row) if (x !== null) m = Math.max(m, x);
      const h4 = document.createElement("h4");
      h4.innerHTML = `${glyphSvg(D.dim)}H${D.dim}`;
      const t = document.createElement("table");
      t.className = "matrix";
      const head = document.createElement("tr");
      head.innerHTML = "<th></th>" + r.names.map((_, i) => `<th>${i + 1}</th>`).join("");
      t.append(head);
      D.matrix.forEach((row, i) => {
        const tr = document.createElement("tr"), th = document.createElement("th");
        tr.style.cursor = "default";
        th.className = "rowh"; th.textContent = `${i + 1}. ${r.names[i]}`; tr.append(th);
        row.forEach((x, j) => {
          const td = document.createElement("td");
          td.className = "cell";
          if (i === j) td.textContent = "–";
          else { const f = x === null ? 1 : m ? x / m : 0; td.textContent = fmt(x); td.style.background = mix(lo, hi, f); td.style.color = f > 0.55 ? css("--surface") : css("--ink"); }
          tr.append(td);
        });
        t.append(tr);
      });
      out.append(h4, t);
      if (D.trunc_error > 0) out.insertAdjacentHTML("beforeend", `<p class="cap">막대가 많아 긴 것만 썼습니다. 오차는 ${fmt(D.trunc_error)} 이하입니다.</p>`);
    }
  } catch (e) { st.textContent = "⚠ " + e.message; }
};

// ---------- events
$("#params").addEventListener("change", syncParams);
$("#run").onclick = async () => {
  try { await post("/api/run", { id: S.cur, params: readParams() }); $("#runErr").hidden = true; await refresh(); }
  catch (e) { $("#runErr").hidden = false; $("#runErr").textContent = e.message; }
};
$("#cancel").onclick = () => post("/api/cancel", { id: S.cur }).then(refresh);
$("#sigCancel").onclick = () => post("/api/cancel", { id: S.cur }).then(refresh);
$("#sigRun").onclick = async () => {
  try { await post("/api/significance", { id: S.cur, B: +$("#sigB").value, alpha: +$("#sigA").value }); await refresh(); }
  catch (e) { $("#sigState").textContent = "⚠ " + e.message; }
};
$("#del").onclick = async () => { if (!confirm("이 데이터와 결과를 지울까요?")) return; const id = S.cur; delete S.data[id]; S.cur = null; await post("/api/delete", { id }); await refresh(); };
$("#dsName").addEventListener("change", (e) => post("/api/rename", { id: S.cur, name: e.target.value }).then(refresh));
$("#tblDim").onchange = renderTable;
$("#vecDim").onchange = loadVector;
$("#vecRes").onchange = () => { loadVector(); renderAll(); };
for (const b of $$(".seg button")) b.onclick = () => { S.view = b.dataset.view; $$(".seg button").forEach((x) => x.setAttribute("aria-pressed", x === b)); drawMain(); };
for (const b of $$(".tabs button")) b.onclick = () => {
  S.tab = b.dataset.tab;
  $$(".tabs button").forEach((x) => x.setAttribute("aria-selected", x === b));
  for (const t of ["explore", "struct", "vector", "compare"]) $("#tab-" + t).hidden = t !== S.tab;
  if (S.tab === "struct") renderStruct();
  if (S.tab === "vector") loadVector();
  if (S.tab === "compare") renderCmpPick();
  if (S.tab === "explore") { drawMain(); drawData(); drawBetti(); }
};

async function upload(files) {
  const err = $("#upErr");
  err.hidden = true;
  let last = null;
  for (const f of files) {
    try {
      const m = await api(`/api/upload?name=${encodeURIComponent(f.name)}&kind=${$("#upKind").value}`, { method: "POST", body: f });
      last = m.id;
    } catch (e) { err.hidden = false; err.textContent = `${f.name}: ${e.message}`; }
  }
  await refresh();
  if (last) await select(last);
}
const drop = $("#drop");
drop.onclick = () => $("#file").click();
drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("#file").click(); } };
$("#file").onchange = (e) => { upload([...e.target.files]); e.target.value = ""; };
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); upload([...e.dataTransfer.files]); };
$("#sample").onchange = async (e) => {
  const name = e.target.value;
  if (!name) return;
  e.target.value = "";
  const m = await post("/api/sample", { name });
  await refresh(); await select(m.id);
  $("#run").click();
};

let rz = null;
addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => { if (res()) { drawMain(); drawData(); drawBetti(); if (S.tab === "vector") loadVector(); if (S.tab === "struct") drawStruct(); } }, 120); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => res() && renderAll());
setInterval(() => { if (S.list.some((d) => d.status === "running" || d.sig_status === "running" || d.st_status === "running")) refresh().catch(() => {}); }, 800);
refresh();
