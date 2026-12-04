import { Engine, DIRS, arcTarget } from "./cost.js";
import { SetPlayer, buildPlan, planDuration } from "./player.js";
import { StyleModel } from "./estilos.js";

// ------------------------------------------------------------------ state

const S = {
  data: null, eng: null,
  cur: null, history: [], set: [], hl: [],
  tab: "next",
  next: { dir: DIRS.keep, family: "any", phase: "any", hideSet: true },
  hl: [], hlp: [], hlMode: "family",
  route: { destType: "family", dest: null, mode: "gradual", dir: DIRS.flow, hideSet: true, results: [], sel: 0 },
  mapMode: "family",
};
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

// The set, its versions and the undo point live on the computer (served /state) so the PC and
// the phone share them; everything else (tab, highlights, player mode) stays per device.
const SYNC_KEYS = ["set", "setVersions", "setUndo"];
const store = {
  get(k, fallback) { try { const v = localStorage.getItem("sf." + k); return v === null ? fallback : JSON.parse(v); } catch { return fallback; } },
  set(k, v, { sync = true } = {}) {
    const json = JSON.stringify(v);
    try {
      if (localStorage.getItem("sf." + k) === json) return; // unchanged: nothing to write or send
      localStorage.setItem("sf." + k, json);
    } catch { /* storage unavailable */ }
    if (sync && SYNC_KEYS.includes(k)) Sync.schedulePush();
  },
};

const Sync = {
  rev: 0, dirty: false, timer: null, enabled: false,

  snapshot() { return Object.fromEntries(SYNC_KEYS.map((k) => [k, store.get(k, null)])); },

  schedulePush() {
    if (!this.enabled) return;
    this.dirty = true;
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.push(), 400);
  },

  async push() {
    try {
      const r = await fetch("state", {
        method: "POST", keepalive: true, headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ data: this.snapshot() }),
      });
      if (r.ok) { this.rev = (await r.json()).rev; this.dirty = false; store.set("rev", this.rev); }
    } catch { /* offline: retried on the next change */ }
  },

  async fetchState() {
    const r = await fetch("state", { cache: "no-store" });
    return r.ok ? r.json() : null;
  },

  apply(data) {
    for (const k of SYNC_KEYS) {
      if (data[k] === null || data[k] === undefined) {
        try { localStorage.removeItem("sf." + k); } catch { /* storage unavailable */ }
      } else {
        store.set(k, data[k], { sync: false });
      }
    }
  },

  /** First load: adopt the shared state, keeping this device's different set as a version. */
  async init() {
    if (!served) return;
    let server;
    try { server = await this.fetchState(); } catch { return; }
    if (!server) return;
    this.enabled = true;
    const local = this.snapshot(), localSet = local.set || [];
    if (!server.data) { // nothing shared yet: this device's set becomes the shared one
      if (localSet.length || (local.setVersions || []).length) await this.push();
      return;
    }
    const serverSet = server.data.set || [];
    if (localSet.length && localSet.join() !== serverSet.join() && store.get("rev", 0) < server.rev) {
      const versions = server.data.setVersions || [];
      versions.unshift({ id: Date.now(), name: "deste aparelho, antes de sincronizar", ids: localSet,
                         at: new Date().toISOString(), auto: false });
      server.data.setVersions = versions;
      this.apply(server.data);
      await this.push();
    } else {
      this.apply(server.data);
      this.rev = server.rev;
      store.set("rev", this.rev);
    }
  },

  /** Pick up changes made on the other device. */
  async pull() {
    if (!this.enabled || this.dirty) return;
    let server;
    try { server = await this.fetchState(); } catch { return; }
    if (!server || !server.data || server.rev <= this.rev || this.dirty) return;
    this.apply(server.data);
    this.rev = server.rev;
    store.set("rev", this.rev);
    S.set = (store.get("set", []) || []).map((id) => S.eng.index.get(id)).filter((i) => i !== undefined);
    $("#setCount").textContent = S.set.length;
    render();
  },
};

// ------------------------------------------------------------------ helpers

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const T = (i) => S.eng.tracks[i];
const famName = (f) => S.data.families.find((x) => x.id === f)?.name ?? "?";
const phaseName = (p) => S.data.phases[p];
const norm = (s) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const inSet = (i) => S.set.includes(i);
const fmtDur = (s) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`;

const NEW_DAYS = 14;
const isNew = (t) => !!t.added && (Date.now() - Date.parse(t.added)) / 864e5 <= NEW_DAYS;

/** The user's styles for track i: confirmed ones, or the model's suggestion marked as unsure. */
function styleInfo(i) {
  if (!S.sm || i === undefined) return { styles: [], sure: false };
  return { styles: S.sm.styles(i), sure: S.sm.reviewed(i) };
}
function plugStyles() {
  if (S.sm) S.eng.setStyles(styleInfo);
}
function styleTags(t) {
  const { styles, sure } = styleInfo(S.eng.index.get(t.id));
  return styles.map((s) => ` <span class="tag${sure ? "" : " guess"}" title="${sure ? "estilo confirmado" : "estilo sugerido, ainda não revisado"}">${esc(s)}${sure ? "" : "?"}</span>`).join("");
}

function trackMeta(t) {
  const tags = styleTags(t) + (isNew(t) ? ` <span class="tag">nova</span>` : "") +
    (t.unclear ? ` <span class="tag" title="não se parece muito com nenhuma família">sem família clara</span>` : "");
  return `<span class="meta"><b>${t.bpm || "?"}</b> BPM · <b>${esc(t.key || "?")}</b>${t.keyEst ? "*" : ""} · energia <b>${t.energy}</b> · ${esc(famName(t.family))}${tags}</span>`;
}
function statusChip(st) {
  return `<span class="st st-${st.level}" title="qualidade da transição">${st.icon} ${st.label}</span>`;
}
/** What the "highlight up to 3" chips act on: families or set moments (each keeps its own picks). */
function hlGroup() {
  if (S.hlMode === "style" && S.sm) {
    const tax = S.sm.taxonomy;
    return { items: tax.map((name, id) => ({ id, name })), has: (t, v) => styleInfo(S.eng.index.get(t.id)).styles.includes(tax[v]),
             sel: S.hls, name: (v) => tax[v], save: (v) => { S.hls = v; store.set("hls", v); } };
  }
  return S.hlMode === "phase"
    ? { items: S.data.phases.map((name, id) => ({ id, name })), has: (t, v) => t.phase === v, sel: S.hlp, name: phaseName,
        save: (v) => { S.hlp = v; store.set("hlp", v); } }
    : { items: S.data.families.map((f) => ({ id: f.id, name: f.name })), has: (t, v) => t.family === v, sel: S.hl, name: famName,
        save: (v) => { S.hl = v; store.set("hl", v); } };
}
function hlColor(id) {
  const k = hlGroup().sel.indexOf(id);
  return k < 0 ? null : css(`--series-${k + 1}`);
}

// ------------------------------------------------------------------ player & current track

const player = $("#player");
const served = location.protocol.startsWith("http");

function play(i) {
  const t = T(i);
  $("#playing").textContent = `ouvindo: ${t.artist} – ${t.title}`;
  if (!served) return;
  player.src = `audio/${t.id}`;
  player.addEventListener("loadedmetadata", () => { player.currentTime = Math.min(60, player.duration * 0.4); }, { once: true });
  player.play().catch((e) => { $("#playing").textContent += ` [${e.message}]`; });
}

function setCurrent(i, { remember = true } = {}) {
  if (i === S.cur) return;
  if (remember && S.cur !== null) S.history.push(S.cur);
  S.cur = i;
  store.set("cur", T(i).id);
  S.route.results = [];
  S.route.stale = true; // recomputed to the same destination from the new current track
  render();
}

/** Adding to the set means "this plays next": the last added track becomes the current one,
 *  so every suggestion continues from it. */
function addToSet(ids) {
  const list = [].concat(ids);
  for (const i of list) if (!inSet(i)) S.set.push(i);
  saveSet();
  const last = list.at(-1);
  if (last !== undefined && last !== S.cur) setCurrent(last);
  else render();
}
function saveSet() {
  store.set("set", S.set.map((i) => T(i).id));
  $("#setCount").textContent = S.set.length;
}

function renderHeader() {
  const el = $("#nowTrack");
  if (S.cur === null) { el.textContent = "Escolha uma faixa na busca"; return; }
  const t = T(S.cur);
  el.innerHTML = `${esc(t.artist)} – ${esc(t.title)} ${trackMeta(t)}`;
  el.title = `${t.artist} – ${t.title}`;
}

// ------------------------------------------------------------------ search combobox

function initSearch() {
  const input = $("#search"), list = $("#searchResults"), box = input.parentElement;
  let items = [], sel = -1;
  const close = () => { list.hidden = true; box.setAttribute("aria-expanded", "false"); sel = -1; };
  const choose = (i) => { setCurrent(i); play(i); input.value = ""; close(); };
  const paint = () => {
    list.innerHTML = items.map((i, k) => {
      const t = T(i);
      return `<li role="option" data-i="${i}" aria-selected="${k === sel}">${esc(t.artist)} – <b>${esc(t.title)}</b><br>${trackMeta(t)}</li>`;
    }).join("") || `<li class="muted">Nada encontrado</li>`;
  };
  input.addEventListener("input", () => {
    const q = norm(input.value.trim());
    if (!q) return close();
    items = S.eng.tracks.map((t, i) => [i, norm(`${t.artist} ${t.title} ${t.genre}`)])
      .filter(([, s]) => q.split(/\s+/).every((w) => s.includes(w))).map(([i]) => i).slice(0, 10);
    sel = items.length ? 0 : -1;
    paint();
    list.hidden = false;
    box.setAttribute("aria-expanded", "true");
  });
  input.addEventListener("keydown", (e) => {
    if (list.hidden) return;
    if (e.key === "ArrowDown") { sel = Math.min(sel + 1, items.length - 1); paint(); e.preventDefault(); }
    else if (e.key === "ArrowUp") { sel = Math.max(sel - 1, 0); paint(); e.preventDefault(); }
    else if (e.key === "Enter" && sel >= 0) choose(items[sel]);
    else if (e.key === "Escape") close();
  });
  list.addEventListener("mousedown", (e) => {
    const li = e.target.closest("li[data-i]");
    if (li) { e.preventDefault(); choose(Number(li.dataset.i)); }
  });
  input.addEventListener("blur", () => setTimeout(close, 100));
}

// ------------------------------------------------------------------ tabs

function showTab(tab) {
  S.tab = tab;
  store.set("tab", tab);
  $$(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
  $$("main > section").forEach((s) => { s.hidden = s.id !== `tab-${tab}`; });
  render();
}

function render() {
  renderHeader();
  ({ next: renderNext, scatter: renderScatter, routes: renderRoutes, set: renderSet, map: renderMap,
     styles: renderStyles })[S.tab]();
}

function segmented(el, value, onChange) {
  $$("button", el).forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.v === value));
    b.onclick = () => onChange(b.dataset.v);
  });
}

// Shared "highlight up to 3 families" chips (scatter + map)
function renderChips() {
  for (const seg of $$("[data-hlmode]")) {
    segmented(seg, S.hlMode, (v) => { S.hlMode = v; store.set("hlMode", v); render(); });
  }
  const g = hlGroup();
  for (const box of $$("[data-hl]")) {
    box.innerHTML = g.items.map((it) => {
      const c = hlColor(it.id);
      return `<button class="chip" data-f="${it.id}" aria-pressed="${!!c}"><span class="dot" style="${c ? `background:${c}` : ""}"></span>${esc(it.name)}</button>`;
    }).join("");
    box.onclick = (e) => {
      const b = e.target.closest("[data-f]");
      if (!b) return;
      const id = Number(b.dataset.f), sel = hlGroup().sel;
      hlGroup().save(sel.includes(id) ? sel.filter((x) => x !== id) : [...sel, id].slice(-3));
      render();
    };
  }
}

// ------------------------------------------------------------------ 1. próxima faixa

function renderNext() {
  const N = S.next;
  segmented($("#nextDir"), N.dir, (v) => { N.dir = v; renderNext(); });
  const fs = $("#nextFamily");
  fs.innerHTML = `<option value="any">qualquer</option>` + S.data.families.map((f) => `<option value="${f.id}">${esc(f.name)}</option>`).join("");
  fs.value = N.family;
  fs.onchange = () => { N.family = fs.value; renderNext(); };
  const ps = $("#nextPhase");
  ps.innerHTML = `<option value="any">qualquer</option>` + S.data.phases.map((p, k) => `<option value="${k}">${esc(p)}</option>`).join("");
  ps.value = N.phase;
  ps.onchange = () => { N.phase = ps.value; renderNext(); };
  const ss = $("#nextStyle");
  ss.hidden = !S.sm;
  if (S.sm) {
    ss.innerHTML = `<option value="any">qualquer estilo</option><option value="same">mesmo estilo da atual</option>` +
      S.sm.taxonomy.map((s) => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
    ss.value = N.style ?? "any";
    ss.onchange = () => { N.style = ss.value; store.set("nextStyle", ss.value); renderNext(); };
  }
  const hs = $("#nextHideSet");
  hs.checked = N.hideSet;
  hs.onchange = () => { N.hideSet = hs.checked; renderNext(); };
  const back = $("#nextBack");
  back.disabled = !S.history.length;
  back.onclick = () => { const p = S.history.pop(); if (p !== undefined) setCurrent(p, { remember: false }); };

  const list = $("#nextList");
  if (S.cur === null) { list.innerHTML = `<li class="empty">Busque a faixa que está tocando (campo no topo) para ver o que encaixa depois dela.</li>`; return; }
  const exclude = new Set(N.hideSet ? S.set : []);
  const wanted = !S.sm || !N.style || N.style === "any" ? null
    : N.style === "same" ? styleInfo(S.cur).styles : [N.style];
  if (wanted) S.eng.tracks.forEach((_, j) => { if (!styleInfo(j).styles.some((s) => wanted.includes(s))) exclude.add(j); });
  const recs = S.eng.next(S.cur, {
    dir: N.dir, exclude, limit: 8,
    family: N.family === "any" ? null : Number(N.family),
    phase: N.phase === "any" ? null : Number(N.phase),
  });
  if (!recs.length) {
    list.innerHTML = currentCard() + `<li class="empty">Nenhuma faixa com esses filtros. Tente outra direção, família ou momento.</li>`;
    return;
  }
  list.innerHTML = currentCard() + recs.map((r, k) => {
      const t = T(r.j);
      return `<li class="card"><span class="rank">${k + 1}</span>
        <div><div class="title">${statusChip(r.status)} ${esc(t.artist)} – ${esc(t.title)}</div>${trackMeta(t)}</div>
        <div class="actions"><button data-play="${r.j}">▶ Ouvir</button><button data-go="${r.j}">Tocar esta →</button>${inSet(r.j) ? "" : `<button data-add="${r.j}">+ Set</button>`}</div>
        <div class="reasons">${r.reasons.map(esc).join(" · ")}</div></li>`;
    }).join("");
}

function currentCard() {
  const cur = T(S.cur);
  return `<li class="card current-card"><span class="rank">▶</span>
      <div><div class="title">${esc(cur.artist)} – ${esc(cur.title)}</div>${trackMeta(cur)} · <span class="meta">${esc(phaseName(cur.phase))}</span></div>
      <div class="actions"><button data-play="${S.cur}">▶ Ouvir</button>${inSet(S.cur) ? "" : `<button data-add="${S.cur}">+ Set</button>`}</div>
    </li>`;
}

function wireCardActions(root) {
  root.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.play) play(Number(b.dataset.play));
    else if (b.dataset.go) { const i = Number(b.dataset.go); setCurrent(i); play(i); }
    else if (b.dataset.add) addToSet(Number(b.dataset.add));
  });
}

// ------------------------------------------------------------------ Plotly helpers

function plotLayout(extra = {}) {
  const ink = css("--text-secondary"), grid = css("--grid"), axis = css("--axis");
  const ax = { gridcolor: grid, linecolor: axis, zerolinecolor: grid, tickfont: { color: ink }, title: { font: { color: ink } } };
  return {
    paper_bgcolor: css("--surface-1"), plot_bgcolor: css("--surface-1"),
    font: { family: "system-ui, -apple-system, Segoe UI, sans-serif", color: css("--text-primary"), size: 12 },
    margin: { l: 56, r: 16, t: 16, b: 48 }, showlegend: false, dragmode: "pan", hovermode: "closest",
    hoverlabel: { bgcolor: css("--surface-1"), bordercolor: axis, font: { color: css("--text-primary") } },
    xaxis: { ...ax }, yaxis: { ...ax }, ...extra,
  };
}
const plotConfig = { displaylogo: false, responsive: true, scrollZoom: true, modeBarButtonsToRemove: ["select2d", "lasso2d"] };

function hoverText(t) {
  return `<b>${esc(t.artist)} – ${esc(t.title)}</b><br>${t.bpm} BPM · ${esc(t.key)}${t.keyEst ? "*" : ""} · energia ${t.energy}<br>${esc(famName(t.family))} · ${esc(phaseName(t.phase))}`;
}

/** Neutral base + up to 3 highlighted families + current track + (optional) suggestions. */
function markerTraces(xy, { suggestions = [] } = {}) {
  const idx = S.eng.tracks.map((_, i) => i);
  const g = hlGroup();
  const base = idx.filter((i) => !g.sel.some((v) => g.has(T(i), v)));
  const ring = css("--surface-1");
  const tr = (ids, color, name, size = 9) => ({
    type: "scatter", mode: "markers", name, x: ids.map((i) => xy(i)[0]), y: ids.map((i) => xy(i)[1]),
    customdata: ids, text: ids.map((i) => hoverText(T(i))), hovertemplate: "%{text}<extra></extra>",
    marker: { size, color, line: { width: 2, color: ring } },
  });
  const traces = [tr(base, css("--neutral-mark"), "outras")];
  // a multi-style track is drawn in the colour of the first highlighted style it has
  const claimed = new Set();
  g.sel.forEach((v, k) => {
    const ids = idx.filter((i) => !claimed.has(i) && g.has(T(i), v));
    ids.forEach((i) => claimed.add(i));
    traces.push(tr(ids, css(`--series-${k + 1}`), g.name(v), 10));
  });
  if (suggestions.length) {
    const s = tr(suggestions, css("--surface-1"), "próximas", 16);
    s.mode = "markers+text";
    s.textposition = "middle center";
    s.textfont = { size: 10, color: css("--text-primary") };
    s.texttemplate = suggestions.map((_, k) => String(k + 1));
    s.marker.line = { width: 2, color: css("--text-primary") };
    traces.push(s);
  }
  if (S.cur !== null) {
    // Primary ink, not a series hue, so "current" never reads as a highlighted family.
    const c = tr([S.cur], css("--text-primary"), "atual", 18);
    c.marker.line = { width: 3, color: css("--surface-1") };
    traces.push(c);
  }
  return traces;
}

function onPointClick(el) {
  el.removeAllListeners?.("plotly_click");
  el.on("plotly_click", (ev) => {
    const i = ev.points[0]?.customdata;
    if (typeof i === "number") { play(i); setCurrent(i); }
  });
}

// ------------------------------------------------------------------ 2. energia × bpm

function renderScatter() {
  renderChips();
  const sugBox = $("#scatterSugg");
  sugBox.checked = store.get("scatterSugg", true);
  sugBox.onchange = () => { store.set("scatterSugg", sugBox.checked); renderScatter(); };
  const sugg = S.cur !== null && sugBox.checked
    ? S.eng.next(S.cur, { dir: S.next.dir, exclude: new Set(S.next.hideSet ? S.set : []), limit: 5 }).map((r) => r.j) : [];
  const xy = (i) => [T(i).bpm, T(i).energy];
  const shapes = sugg.map((j) => ({
    type: "line", x0: T(S.cur).bpm, y0: T(S.cur).energy, x1: T(j).bpm, y1: T(j).energy,
    line: { color: css("--text-secondary"), width: 1.5, dash: "dot" }, layer: "below",
  }));
  // Moments 1-4 are energy quartiles, so they are horizontal bands; Closing is picked by
  // "anthem" character, so it has no band (highlight it with the chips instead).
  const guide = css("--axis");
  for (const y of [25, 50, 75]) {
    shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, y0: y, y1: y, layer: "below", line: { color: guide, width: 1, dash: "dash" } });
  }
  const bandLabels = S.data.phases.slice(0, 4).map((p, k) => ({
    xref: "paper", x: 0.995, xanchor: "right", y: 12.5 + 25 * k, text: esc(p), showarrow: false,
    font: { size: 11, color: css("--text-secondary") },
  }));
  const el = $("#scatterPlot");
  Plotly.react(el, markerTraces(xy, { suggestions: sugg }), plotLayout({
    shapes, annotations: bandLabels,
    xaxis: { ...plotLayout().xaxis, title: { text: "BPM", font: { color: css("--text-secondary") } } },
    yaxis: { ...plotLayout().yaxis, title: { text: "Energia", font: { color: css("--text-secondary") } }, range: [-5, 105] },
  }), plotConfig);
  onPointClick(el);
}

// ------------------------------------------------------------------ 5. mapa

function renderMap() {
  segmented($("#mapMode"), S.mapMode, (v) => { S.mapMode = v; renderMap(); });
  renderChips();
  $$("#tab-map [data-hl], #tab-map [data-hlmode]").forEach((c) => { c.hidden = S.mapMode !== "family"; });
  const xy = (i) => [T(i).x, T(i).y];
  let traces;
  if (S.mapMode === "energy") {
    const ramp = css("--energy-ramp").split(",").map((s) => s.trim());
    const idx = S.eng.tracks.map((_, i) => i);
    traces = [{
      type: "scatter", mode: "markers", x: idx.map((i) => T(i).x), y: idx.map((i) => T(i).y), customdata: idx,
      text: idx.map((i) => hoverText(T(i))), hovertemplate: "%{text}<extra></extra>",
      marker: {
        size: 10, color: idx.map((i) => T(i).energy), cmin: 0, cmax: 100,
        colorscale: ramp.map((c, k) => [k / (ramp.length - 1), c]), line: { width: 2, color: css("--surface-1") },
        colorbar: { title: { text: "Energia" }, thickness: 12, outlinewidth: 0, tickfont: { color: css("--text-secondary") } },
      },
    }];
    if (S.cur !== null) traces.push(markerTraces(xy).at(-1));
  } else {
    traces = markerTraces(xy);
  }
  const annotations = S.data.families.map((f) => ({
    x: f.cx, y: f.cy, text: esc(f.name).replace(" / ", "<br>"), showarrow: false,
    font: { size: 12, color: css("--text-secondary") }, bgcolor: css("--surface-1"), opacity: 0.85,
  }));
  const el = $("#mapPlot");
  Plotly.react(el, traces, plotLayout({
    annotations,
    xaxis: { visible: false }, yaxis: { visible: false, scaleanchor: "x" },
    margin: { l: 8, r: 8, t: 8, b: 8 },
  }), plotConfig);
  onPointClick(el);
}

// ------------------------------------------------------------------ 3. rotas (grafo)

const G = { W: 1000, H: 640, pad: 70, links: null };

function graphScale() {
  const xs = S.eng.tracks.map((t) => t.x), ys = S.eng.tracks.map((t) => t.y);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const k = Math.min((G.W - 2 * G.pad) / (x1 - x0), (G.H - 2 * G.pad) / (y1 - y0));
  const ox = (G.W - k * (x1 - x0)) / 2, oy = (G.H - k * (y1 - y0)) / 2;
  return (x, y) => [ox + (x - x0) * k, G.H - (oy + (y - y0) * k)];
}

function familyLinks() {
  if (G.links) return G.links;
  const M = S.eng.matrix(DIRS.flow), n = S.eng.n, fams = S.data.families;
  const links = [];
  for (let a = 0; a < fams.length; a++) {
    for (let b = a + 1; b < fams.length; b++) {
      const A = [], B = [];
      S.eng.tracks.forEach((t, i) => { if (t.family === fams[a].id) A.push(i); else if (t.family === fams[b].id) B.push(i); });
      const pairs = [];
      for (const i of A) for (const j of B) {
        if (M[i * n + j] <= 0.25) pairs.push([i, j, M[i * n + j]]);
        if (M[j * n + i] <= 0.25) pairs.push([j, i, M[j * n + i]]);
      }
      const density = pairs.length / (2 * Math.sqrt(A.length * B.length));
      if (pairs.length) links.push({ a: fams[a].id, b: fams[b].id, count: pairs.length, density, pairs: pairs.sort((p, q) => p[2] - q[2]).slice(0, 4) });
    }
  }
  links.sort((p, q) => q.density - p.density);
  G.links = links.slice(0, 14); // strongest connections only: keeps the overview readable
  return G.links;
}

function bubbleR(f) { return 34 + Math.sqrt(f.count) * 7; }

/** Bubbles start at their family's place on the sound map and are pushed apart until
 *  none overlap; each track is drawn inside its own bubble, keeping its relative spot. */
function graphLayout() {
  if (G.layout) return G.layout;
  const P = graphScale(), fams = S.data.families;
  const pos = fams.map((f) => P(f.cx, f.cy)), rad = fams.map(bubbleR);
  for (let it = 0; it < 400; it++) {
    let moved = false;
    for (let a = 0; a < fams.length; a++) {
      for (let b = a + 1; b < fams.length; b++) {
        let dx = pos[b][0] - pos[a][0], dy = pos[b][1] - pos[a][1];
        let d = Math.hypot(dx, dy);
        if (d < 1e-6) { dx = 1; dy = 0; d = 1; }
        const min = rad[a] + rad[b] + 44; // room for the label above each bubble
        if (d < min) {
          const push = (min - d) / 2;
          pos[a][0] -= (dx / d) * push; pos[a][1] -= (dy / d) * push;
          pos[b][0] += (dx / d) * push; pos[b][1] += (dy / d) * push;
          moved = true;
        }
      }
    }
    for (let a = 0; a < fams.length; a++) {
      pos[a][0] = Math.min(G.W - rad[a] - 8, Math.max(rad[a] + 8, pos[a][0]));
      pos[a][1] = Math.min(G.H - rad[a] - 8, Math.max(rad[a] + 52, pos[a][1]));
    }
    if (!moved) break;
  }
  const fpos = new Map(fams.map((f, k) => [f.id, pos[k]]));
  const frad = new Map(fams.map((f, k) => [f.id, rad[k]]));
  const off = S.eng.tracks.map((t) => {
    const f = fams.find((x) => x.id === t.family), [cx, cy] = P(f.cx, f.cy), [x, y] = P(t.x, t.y);
    return [x - cx, y - cy];
  });
  const reach = new Map();
  S.eng.tracks.forEach((t, i) => reach.set(t.family, Math.max(reach.get(t.family) ?? 1e-6, Math.hypot(...off[i]))));
  const tpos = S.eng.tracks.map((t, i) => {
    const s = (0.72 * frad.get(t.family)) / reach.get(t.family), [cx, cy] = fpos.get(t.family);
    return [cx + off[i][0] * s, cy + off[i][1] * s];
  });
  G.layout = { fpos, frad, tpos };
  return G.layout;
}

function destOptions() {
  const R = S.route, sel = $("#destValue");
  let opts;
  if (R.destType === "family") opts = S.data.families.map((f) => [f.id, f.name]);
  else if (R.destType === "phase") opts = S.data.phases.map((p, k) => [k, p]);
  else if (R.destType === "style") opts = (S.sm?.taxonomy || []).map((s, k) => [k, s]);
  else opts = S.eng.tracks.map((t, i) => [i, `${t.artist} – ${t.title}`]).sort((a, b) => a[1].localeCompare(b[1]));
  sel.innerHTML = `<option value="">escolha…</option>` + opts.map(([v, l]) => `<option value="${v}">${esc(l)}</option>`).join("");
  sel.value = R.dest ?? "";
}

function computeRoutes() {
  const R = S.route;
  R.results = []; R.sel = 0;
  if (S.cur === null || R.dest === null || R.dest === "") return;
  const d = Number(R.dest);
  const isTarget = (i) => (R.destType === "family" ? T(i).family === d
    : R.destType === "phase" ? T(i).phase === d
    : R.destType === "style" ? styleInfo(i).styles.includes(S.sm?.taxonomy[d])
    : i === d);
  if (isTarget(S.cur)) {
    R.error = "Você chegou ao destino ✓ Veja em \"Próxima faixa\" como seguir, ou escolha um novo destino.";
    return;
  }
  const targets = S.eng.tracks.map((t, i) => i).filter(isTarget);
  const exclude = new Set(R.hideSet ? S.set : []);
  R.results = S.eng.routes(S.cur, targets, { mode: R.mode, dir: R.dir, exclude });
  R.error = R.results.length ? "" : (R.mode === "gradual"
    ? "Nenhuma rota só com transições suaves. Tente \"Corte rápido\"."
    : "Nenhuma rota encontrada.");
}

function renderRoutes() {
  const R = S.route;
  segmented($("#routeMode"), R.mode, (v) => { R.mode = v; computeRoutes(); renderRoutes(); });
  const dt = $("#destType");
  dt.value = R.destType;
  dt.onchange = () => { R.destType = dt.value; R.dest = null; R.results = []; renderRoutes(); };
  destOptions();
  $("#destValue").onchange = (e) => { R.dest = e.target.value === "" ? null : e.target.value; computeRoutes(); renderRoutes(); };
  const rd = $("#routeDir");
  rd.value = R.dir;
  rd.onchange = () => { R.dir = rd.value; computeRoutes(); renderRoutes(); };
  const hs = $("#routeHideSet");
  hs.checked = R.hideSet;
  hs.onchange = () => { R.hideSet = hs.checked; computeRoutes(); renderRoutes(); };
  if (R.stale) { R.stale = false; computeRoutes(); }
  drawGraph();
  renderRouteList();
}

function drawGraph() {
  const svg = $("#graph"), R = S.route, L = graphLayout();
  const P = (i) => L.tpos[i];
  svg.setAttribute("viewBox", `0 0 ${G.W} ${G.H}`);
  const fams = S.data.families, pos = L.fpos;
  const route = R.results[R.sel];
  const routeFams = new Set(route ? route.path.map((i) => T(i).family) : []);
  const maxD = Math.max(...familyLinks().map((l) => l.density));
  let h = "";
  // links
  for (const [k, l] of familyLinks().entries()) {
    const [x1, y1] = pos.get(l.a), [x2, y2] = pos.get(l.b);
    h += `<line class="g-link" data-link="${k}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke-width="${1.5 + 8 * l.density / maxD}" opacity="${route ? 0.25 : 0.7}"/>`;
  }
  // track dots (context)
  // bubbles
  for (const f of fams) {
    const [x, y] = pos.get(f.id), r = L.frad.get(f.id);
    const dim = route && !routeFams.has(f.id) ? " dim" : "";
    h += `<circle class="g-bubble${dim}" data-f="${f.id}" cx="${x}" cy="${y}" r="${r}" fill-opacity="0.6"/>`;
  }
  // track dots (context), inside their bubble
  S.eng.tracks.forEach((t, i) => { const [x, y] = P(i); h += `<circle class="g-dot" cx="${x}" cy="${y}" r="3.5" opacity="${route ? 0.3 : 0.6}"/>`; });
  // family labels above the dots
  for (const f of fams) {
    const [x, y] = pos.get(f.id), r = L.frad.get(f.id);
    const dim = route && !routeFams.has(f.id) ? ' opacity="0.45"' : "";
    const [mood, tex] = f.name.split(" / ");
    h += `<text class="g-label" x="${x}" y="${y - r - 26}"${dim}>${esc(mood)} <tspan class="g-sub">· ${f.count}</tspan><tspan class="g-sub" x="${x}" dy="17">${esc(tex ?? "")}</tspan></text>`;
  }
  // alternative routes (thin dashed), then the selected one
  R.results.forEach((r, k) => {
    if (k === R.sel) return;
    h += `<polyline class="g-alt" points="${r.path.map((i) => P(i).join(",")).join(" ")}"/>`;
  });
  if (route) {
    route.steps.forEach((s, k) => {
      if (!k) return;
      const [x1, y1] = P(route.path[k - 1]), [x2, y2] = P(s.j);
      h += `<line class="g-seg ${s.status.level}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/>`;
    });
    route.path.forEach((i, k) => {
      if (!k) return;
      const [x, y] = P(i);
      h += `<circle class="g-node" data-i="${i}" cx="${x}" cy="${y}" r="13"/><text class="g-node-num" x="${x}" y="${y + 5}">${k}</text>`;
      h += `<text class="g-node-label" x="${x + 18}" y="${y + 5}">${esc(T(i).title.slice(0, 30))}</text>`;
    });
  }
  // current track marker (draggable)
  if (S.cur !== null) {
    const [x, y] = P(S.cur);
    h += `<circle id="curMarker" class="g-current" cx="${x}" cy="${y}" r="15"/><text class="g-current-label" x="${x}" y="${y - 22}" text-anchor="middle">atual</text>`;
  }
  svg.innerHTML = h;
  wireGraph(svg);
}

function svgPoint(svg, e) {
  const p = svg.createSVGPoint();
  p.x = e.clientX; p.y = e.clientY;
  return p.matrixTransform(svg.getScreenCTM().inverse());
}

function familyAt(x, y) {
  const L = graphLayout();
  return S.data.families.find((f) => { const [cx, cy] = L.fpos.get(f.id); return Math.hypot(x - cx, y - cy) <= L.frad.get(f.id); });
}

function wireGraph(svg) {
  const tip = $("#graphTip");
  svg.onmousemove = (e) => {
    const l = e.target.closest?.("[data-link]");
    const n = e.target.closest?.("[data-i]");
    if (!l && !n) { tip.hidden = true; return; }
    let html;
    if (l) {
      const link = familyLinks()[Number(l.dataset.link)];
      html = `<b>${esc(famName(link.a))} ↔ ${esc(famName(link.b))}</b><br>${link.count} transições suaves. Pontes:<br>` +
        link.pairs.map(([i, j, c]) => `${statusChip(S.eng.status(c))} ${esc(T(i).title)} → ${esc(T(j).title)}`).join("<br>");
    } else {
      const t = T(Number(n.dataset.i));
      html = `<b>${esc(t.artist)} – ${esc(t.title)}</b><br>${trackMeta(t)}`;
    }
    tip.innerHTML = html;
    const box = svg.parentElement.getBoundingClientRect();
    tip.style.left = `${Math.min(e.clientX - box.left + 14, box.width - 330)}px`;
    tip.style.top = `${e.clientY - box.top + 14}px`;
    tip.hidden = false;
  };
  svg.onmouseleave = () => { tip.hidden = true; };
  svg.onclick = (e) => {
    const n = e.target.closest?.("[data-i]");
    if (n) play(Number(n.dataset.i));
  };

  const marker = $("#curMarker", svg);
  if (!marker) return;
  marker.onpointerdown = (e) => {
    marker.setPointerCapture(e.pointerId);
    marker.style.cursor = "grabbing";
    const move = (ev) => {
      const p = svgPoint(svg, ev);
      marker.setAttribute("cx", p.x); marker.setAttribute("cy", p.y);
      const f = familyAt(p.x, p.y);
      $$(".g-bubble", svg).forEach((b) => b.classList.toggle("drop", f && Number(b.dataset.f) === f.id));
    };
    const up = (ev) => {
      marker.removeEventListener("pointermove", move);
      marker.removeEventListener("pointerup", up);
      const p = svgPoint(svg, ev), f = familyAt(p.x, p.y);
      if (f) { S.route.destType = "family"; S.route.dest = String(f.id); computeRoutes(); }
      renderRoutes();
    };
    marker.addEventListener("pointermove", move);
    marker.addEventListener("pointerup", up);
  };
}

function renderRouteList() {
  const R = S.route, box = $("#routeList");
  if (S.cur === null) { box.innerHTML = `<div class="empty">Escolha a faixa atual na busca do topo.</div>`; return; }
  if (!R.results.length) {
    box.innerHTML = `<div class="empty">${R.error && R.dest !== null ? esc(R.error) : "Arraste o marcador <b>atual</b> até uma família ou escolha um destino."}</div>`;
    return;
  }
  box.innerHTML = R.results.map((r, k) => {
    const hard = r.steps.filter((s) => s.status && s.status.level === "hard").length;
    return `<div class="route-card${k === R.sel ? " selected" : ""}" data-r="${k}">
      <header data-sel="${k}"><b>Rota ${k + 1}</b><span class="muted small">${r.path.length - 1} ${r.path.length === 2 ? "passo" : "passos"} · média</span>
        ${statusChip(S.eng.status(r.avg))}<span class="muted small">pior</span>${statusChip(S.eng.status(r.worst))}</header>
      <ol>${r.steps.slice(1).map((s) => `<li>${statusChip(s.status)} <b>${esc(T(s.j).title)}</b> <span class="muted">${esc(T(s.j).artist)}</span>
        <span class="step-actions"><button data-play="${s.j}" title="ouvir">▶</button>${inSet(s.j) ? "" : `<button data-add="${s.j}" title="adicionar ao set">+</button>`}</span>
        <div class="meta">${s.reasons.map(esc).join(" · ")}</div></li>`).join("")}</ol>
      <button data-addroute="${k}">+ Adicionar rota inteira ao set</button>
    </div>`;
  }).join("") + (hardNote(R) ? `<p class="muted small">${hardNote(R)}</p>` : "");
  box.onclick = (e) => {
    const b = e.target.closest("button,[data-sel]");
    if (!b) return;
    if (b.dataset.sel !== undefined && b.tagName !== "BUTTON") { R.sel = Number(b.dataset.sel); drawGraph(); renderRouteList(); }
    else if (b.dataset.play) play(Number(b.dataset.play));
    else if (b.dataset.add) { addToSet(Number(b.dataset.add)); }
    else if (b.dataset.addroute) {
      const r = R.results[Number(b.dataset.addroute)];
      addToSet(inSet(S.cur) ? r.path.slice(1) : r.path);
    }
  };
}
function hardNote(R) {
  return R.mode === "rapido" ? "Corte rápido aceita passos mais ousados para chegar em menos faixas." : "";
}

// ------------------------------------------------------------------ 4. montador de set

const setMode = () => store.get("setMode", "arc");

// ---- saved versions of the set ({id, name, ids, at, auto}); autos keep only the latest 10

const MAX_AUTO_VERSIONS = 10;
const setIds = () => S.set.map((i) => T(i).id);
const versions = () => store.get("setVersions", []) || [];

function saveVersion(name, auto = false) {
  const ids = setIds();
  if (!ids.length) return;
  let list = versions();
  if (list.length && list[0].ids.join() === ids.join()) return; // identical to the latest: nothing new to keep
  list.unshift({ id: Date.now(), name, ids, at: new Date().toISOString(), auto });
  const autos = list.filter((v) => v.auto).slice(MAX_AUTO_VERSIONS).map((v) => v.id);
  list = list.filter((v) => !autos.includes(v.id));
  store.set("setVersions", list);
}

function versionDiff(v) {
  const cur = new Set(setIds()), old = new Set(v.ids);
  const add = v.ids.filter((id) => !cur.has(id)).length, rem = [...cur].filter((id) => !old.has(id)).length;
  if (!add && !rem) return v.ids.join() === setIds().join() ? "igual ao set atual" : "mesmas faixas, outra ordem";
  return [add && `+${add}`, rem && `−${rem}`].filter(Boolean).join(" ") + " faixas em relação ao atual";
}

function renderVersions() {
  const list = versions();
  $("#versionCount").textContent = list.length;
  $("#versionList").innerHTML = list.length ? list.map((v) => {
    const when = new Date(v.at).toLocaleString("pt-BR", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
    return `<li><span class="vname">${esc(v.name)}${v.auto ? ` <span class="vauto">(automática)</span>` : ""}</span>
      <span class="muted small">${v.ids.length} faixas · ${when} · ${esc(versionDiff(v))}</span>
      <span class="actions"><button data-restore="${v.id}">Restaurar</button><button data-vdel="${v.id}" title="apagar versão">✕</button></span></li>`;
  }).join("") : `<li class="muted small">Nenhuma versão ainda. Use "Salvar ordem" quando gostar de uma sequência.</li>`;
}

// Order before the last "Otimizar", kept until the set's tracks change (reordering is fine).
const sameMembers = (a, b) => a.length === b.length && [...a].sort().join() === [...b].sort().join();
function undoAvailable() {
  const u = store.get("setUndo", null);
  return !!u && sameMembers(u, S.set.map((i) => T(i).id)) && u.join() !== S.set.map((i) => T(i).id).join();
}

function renderSet() {
  saveSet();
  const list = $("#setList");
  const trans = S.set.slice(1).map((j, k) => S.eng.explain(S.set[k], j, DIRS.flow));
  const counts = { good: 0, warn: 0, hard: 0 };
  trans.forEach((t) => counts[t.status.level]++);
  const dur = S.set.reduce((s, i) => s + (T(i).length || 0), 0);
  const arc = setMode() === "arc";
  let styleLine = "";
  if (S.sm && S.set.length) {
    const mix = {};
    S.set.forEach((i) => styleInfo(i).styles.forEach((s) => { mix[s] = (mix[s] || 0) + 1; }));
    const jumps = S.set.slice(1).filter((j, k) => (trans[k].parts.style ?? 0) >= 0.6).length; // unrelated scenes
    styleLine = ` · estilos: ${Object.entries(mix).sort((a, b) => b[1] - a[1]).map(([s, n]) => `${s} ${n}`).join(", ")}` +
      ` · ${jumps} ${jumps === 1 ? "troca brusca" : "trocas bruscas"} de estilo`;
  }
  $("#setSummary").textContent = S.set.length
    ? `${S.set.length} faixas · ${fmtDur(dur)} · transições: ${counts.good} suaves, ${counts.warn} ok, ${counts.hard} difíceis` +
      (arc && S.set.length > 2 ? ` · distância média do arco: ${Math.round(S.eng.arcDeviation(S.set))} pts de energia` : "") +
      styleLine
    : "";
  $("#setOptimize").disabled = S.set.length < 3;
  $("#setUndo").hidden = !undoAvailable();
  $("#setSave").disabled = !S.set.length;
  renderVersions();
  spRender(SP.status());
  $("#setExport").disabled = !S.set.length;
  $("#setClear").disabled = !S.set.length;

  if (!S.set.length) {
    list.innerHTML = `<li class="empty">Set vazio. Adicione faixas com <b>+ Set</b> nas outras abas.</li>`;
    Plotly.purge($("#setCurve"));
    $("#setCurve").hidden = true;
    return;
  }
  $("#setCurve").hidden = false;
  list.innerHTML = S.set.map((i, k) => {
    const t = T(i);
    const tr = k ? `<li class="transition">${statusChip(trans[k - 1].status)} ${trans[k - 1].reasons.map(esc).join(" · ")}</li>` : "";
    return `${tr}<li class="set-row" draggable="true" data-k="${k}">
      <span class="handle" aria-hidden="true">⋮⋮</span><span class="num">${k + 1}</span>
      <div><div class="title">${esc(t.artist)} – ${esc(t.title)}</div>${trackMeta(t)}</div>
      <div class="actions"><button data-play="${i}" title="ouvir">▶</button><button data-cur="${i}" title="tornar faixa atual">◎</button>
        <button data-up="${k}" title="subir" ${k ? "" : "disabled"}>↑</button><button data-down="${k}" title="descer" ${k < S.set.length - 1 ? "" : "disabled"}>↓</button>
        <button data-del="${k}" title="remover">✕</button><button data-from="${k}" title="tocar o set a partir desta faixa">▶▶</button></div></li>`;
  }).join("");

  const ink = css("--text-secondary");
  const traces = [{
    type: "scatter", mode: "lines+markers", name: "energia do set", x: S.set.map((_, k) => k + 1), y: S.set.map((i) => T(i).energy),
    text: S.set.map((i) => hoverText(T(i))), hovertemplate: "%{x}. %{text}<extra></extra>",
    line: { color: css("--series-1"), width: 2 },
    marker: { size: 8, color: css("--series-1"), line: { width: 2, color: css("--surface-1") } },
  }];
  const n = S.set.length;
  if (arc && n > 1) {
    const xs = Array.from({ length: 41 }, (_, k) => 1 + (k / 40) * (n - 1));
    traces.unshift({
      type: "scatter", mode: "lines", name: "curva-alvo do arco", x: xs, y: xs.map((x) => arcTarget((x - 1) / (n - 1))),
      hoverinfo: "skip", line: { color: css("--muted"), width: 2, dash: "dash" },
    });
  }
  Plotly.react($("#setCurve"), traces, plotLayout({
    showlegend: traces.length > 1,
    legend: { orientation: "h", x: 0, y: 1.18, font: { color: ink } },
    margin: { l: 48, r: 16, t: traces.length > 1 ? 30 : 10, b: 36 },
    xaxis: { ...plotLayout().xaxis, title: { text: "posição no set", font: { color: ink } }, dtick: 1 },
    yaxis: { ...plotLayout().yaxis, title: { text: "Energia", font: { color: ink } }, range: [-5, 105] },
  }), { ...plotConfig, scrollZoom: false });
}

function initSet() {
  const list = $("#setList");
  const move = (from, to) => {
    const [x] = S.set.splice(from, 1);
    S.set.splice(to, 0, x);
    renderSet();
  };
  list.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    const d = b.dataset;
    if (d.play) play(Number(d.play));
    else if (d.cur) setCurrent(Number(d.cur));
    else if (d.up) move(Number(d.up), Number(d.up) - 1);
    else if (d.down) move(Number(d.down), Number(d.down) + 1);
    else if (d.del) { S.set.splice(Number(d.del), 1); renderSet(); }
    else if (d.from) startSet(Number(d.from));
  });
  let dragK = null;
  list.addEventListener("dragstart", (e) => {
    const row = e.target.closest(".set-row");
    if (!row) return;
    dragK = Number(row.dataset.k);
    row.classList.add("dragging");
    e.dataTransfer.effectAllowed = "move";
  });
  list.addEventListener("dragover", (e) => {
    const row = e.target.closest(".set-row");
    if (dragK === null || !row) return;
    e.preventDefault();
    $$(".drop-before", list).forEach((r) => r.classList.remove("drop-before"));
    row.classList.add("drop-before");
  });
  list.addEventListener("drop", (e) => {
    const row = e.target.closest(".set-row");
    if (dragK === null || !row) return;
    e.preventDefault();
    let to = Number(row.dataset.k);
    if (to > dragK) to -= 1;
    const from = dragK;
    dragK = null;
    move(from, to);
  });
  list.addEventListener("dragend", () => { dragK = null; $$(".dragging,.drop-before", list).forEach((r) => r.classList.remove("dragging", "drop-before")); });

  const mode = $("#setMode");
  mode.value = setMode();
  mode.onchange = () => { store.set("setMode", mode.value); renderSet(); };
  $("#setOptimize").onclick = () => {
    // Keep the hand-made order; a second optimize in a row keeps the original, not the optimized one.
    if (!undoAvailable()) store.set("setUndo", S.set.map((i) => T(i).id));
    saveVersion("antes de otimizar", true);
    S.set = setMode() === "arc" ? S.eng.optimizeArc(S.set) : S.eng.optimize(S.set, DIRS.flow);
    renderSet();
  };
  $("#setUndo").onclick = () => {
    if (!undoAvailable()) return;
    S.set = store.get("setUndo", []).map((id) => S.eng.index.get(id));
    store.set("setUndo", null);
    renderSet();
  };
  $("#setClear").onclick = () => {
    if (!confirm("Limpar o set inteiro? (ele fica guardado em \"Versões salvas\")")) return;
    saveVersion("antes de limpar", true);
    S.set = [];
    renderSet();
  };
  $("#setSave").onclick = () => {
    const now = new Date().toLocaleString("pt-BR", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
    const name = prompt("Nome desta versão do set:", `Set ${now} · ${S.set.length} faixas`);
    if (name === null) return;
    const before = versions().length;
    saveVersion(name.trim() || `Set ${now}`);
    if (versions().length === before) { // identical to the latest auto version: keep it as a named one
      const list = versions();
      list[0] = { ...list[0], name: name.trim() || list[0].name, auto: false };
      store.set("setVersions", list);
    }
    $("#setVersions").open = true;
    renderSet();
  };
  $("#versionList").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.restore) {
      const v = versions().find((x) => String(x.id) === b.dataset.restore);
      if (!v) return;
      saveVersion("antes de restaurar", true);
      S.set = v.ids.map((id) => S.eng.index.get(id)).filter((i) => i !== undefined); // songs gone from the library are skipped
      store.set("setUndo", null);
      renderSet();
    } else if (b.dataset.vdel) {
      store.set("setVersions", versions().filter((x) => String(x.id) !== b.dataset.vdel));
      renderSet();
    }
  });
  $("#setExport").onclick = () => {
    const lines = ["#EXTM3U", ...S.set.flatMap((i) => {
      const t = T(i);
      return [`#EXTINF:${t.length || -1},${t.artist} - ${t.title}`, t.path.replace(/\//g, "\\")];
    })];
    const blob = new Blob([lines.join("\r\n") + "\r\n"], { type: "audio/x-mpegurl" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `set-${new Date().toISOString().slice(0, 10)}.m3u8`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
}

// ------------------------------------------------------------------ tocar set

const SP = new SetPlayer({ onChange: (st) => spRender(st), onEnd: () => spRender(SP.status()) });
let spTracks = []; // the set as it was when playback started

const spMode = () => store.get("spMode", "preview");
const spFade = () => store.get("spFade", 8);

function startSet(from = 0) {
  if (!S.set.length) return;
  player.pause(); // the header preview player, the set player and the mix never play together
  mixPlayer.pause();
  spTracks = S.set.map((i) => T(i));
  SP.start(spTracks, { mode: spMode(), fade: spFade(), from });
}

function spRender(st) {
  const playing = st.state !== "stopped";
  $(".sp-controls").hidden = !playing;
  $(".sp-bar").hidden = !playing;
  $("#spPlay").hidden = playing;
  $("#spToggle").textContent = st.state === "paused" ? "▶" : "⏸";
  $$(".set-row").forEach((r) => r.classList.remove("playing"));
  const status = $("#spStatus");
  if (!playing) {
    const n = S.set.length;
    status.textContent = n < 2 ? "" : `≈ ${Math.round(planDuration(buildPlan(S.set.map((i) => T(i)), spMode(), spFade()), spFade()) / 60)} min ` +
      (spMode() === "preview" ? `para ouvir as ${n - 1} transições` : "de set");
    return;
  }
  const t = spTracks[st.track];
  const row = $$(".set-row").find((r) => T(S.set[Number(r.dataset.k)])?.id === t.id);
  row?.classList.add("playing");
  const n = spTracks.length;
  status.textContent = st.part === "full" ? `${st.track + 1}/${n} · ${t.artist} – ${t.title}`
    : st.part === "outro" ? `transição ${st.track + 1}→${st.track + 2} · final de “${t.title}”`
    : `transição ${st.track}→${st.track + 1} · começo de “${t.title}”`;
  if (st.state === "paused") status.textContent += " (pausado)";
}

function initSetPlayer() {
  const mode = $("#spMode"), fade = $("#spFade");
  mode.value = spMode();
  fade.value = String(spFade());
  mode.onchange = () => { store.set("spMode", mode.value); spRender(SP.status()); };
  fade.onchange = () => { store.set("spFade", Number(fade.value)); spRender(SP.status()); };
  $("#spPlay").onclick = () => startSet(0);
  $("#spToggle").onclick = () => SP.toggle();
  $("#spNext").onclick = () => SP.next();
  $("#spPrev").onclick = () => SP.prev();
  $("#spStop").onclick = () => SP.stop();
  player.addEventListener("play", () => { if (SP.state === "playing") SP.toggle(); });
  setInterval(() => {
    const st = SP.status();
    if (st.state === "stopped" || !SP.plan.length) return;
    const seg = SP.plan[st.segment];
    const frac = Math.min(1, Math.max(0, (st.time - seg.start) / Math.max(1, seg.end - seg.start)));
    $("#spProgress").style.width = `${((st.segment + frac) / st.segments) * 100}%`;
  }, 300);
}

const Phone = { onPC: false, lanUrl: null }; // lanUrl set when opened with abrir_no_celular.bat

async function initPhone() {
  const btn = $("#phoneBtn");
  if (!served) { btn.hidden = true; return; }
  let info;
  try {
    const r = await fetch("lan-info", { cache: "no-store" });
    if (!r.ok) { btn.hidden = true; return; } // opened from the phone itself: nothing to show
    info = await r.json();
  } catch { btn.hidden = true; return; }
  Phone.onPC = true;
  Phone.lanUrl = info.url;
  renderMixList();
  btn.onclick = () => {
    const on = !!info.url;
    $("#phoneOn").hidden = !on;
    $("#phoneOff").hidden = on;
    if (on) {
      $("#phoneQr").src = `qr.svg?${Date.now()}`;
      $("#phoneUrl").textContent = info.url;
    }
    $("#phoneDialog").showModal();
  };
}

// ------------------------------------------------------------------ mix em arquivo

const Mix = { list: [], polling: null, nowIdx: -1, playing: null };
const mixPlayer = $("#mixPlayer");

function mixLabel(m) {
  const when = new Date(m.created).toLocaleString("pt-BR", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
  return {
    name: m.mode === "full" ? "Set completo" : "Só as transições",
    info: `${m.tracks} faixas · ${fmtDur(m.duration)} · ${(m.size / 1048576).toFixed(0)} MB · ${when}`,
  };
}

async function refreshMixes() {
  if (!served) return;
  try { Mix.list = await (await fetch("mixes", { cache: "no-store" })).json(); } catch { Mix.list = []; }
  renderMixList();
}

function renderMixList() {
  const ul = $("#mixList");
  if (!ul) return;
  ul.innerHTML = Mix.list.map((m) => {
    const l = mixLabel(m);
    return `<li><span class="mname">${l.name}</span><span class="muted small">${l.info}</span>
      <span class="actions">
        <button data-mixplay="${esc(m.file)}">${Mix.playing === m.file && !mixPlayer.paused ? "⏸ Pausar" : "▶ Ouvir"}</button>
        <a class="btn" href="mixes/${esc(m.file)}?download=1" download="${esc(m.file)}">⬇ Baixar</a>
        ${Phone.onPC ? `<button data-mixqr="${esc(m.file)}">📱 QR</button>` : ""}
      </span></li>`;
  }).join("");
}

async function makeMix() {
  if (S.set.length < 2) return;
  $("#mixMake").disabled = true;
  $("#mixStatus").textContent = "começando…";
  try {
    const r = await (await fetch("mix", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids: S.set.map((i) => T(i).id), mode: spMode(), fade: spFade() }),
    })).json();
    if (r.error) { $("#mixStatus").textContent = r.error; $("#mixMake").disabled = false; return; }
  } catch (e) { $("#mixStatus").textContent = `erro: ${e.message}`; $("#mixMake").disabled = false; return; }
  pollMix();
}

function pollMix() {
  clearInterval(Mix.polling);
  Mix.polling = setInterval(async () => {
    let st;
    try { st = await (await fetch("mix-status", { cache: "no-store" })).json(); } catch { return; }
    const box = $("#mixStatus");
    if (st.state === "running") {
      box.textContent = `gerando… ${Math.round((100 * st.done) / Math.max(1, st.total))}%`;
      $("#mixMake").disabled = true;
      return;
    }
    clearInterval(Mix.polling);
    $("#mixMake").disabled = S.set.length < 2;
    if (st.state === "done") { box.textContent = "pronto ✓"; refreshMixes(); }
    else if (st.state === "error") box.textContent = `não consegui gerar: ${st.error}`;
    else box.textContent = "";
  }, 1000);
}

function playMix(file) {
  if (Mix.playing === file && !mixPlayer.paused) { mixPlayer.pause(); return; }
  player.pause();
  if (SP.state === "playing") SP.toggle();
  if (Mix.playing !== file) { mixPlayer.src = `mixes/${file}`; Mix.playing = file; Mix.nowIdx = -1; }
  mixPlayer.hidden = false;
  mixPlayer.play().catch(() => {});
}

function mixNowPlaying() {
  const m = Mix.list.find((x) => x.file === Mix.playing);
  if (!m) return;
  const t = mixPlayer.currentTime, tl = m.tracklist;
  let k = 0;
  while (k + 1 < tl.length && tl[k + 1].t <= t) k++;
  if (k === Mix.nowIdx) return;
  Mix.nowIdx = k;
  $("#mixNow").innerHTML = `tocando no mix: <b>${esc(tl[k].artist)} – ${esc(tl[k].title)}</b> <span class="muted">(${k + 1}/${tl.length})</span>`;
  if ("mediaSession" in navigator) {
    navigator.mediaSession.metadata = new MediaMetadata({ title: tl[k].title, artist: tl[k].artist, album: `Sound Families · ${mixLabel(m).name}` });
  }
}

function showMixQr(file) {
  const on = !!Phone.lanUrl;
  $("#qrOn").hidden = !on;
  $("#qrOff").hidden = on;
  if (on) {
    $("#qrImg").src = `qr.svg?path=${encodeURIComponent(`/mixes/${file}?download=1`)}&t=${Date.now()}`;
    const m = Mix.list.find((x) => x.file === file);
    $("#qrName").textContent = m ? `${mixLabel(m).name} · ${mixLabel(m).info}` : file;
    $("#qrHint").textContent = "No iPhone o arquivo vai para o app Arquivos (Downloads). No Android, para a pasta Downloads.";
  }
  $("#qrDialog").showModal();
}

function initMix() {
  $("#mixMake").onclick = makeMix;
  $("#mixList").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    if (b.dataset.mixplay) playMix(b.dataset.mixplay);
    else if (b.dataset.mixqr) showMixQr(b.dataset.mixqr);
  });
  mixPlayer.addEventListener("timeupdate", mixNowPlaying);
  mixPlayer.addEventListener("play", () => { player.pause(); if (SP.state === "playing") SP.toggle(); renderMixList(); });
  mixPlayer.addEventListener("pause", renderMixList);
  player.addEventListener("play", () => mixPlayer.pause());
  if (!served) { $("#mixBox").hidden = true; return; }
  refreshMixes();
  pollMix(); // a mix may already be rendering (started from the other device)
}

// ------------------------------------------------------------------ boot

// ------------------------------------------------------------------ 6. estilos

const ST = { pending: new Map(), view: "todo", style: "" }; // pending: track index -> Set of chosen styles

async function loadStyles() {
  if (!served) return;
  try {
    const [escuta, styles] = await Promise.all([
      fetch("escuta.json", { cache: "no-cache" }).then((r) => (r.ok ? r.json() : null)),
      fetch("estilos", { cache: "no-store" }).then((r) => (r.ok ? r.json() : null)),
    ]);
    if (escuta && styles?.taxonomy?.length) {
      S.sm = new StyleModel(S.eng.tracks, escuta, styles);
      plugStyles();
      $$("[data-hlmode] [data-v=\"style\"]").forEach((b) => { b.hidden = false; });
    }
  } catch { /* tab shows how to enable it */ }
  updateStyleBadge();
}

function updateStyleBadge() {
  const n = S.sm ? S.eng.tracks.filter((_, i) => !S.sm.reviewed(i)).length : 0;
  $("#stBadge").textContent = n;
  $("#stBadge").hidden = !n;
}

const chosenFor = (i) => ST.pending.get(i) ?? new Set(S.sm.styles(i));

async function saveStyle(i) {
  const L = S.sm.setStyles(i, [...chosenFor(i)]);
  ST.pending.delete(i);
  plugStyles(); // transition costs depend on styles: drop the cached matrices
  try {
    await fetch("estilos", { method: "POST", headers: { "Content-Type": "application/json" },
                             body: JSON.stringify({ labels: { [T(i).id]: L } }) });
  } catch { /* kept locally until the next save */ }
}

function styleRow(i) {
  const t = T(i), sm = S.sm, done = sm.reviewed(i), chosen = chosenFor(i);
  const sc = sm.scores[i];
  const v = sm.voice(i);
  const voice = !v ? "" : v.has ? `voz ${v.lang && v.lang !== "?" ? v.lang : ""}` : "instrumental";
  const chips = [...new Set([...chosen, ...(done ? [] : sm.suggest(i).map((x) => x.style))])].map((s) =>
    `<button class="st-chip" data-i="${i}" data-s="${esc(s)}" aria-pressed="${chosen.has(s)}">${esc(s)}` +
    (done ? "" : `<span class="pct">${Math.round(sc[s] * 100)}%</span>`) + `</button>`).join("");
  const others = sm.taxonomy.filter((s) => !chosen.has(s));
  return `<div class="st-row${done ? " done" : ""}" data-row="${i}">
    <button data-play="${i}" title="ouvir">▶</button>
    <div><div class="title">${esc(t.artist)} – ${esc(t.title)}</div>
      <div class="hint">${t.bpm} BPM · ${esc(t.key)} · energia ${t.energy} · ${esc(voice)} · Discogs: ${esc(sm.discogs(i).join(", "))}
      ${v?.lyrics ? ` · “${esc(v.lyrics.slice(0, 50))}”` : ""}</div></div>
    <span class="sure">${done ? "✓ revisada" : `certeza ${Math.round(sm.confidence(i) * 100)}%`}</span>
    <div class="pick">${chips}
      <select data-add="${i}" aria-label="adicionar estilo"><option value="">+ estilo</option>${others.map((s) => `<option>${esc(s)}</option>`).join("")}</select>
      ${done ? "" : `<button class="ok" data-ok="${i}" title="confirmar estes estilos">✓ confirmar</button>`}
    </div></div>`;
}

function renderStyles() {
  const list = $("#stList");
  if (!S.sm) {
    list.innerHTML = `<div class="empty">A análise de estilo ainda não está disponível. Rode <code>uv run python escuta.py</code>
      e abra o app pelo <code>abrir_mapa.bat</code>.</div>`;
    return;
  }
  const sm = S.sm, n = S.eng.n;
  const view = $("#stView"), sel = $("#stStyle");
  view.value = ST.view;
  sel.innerHTML = `<option value="">todos</option>` + sm.taxonomy.map((s) =>
    `<option value="${esc(s)}">${esc(s)} (${sm.examples[s]} ex.)</option>`).join("");
  sel.value = ST.style;
  view.onchange = () => { ST.view = view.value; renderStyles(); };
  sel.onchange = () => { ST.style = sel.value; renderStyles(); };
  const reviewed = S.eng.tracks.filter((_, i) => sm.reviewed(i)).length;
  $("#stProgress").textContent = `${reviewed} de ${n} revisadas`;
  updateStyleBadge();

  let idx = S.eng.tracks.map((_, i) => i).filter((i) => (ST.view === "done") === sm.reviewed(i));
  if (ST.style) idx = idx.filter((i) => sm.styles(i).includes(ST.style));
  const y = window.scrollY;
  if (ST.view === "todo") {
    const groups = new Map();
    for (const i of idx) {
      const g = sm.suggest(i)[0].style;
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(i);
    }
    const order = [...groups.entries()].sort((a, b) => b[1].length - a[1].length);
    list.innerHTML = order.map(([g, items]) => {
      items.sort((a, b) => sm.confidence(b) - sm.confidence(a));
      return `<div class="st-group"><h3>${esc(g)}</h3><span class="muted small">${items.length} sugeridas · ${sm.examples[g]} exemplos seus</span>
        <button data-okall="${esc(g)}" title="confirma a sugestão de cada faixa deste grupo">✓ confirmar as ${items.length}</button></div>` +
        items.map(styleRow).join("");
    }).join("") || `<div class="empty">Tudo revisado. 🎉</div>`;
  } else {
    if (ST.view === "doubt") idx.sort((a, b) => sm.confidence(a) - sm.confidence(b));
    list.innerHTML = idx.map(styleRow).join("") || `<div class="empty">Nada aqui.</div>`;
  }
  window.scrollTo(0, y);
}

function initStyles() {
  const list = $("#stList");
  list.addEventListener("click", async (e) => {
    const b = e.target.closest("button");
    if (!b || !S.sm) return;
    if (b.dataset.play) return play(Number(b.dataset.play));
    if (b.dataset.s) { // toggle a style
      const i = Number(b.dataset.i), set = new Set(chosenFor(i));
      set.has(b.dataset.s) ? set.delete(b.dataset.s) : set.add(b.dataset.s);
      ST.pending.set(i, set);
      if (S.sm.reviewed(i)) await saveStyle(i); // already reviewed: edits save right away
      return renderStyles();
    }
    if (b.dataset.ok) {
      const i = Number(b.dataset.ok);
      if (!chosenFor(i).size) return alert("Escolha pelo menos um estilo.");
      await saveStyle(i);
      return renderStyles();
    }
    if (b.dataset.okall) {
      const group = b.dataset.okall;
      const items = S.eng.tracks.map((_, i) => i).filter((i) => !S.sm.reviewed(i) && S.sm.suggest(i)[0].style === group);
      if (!confirm(`Confirmar a sugestão de ${items.length} faixas em "${group}"?`)) return;
      for (const i of items) await saveStyle(i);
      return renderStyles();
    }
  });
  list.addEventListener("change", async (e) => {
    const s = e.target.closest("select[data-add]");
    if (!s || !s.value) return;
    const i = Number(s.dataset.add), set = new Set(chosenFor(i));
    set.add(s.value);
    ST.pending.set(i, set);
    if (S.sm.reviewed(i)) await saveStyle(i);
    renderStyles();
  });
}

async function boot() {
  if (!served) $("#warn").hidden = false;
  const data = await (await fetch("biblioteca.json", { cache: "no-cache" })).json();
  S.data = data;
  S.eng = new Engine(data);
  const drift = S.eng.selfTest();
  if (drift > 1e-3) console.warn(`cost.js differs from ordem.py by up to ${drift.toFixed(4)}`);
  const nNew = data.tracks.filter(isNew).length, nUnclear = data.tracks.filter((t) => t.unclear).length;
  $("#libinfo").textContent = `${data.tracks.length} faixas · ${data.families.length} famílias` +
    (nNew ? ` · ${nNew} novas` : "") + (nUnclear ? ` · ${nUnclear} sem família clara` : "");

  await Sync.init(); // shared set from the computer before anything reads it
  setInterval(() => Sync.pull(), 4000);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) Sync.pull(); });

  const byId = (id) => S.eng.index.get(id);
  S.cur = byId(store.get("cur", null)) ?? null;
  S.set = (store.get("set", []) || []).map(byId).filter((i) => i !== undefined);
  S.hl = store.get("hl", []).filter((f) => data.families.some((x) => x.id === f)).slice(0, 3);
  S.hlp = store.get("hlp", []).filter((p) => p >= 0 && p < data.phases.length).slice(0, 3);
  S.hlMode = store.get("hlMode", "family");
  S.hls = store.get("hls", []).slice(0, 3);
  S.next.style = store.get("nextStyle", "any");
  $("#setCount").textContent = S.set.length;

  initSearch();
  initSet();
  initSetPlayer();
  initMix();
  initPhone();
  initStyles();
  await loadStyles();
  wireCardActions($("#nextList"));
  $$(".tabs button").forEach((b) => { b.onclick = () => showTab(b.dataset.tab); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
  showTab(store.get("tab", "next"));
}

boot().catch((e) => {
  document.querySelector("main").innerHTML = `<div class="empty">Não consegui carregar a biblioteca: ${esc(e.message)}</div>`;
  console.error(e);
});
