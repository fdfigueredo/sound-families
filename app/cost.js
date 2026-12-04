// Transition logic shared by every tab. Mirrors ordem.py (weights and cost shapes come
// from biblioteca.json); `selfTest` checks this file against costs computed in Python.

export const DIRS = { flow: "flow", rise: "rise", keep: "keep", up: "up", down: "down" };

export class Engine {
  constructor(data) {
    this.d = data;
    this.tracks = data.tracks;
    this.n = data.tracks.length;
    this.w = data.weights;
    this.index = new Map(this.tracks.map((t, i) => [t.id, i]));
    this.cam = this.tracks.map((t) => parseCamelot(t.key));
    this.styleOf = null; // i -> {styles: string[], sure: bool}; set by the app once styles load
  }

  /** Plug in the user's styles (Estilos tab). Clears cached cost matrices. */
  setStyles(styleOf) {
    this.styleOf = styleOf;
    this._m = {};
  }

  /** 0 same style, 0.4 neighbouring styles, 1 unrelated; softened when a style is only a suggestion. */
  styleCost(i, j) {
    if (!this.styleOf) return 0;
    const a = this.styleOf(i), b = this.styleOf(j);
    if (!a.styles.length || !b.styles.length) return 0;
    let c = 1;
    for (const x of a.styles) {
      for (const y of b.styles) {
        if (x === y) c = 0;
        else if (STYLE_NEIGHBOURS[x]?.includes(y) || STYLE_NEIGHBOURS[y]?.includes(x)) c = Math.min(c, 0.4);
      }
    }
    // a suggested style counts a little less than a confirmed one
    return c * (a.sure && b.sure ? 1 : a.sure || b.sure ? 0.85 : 0.7);
  }

  styleReason(i, j) {
    if (!this.styleOf) return null;
    const a = this.styleOf(i), b = this.styleOf(j);
    if (!a.styles.length || !b.styles.length) return null;
    const shared = a.styles.find((s) => b.styles.includes(s));
    const guess = a.sure && b.sure ? "" : " (estilo sugerido)";
    if (shared) return `mesmo estilo: ${shared}${guess}`;
    const c = this.styleCost(i, j) / (a.sure && b.sure ? 1 : a.sure || b.sure ? 0.85 : 0.7);
    return `${c < 1 ? "estilos vizinhos" : "muda de estilo"}: ${a.styles[0]} → ${b.styles[0]}${guess}`;
  }

  sound(i, j) {
    return this.d.sound[i * this.n + j];
  }

  keyCost(i, j) {
    let k = keyCost(this.cam[i], this.cam[j]);
    if (this.tracks[i].keyEst || this.tracks[j].keyEst) {
      const trust = this.d.estimatedKeyTrust;
      k = trust * k + (1 - trust) * 0.5;
    }
    return k;
  }

  /** Cost of mixing track i into track j. `dir` shapes the energy term (see energyCost). */
  cost(i, j, dir = DIRS.flow) {
    const a = this.tracks[i], b = this.tracks[j];
    const parts = {
      key: this.keyCost(i, j),
      bpm: bpmCost(a.bpm, b.bpm),
      sound: this.sound(i, j),
      energy: energyCost(a.energy, b.energy, dir),
    };
    // Choosing a direction makes energy matter more than in the default flow.
    const we = dir === DIRS.up || dir === DIRS.down || dir === DIRS.keep ? 0.25 : this.w.energy;
    let total = this.w.key * parts.key + this.w.bpm * parts.bpm + this.w.sound * parts.sound + we * parts.energy;
    if (this.styleOf) {
      // Style on top of ordem.py's cost: smooth key/BPM no longer hides a jump between unrelated scenes.
      parts.style = this.styleCost(i, j);
      total += W_STYLE * parts.style;
    }
    return { total, parts };
  }

  status(total) {
    if (total <= 0.25) return { level: "good", icon: "✓", label: "suave" };
    if (total <= this.d.hard) return { level: "warn", icon: "~", label: "ok" };
    return { level: "hard", icon: "!", label: "difícil" };
  }

  /** Short human reasons, best first. */
  explain(i, j, dir = DIRS.flow) {
    const a = this.tracks[i], b = this.tracks[j];
    const { total, parts } = this.cost(i, j, dir);
    const out = [];
    out.push(keyReason(this.cam[i], this.cam[j], a.key, b.key) + (a.keyEst || b.keyEst ? " (tom estimado)" : ""));
    out.push(bpmReason(a.bpm, b.bpm));
    if (parts.sound < 0.35) out.push("som muito parecido");
    else if (parts.sound > 0.75) out.push("som bem diferente");
    const de = b.energy - a.energy;
    out.push(de === 0 ? "mesma energia" : `energia ${de > 0 ? "+" : ""}${de}`);
    const sr = this.styleReason(i, j);
    if (sr) out.unshift(sr);
    let status = this.status(total);
    // A big energy drop is felt on the floor even when key and BPM fit perfectly.
    if (de <= -30 && status.level === "good") status = this.status(this.d.hard);
    return { total, parts, status, reasons: out };
  }

  /** Best next tracks after i. */
  next(i, { dir = DIRS.keep, family = null, phase = null, exclude = new Set(), limit = 8 } = {}) {
    const res = [];
    for (let j = 0; j < this.n; j++) {
      if (j === i || exclude.has(j)) continue;
      if (family !== null && this.tracks[j].family !== family) continue;
      if (phase !== null && this.tracks[j].phase !== phase) continue;
      const de = this.tracks[j].energy - this.tracks[i].energy;
      if ((dir === DIRS.up && de < 2) || (dir === DIRS.down && de > -2)) continue; // the direction is a promise
      res.push({ j, ...this.explain(i, j, dir) });
    }
    res.sort((x, y) => x.total - y.total);
    return res.slice(0, limit);
  }

  /**
   * Cheapest route from `start` to any track in `targets` with at most `maxHops` steps.
   * mode "gradual": only smooth-ish steps, small per-step penalty (more tracks, all soft).
   * mode "rapido": any step allowed, big per-step penalty (few tracks, bolder moves).
   * Returns up to `alternatives` routes that share no intermediate track.
   */
  routes(start, targets, { mode = "gradual", dir = DIRS.flow, exclude = new Set(), maxHops = 6, alternatives = 3 } = {}) {
    const hop = mode === "rapido" ? 0.25 : 0.03;
    const cap = mode === "rapido" ? Infinity : 0.36;
    const banned = new Set(exclude);
    banned.delete(start);
    const targetSet = new Set([...targets].filter((t) => t !== start && !banned.has(t)));
    const found = [];
    for (let r = 0; r < alternatives; r++) {
      const path = this._layeredShortest(start, targetSet, banned, hop, cap, dir, maxHops);
      if (!path) break;
      found.push(this.describePath(path, dir));
      path.slice(1, -1).forEach((k) => banned.add(k));
      if (path.length === 2) { targetSet.delete(path[1]); banned.add(path[1]); } // direct hop: find another way next
    }
    return found;
  }

  /** Full cost matrix for a direction, cached (row i = from track i). */
  matrix(dir = DIRS.flow) {
    this._m ??= {};
    if (!this._m[dir]) {
      const n = this.n, M = new Float64Array(n * n);
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) M[i * n + j] = this.cost(i, j, dir).total;
      this._m[dir] = M;
    }
    return this._m[dir];
  }

  _layeredShortest(start, targets, banned, hop, cap, dir, maxHops) {
    const n = this.n, M = this.matrix(dir);
    let dist = new Float64Array(n).fill(Infinity);
    dist[start] = 0;
    const prev = []; // prev[h][j] = predecessor at layer h
    let best = null;
    for (let h = 1; h <= maxHops; h++) {
      const nd = new Float64Array(n).fill(Infinity);
      const pv = new Int32Array(n).fill(-1);
      for (let i = 0; i < n; i++) {
        if (dist[i] === Infinity || (h > 1 && targets.has(i))) continue; // routes end at the first target
        for (let j = 0; j < n; j++) {
          if (j === i || j === start || banned.has(j)) continue;
          if (h === maxHops && !targets.has(j)) continue; // last layer can only land on a target
          const c = M[i * n + j];
          if (c > cap) continue;
          const v = dist[i] + c + hop;
          if (v < nd[j]) { nd[j] = v; pv[j] = i; }
        }
      }
      prev.push(pv);
      for (const t of targets) {
        if (nd[t] < Infinity && (!best || nd[t] < best.cost)) best = { cost: nd[t], layer: h, end: t };
      }
      dist = nd;
    }
    if (!best) return null;
    const path = [best.end];
    for (let h = best.layer; h >= 1; h--) path.unshift(prev[h - 1][path[0]]);
    return path;
  }

  describePath(path, dir = DIRS.flow) {
    const steps = path.map((j, k) => (k === 0 ? { j } : { j, ...this.explain(path[k - 1], j, dir) }));
    const costs = steps.slice(1).map((s) => s.total);
    return {
      path, steps,
      avg: costs.length ? costs.reduce((a, b) => a + b, 0) / costs.length : 0,
      worst: costs.length ? Math.max(...costs) : 0,
    };
  }

  /** Mix order for a set (first track fixed): greedy start + 2-opt + or-opt, as ordem.py. */
  optimize(list, dir = DIRS.flow) {
    const n = list.length;
    if (n < 3) return list.slice();
    const C = list.map((a) => list.map((b) => (a === b ? 0 : this.cost(a, b, dir).total)));
    let path = [0];
    const left = new Set(list.map((_, k) => k).slice(1));
    while (left.size) {
      const last = path[path.length - 1];
      let bestK = null;
      for (const k of left) if (bestK === null || C[last][k] < C[last][bestK]) bestK = k;
      path.push(bestK);
      left.delete(bestK);
    }
    const total = (p) => p.slice(1).reduce((s, k, x) => s + C[p[x]][k], 0);
    let best = total(path), improved = true;
    while (improved) {
      improved = false;
      for (let i = 1; i < n - 1; i++) {
        for (let j = i + 1; j < n; j++) {
          const cand = [...path.slice(0, i), ...path.slice(i, j + 1).reverse(), ...path.slice(j + 1)];
          const c = total(cand);
          if (c < best - 1e-9) { path = cand; best = c; improved = true; }
        }
      }
      for (const size of [1, 2, 3]) {
        for (let i = 1; i + size <= n; i++) {
          const seg = path.slice(i, i + size), rest = [...path.slice(0, i), ...path.slice(i + size)];
          for (let j = 1; j <= rest.length; j++) {
            const cand = [...rest.slice(0, j), ...seg, ...rest.slice(j)];
            const c = total(cand);
            if (c < best - 1e-9) { path = cand; best = c; improved = true; }
          }
        }
      }
    }
    return path.map((k) => list[k]);
  }

  /** How badly track i fits position p (0 = opening, 1 = last track) of a classic set arc. */
  arcPenalty(i, p) {
    const t = this.tracks[i], last = this.d.phases.length - 1; // phases: warm-up ... closing
    let pen = Math.abs(t.energy - arcTarget(p)) / 100;
    if (t.phase === last && p < 0.75) pen += 0.15 + 0.3 * (0.75 - p);   // closers belong at the end
    if (t.phase === 0 && p > 0.4) pen += 0.3 + 0.6 * (p - 0.4);         // warm-up tracks at the start
    return pen;
  }

  /**
   * Order for a whole set following warm-up → peak → closing (see arcTarget), while keeping
   * transitions smooth. Objective = Σ transition cost + ARC_WEIGHT · Σ arc penalty.
   * Greedy fill by position, then pair swaps and short-run moves until nothing improves.
   */
  optimizeArc(list) {
    const n = list.length;
    if (n < 3) return list.slice();
    const M = this.matrix(DIRS.flow), N = this.n;
    // In an arc, a lone spike (9 → 77 → 16) breaks the story even if key and BPM fit.
    const jump = (a, b) => Math.min(1, Math.max(0, Math.abs(this.tracks[list[b]].energy - this.tracks[list[a]].energy) - 20) / 40);
    const tc = (a, b) => M[list[a] * N + list[b]] + JUMP_WEIGHT * jump(a, b);
    const pos = (k) => k / (n - 1);
    const ap = list.map((i) => Array.from({ length: n }, (_, k) => this.arcPenalty(i, pos(k))));
    const score = (p) => {
      let s = 0;
      for (let k = 0; k < n; k++) s += ARC_WEIGHT * ap[p[k]][k] + (k ? tc(p[k - 1], p[k]) : 0);
      return s;
    };
    // Start 1: fill positions greedily. Start 2: energy ranks matched to the target curve.
    const greedy = [];
    const left = new Set(list.map((_, k) => k));
    for (let k = 0; k < n; k++) {
      let pick = null, pickV = Infinity;
      for (const c of left) {
        const v = ARC_WEIGHT * ap[c][k] + (k ? 0.5 * tc(greedy[k - 1], c) : 0);
        if (v < pickV) { pickV = v; pick = c; }
      }
      greedy.push(pick);
      left.delete(pick);
    }
    const byTarget = [...Array(n).keys()].sort((a, b) => arcTarget(pos(a)) - arcTarget(pos(b)));
    const byEnergy = list.map((_, k) => k).sort((a, b) => this.tracks[list[a]].energy - this.tracks[list[b]].energy);
    const ranked = new Array(n);
    byTarget.forEach((p, r) => { ranked[p] = byEnergy[r]; });

    const improve = (path) => {
      let best = score(path), improved = true;
      while (improved) {
        improved = false;
        for (let a = 0; a < n - 1; a++) {
          for (let b = a + 1; b < n; b++) {
            const cand = path.slice();
            [cand[a], cand[b]] = [cand[b], cand[a]];
            const s = score(cand);
            if (s < best - 1e-9) { path = cand; best = s; improved = true; }
          }
        }
        for (const size of [1, 2, 3]) {
          for (let a = 0; a + size <= n; a++) {
            const seg = path.slice(a, a + size), rest = [...path.slice(0, a), ...path.slice(a + size)];
            for (let b = 0; b <= rest.length; b++) {
              const cand = [...rest.slice(0, b), ...seg, ...rest.slice(b)];
              const s = score(cand);
              if (s < best - 1e-9) { path = cand; best = s; improved = true; }
            }
          }
        }
      }
      return { path, best };
    };
    const [a, b] = [improve(greedy), improve(ranked)];
    return (a.best <= b.best ? a : b).path.map((k) => list[k]);
  }

  /** Mean distance (energy points) between a set and the arc target. */
  arcDeviation(list) {
    const n = list.length;
    if (n < 2) return 0;
    return list.reduce((s, i, k) => s + Math.abs(this.tracks[i].energy - arcTarget(k / (n - 1))), 0) / n;
  }

  /** Compare with costs computed in Python. Returns the worst absolute difference. */
  selfTest() {
    const styleOf = this.styleOf; // ordem.py has no style term: compare the shared part only
    this.styleOf = null;
    let worst = 0;
    for (const s of this.d.selftest || []) {
      const c = this.cost(s.i, s.j, s.rising ? DIRS.rise : DIRS.flow).total;
      worst = Math.max(worst, Math.abs(c - s.cost));
    }
    this.styleOf = styleOf;
    return worst;
  }
}

// ------------------------------------------------------------------ set arc

// ------------------------------------------------------------------ styles

// An unrelated style change costs about as much as a clashing key: a perfect key/BPM match into
// another scene must not beat a decent match within the same scene (the 1h30 warm-up lesson).
const W_STYLE = 0.35;

// Styles a DJ can move between without the floor feeling a change of scene (symmetric).
const STYLE_NEIGHBOURS = {
  "Funk / Bass BR": ["Funk House", "Funk Minimal", "Brasilidades"],
  "Funk House": ["Funk / Bass BR", "Funk Minimal", "Tech House", "House", "Brasilidades", "Afro / Latin House"],
  "Funk Minimal": ["Funk / Bass BR", "Funk House", "Minimal", "Brasilidades"],
  "Brasilidades": ["Funk House", "Afro / Latin House", "Deep House", "Downtempo / Dreamy", "Disco / Boogie"],
  "Tech House": ["House", "Deep House", "Minimal", "Funk House", "Afro / Latin House"],
  "House": ["Tech House", "Deep House", "Afro / Latin House", "Synth-pop / Disco-pop", "Disco / Boogie", "Italo Disco", "Funk House"],
  "Deep House": ["House", "Tech House", "Minimal", "Downtempo / Dreamy", "Afro / Latin House"],
  "French House": ["Synth-pop / Disco-pop", "Italo Disco", "Electroclash / Techno", "Downtempo / Dreamy"],
  "Italo Disco": ["Synth-pop / Disco-pop", "French House", "House", "Electroclash / Techno"],
  "Minimal": ["Tech House", "Deep House", "Electroclash / Techno"],
  "Electroclash / Techno": ["French House", "Italo Disco", "Minimal"],
  "Synth-pop / Disco-pop": ["Italo Disco", "French House", "House", "Disco / Boogie"],
  "Disco / Boogie": ["House", "Synth-pop / Disco-pop", "Italo Disco", "Brasilidades", "R&B / Soul"],
  "R&B / Soul": ["Disco / Boogie", "Downtempo / Dreamy"],
  "Downtempo / Dreamy": ["Deep House", "French House", "Brasilidades"],
  "Afro / Latin House": ["House", "Tech House", "Deep House", "Funk House", "Brasilidades"],
};

const ARC_WEIGHT = 1.0; // arc penalty vs transition cost (both ~0-1 per track)
const JUMP_WEIGHT = 0.4; // extra cost for energy jumps above 20 points between neighbours

/** Target energy at position p (0..1): warm-up ~20, climbing to a ~90 peak at 75%, closing ~50. */
export function arcTarget(p) {
  return p <= 0.75 ? 20 + 70 * Math.pow(p / 0.75, 1.3) : 90 - 40 * ((p - 0.75) / 0.25);
}

// ------------------------------------------------------------------ pure cost shapes (= ordem.py)

export function parseCamelot(key) {
  const m = /^(\d{1,2})([AB])$/.exec(key || "");
  return m ? [Number(m[1]), m[2]] : null;
}

function wheelStep(a, b) {
  const d = (((a - b) % 12) + 12) % 12;
  return Math.min(d, 12 - d);
}

export function keyCost(a, b) {
  if (!a || !b) return 0.5;
  const step = wheelStep(a[0], b[0]);
  if (step === 0) return a[1] === b[1] ? 0.0 : 0.1;
  if (step === 1 && a[1] === b[1]) return 0.1;
  if (step === 2 && a[1] === b[1]) return 0.5;
  if (step === 1) return 0.6;
  return 1.0;
}

function bpmDiff(a, b) {
  return Math.min(...[0.5, 1, 2].map((r) => Math.abs(a * r - b) / b));
}

export function bpmCost(a, b) {
  if (!a || !b) return 0.5;
  const diff = bpmDiff(a, b);
  if (diff <= 0.03) return 0.0;
  return Math.min(1.0, (diff - 0.03) / 0.05) + (diff > 0.08 ? 0.5 : 0.0);
}

export function energyCost(a, b, dir) {
  const delta = b - a;
  let cost;
  switch (dir) {
    case DIRS.rise: cost = Math.max(0, -delta - 10) / 30 + Math.max(0, delta - 25) / 50; break;
    case DIRS.up: cost = Math.max(0, -delta) / 30 + Math.max(0, 3 - delta) / 30 + Math.max(0, delta - 25) / 50; break;
    case DIRS.down: cost = Math.max(0, delta) / 30 + Math.max(0, delta + 3) / 30 + Math.max(0, -delta - 25) / 50; break;
    case DIRS.keep: cost = Math.max(0, Math.abs(delta) - 10) / 30; break;
    default: cost = Math.max(0, -delta - 10) / 30; // flow: only big drops hurt
  }
  return Math.min(cost, 1.0);
}

function keyReason(a, b, ka, kb) {
  if (!a || !b) return "tom desconhecido";
  const step = wheelStep(a[0], b[0]);
  if (step === 0) return a[1] === b[1] ? `mesmo tom (${ka})` : `relativo maior/menor (${ka}→${kb})`;
  if (step === 1 && a[1] === b[1]) return `vizinho na roda (${ka}→${kb})`;
  if (step === 2 && a[1] === b[1]) return `+2 na roda, "energy boost" (${ka}→${kb})`;
  if (step === 1) return `diagonal na roda (${ka}→${kb})`;
  return `tons distantes (${ka}→${kb})`;
}

function bpmReason(a, b) {
  if (!a || !b) return "BPM desconhecido";
  const direct = Math.abs(a - b) / b;
  const diff = bpmDiff(a, b);
  const pct = ((b - a) / a) * 100;
  if (diff < direct - 1e-9) return `meio/dobro de tempo (${a}→${b})`;
  if (diff <= 0.005) return `mesmo BPM (${b})`;
  return `${pct > 0 ? "+" : ""}${pct.toFixed(1)}% BPM (${a}→${b})`;
}
