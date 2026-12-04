// The user's own styles, suggested from what the models heard (escuta.json) and learned from the
// user's labels (estilos.json). Recomputed in the browser after every confirmation.
//
// score(style, track) = blend of
//   prior: the Discogs styles MAEST heard that mean this style (French House also uses the vocal language)
//   knn:   close to tracks the user said ARE this style, far from tracks the user said are NOT
// The more examples a style has, the more its score comes from the user's examples.

const PRIORS = {
  "Funk / Bass BR": ["Favela Funk", "Bass Music", "Miami Bass", "Footwork", "Baile Funk"],
  "Funk House": [],
  "Funk Minimal": [],
  "Brasilidades": ["MPB", "Samba", "Bossanova", "Batucada", "Baião", "Axé", "Forró", "Carimbó", "Lambada"],
  "Tech House": ["Tech House"],
  "House": ["House", "Garage House", "Hip-House", "Euro House", "Ghetto House", "Speed Garage", "UK Garage",
            "Bassline", "Electro House", "Progressive House", "Acid House", "Hard House"],
  "Deep House": ["Deep House"],
  "French House": ["Indie Pop", "Indie Rock", "Lo-Fi", "No Wave", "Surf", "Chanson", "Coldwave", "New Wave",
                   "Nu-Disco", "Synth-pop"],
  "Italo Disco": ["Italo-Disco", "Italo House", "Euro-Disco", "Italodance"],
  "Minimal": ["Minimal", "Minimal Techno", "Microhouse"],
  "Electroclash / Techno": ["Electroclash", "Techno", "Electro", "EBM", "Industrial", "Hard Techno", "Acid"],
  "Synth-pop / Disco-pop": ["Synth-pop", "Dance-pop", "Europop", "Hi NRG", "Euro-Disco"],
  "Disco / Boogie": ["Disco", "Boogie", "Nu-Disco", "Funk", "Beatdown"],
  "R&B / Soul": ["Soul", "Contemporary R&B", "Neo Soul", "RnB/Swing", "Rhythm & Blues"],
  "Downtempo / Dreamy": ["Downtempo", "Dream Pop", "Chillwave", "Ambient", "Trip Hop", "Balearic", "Leftfield"],
  "Afro / Latin House": ["Afrobeat", "African", "Afro-Cuban", "Latin", "Tribal House", "Tribal", "Cumbia",
                         "Salsa", "Afro House"],
};

const TOPK = 3;
const sigmoid = (x) => 1 / (1 + Math.exp(-x));

export class StyleModel {
  constructor(tracks, escuta, styles) {
    this.tracks = tracks;
    this.taxonomy = styles.taxonomy;
    this.labels = styles.labels || {};
    this.ear = tracks.map((t) => escuta[t.id] || null);
    this.n = tracks.length;
    // pairwise cosine similarity of the MAEST fingerprints (unit length): 164 x 164
    const E = this.ear.map((e) => (e ? e.e : null));
    this.sim = new Float32Array(this.n * this.n);
    for (let i = 0; i < this.n; i++) {
      for (let j = i; j < this.n; j++) {
        let s = 0;
        if (E[i] && E[j]) for (let k = 0; k < E[i].length; k++) s += E[i][k] * E[j][k];
        this.sim[i * this.n + j] = this.sim[j * this.n + i] = s;
      }
    }
    // Each track's own neighbourhood level (mean of its 5 closest tracks). Being "close to the examples"
    // only counts when it is about as close as the track usually is to its own neighbours; otherwise
    // a house track would be called Funk House just because funk is all the user has labelled so far.
    this.hood = Array.from({ length: this.n }, (_, i) => {
      const v = [];
      for (let j = 0; j < this.n; j++) if (j !== i) v.push(this.sim[i * this.n + j]);
      v.sort((a, b) => b - a);
      return v.slice(0, 5).reduce((a, b) => a + b, 0) / 5;
    });
    this.recompute();
  }

  label(i) { return this.labels[this.tracks[i].id] || null; }
  reviewed(i) { return !!this.label(i)?._ok; }

  prior(style, i) {
    const e = this.ear[i];
    if (!e) return 0;
    const names = new Set(PRIORS[style] || []);
    let p = 0;
    for (const [name, prob] of e.d) if (names.has(name)) p = Math.max(p, prob);
    if (style === "French House") {
      const fr = e.l === "fr" ? 1 : (e.lg === "fr" && e.lc >= 0.4 ? 0.5 : 0);
      p = 0.55 * p + 0.45 * fr;
    }
    return p;
  }

  /** Recompute every track's score for every style from the current labels. */
  recompute() {
    const pos = {}, neg = {};
    for (const s of this.taxonomy) { pos[s] = []; neg[s] = []; }
    this.tracks.forEach((t, i) => {
      const L = this.labels[t.id];
      if (!L) return;
      for (const s of this.taxonomy) {
        if (L[s] === true) pos[s].push(i);
        // a reviewed track without this style is a "no" for it, as is an explicit false
        else if (L[s] === false || L._ok) neg[s].push(i);
      }
    });
    this.examples = Object.fromEntries(this.taxonomy.map((s) => [s, pos[s].length]));
    const topMean = (i, idx) => {
      if (!idx.length) return null;
      const v = idx.filter((j) => j !== i).map((j) => this.sim[i * this.n + j]).sort((a, b) => b - a).slice(0, TOPK);
      return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
    };
    // Per style, how close its own examples sit to the other examples, relative to their neighbourhood:
    // a new track needs to be about that close to be suggested.
    const gap = (i, idx) => topMean(i, idx) - this.hood[i];
    const center = {};
    for (const s of this.taxonomy) {
      if (pos[s].length < 2) { center[s] = -0.02; continue; }
      const g = pos[s].map((i) => gap(i, pos[s])).sort((a, b) => a - b);
      center[s] = g[Math.floor(g.length / 2)] - 0.01;
    }
    this.scores = this.tracks.map((t, i) => {
      const out = {};
      const said = this.labels[t.id] || {};
      for (const s of this.taxonomy) {
        if (said[s] === false) { out[s] = 0; continue; } // the user said no: never suggest it again
        const prior = this.prior(s, i);
        const np = pos[s].length;
        if (!np) { out[s] = prior; continue; }
        const a = topMean(i, pos[s]);
        const b = topMean(i, neg[s]) ?? 0.42; // median similarity in this library when there are no "no"s
        const near = sigmoid((a - this.hood[i] - center[s]) / 0.012); // as close as its own examples are
        const knn = Math.min(near, sigmoid((a - b) / 0.04));          // ...and closer to "yes" than "no"
        const w = Math.min(0.85, 0.25 + 0.12 * np); // trust the user's examples more as they grow
        out[s] = (PRIORS[s]?.length ? 1 - w : 0) * prior + (PRIORS[s]?.length ? w : 1) * knn;
      }
      return out;
    });
  }

  /** Styles of a track: the user's labels when reviewed, otherwise the suggestions. */
  styles(i) {
    if (this.reviewed(i)) return this.taxonomy.filter((s) => this.label(i)[s] === true);
    return this.suggest(i).map((x) => x.style);
  }

  /** Suggested styles: every style scoring >= 0.5, at least the best one, at most three. */
  suggest(i) {
    const sc = this.scores[i];
    const ranked = this.taxonomy.map((s) => ({ style: s, p: sc[s] })).sort((a, b) => b.p - a.p);
    const keep = ranked.filter((x) => x.p >= 0.5).slice(0, 3);
    return keep.length ? keep : ranked.slice(0, 1);
  }

  /** How sure the suggestion is (0-1): confident top style, clear gap to the next. */
  confidence(i) {
    const r = this.taxonomy.map((s) => this.scores[i][s]).sort((a, b) => b - a);
    return Math.min(1, r[0]) * Math.min(1, 0.5 + (r[0] - (r[1] ?? 0)));
  }

  /** Set a track's full label set (chosen styles true, every other style false) as reviewed. */
  setStyles(i, chosen) {
    const L = { _ok: true };
    for (const s of this.taxonomy) L[s] = chosen.includes(s);
    this.labels[this.tracks[i].id] = L;
    this.recompute();
    return L;
  }

  voice(i) {
    const e = this.ear[i];
    if (!e) return null;
    return { has: e.l !== null, lang: e.l, lyrics: e.ly };
  }

  discogs(i, k = 2) {
    return (this.ear[i]?.d || []).slice(0, k).map(([name]) => name);
  }
}
