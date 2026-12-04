// Plays a whole set with crossfades, on two "decks" like a DJ controller.
// Volume goes through Web Audio gain nodes: iOS ignores <audio>.volume, gain nodes work everywhere.
//
// Modes
//   full:    every track from the start, crossfading into the next one at the end
//   preview: only the joins: the last OUTRO_S of a track, crossfading into the first INTRO_S
//            of the next, so a 1-hour set can be checked in ~10 minutes

const OUTRO_S = 30;
const INTRO_S = 25;
const CUT_S = 1.2;   // quick fade when preview jumps from a track's intro to its own outro
const PREPARE_S = 12; // load the next deck this long before it is needed

export class SetPlayer {
  constructor({ onChange = () => {}, onEnd = () => {} } = {}) {
    this.onChange = onChange;
    this.onEnd = onEnd;
    this.ctx = null;
    this.decks = [];
    this.plan = [];
    this.idx = -1;
    this.active = 0;
    this.timer = null;
    this.state = "stopped"; // stopped | playing | paused
  }

  _ensureAudio() {
    if (this.ctx) return;
    this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    for (let k = 0; k < 2; k++) {
      const el = new Audio();
      el.preload = "auto";
      el.crossOrigin = "anonymous";
      const gain = this.ctx.createGain();
      gain.gain.value = 0;
      this.ctx.createMediaElementSource(el).connect(gain).connect(this.ctx.destination);
      this.decks.push({ el, gain, seg: -1, prepared: false });
    }
  }

  /**
   * tracks: [{id, length, title, artist}] in set order. Lengths come from rekordbox, so the
   * plan is known before any audio loads.
   */
  start(tracks, { mode = "full", fade = 8, from = 0 } = {}) {
    this._ensureAudio();
    this.stop(false);
    this.ctx.resume();
    this.fade = fade;
    this.mode = mode;
    this.tracks = tracks;
    this.plan = buildPlan(tracks, mode, fade);
    if (!this.plan.length) return;
    // In preview, "from track k" means hearing the transition INTO k: start at the previous outro.
    const into = mode === "preview" && from > 0 ? this.plan.findIndex((s) => s.track === from - 1 && s.part === "outro") : -1;
    const first = into >= 0 ? into : Math.max(0, this.plan.findIndex((s) => s.track >= from));
    this.state = "playing";
    this._startSegment(first, this.active, 0.3);
    this.timer = setInterval(() => this._tick(), 150);
    this._mediaSession();
  }

  toggle() {
    if (this.state === "playing") {
      this.state = "paused";
      this.decks.forEach((d) => d.el.pause());
      this.ctx.suspend();
    } else if (this.state === "paused") {
      this.state = "playing";
      this.ctx.resume();
      const d = this.decks[this.active];
      d.el.play().catch(() => {});
      const other = this.decks[1 - this.active];
      if (other.gain.gain.value > 0.01) other.el.play().catch(() => {});
    }
    this._emit();
  }

  stop(emit = true) {
    clearInterval(this.timer);
    this.timer = null;
    for (const d of this.decks) {
      d.el.pause();
      d.gain.gain.cancelScheduledValues(0);
      d.gain.gain.value = 0;
      d.seg = -1;
      d.prepared = false;
    }
    this.idx = -1;
    this.state = "stopped";
    if (emit) this._emit();
  }

  /** Jump to the next / previous track (not segment): skips the rest of the current one. */
  next() { this._jumpTrack(+1); }
  prev() { this._jumpTrack(-1); }

  _jumpTrack(step) {
    if (this.idx < 0) return;
    const cur = this.plan[this.idx].track;
    const target = step > 0
      ? this.plan.findIndex((s, k) => k > this.idx && s.track > cur)
      : this.plan.findIndex((s) => s.track === Math.max(0, cur - 1));
    if (target < 0) return;
    const other = 1 - this.active;
    this._fadeOut(this.active, 0.4);
    this.active = other;
    this._startSegment(target, other, 0.4);
  }

  _prepare(segIdx, deckIdx) {
    const seg = this.plan[segIdx], d = this.decks[deckIdx];
    if (!seg || d.seg === segIdx) return;
    d.seg = segIdx;
    d.prepared = true;
    const src = `audio/${this.tracks[seg.track].id}`;
    const seek = () => { try { d.el.currentTime = seg.start; } catch { /* not seekable yet */ } };
    if (!d.el.src.endsWith(src)) {
      d.el.src = src;
      d.el.addEventListener("loadedmetadata", seek, { once: true });
      d.el.load();
    } else {
      seek();
    }
  }

  _startSegment(segIdx, deckIdx, fadeIn) {
    this._prepare(segIdx, deckIdx);
    const d = this.decks[deckIdx], now = this.ctx.currentTime;
    d.gain.gain.cancelScheduledValues(now);
    d.gain.gain.setValueAtTime(d.gain.gain.value, now);
    d.gain.gain.linearRampToValueAtTime(1, now + fadeIn);
    d.el.play().catch(() => {});
    this.idx = segIdx;
    this._emit();
  }

  _fadeOut(deckIdx, secs) {
    const d = this.decks[deckIdx], now = this.ctx.currentTime;
    d.gain.gain.cancelScheduledValues(now);
    d.gain.gain.setValueAtTime(d.gain.gain.value, now);
    d.gain.gain.linearRampToValueAtTime(0, now + secs);
    const el = d.el;
    setTimeout(() => { if (d.gain.gain.value < 0.02) el.pause(); d.seg = -1; d.prepared = false; }, secs * 1000 + 150);
  }

  _tick() {
    if (this.state !== "playing" || this.idx < 0) return;
    const seg = this.plan[this.idx], d = this.decks[this.active], t = d.el.currentTime;
    if (d.el.readyState < 2) return; // still loading
    const nextIdx = this.idx + 1, nextSeg = this.plan[nextIdx];
    const joinLen = nextSeg ? (nextSeg.join === "cut" ? CUT_S : this.fade) : 0;
    // rekordbox's length can differ a little from the file: trust whichever ends first.
    const end = Number.isFinite(d.el.duration) ? Math.min(seg.end, d.el.duration) : seg.end;
    const handover = end - joinLen;
    if (nextSeg && t >= handover - PREPARE_S) this._prepare(nextIdx, 1 - this.active);
    if (nextSeg && (t >= handover || d.el.ended)) {
      const other = 1 - this.active;
      this._fadeOut(this.active, joinLen);
      this.active = other;
      this._startSegment(nextIdx, other, joinLen);
    } else if (!nextSeg && (t >= end - 0.2 || d.el.ended)) {
      this.stop();
      this.onEnd();
    }
  }

  status() {
    if (this.idx < 0) return { state: this.state };
    const seg = this.plan[this.idx], d = this.decks[this.active];
    return {
      state: this.state, mode: this.mode, track: seg.track, segment: this.idx, segments: this.plan.length,
      part: seg.part, time: d.el.currentTime || 0, end: seg.end,
    };
  }

  _emit() {
    this.onChange(this.status());
    if ("mediaSession" in navigator && this.idx >= 0) {
      const t = this.tracks[this.plan[this.idx].track];
      navigator.mediaSession.metadata = new MediaMetadata({ title: t.title, artist: t.artist, album: "Sound Families · set" });
      navigator.mediaSession.playbackState = this.state === "playing" ? "playing" : "paused";
    }
  }

  _mediaSession() {
    if (!("mediaSession" in navigator)) return;
    const ms = navigator.mediaSession;
    ms.setActionHandler("play", () => this.state === "paused" && this.toggle());
    ms.setActionHandler("pause", () => this.state === "playing" && this.toggle());
    ms.setActionHandler("nexttrack", () => this.next());
    ms.setActionHandler("previoustrack", () => this.prev());
  }
}

/** Segments [{track, start, end, join: "xfade"|"cut"|null, part: "full"|"outro"|"intro"}]. */
export function buildPlan(tracks, mode, fade) {
  const len = (t) => Math.max(t.length || 0, 30);
  if (mode === "full") {
    return tracks.map((t, k) => ({ track: k, start: 0, end: len(t), join: k ? "xfade" : null, part: "full" }));
  }
  const plan = [];
  tracks.forEach((t, k) => {
    const L = len(t);
    if (k > 0) plan.push({ track: k, start: 0, end: Math.min(L, INTRO_S + fade), join: "xfade", part: "intro" });
    if (k < tracks.length - 1) {
      const start = Math.max(0, L - OUTRO_S - fade);
      // Short tracks: the intro already reaches the outro, so skip the cut and keep playing.
      if (k > 0 && start <= plan.at(-1).end) plan.at(-1).end = L;
      else plan.push({ track: k, start, end: L, join: k ? "cut" : null, part: "outro" });
    }
  });
  return plan;
}

export function planDuration(plan, fade) {
  return plan.reduce((s, seg, k) => s + (seg.end - seg.start) - (k && seg.join === "xfade" ? fade : k ? CUT_S : 0), 0);
}
