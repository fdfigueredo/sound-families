"""Render a set into a single MP3 with crossfades, so it plays anywhere (locked phone, offline).

Same plan as app/player.js: "full" = every track from start to end; "preview" = only the joins
(the last OUTRO_S of a track crossfading into the first INTRO_S of the next).
Streams one segment at a time into the encoder: a 2-hour set never sits in memory.
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

SR = 44_100
OUTRO_S = 30
INTRO_S = 25
CUT_S = 1.2
TARGET_RMS = 0.2          # ~ -14 dBFS: tracks are gain-matched towards this
MAX_GAIN_DB = 6.0         # never boost or cut a track by more than this
LIMIT_KNEE = 0.9          # soft limiter above this level
KEEP_MIXES = 6            # older rendered mixes are deleted


def build_plan(tracks: list[dict], mode: str, fade: float) -> list[dict]:
    """Segments [{track, start, end, join}], join = crossfade length into this segment."""
    length = lambda t: max(t.get("length") or 0, 30)
    if mode == "full":
        return [{"track": k, "start": 0.0, "end": float(length(t)), "join": fade if k else 0.0}
                for k, t in enumerate(tracks)]
    plan: list[dict] = []
    for k, t in enumerate(tracks):
        L = float(length(t))
        if k > 0:
            plan.append({"track": k, "start": 0.0, "end": min(L, INTRO_S + fade), "join": fade})
        if k < len(tracks) - 1:
            start = max(0.0, L - OUTRO_S - fade)
            if k > 0 and start <= plan[-1]["end"]:
                plan[-1]["end"] = L  # short track: intro already reaches the outro
            else:
                plan.append({"track": k, "start": start, "end": L, "join": CUT_S if k else 0.0})
    return plan


def _load(path: str, start: float, end: float) -> np.ndarray:
    import librosa

    y, _ = librosa.load(path, sr=SR, mono=False, offset=start, duration=max(0.1, end - start))
    y = np.atleast_2d(y)
    if y.shape[0] == 1:
        y = np.vstack([y, y])
    return np.ascontiguousarray(y[:2].T, dtype=np.float32)  # (n, 2)


def _gain_match(y: np.ndarray) -> np.ndarray:
    rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
    if rms < 1e-4:
        return y
    lim = 10 ** (MAX_GAIN_DB / 20)
    return y * float(np.clip(TARGET_RMS / rms, 1 / lim, lim))


def _limit(y: np.ndarray) -> np.ndarray:
    a = np.abs(y)
    over = a > LIMIT_KNEE
    if over.any():
        head = 1.0 - LIMIT_KNEE
        y = y.copy()
        y[over] = np.sign(y[over]) * (LIMIT_KNEE + head * np.tanh((a[over] - LIMIT_KNEE) / head))
    return y


def render(tracks: list[dict], mode: str, fade: float, out: Path, progress=lambda done, total: None) -> dict:
    """Write `out` (.mp3) and `out.with_suffix('.json')` (tracklist). Returns the metadata."""
    import soundfile as sf

    plan = build_plan(tracks, mode, fade)
    tracklist: list[dict] = []
    seen: set[int] = set()
    written = 0
    tail: np.ndarray | None = None
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.mp3")

    with sf.SoundFile(tmp, "w", samplerate=SR, channels=2, format="MP3",
                      subtype="MPEG_LAYER_III", compression_level=0.3) as f:
        def write(chunk: np.ndarray):
            nonlocal written
            if len(chunk):
                f.write(_limit(chunk))
                written += len(chunk)

        for k, seg in enumerate(plan):
            t = tracks[seg["track"]]
            y = _gain_match(_load(t["path"], seg["start"], seg["end"]))
            join_start = written  # where this segment becomes audible
            if tail is not None and len(tail):
                n = min(len(tail), len(y))
                ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
                # equal-power crossfade: no dip in loudness halfway through the transition
                write(tail[:n] * np.cos(ramp * math.pi / 2) + y[:n] * np.sin(ramp * math.pi / 2))
                write(tail[n:])
                y = y[n:]
            if seg["track"] not in seen:
                seen.add(seg["track"])
                tracklist.append({"t": round(join_start / SR, 2), "id": t["id"],
                                  "artist": t.get("artist", ""), "title": t.get("title", "")})
            nxt = plan[k + 1] if k + 1 < len(plan) else None
            keep = int((nxt["join"] if nxt else 0) * SR)
            if keep and len(y) > keep:
                write(y[:-keep])
                tail = y[-keep:]
            else:
                write(y)
                tail = None
            progress(k + 1, len(plan))
    tmp.replace(out)

    meta = {
        "file": out.name, "mode": mode, "fade": fade, "duration": round(written / SR, 1),
        "created": datetime.now().isoformat(timespec="seconds"), "size": out.stat().st_size,
        "tracks": len(tracks), "tracklist": tracklist,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), "utf-8")
    _prune(out.parent)
    return meta


def list_mixes(folder: Path) -> list[dict]:
    if not folder.exists():
        return []
    metas = []
    for j in folder.glob("*.json"):
        try:
            m = json.loads(j.read_text("utf-8"))
        except ValueError:
            continue
        if (folder / m["file"]).exists():
            metas.append(m)
    return sorted(metas, key=lambda m: m["created"], reverse=True)


def _prune(folder: Path) -> None:
    for m in list_mixes(folder)[KEEP_MIXES:]:
        for p in (folder / m["file"], (folder / m["file"]).with_suffix(".json")):
            p.unlink(missing_ok=True)
