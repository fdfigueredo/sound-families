"""Order a playlist so every next track mixes into the previous one.

Transition cost between two tracks = key (Camelot) + BPM + sound (CLAP) + energy flow.
The order is the cheapest open path through all tracks (greedy start + 2-opt / or-opt).

    uv run python ordem.py      # prints every playlist in mix order, flagging hard transitions
"""
from __future__ import annotations

import json
import re

import numpy as np

import familias as fam

W_KEY, W_BPM, W_SOUND, W_ENERGY = 0.35, 0.30, 0.25, 0.10
HARD = 0.45  # transitions above this cost get flagged
ESTIMATED_KEY_TRUST = 0.5  # estimated keys pull the key cost halfway to neutral

MINOR = ["Abm", "Ebm", "Bbm", "Fm", "Cm", "Gm", "Dm", "Am", "Em", "Bm", "F#m", "Dbm"]
MAJOR = ["B", "F#", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E"]
ENHARMONIC = {"G#": "Ab", "D#": "Eb", "A#": "Bb", "Gb": "F#", "C#": "Db"}
CAMELOT = {**{k: (i + 1, "A") for i, k in enumerate(MINOR)}, **{k: (i + 1, "B") for i, k in enumerate(MAJOR)}}

# Krumhansl-Kessler profiles, index 0 = C
KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
PITCHES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def camelot(key: str) -> tuple[int, str] | None:
    key = (key or "").strip()
    if m := re.fullmatch(r"(\d{1,2})([AB])", key):
        return int(m[1]), m[2]
    root, minor = (key[:-1], True) if key.endswith("m") else (key, False)
    root = ENHARMONIC.get(root, root)
    return CAMELOT.get(root + ("m" if minor else ""))


def estimate_key(path: str, length_s: float) -> str:
    import librosa

    y = np.concatenate(fam.read_windows(path, length_s, fam.FEAT_SR))
    chroma = librosa.feature.chroma_cqt(y=y, sr=fam.FEAT_SR).mean(axis=1)
    best, name = -2.0, ""
    for i in range(12):
        for prof, suffix in ((KS_MAJOR, ""), (KS_MINOR, "m")):
            r = np.corrcoef(chroma, np.roll(prof, i))[0, 1]
            if r > best:
                best, name = r, PITCHES[i] + suffix
    n, letter = camelot(name)
    return f"{n}{letter}"


def key_cost(a, b) -> float:
    if a is None or b is None:
        return 0.5
    (na, la), (nb, lb) = a, b
    step = min((na - nb) % 12, (nb - na) % 12)
    if step == 0:
        return 0.0 if la == lb else 0.1          # same key / relative major-minor
    if step == 1 and la == lb:
        return 0.1                                 # adjacent on the wheel
    if step == 2 and la == lb:
        return 0.5                                 # energy boost, usable
    if step == 1:
        return 0.6                                 # diagonal move
    return 1.0


def bpm_cost(a: float, b: float) -> float:
    if not a or not b:
        return 0.5
    diff = min(abs(a * r - b) / b for r in (0.5, 1.0, 2.0))
    if diff <= 0.03:
        return 0.0
    return min(1.0, (diff - 0.03) / 0.05) + (0.5 if diff > 0.08 else 0.0)


def energy_cost(a: int, b: int, rising: bool) -> float:
    delta = b - a
    cost = max(0, -delta - 10) / 30               # drops hurt the floor
    if rising:
        cost += max(0, delta - 25) / 50           # jumps too big for a gradual climb
    return min(cost, 1.0)


_live: dict[str, dict] | None = None


def live_tracks() -> dict[str, dict]:
    """Current BPM/key from rekordbox (they may have been re-analysed since embedding)."""
    global _live
    if _live is None:
        _live = {t["id"]: t for t in fam.load_tracks()}
    return _live


class Transitions:
    def __init__(self, tracks: list[dict]):
        self.tracks = tracks
        live = live_tracks()
        feats = json.loads(fam.FEATURES_JSON.read_text("utf-8")) if fam.FEATURES_JSON.exists() else {}
        dirty = False
        for t in tracks:
            fresh = live.get(t["id"], {})
            t["bpm"], t["key"] = fresh.get("bpm", t["bpm"]), fresh.get("key", t["key"])
            t["key_estimated"] = False
            if not camelot(t["key"]):
                f = feats.setdefault(t["id"], {})
                if "key_est" not in f:
                    f["key_est"] = estimate_key(t["path"], t.get("length", 0))
                    dirty = True
                t["key"], t["key_estimated"] = f["key_est"], True
        if dirty:
            fam.FEATURES_JSON.write_text(json.dumps(feats, indent=1), "utf-8")

        got = fam.collection().get(ids=[t["id"] for t in tracks], include=["embeddings"])
        emb = dict(zip(got["ids"], got["embeddings"]))
        X = np.array([emb[t["id"]] for t in tracks])
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        dist = 1 - X @ X.T
        self.sound = np.clip(dist / (np.median(dist[np.triu_indices(len(tracks), 1)]) * 2), 0, 1)
        self.cam = [camelot(t["key"]) for t in tracks]

    def cost(self, i: int, j: int, rising: bool) -> tuple[float, dict]:
        a, b = self.tracks[i], self.tracks[j]
        k = key_cost(self.cam[i], self.cam[j])
        if a["key_estimated"] or b["key_estimated"]:
            k = ESTIMATED_KEY_TRUST * k + (1 - ESTIMATED_KEY_TRUST) * 0.5
        parts = {"key": k, "bpm": bpm_cost(a["bpm"], b["bpm"]), "sound": float(self.sound[i, j]),
                 "energy": energy_cost(a["energy"], b["energy"], rising)}
        total = W_KEY * parts["key"] + W_BPM * parts["bpm"] + W_SOUND * parts["sound"] + W_ENERGY * parts["energy"]
        return total, parts


def best_path(C: np.ndarray, start: int) -> list[int]:
    n = len(C)
    path, left = [start], set(range(n)) - {start}
    while left:
        nxt = min(left, key=lambda j: C[path[-1], j])
        path.append(nxt)
        left.remove(nxt)

    def total(p):
        return sum(C[p[i], p[i + 1]] for i in range(len(p) - 1))

    best, improved = total(path), True
    while improved:
        improved = False
        for i in range(1, n - 1):                  # 2-opt: reverse a segment (keeps the start)
            for j in range(i + 1, n):
                cand = path[:i] + path[i:j + 1][::-1] + path[j + 1:]
                if (c := total(cand)) < best - 1e-9:
                    path, best, improved = cand, c, True
        for size in (1, 2, 3):                     # or-opt: move a short run elsewhere
            for i in range(1, n - size + 1):
                seg, rest = path[i:i + size], path[:i] + path[i + size:]
                for j in range(1, len(rest) + 1):
                    cand = rest[:j] + seg + rest[j:]
                    if (c := total(cand)) < best - 1e-9:
                        path, best, improved = cand, c, True
                        break
                else:
                    continue
                break
    return path


def order(tracks: list[dict], rising: bool) -> list[tuple[dict, float | None, dict | None]]:
    """Return [(track, cost_from_previous, parts)] in mix order, starting at the lowest energy."""
    if len(tracks) < 2:
        return [(t, None, None) for t in tracks]
    tr = Transitions(tracks)
    n = len(tracks)
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                C[i, j] = tr.cost(i, j, rising)[0]
    start = min(range(n), key=lambda i: (tracks[i]["energy"], tracks[i]["bpm"] or 0))
    path = best_path(C, start)
    out = [(tracks[path[0]], None, None)]
    for a, b in zip(path, path[1:]):
        out.append((tracks[b], *tr.cost(a, b, rising)))
    return out


def export_app(tracks: list[dict], names: dict[str, str], phases: list[str], path) -> None:
    """Write the data file the web app (app/) reads. The app re-implements the cost in JS;
    `selftest` carries Python-computed costs so the app can check both agree."""
    import random
    from datetime import datetime

    tr = Transitions(tracks)
    n = len(tracks)
    fams = []
    for c in sorted({t["cluster"] for t in tracks}):
        members = [t for t in tracks if t["cluster"] == c]
        fams.append({"id": c, "name": names[str(c)], "count": len(members),
                     "cx": float(np.mean([t["x"] for t in members])),
                     "cy": float(np.mean([t["y"] for t in members]))})
    out_tracks = []
    for i, t in enumerate(tracks):
        cam = tr.cam[i]
        out_tracks.append({
            "id": t["id"], "title": t["title"], "artist": t["artist"], "genre": t.get("genre", ""),
            "bpm": t["bpm"], "key": f"{cam[0]}{cam[1]}" if cam else "", "keyEst": t["key_estimated"],
            "energy": t["energy"], "anthem": t["anthem"], "phase": t["phase"],
            "family": t["cluster"], "core": t["core"], "x": round(t["x"], 4), "y": round(t["y"], 4),
            "length": t.get("length", 0), "path": t["path"], "copies": len(t.get("copies", [])),
            "unclear": t.get("unclear", False), "added": t.get("added", ""),
        })
    rng = random.Random(0)
    selftest = []
    for _ in range(40):
        i, j = rng.sample(range(n), 2)
        rising = rng.random() < 0.5
        selftest.append({"i": i, "j": j, "rising": rising, "cost": round(tr.cost(i, j, rising)[0], 6)})
    data = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "weights": {"key": W_KEY, "bpm": W_BPM, "sound": W_SOUND, "energy": W_ENERGY},
        "hard": HARD, "estimatedKeyTrust": ESTIMATED_KEY_TRUST,
        "families": fams, "phases": phases, "tracks": out_tracks,
        "sound": [round(float(v), 4) for v in tr.sound.flatten()],
        "selftest": selftest,
    }
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), "utf-8")


def describe(seq) -> str:
    lines = []
    for n, (t, c, parts) in enumerate(seq, 1):
        key = t["key"] + ("*" if t.get("key_estimated") else "")
        flag = ""
        if c is not None and c > HARD:
            worst = max(parts, key=lambda k: parts[k])
            flag = f"   <-- hard ({worst})"
        lines.append(f"  {n:>2}. {t['bpm']:>6.1f} {key:<4} E{t['energy']:>3}  "
                     f"{t['artist'][:22]} - {t['title'][:34]}{flag}")
    costs = [c for _, c, _ in seq if c is not None]
    if costs:
        lines.append(f"      avg transition cost {np.mean(costs):.2f}, hard: {sum(c > HARD for c in costs)}")
    return "\n".join(lines)


if __name__ == "__main__":
    import escrever_playlists as ep

    report = ["Mix order per playlist.  columns: BPM, key (* = estimated from audio), energy 0-100.",
              "'hard' marks transitions that need a trick (FX, loop, cut) and names the reason."]
    for folder, playlists in ep.plan().items():
        for name, seq in playlists.items():
            report += [f"\n== {folder} / {name}", describe(seq)]
    text = "\n".join(report)
    (fam.ROOT / "ordem_playlists.txt").write_text(text, "utf-8")
    print(text)
