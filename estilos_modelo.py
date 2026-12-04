"""The app's style model (app/estilos.js) in Python, so rekordbox playlists use the same styles.

Reads PRIORS straight from app/estilos.js so the two never drift apart.
styles_of(tracks) -> {track id: [styles]}: the user's labels when reviewed, otherwise the suggestions.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
TOPK = 3


def _priors() -> dict[str, list[str]]:
    src = (ROOT / "app" / "estilos.js").read_text("utf-8")
    block = src[src.index("const PRIORS = {") + len("const PRIORS = "):]
    block = block[:block.index("};") + 1]
    return json.loads(re.sub(r",\s*}", "}", block))


def styles_of(tracks: list[dict]) -> dict[str, list[str]]:
    escuta = json.loads((ROOT / "app" / "escuta.json").read_text("utf-8"))
    st = json.loads((ROOT / "estilos.json").read_text("utf-8"))
    tax, labels, priors = st["taxonomy"], st.get("labels", {}), _priors()
    n = len(tracks)
    ear = [escuta.get(t["id"]) for t in tracks]
    dim = next(len(e["e"]) for e in ear if e)
    E = np.array([e["e"] if e else np.zeros(dim) for e in ear])
    sim = E @ E.T
    off = sim.copy()
    np.fill_diagonal(off, -np.inf)
    hood = np.sort(off, axis=1)[:, ::-1][:, :5].mean(axis=1)

    def prior(s, i):
        e = ear[i]
        if not e:
            return 0.0
        names = set(priors.get(s, []))
        p = max([pr for nm, pr in e["d"] if nm in names], default=0.0)
        if s == "French House":
            fr = 1 if e["l"] == "fr" else (0.5 if e["lg"] == "fr" and e["lc"] >= 0.4 else 0)
            p = 0.55 * p + 0.45 * fr
        return p

    pos = {s: [] for s in tax}
    neg = {s: [] for s in tax}
    for i, t in enumerate(tracks):
        L = labels.get(t["id"])
        if not L:
            continue
        for s in tax:
            if L.get(s) is True:
                pos[s].append(i)
            elif L.get(s) is False or L.get("_ok"):
                neg[s].append(i)

    def top(i, idx):
        v = sorted((sim[i, j] for j in idx if j != i), reverse=True)[:TOPK]
        return float(np.mean(v)) if v else None

    center = {}
    for s in tax:
        if len(pos[s]) < 2:
            center[s] = -0.02
            continue
        g = sorted(top(i, pos[s]) - hood[i] for i in pos[s])
        center[s] = g[len(g) // 2] - 0.01

    sig = lambda x: 1 / (1 + math.exp(-x))
    out = {}
    for i, t in enumerate(tracks):
        L = labels.get(t["id"]) or {}
        if L.get("_ok"):
            out[t["id"]] = [s for s in tax if L.get(s) is True]
            continue
        sc = {}
        for s in tax:
            if L.get(s) is False:
                sc[s] = 0.0
                continue
            p, npos = prior(s, i), len(pos[s])
            if not npos:
                sc[s] = p
                continue
            a = top(i, pos[s]) or 0.0
            b = top(i, neg[s])
            b = 0.42 if b is None else b
            knn = min(sig((a - hood[i] - center[s]) / 0.012), sig((a - b) / 0.04))
            w = min(0.85, 0.25 + 0.12 * npos)
            has = bool(priors.get(s))
            sc[s] = (1 - w if has else 0) * p + (w if has else 1) * knn
        ranked = sorted(tax, key=lambda s: -sc[s])
        keep = [s for s in ranked if sc[s] >= 0.5][:3]
        out[t["id"]] = keep or ranked[:1]
    return out
