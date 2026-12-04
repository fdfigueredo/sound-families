"""Shared pieces for the evaluation scripts.

Line-by-line ports of the app's own logic, so the evaluation measures what the app actually does:
- StyleModel  = app/estilos.js (prior Discogs/MAEST + kNN on MAEST embeddings + neighbourhood gate)
- Engine      = app/cost.js   (transition cost, status, set optimizers)

Both read the same JSON files the app reads. The data folder is the app's project folder, set with
the SF_DATA environment variable (default: the repository root, where the pipeline writes its JSONs).
Nothing is written there.
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("SF_DATA", REPO))
OUT = REPO / "docs" / "avaliacao"            # aggregated numbers + charts (safe to publish)
PRIVATE = REPO.parent / "avaliacao-detalhes"  # per-track details (library data: stays out of git)

TOPK = 3


def load(name: str):
    return json.loads((DATA / name).read_text("utf-8"))


def priors() -> dict[str, list[str]]:
    """PRIORS read straight from app/estilos.js (same trick as estilos_modelo.py)."""
    src = (DATA / "app" / "estilos.js").read_text("utf-8")
    block = src[src.index("const PRIORS = {") + len("const PRIORS = "):]
    block = block[:block.index("};") + 1]
    return json.loads(re.sub(r",\s*}", "}", block))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


# ---------------------------------------------------------------------------------------- styles

class StyleModel:
    """app/estilos.js StyleModel. `labels` can be any subset of the user's labels (for leave-one-out).

    variant: "app" (default) | "prior" (Discogs prior only) | "knn" (no prior) | "nogate" (no
    neighbourhood gate: knn = closer-to-yes-than-no only). Only "app" is what the app runs.
    """

    def __init__(self, tracks, escuta, taxonomy, pri):
        self.tracks, self.taxonomy, self.pri = tracks, taxonomy, pri
        self.ear = [escuta.get(t["id"]) for t in tracks]
        self.n = len(tracks)
        dim = next(len(e["e"]) for e in self.ear if e)
        E = np.array([e["e"] if e else np.zeros(dim) for e in self.ear], dtype=np.float64)
        self.sim = E @ E.T  # MAEST fingerprints are unit length: cosine similarity
        off = self.sim.copy()
        np.fill_diagonal(off, -np.inf)
        self.hood = np.sort(off, axis=1)[:, ::-1][:, :5].mean(axis=1)
        self._prior = np.array([[self.prior(s, i) for s in taxonomy] for i in range(self.n)])

    def prior(self, style, i):
        e = self.ear[i]
        if not e:
            return 0.0
        names = set(self.pri.get(style, []))
        p = max([pr for nm, pr in e["d"] if nm in names], default=0.0)
        if style == "French House":
            fr = 1 if e["l"] == "fr" else (0.5 if e["lg"] == "fr" and e["lc"] >= 0.4 else 0)
            p = 0.55 * p + 0.45 * fr
        return p

    def _top(self, i, idx):
        v = sorted((self.sim[i, j] for j in idx if j != i), reverse=True)[:TOPK]
        return float(np.mean(v)) if v else None

    def fit(self, labels: dict):
        """recompute() minus the per-track scoring: examples per style and each style's gate centre."""
        self.labels = labels
        idx = {t["id"]: i for i, t in enumerate(self.tracks)}
        self.pos = {s: [] for s in self.taxonomy}
        self.neg = {s: [] for s in self.taxonomy}
        for tid, L in labels.items():
            if tid not in idx:
                continue
            i = idx[tid]
            for s in self.taxonomy:
                if L.get(s) is True:
                    self.pos[s].append(i)
                elif L.get(s) is False or L.get("_ok"):
                    self.neg[s].append(i)
        self.center = {}
        for s in self.taxonomy:
            if len(self.pos[s]) < 2:
                self.center[s] = -0.02
                continue
            g = sorted(self._top(i, self.pos[s]) - self.hood[i] for i in self.pos[s])
            self.center[s] = g[len(g) // 2] - 0.01
        return self

    def scores(self, i, variant="app") -> dict[str, float]:
        said = self.labels.get(self.tracks[i]["id"]) or {}
        out = {}
        for k, s in enumerate(self.taxonomy):
            if said.get(s) is False:
                out[s] = 0.0
                continue
            prior = float(self._prior[i, k])
            if variant == "prior":
                out[s] = prior
                continue
            npos = len(self.pos[s])
            if not npos:
                out[s] = 0.0 if variant == "knn" else prior
                continue
            a = self._top(i, self.pos[s])
            b = self._top(i, self.neg[s])
            b = 0.42 if b is None else b
            near = sigmoid((a - self.hood[i] - self.center[s]) / 0.012)
            apart = sigmoid((a - b) / 0.04)
            knn = apart if variant == "nogate" else min(near, apart)
            if variant == "knn":
                out[s] = knn
                continue
            w = min(0.85, 0.25 + 0.12 * npos)
            has = bool(self.pri.get(s))
            out[s] = (1 - w if has else 0) * prior + (w if has else 1) * knn
        return out

    def suggest(self, sc: dict) -> list[str]:
        """Every style scoring >= 0.5, at least the best one, at most three (estilos.js suggest)."""
        ranked = sorted(self.taxonomy, key=lambda s: -sc[s])  # stable: ties keep taxonomy order, as JS sort
        keep = [s for s in ranked if sc[s] >= 0.5][:3]
        return keep or ranked[:1]

    def reviewed(self, i) -> bool:
        return bool((self.labels.get(self.tracks[i]["id"]) or {}).get("_ok"))

    def styles(self, i) -> list[str]:
        if self.reviewed(i):
            L = self.labels[self.tracks[i]["id"]]
            return [s for s in self.taxonomy if L.get(s) is True]
        return self.suggest(self.scores(i))


# ---------------------------------------------------------------------------------- transitions

W_STYLE = 0.35
STYLE_NEIGHBOURS = {
    "Funk / Bass BR": ["Funk House", "Funk Minimal", "Brasilidades"],
    "Funk House": ["Funk / Bass BR", "Funk Minimal", "Tech House", "House", "Brasilidades", "Afro / Latin House"],
    "Funk Minimal": ["Funk / Bass BR", "Funk House", "Minimal", "Brasilidades"],
    "Brasilidades": ["Funk House", "Afro / Latin House", "Deep House", "Downtempo / Dreamy", "Disco / Boogie"],
    "Tech House": ["House", "Deep House", "Minimal", "Funk House", "Afro / Latin House"],
    "House": ["Tech House", "Deep House", "Afro / Latin House", "Synth-pop / Disco-pop", "Disco / Boogie",
              "Italo Disco", "Funk House"],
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
}
ARC_WEIGHT, JUMP_WEIGHT = 1.0, 0.4


def parse_camelot(key):
    m = re.fullmatch(r"(\d{1,2})([AB])", key or "")
    return (int(m[1]), m[2]) if m else None


def wheel_step(a, b):
    d = (a - b) % 12
    return min(d, 12 - d)


def key_cost(a, b):
    if not a or not b:
        return 0.5
    step = wheel_step(a[0], b[0])
    if step == 0:
        return 0.0 if a[1] == b[1] else 0.1
    if step == 1 and a[1] == b[1]:
        return 0.1
    if step == 2 and a[1] == b[1]:
        return 0.5
    if step == 1:
        return 0.6
    return 1.0


def bpm_cost(a, b):
    if not a or not b:
        return 0.5
    diff = min(abs(a * r - b) / b for r in (0.5, 1, 2))
    if diff <= 0.03:
        return 0.0
    return min(1.0, (diff - 0.03) / 0.05) + (0.5 if diff > 0.08 else 0.0)


def energy_cost(a, b, rise=False):
    d = b - a
    c = max(0, -d - 10) / 30 + (max(0, d - 25) / 50 if rise else 0)
    return min(c, 1.0)


def arc_target(p):
    return 20 + 70 * (p / 0.75) ** 1.3 if p <= 0.75 else 90 - 40 * ((p - 0.75) / 0.25)


class Engine:
    """app/cost.js Engine (flow/rise directions, styles plugged in as in app.js styleInfo)."""

    def __init__(self, data, style_model: StyleModel | None = None):
        self.d, self.t = data, data["tracks"]
        self.n = len(self.t)
        self.w = data["weights"]
        self.cam = [parse_camelot(t["key"]) for t in self.t]
        self.sound = np.array(data["sound"]).reshape(self.n, self.n)
        self.sm = style_model
        self._style = {}
        if style_model is not None:
            for i in range(self.n):
                self._style[i] = (style_model.styles(i), style_model.reviewed(i))

    def style_cost(self, i, j):
        if self.sm is None:
            return 0.0
        (a, sa), (b, sb) = self._style[i], self._style[j]
        if not a or not b:
            return 0.0
        c = 1.0
        for x in a:
            for y in b:
                if x == y:
                    c = 0.0
                elif y in STYLE_NEIGHBOURS.get(x, []) or x in STYLE_NEIGHBOURS.get(y, []):
                    c = min(c, 0.4)
        return c * (1 if sa and sb else 0.85 if sa or sb else 0.7)

    def key_cost(self, i, j):
        k = key_cost(self.cam[i], self.cam[j])
        if self.t[i]["keyEst"] or self.t[j]["keyEst"]:
            trust = self.d["estimatedKeyTrust"]
            k = trust * k + (1 - trust) * 0.5
        return k

    def cost(self, i, j, rise=False):
        a, b = self.t[i], self.t[j]
        parts = {"key": self.key_cost(i, j), "bpm": bpm_cost(a["bpm"], b["bpm"]),
                 "sound": float(self.sound[i, j]), "energy": energy_cost(a["energy"], b["energy"], rise)}
        total = sum(self.w[k] * parts[k] for k in ("key", "bpm", "sound", "energy"))
        if self.sm is not None:
            parts["style"] = self.style_cost(i, j)
            total += W_STYLE * parts["style"]
        return total, parts

    def status(self, total):
        if total <= 0.25:
            return "suave"
        if total <= self.d["hard"]:
            return "ok"
        return "difícil"

    def explain(self, i, j):
        total, parts = self.cost(i, j)
        st = self.status(total)
        if self.t[j]["energy"] - self.t[i]["energy"] <= -30 and st == "suave":
            st = self.status(self.d["hard"])
        return total, parts, st

    def summary(self, order):
        tr = [self.explain(a, b) for a, b in zip(order, order[1:])]
        counts = {"suave": 0, "ok": 0, "difícil": 0}
        for _, _, st in tr:
            counts[st] += 1
        return {"transicoes": len(tr), **counts,
                "custo_medio": float(np.mean([c for c, _, _ in tr])),
                "trocas_bruscas_estilo": sum(1 for _, p, _ in tr if p.get("style", 0) >= 0.6),
                "distancia_arco": self.arc_deviation(order)}

    # ----- optimizers (cost.js optimize / optimizeArc)

    def optimize(self, lst):
        n = len(lst)
        C = [[0 if a == b else self.cost(a, b)[0] for b in lst] for a in lst]
        path, left = [0], set(range(1, n))
        while left:
            last = path[-1]
            k = min(sorted(left), key=lambda k: C[last][k])
            path.append(k)
            left.remove(k)
        tot = lambda p: sum(C[p[x]][p[x + 1]] for x in range(n - 1))
        best, improved = tot(path), True
        while improved:
            improved = False
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    cand = path[:i] + path[i:j + 1][::-1] + path[j + 1:]
                    c = tot(cand)
                    if c < best - 1e-9:
                        path, best, improved = cand, c, True
            for size in (1, 2, 3):
                for i in range(1, n - size + 1):
                    seg, rest = path[i:i + size], path[:i] + path[i + size:]
                    for j in range(1, len(rest) + 1):
                        cand = rest[:j] + seg + rest[j:]
                        c = tot(cand)
                        if c < best - 1e-9:
                            path, best, improved = cand, c, True
        return [lst[k] for k in path]

    def arc_penalty(self, i, p):
        t, last = self.t[i], len(self.d["phases"]) - 1
        pen = abs(t["energy"] - arc_target(p)) / 100
        if t["phase"] == last and p < 0.75:
            pen += 0.15 + 0.3 * (0.75 - p)
        if t["phase"] == 0 and p > 0.4:
            pen += 0.3 + 0.6 * (p - 0.4)
        return pen

    def optimize_arc(self, lst):
        n = len(lst)
        M = np.array([[0 if a == b else self.cost(a, b)[0] for b in lst] for a in lst])
        E = np.array([self.t[i]["energy"] for i in lst], dtype=float)
        J = np.minimum(1, np.maximum(0, np.abs(E[None, :] - E[:, None]) - 20) / 40)
        TC = M + JUMP_WEIGHT * J
        pos = lambda k: k / (n - 1)
        ap = np.array([[self.arc_penalty(i, pos(k)) for k in range(n)] for i in lst])
        ks = np.arange(n)

        def score(p):
            p = np.asarray(p)
            return ARC_WEIGHT * ap[p, ks].sum() + TC[p[:-1], p[1:]].sum()

        greedy, left = [], list(range(n))
        for k in range(n):
            pick = min(left, key=lambda c: ARC_WEIGHT * ap[c, k] + (0.5 * TC[greedy[-1], c] if k else 0))
            greedy.append(pick)
            left.remove(pick)
        by_target = sorted(range(n), key=lambda a: arc_target(pos(a)))
        by_energy = sorted(range(n), key=lambda a: E[a])
        ranked = [0] * n
        for r, p in enumerate(by_target):
            ranked[p] = by_energy[r]

        def improve(path):
            best, improved = score(path), True
            while improved:
                improved = False
                for a in range(n - 1):
                    for b in range(a + 1, n):
                        cand = path[:]
                        cand[a], cand[b] = cand[b], cand[a]
                        s = score(cand)
                        if s < best - 1e-9:
                            path, best, improved = cand, s, True
                for size in (1, 2, 3):
                    for a in range(n - size + 1):
                        seg, rest = path[a:a + size], path[:a] + path[a + size:]
                        for b in range(len(rest) + 1):
                            cand = rest[:b] + seg + rest[b:]
                            s = score(cand)
                            if s < best - 1e-9:
                                path, best, improved = cand, s, True
            return path, best

        (pa, sa), (pb, sb) = improve(greedy), improve(ranked)
        return [lst[k] for k in (pa if sa <= sb else pb)]

    def arc_deviation(self, lst):
        n = len(lst)
        if n < 2:
            return 0.0
        return sum(abs(self.t[i]["energy"] - arc_target(k / (n - 1))) for k, i in enumerate(lst)) / n


def style_model_full():
    """StyleModel over the app's tracks with every label the user gave (what the app runs)."""
    data = load("app/biblioteca.json")
    st = load("estilos.json")
    sm = StyleModel(data["tracks"], load("app/escuta.json"), st["taxonomy"], priors())
    return data, st, sm.fit(st.get("labels", {}))
