"""Group a rekordbox collection into sound "families" and set moments.

    uv run python familias.py update    # new files -> embed + place in the existing families (atualizar.bat)
    uv run python familias.py cluster   # full regroup, names carried over (reagrupar.bat); --rename for fresh names
    uv run python familias.py embed     # CLAP audio embeddings -> ./chroma (incremental)
    uv run python familias.py app       # rebuild app/biblioteca.json after editing names.json
    uv run python familias.py serve     # open the app at http://127.0.0.1:8765 with audio preview

Reads master.db through pyrekordbox (read-only). Never writes to rekordbox.
"""
from __future__ import annotations

import argparse
import html
import json
import mimetypes
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
CHROMA_DIR = ROOT / "chroma"
CLUSTERS_JSON = ROOT / "clusters.json"
NAMES_JSON = ROOT / "names.json"
FEATURES_JSON = ROOT / "features.json"
APP_DIR = ROOT / "app"
APP_DATA = APP_DIR / "biblioteca.json"
APP_STATE = ROOT / "app_state.json"  # the set shared by every device (PC, phone)
APP_STATE_KEYS = {"set", "setVersions", "setUndo"}
APP_STATE_MAX = 2_000_000  # bytes
MIXES_DIR = ROOT / "mixes"  # rendered set mixes (mix.py), newest few kept
APP_FILES = {"index.html": "text/html", "app.js": "text/javascript", "cost.js": "text/javascript",
             "player.js": "text/javascript", "estilos.js": "text/javascript",
             "app.css": "text/css", "plotly.min.js": "text/javascript", "biblioteca.json": "application/json",
             "escuta.json": "application/json"}
STYLES_JSON = ROOT / "estilos.json"  # the user's style taxonomy and labels (edited in the Estilos tab)

MODEL_ID = "laion/clap-htsat-unfused"  # larger_clap_music on HF has broken weights (text-audio sims ~0)
SR = 48_000
FEAT_SR = 22_050
WINDOW_S = 10.0
WINDOW_POSITIONS = (0.2, 0.4, 0.6, 0.8)  # fractions of the track to sample
MIN_TRACK_S = 45  # shorter items are samples / loops, not tracks
MAX_TRACK_S = 15 * 60  # longer items are recorded mixes, not tracks
SKIP_PATH_PARTS = ("/rekordbox/Sampler/", "/PioneerDJ/Demo Tracks/")
SKIP_GENRES = ("Loop Samples",)
DUP_SIM = 0.999  # embeddings this close are the same audio saved under another name

# Vocabulary used to suggest "Mood / Texture" names via CLAP text-audio similarity.
MOODS = [
    "Euphoric", "Dark", "Hypnotic", "Melancholic", "Playful", "Sensual", "Aggressive",
    "Dreamy", "Groovy", "Warm", "Tense", "Uplifting", "Sunny", "Nocturnal", "Nostalgic",
    "Raw", "Cheeky", "Mysterious", "Festive", "Laid-back", "Driving", "Romantic", "Gritty",
]
TEXTURES = [
    "Rolling Bass", "Crisp Percussion", "Lush Pads", "Chopped Vocals", "Distorted Synths",
    "Punchy Kicks", "Airy Piano", "Acid Lines", "Brass Stabs", "Tribal Drums", "Glitchy FX",
    "Deep Sub Bass", "Disco Strings", "Funky Guitar", "Shuffled Hats", "Wobbly Bass",
    "Vocal Chants", "Retro Synths", "Organic Percussion", "Plucky Leads", "Big Room Leads",
    "Tamborzão Beat", "Latin Percussion", "Warm Rhodes", "Filtered Loops",
]

# Set moments. Energy percentile bands; Closing is taken first from anthemic tracks.
PHASES = ["1 · Warm-up", "2 · Build-up", "3 · Main Floor", "4 · Peak Time", "5 · Closing"]
ENERGY_HI = ["high energy peak time club banger", "intense powerful dance music with a heavy driving beat",
             "hard hitting energetic rave track"]
ENERGY_LO = ["calm mellow relaxed warm-up music", "soft gentle chill groove with low energy",
             "laid-back downtempo music"]
ANTHEM = ["the last song of the night, emotional and uplifting", "a big nostalgic singalong hit to close the party",
          "euphoric disco anthem with piano and strings"]
# Contrasted against peak-time styles, otherwise loud funk also reads as "anthemic".
NOT_ANTHEM = ["aggressive brazilian funk with heavy bass", "dark hypnotic minimal techno", "raw distorted electro"]
CLOSING_SHARE = 0.15  # fraction of the collection that goes to Closing
CLOSING_MIN_ENERGY = 0.35  # closers still need a floor, not ambient fillers


# --------------------------------------------------------------------------- rekordbox

def load_tracks() -> list[dict]:
    from pyrekordbox import Rekordbox6Database

    db = Rekordbox6Database()
    try:
        out = []
        for c in db.get_content():
            out.append({
                "id": str(c.ID),
                "title": c.Title or "",
                "artist": c.ArtistName or "",
                "genre": c.GenreName or "",
                "key": c.KeyName or "",
                "bpm": round(c.BPM / 100, 1) if c.BPM else 0.0,
                "length": c.Length or 0,
                "path": c.FolderPath or "",
            })
        return out
    finally:
        db.session.rollback()
        db.close()


def eligible(t: dict) -> str | None:
    """Return a skip reason, or None if the track should be analysed."""
    if any(p in t["path"] for p in SKIP_PATH_PARTS) or t["genre"] in SKIP_GENRES:
        return "sample"
    if t["length"] and t["length"] < MIN_TRACK_S:
        return "short"
    if t["length"] and t["length"] > MAX_TRACK_S:
        return "mix"
    if not os.path.exists(t["path"]):
        return "missing"
    return None


# --------------------------------------------------------------------------- audio

class Clap:
    def __init__(self):
        import torch
        from transformers import ClapModel, ClapProcessor

        self.torch = torch
        self.model = ClapModel.from_pretrained(MODEL_ID).eval()
        self.proc = ClapProcessor.from_pretrained(MODEL_ID)

    @staticmethod
    def _vec(out):
        if not hasattr(out, "shape"):  # transformers 5 returns a ModelOutput
            pooled = getattr(out, "pooler_output", None)
            out = pooled if pooled is not None else out[0]
        out = out.detach().cpu().numpy()
        return out / np.linalg.norm(out, axis=-1, keepdims=True)

    def audio(self, windows: list[np.ndarray]) -> np.ndarray:
        inputs = self.proc(audio=windows, sampling_rate=SR, return_tensors="pt")
        with self.torch.no_grad():
            return self._vec(self.model.get_audio_features(**inputs))

    def text(self, prompts: list[str]) -> np.ndarray:
        inputs = self.proc(text=prompts, return_tensors="pt", padding=True)
        with self.torch.no_grad():
            return self._vec(self.model.get_text_features(**inputs))


def read_windows(path: str, length_s: float, sr: int = SR) -> list[np.ndarray]:
    import librosa

    if not length_s:
        length_s = librosa.get_duration(path=path)
    windows = []
    for pos in WINDOW_POSITIONS:
        offset = max(0.0, min(length_s * pos, length_s - WINDOW_S))
        y, _ = librosa.load(path, sr=sr, mono=True, offset=offset, duration=WINDOW_S)
        if len(y) > sr:  # at least 1 s of audio
            windows.append(y)
    return windows


def audio_features(path: str, length_s: float) -> dict:
    """Signal-level energy cues from the same windows CLAP sees."""
    import librosa

    y = np.concatenate(read_windows(path, length_s, FEAT_SR))
    rms = librosa.feature.rms(y=y)[0]
    onset = librosa.onset.onset_strength(y=y, sr=FEAT_SR)
    harm, perc = librosa.effects.hpss(y)
    spec = np.abs(librosa.stft(y)) ** 2
    freqs = librosa.fft_frequencies(sr=FEAT_SR)
    return {
        "loudness_db": float(20 * np.log10(rms.mean() + 1e-9)),
        "onset_strength": float(onset.mean()),
        "percussive": float((perc ** 2).sum() / ((harm ** 2).sum() + (perc ** 2).sum() + 1e-9)),
        "brightness": float(librosa.feature.spectral_centroid(S=np.sqrt(spec), sr=FEAT_SR).mean()),
        "sub_share": float(spec[freqs < 150].sum() / (spec.sum() + 1e-9)),
    }


def collection():
    import chromadb

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection("tracks", metadata={"hnsw:space": "cosine"})


# --------------------------------------------------------------------------- embed

def migrate_by_path(tracks: list[dict], col) -> int:
    """Re-imported files get new rekordbox IDs: reuse their embedding/features by file path."""
    live = {t["id"] for t in tracks}
    old = col.get(include=["embeddings", "metadatas"])
    stale = {m["path"]: (tid, emb) for tid, emb, m in zip(old["ids"], old["embeddings"], old["metadatas"])
             if tid not in live}
    feats = json.loads(FEATURES_JSON.read_text("utf-8")) if FEATURES_JSON.exists() else {}
    moved = 0
    for t in tracks:
        if t["id"] in old["ids"] or t["path"] not in stale or eligible(t):
            continue
        old_id, emb = stale[t["path"]]
        meta = {k: t[k] for k in ("title", "artist", "genre", "key", "bpm", "length", "path")}
        col.upsert(ids=[t["id"]], embeddings=[list(emb)], metadatas=[meta])
        if old_id in feats:
            feats[t["id"]] = feats[old_id]
        moved += 1
    gone = {tid for tid in old["ids"] if tid not in live}
    if gone:
        col.delete(ids=list(gone))
    feats = {k: v for k, v in feats.items() if k in live}
    FEATURES_JSON.write_text(json.dumps(feats, indent=1), "utf-8")
    return moved


def cmd_embed(args):
    tracks = load_tracks()
    col = collection()
    moved = migrate_by_path(tracks, col)
    if moved:
        print(f"reused {moved} embeddings from previous IDs (same file path)")
    done = set(col.get(include=[])["ids"])

    skipped: dict[str, int] = {}
    todo = []
    for t in tracks:
        reason = eligible(t)
        if reason:
            skipped[reason] = skipped.get(reason, 0) + 1
        elif t["id"] not in done or args.force:
            todo.append(t)
    print(f"{len(tracks)} tracks | already embedded {len(done)} | to embed {len(todo)} | skipped {skipped}")
    if not todo:
        return

    clap = Clap()
    for i, t in enumerate(todo, 1):
        try:
            windows = read_windows(t["path"], t["length"])
            if not windows:
                raise ValueError("no audio decoded")
            emb = clap.audio(windows).mean(axis=0)
            emb /= np.linalg.norm(emb)
        except Exception as e:  # corrupt / unsupported file: report and continue
            print(f"  [{i}/{len(todo)}] FAIL {t['path']}: {e}", file=sys.stderr)
            continue
        meta = {k: t[k] for k in ("title", "artist", "genre", "key", "bpm", "length", "path")}
        col.upsert(ids=[t["id"]], embeddings=[emb.tolist()], metadatas=[meta])
        print(f"  [{i}/{len(todo)}] {t['artist']} - {t['title']}", flush=True)


# --------------------------------------------------------------------------- cluster

VERSION_WORDS = r"\b(extended|original|radio|club|edit|mix|version|versao|remaster(ed)?|\d{4})\b"


def song_key(m: dict) -> tuple[str, str, str]:
    """(main artist, base title, version) — Radio Edit and Extended Mix of one song share a key."""
    main = re.split(r",|&| x | feat\.? | ft\.? ", m["artist"].lower())[0].strip()
    title = re.sub(r"[(\[]\s*(feat|ft)\b[^)\]]*[)\]]|\b(feat|ft)\.? [^()\[\]-]*", "", m["title"].lower())
    version = " ".join(re.findall(r"[(\[]([^)\]]*)[)\]]", title))
    base = re.sub(r"[(\[][^)\]]*[)\]]", "", title)
    if " - " in base:
        base, suffix = base.split(" - ", 1)
        version += " " + suffix
    version = re.sub(VERSION_WORDS, " ", version)
    norm = lambda s: re.sub(r"[^\w]+", " ", s).strip()
    return norm(main), norm(base), norm(version)


def dedupe(ids, Xn, metas):
    """Map every entry to a representative: same song (any edit) or identical audio.

    The longest copy wins, so extended mixes are kept over radio edits."""
    order = sorted(range(len(ids)), key=lambda i: -(metas[i].get("length") or 0))
    rep = {i: i for i in range(len(ids))}
    first: dict[tuple, int] = {}
    seen: list[int] = []
    for i in order:
        j = first.setdefault(song_key(metas[i]), i)
        if j == i and seen:
            close = [s for s in seen if Xn[s] @ Xn[i] >= DUP_SIM]
            j = rep[close[0]] if close else i
        rep[i] = j
        seen.append(i)
    keep = [i for i in range(len(ids)) if rep[i] == i]
    copies = {i: [ids[k] for k in range(len(ids)) if rep[k] == i and k != i] for i in keep}
    return keep, copies


def ensure_features(ids, metas) -> dict[str, dict]:
    feats = json.loads(FEATURES_JSON.read_text("utf-8")) if FEATURES_JSON.exists() else {}
    todo = [(tid, m) for tid, m in zip(ids, metas) if tid not in feats]
    for n, (tid, m) in enumerate(todo, 1):
        try:
            feats[tid] = audio_features(m["path"], m.get("length", 0))
        except Exception as e:
            print(f"  features FAIL {m['path']}: {e}", file=sys.stderr)
        if n % 20 == 0 or n == len(todo):
            print(f"  audio features {n}/{len(todo)}", flush=True)
            FEATURES_JSON.write_text(json.dumps(feats, indent=1), "utf-8")
    return feats


def zscore(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / (v.std() + 1e-9)


def percentile(v: np.ndarray) -> np.ndarray:
    return v.argsort().argsort() / max(len(v) - 1, 1)


def set_moments(ids, X, metas, clap: Clap):
    """Energy percentile (0-1), anthem percentile and a set phase per track."""
    feats = ensure_features(ids, metas)
    f = lambda k: np.array([feats.get(i, {}).get(k, np.nan) for i in ids])

    def contrast(pos, neg):
        return (X @ clap.text(pos).T).mean(1) - (X @ clap.text(neg).T).mean(1)

    bpm = np.clip(np.array([m["bpm"] or 120 for m in metas]), 90, 150)
    parts = {  # weight, values
        "clap": (0.35, contrast(ENERGY_HI, ENERGY_LO)),
        "loud": (0.15, f("loudness_db")),
        "onset": (0.15, f("onset_strength")),
        "perc": (0.15, f("percussive")),
        "bright": (0.10, f("brightness")),
        "bpm": (0.10, bpm),
    }
    score = np.zeros(len(ids))
    for w, v in parts.values():
        v = np.where(np.isnan(v), np.nanmean(v), v)
        score += w * zscore(v)
    energy = percentile(score)
    anthem = percentile(contrast(ANTHEM, NOT_ANTHEM))

    phase = np.where(energy < 0.25, 0, np.where(energy < 0.5, 1, np.where(energy < 0.75, 2, 3)))
    candidates = np.where(energy >= CLOSING_MIN_ENERGY)[0]
    n_close = int(round(CLOSING_SHARE * len(ids)))
    closing = candidates[np.argsort(-anthem[candidates])][:n_close]
    phase[closing] = 4
    return energy, anthem, phase


def suggest_names(centroids: np.ndarray, clap: Clap) -> list[str]:
    """Pick, per cluster, the mood and texture that are most *distinctive* for it."""
    mood_t = clap.text([f"{m.lower()} electronic dance music" for m in MOODS])
    tex_t = clap.text([f"dance music with {x.lower()}" for x in TEXTURES])
    c = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)

    def pick(text_emb, vocab):
        s = c @ text_emb.T
        s = s - s.mean(axis=0, keepdims=True)  # relative to the other clusters
        return [vocab[j] for j in s.argmax(axis=1)]

    return [f"{m} / {x}" for m, x in zip(pick(mood_t, MOODS), pick(tex_t, TEXTURES))]


def unique_songs():
    """Embedded, live, eligible entries collapsed to one entry per song."""
    col = collection()
    got = col.get(include=["embeddings", "metadatas"])
    ids, X, metas = got["ids"], np.asarray(got["embeddings"]), got["metadatas"]
    # Tracks deleted from rekordbox since embedding, and samples/demos/mixes, are dropped.
    live = {t["id"]: t for t in load_tracks()}
    keep = [i for i, tid in enumerate(ids) if tid in live and not eligible(live[tid])]
    ids, X, metas = [ids[i] for i in keep], X[keep], [metas[i] for i in keep]
    for tid, m in zip(ids, metas):
        m.setdefault("length", live[tid]["length"])
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    keep, copies = dedupe(ids, X, metas)
    copies = {ids[i]: copies[i] for i in keep}
    n_all = len(ids)
    ids, X, metas = [ids[i] for i in keep], X[keep], [metas[i] for i in keep]
    print(f"{n_all} embedded entries -> {len(ids)} unique songs")
    return ids, X, metas, copies


def previous_state() -> tuple[dict, list[str]]:
    """{any id of a song (incl. merged copies) -> its previous track record}, previous auto names."""
    if not CLUSTERS_JSON.exists():
        return {}, []
    data = json.loads(CLUSTERS_JSON.read_text("utf-8"))
    old = {}
    for t in data["tracks"]:
        for tid in [t["id"], *t.get("copies", [])]:
            old[tid] = t
    return old, data.get("auto_names", [])


def find_old(tid: str, copies: dict, old: dict) -> dict | None:
    return next((old[x] for x in [tid, *copies[tid]] if x in old), None)


def finalize(ids, X, metas, copies, cluster, core, unclear, xy, added, auto_names, names):
    """Energy/moments for every song, then clusters.json + app data."""
    energy, anthem, phase = set_moments(ids, X, metas, Clap())
    tracks = []
    for i, tid in enumerate(ids):
        tracks.append({
            "id": tid, **metas[i], "copies": copies[tid],
            "cluster": int(cluster[i]), "core": bool(core[i]), "unclear": bool(unclear[i]),
            "energy": round(float(energy[i]) * 100), "anthem": round(float(anthem[i]) * 100),
            "phase": int(phase[i]), "x": float(xy[i][0]), "y": float(xy[i][1]), "added": added[i],
        })
    CLUSTERS_JSON.write_text(json.dumps({"auto_names": auto_names, "phases": PHASES, "tracks": tracks},
                                        indent=1, ensure_ascii=False), "utf-8")
    NAMES_JSON.write_text(json.dumps(names, indent=2, ensure_ascii=False), "utf-8")
    print()
    for c in sorted(set(int(x) for x in cluster)):
        n = sum(1 for t in tracks if t["cluster"] == c)
        print(f"  {names[str(c)]:<42} {n:>3}")
    print("  " + " · ".join(f"{p} {sum(1 for t in tracks if t['phase'] == k)}" for k, p in enumerate(PHASES)))
    export_app()
    return tracks


def carry_names(ids, copies, labels, k, auto, old, old_names) -> tuple[dict, list[int]]:
    """Give each new cluster the name of the old family it overlaps most (Jaccard >= 0.3)."""
    new_sets = [set() for _ in range(k)]
    for i, tid in enumerate(ids):
        new_sets[labels[i]].update([tid, *copies[tid]])
    old_sets: dict[int, set] = {}
    for tid, t in old.items():
        old_sets.setdefault(t["cluster"], set()).add(tid)
    pairs = sorted(((len(a & b) / len(a | b), c, o) for c, a in enumerate(new_sets)
                    for o, b in old_sets.items() if a | b), reverse=True)
    names, used_new, used_old = {}, set(), set()
    for jac, c, o in pairs:
        if jac < 0.3 or c in used_new or o in used_old or str(o) not in old_names:
            continue
        names[str(c)] = old_names[str(o)]
        used_new.add(c)
        used_old.add(o)
    fresh = [c for c in range(k) if str(c) not in names]
    for c in fresh:
        names[str(c)] = auto[c]
    return names, fresh


def cmd_cluster(args):
    """Full regroup. Names carry over from the previous families unless --rename."""
    import umap
    from datetime import date
    from sklearn.cluster import HDBSCAN

    ids, X, metas, copies = unique_songs()
    old, _ = previous_state()
    old_names = json.loads(NAMES_JSON.read_text("utf-8")) if NAMES_JSON.exists() else {}

    reducer = dict(n_neighbors=args.neighbors, min_dist=0.0, metric="cosine", random_state=args.seed)
    Xc = umap.UMAP(n_components=10, **reducer).fit_transform(X)
    X2 = umap.UMAP(n_components=2, **{**reducer, "min_dist": 0.15}).fit_transform(X)

    labels = HDBSCAN(min_cluster_size=args.min_size, min_samples=args.min_samples).fit_predict(Xc)
    k = labels.max() + 1
    if k == 0:
        sys.exit("HDBSCAN found no clusters; try a smaller --min-size")
    centroids = np.stack([X[labels == c].mean(axis=0) for c in range(k)])

    # Noise points join the closest family (cosine, full embedding space) but stay flagged.
    cn = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
    final = np.where(labels >= 0, labels, (X @ cn.T).argmax(axis=1))
    print(f"{k} clusters, {int((labels < 0).sum())} noise points assigned to nearest cluster")

    auto = suggest_names(centroids, Clap())
    if args.rename or not old:
        names, fresh = {str(c): auto[c] for c in range(k)}, list(range(k))
    else:
        names, fresh = carry_names(ids, copies, final, k, auto, old, old_names)
    today = date.today().isoformat()
    # Songs grouped before dates were tracked keep "" (old), so only real arrivals show as new.
    added = [o.get("added", "") if (o := find_old(tid, copies, old)) else today for tid in ids]
    finalize(ids, X, metas, copies, final, labels >= 0, [False] * len(ids), X2, added, auto, names)
    if fresh:
        print("\nFamilies with a suggested name to review in names.json: "
              + ", ".join(f"{c} = {names[str(c)]!r}" for c in fresh))


def cmd_update(args):
    """Incremental: analyse new files, keep existing families fixed, place new songs in the
    closest family. Never writes to rekordbox."""
    from datetime import date

    args.force = False
    cmd_embed(args)
    old, auto = previous_state()
    if not old:
        print("No previous grouping: running a full cluster instead.")
        return cmd_cluster(argparse.Namespace(min_size=8, min_samples=3, neighbors=15, seed=42, rename=False))
    names = json.loads(NAMES_JSON.read_text("utf-8"))
    ids, X, metas, copies = unique_songs()
    today = date.today().isoformat()

    prev = [find_old(tid, copies, old) for tid in ids]
    known = [i for i, p in enumerate(prev) if p]
    fams = sorted(set(prev[i]["cluster"] for i in known))
    cent, thr = {}, {}
    for c in fams:
        members = ([i for i in known if prev[i]["cluster"] == c and prev[i]["core"]]
                   or [i for i in known if prev[i]["cluster"] == c])
        v = X[members].mean(axis=0)
        cent[c] = v / np.linalg.norm(v)
        thr[c] = float(np.percentile(X[members] @ cent[c], 10))  # 90% of members fit at least this well
    C = np.stack([cent[c] for c in fams])

    cluster, core, unclear, xy, added, new = [], [], [], [], [], []
    Xk = X[known]
    for i, tid in enumerate(ids):
        p = prev[i]
        if p:
            cluster.append(p["cluster"]); core.append(p["core"]); unclear.append(p.get("unclear", False))
            xy.append((p["x"], p["y"])); added.append(p.get("added", ""))
            continue
        sims = X[i] @ C.T
        c = fams[int(sims.argmax())]
        fits = bool(sims.max() >= thr[c])
        # Place it on the map among its 5 most similar known songs.
        nn = np.argsort(-(Xk @ X[i]))[:5]
        w = np.clip(Xk[nn] @ X[i], 1e-3, None)
        pos = np.array([[prev[known[j]]["x"], prev[known[j]]["y"]] for j in nn])
        cluster.append(c); core.append(fits); unclear.append(not fits)
        xy.append(tuple((pos * w[:, None]).sum(0) / w.sum())); added.append(today)
        new.append(i)

    finalize(ids, X, metas, copies, cluster, core, unclear, xy, added, auto, names)
    print(f"\n{len(new)} new song(s):")
    for i in new:
        flag = "  (no clear family)" if unclear[i] else ""
        print(f"  + {metas[i]['artist']} - {metas[i]['title']}  ->  {names[str(cluster[i])]}{flag}")
    n_unclear = sum(unclear)
    if n_unclear >= max(8, 0.1 * len(ids)):
        print(f"\n{n_unclear} songs have no clear family. Worth a full regroup: reagrupar.bat")


def export_app():
    from ordem import export_app as write_app_data

    data = json.loads(CLUSTERS_JSON.read_text("utf-8"))
    write_app_data(data["tracks"], json.loads(NAMES_JSON.read_text("utf-8")), data["phases"], APP_DATA)
    print(f"-> {APP_DATA}")


def cmd_app(args):
    export_app()


# --------------------------------------------------------------------------- serve

def lan_ip() -> str:
    """This PC's address on the local network (no packet is actually sent)."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def cmd_serve(args):
    import secrets
    import threading
    import webbrowser
    from http.cookies import SimpleCookie
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlsplit

    # Only files that are in the map can be streamed.
    library = {t["id"]: t for t in json.loads(CLUSTERS_JSON.read_text("utf-8"))["tracks"]}
    paths = {tid: t["path"] for tid, t in library.items()}
    # One mix render at a time, in a background thread; the app polls /mix-status.
    mix_job = {"state": "idle"}
    mix_lock = threading.Lock()

    def start_mix(body: dict) -> dict:
        import mix
        from datetime import datetime

        ids = [i for i in body.get("ids", []) if i in library]
        mode = "full" if body.get("mode") == "full" else "preview"
        fade = float(body.get("fade", 8))
        if len(ids) < 2 or not 1 <= fade <= 20:
            return {"error": "O set precisa de pelo menos 2 faixas."}
        if not mix_lock.acquire(blocking=False):
            return {"error": "Já existe um mix sendo gerado."}
        stamp = datetime.now().strftime("%Y-%m-%d-%H%M")
        out = MIXES_DIR / f"set-{stamp}-{'completo' if mode == 'full' else 'transicoes'}.mp3"
        mix_job.clear()
        mix_job.update(state="running", done=0, total=1, file=out.name)

        def run():
            try:
                meta = mix.render([library[i] for i in ids], mode, fade, out,
                                  progress=lambda d, t: mix_job.update(done=d, total=t))
                mix_job.update(state="done", meta=meta)
            except Exception as e:  # report to the app instead of dying silently
                mix_job.update(state="error", error=str(e))
            finally:
                mix_lock.release()

        threading.Thread(target=run, daemon=True).start()
        return {"ok": True}
    # --lan: other devices on the Wi-Fi need this key (from the QR code); this PC never does.
    state_lock = threading.Lock()

    def save_styles(body: dict) -> dict:
        """Merge {"labels": {track_id: {style: bool, "_ok": bool}}} into estilos.json."""
        with state_lock:
            cur = json.loads(STYLES_JSON.read_text("utf-8")) if STYLES_JSON.exists() else {"taxonomy": [], "labels": {}}
            allowed = set(cur["taxonomy"]) | {"_ok"}
            for tid, styles in (body.get("labels") or {}).items():
                if tid not in library or not isinstance(styles, dict):
                    continue
                clean = {k: bool(v) for k, v in styles.items() if k in allowed}
                if clean:
                    cur["labels"][tid] = clean  # the app always sends the track's full label set
            from datetime import date
            cur["updated"] = date.today().isoformat()
            tmp = STYLES_JSON.with_suffix(".tmp")
            tmp.write_text(json.dumps(cur, ensure_ascii=False, indent=1), "utf-8")
            tmp.replace(STYLES_JSON)
        return {"ok": True, "labelled": len(cur["labels"])}
    token = secrets.token_urlsafe(12) if args.lan else None
    phone_url = f"http://{lan_ip()}:{args.port}/?k={token}" if args.lan else None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def is_local(self):
            return self.client_address[0] in ("127.0.0.1", "::1")

        def authorized(self, query) -> bool:
            if self.is_local():
                return True
            cookie = SimpleCookie(self.headers.get("Cookie", ""))
            return token is not None and (query.get("k", [None])[0] == token
                                          or (cookie.get("sf_k") and cookie["sf_k"].value == token))

        def send_body(self, body: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            """Save the shared set state: {"data": {set, setVersions, setUndo}} -> {"rev": n}."""
            try:
                url = urlsplit(self.path)
                if not self.authorized(parse_qs(url.query)):
                    return self.send_error(403)
                if url.path not in ("/state", "/mix", "/estilos"):
                    return self.send_error(404)
                size = int(self.headers.get("Content-Length", 0))
                if size > APP_STATE_MAX:
                    return self.send_error(413)
                body = json.loads(self.rfile.read(size) or b"{}")
                if url.path == "/mix":
                    return self.send_body(json.dumps(start_mix(body)).encode(), "application/json")
                if url.path == "/estilos":
                    return self.send_body(json.dumps(save_styles(body)).encode(), "application/json")
                data = {k: v for k, v in (body.get("data") or {}).items() if k in APP_STATE_KEYS}
                with state_lock:
                    cur = json.loads(APP_STATE.read_text("utf-8")) if APP_STATE.exists() else {"rev": 0}
                    new = {"rev": cur["rev"] + 1, "data": data}
                    tmp = APP_STATE.with_suffix(".tmp")
                    tmp.write_text(json.dumps(new, ensure_ascii=False), "utf-8")
                    tmp.replace(APP_STATE)
                self.send_body(json.dumps({"rev": new["rev"]}).encode(), "application/json")
            except (ValueError, AttributeError):
                self.send_error(400)
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                pass

        def do_GET(self):
            try:
                url = urlsplit(self.path)
                query = parse_qs(url.query)
                if not self.authorized(query):
                    return self.send_error(403, "Open the link from the QR code shown on the computer")
                if "k" in query and not self.is_local():
                    # Remember the key in a cookie and drop it from the address bar, keeping the
                    # rest of the link (a QR can point at a mix download, not only the home page).
                    from urllib.parse import urlencode
                    rest = urlencode({k: v for k, v in query.items() if k != "k"}, doseq=True)
                    self.send_response(303)
                    # Lax (not Strict): the link arrives from the camera app, a cross-site navigation.
                    self.send_header("Set-Cookie", f"sf_k={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age=2592000")
                    self.send_header("Location", url.path + (f"?{rest}" if rest else ""))
                    self.end_headers()
                    return
                name = "index.html" if url.path == "/" else url.path.lstrip("/")
                if name == "mix-status":
                    return self.send_body(json.dumps(mix_job, ensure_ascii=False).encode(), "application/json")
                if name == "mixes":
                    import mix
                    return self.send_body(json.dumps(mix.list_mixes(MIXES_DIR), ensure_ascii=False).encode(),
                                          "application/json")
                if (m := re.fullmatch(r"mixes/(set-[\w-]+\.mp3)", name)) and (MIXES_DIR / m[1]).exists():
                    return self.send_audio(str(MIXES_DIR / m[1]), download="download" in query)
                if name == "state":
                    body = APP_STATE.read_bytes() if APP_STATE.exists() else b'{"rev": 0, "data": null}'
                    return self.send_body(body, "application/json")
                if name == "estilos":
                    body = STYLES_JSON.read_bytes() if STYLES_JSON.exists() else b'{"taxonomy": [], "labels": {}}'
                    return self.send_body(body, "application/json")
                if name == "lan-info" and self.is_local():
                    return self.send_body(json.dumps({"url": phone_url}).encode(), "application/json")
                if name == "qr.svg" and self.is_local() and phone_url:
                    import io
                    import qrcode
                    import qrcode.image.svg
                    # ?path=/mixes/x.mp3?download=1 -> QR for that page on the phone, key included.
                    target = query.get("path", ["/"])[0]
                    if not target.startswith("/") or target.startswith("//"):
                        return self.send_error(400)
                    base = phone_url.split("/?k=")[0]
                    link = f"{base}{target}{'&' if '?' in target else '?'}k={token}"
                    buf = io.BytesIO()
                    qrcode.make(link, image_factory=qrcode.image.svg.SvgPathImage, border=2).save(buf)
                    return self.send_body(buf.getvalue(), "image/svg+xml")
                if name in APP_FILES:
                    body = (APP_DIR / name).read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", f"{APP_FILES[name]}; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    self.wfile.write(body)
                elif (m := re.fullmatch(r"/audio/(\d+)", url.path)) and m[1] in paths:
                    self.send_audio(paths[m[1]])
                else:
                    self.send_error(404)
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                pass  # browser cancelled the request (seek / next track)

        def send_audio(self, path, download=False):
            size = os.path.getsize(path)
            start, end = 0, size - 1
            rng = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if rng and (rng[1] or rng[2]):
                if rng[1]:
                    start, end = int(rng[1]), min(int(rng[2]), size - 1) if rng[2] else size - 1
                else:
                    start = max(0, size - int(rng[2]))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(path)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{os.path.basename(path)}"')
            self.end_headers()
            with open(path, "rb") as fh:
                fh.seek(start)
                left = end - start + 1
                while left > 0 and (chunk := fh.read(min(256 * 1024, left))):
                    self.wfile.write(chunk)
                    left -= len(chunk)

    mimetypes.add_type("audio/flac", ".flac")
    import socket

    # Windows lets 0.0.0.0 and 127.0.0.1 share a port, so a second copy would start "fine" while
    # the browser keeps talking to the first one. Refuse if anything already answers here.
    with socket.socket() as probe:
        probe.settimeout(0.5)
        busy = probe.connect_ex(("127.0.0.1", args.port)) == 0
    try:
        if busy:
            raise OSError("port in use")
        srv = ThreadingHTTPServer(("0.0.0.0" if args.lan else "127.0.0.1", args.port), Handler)
    except OSError:
        sys.exit(f"\nA porta {args.port} ja esta em uso: o app provavelmente ja esta aberto em outra janela.\n"
                 f"Feche a outra janela do app (abrir_mapa.bat ou abrir_no_celular.bat) e tente de novo.")
    url = f"http://127.0.0.1:{args.port}/"
    print(f"App with audio at {url}  (Ctrl+C to stop)", flush=True)
    if phone_url:
        import qrcode
        print(f"\nPhone (same Wi-Fi): scan the QR code, or click the phone button in the app:\n{phone_url}\n")
        try:  # some Windows consoles can't draw the block characters; the app button always works
            sys.stdout.reconfigure(encoding="utf-8")
            q = qrcode.QRCode(border=1)
            q.add_data(phone_url)
            q.print_ascii(out=sys.stdout, invert=True)
        except (UnicodeEncodeError, AttributeError, ValueError):
            print("(QR code: use the phone button at the top of the app)")
        sys.stdout.flush()
    if not args.no_open:
        webbrowser.open(url)
    srv.serve_forever()


# --------------------------------------------------------------------------- main

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed"); e.add_argument("--force", action="store_true"); e.set_defaults(fn=cmd_embed)
    c = sub.add_parser("cluster")
    c.add_argument("--min-size", type=int, default=8)
    c.add_argument("--min-samples", type=int, default=3)
    c.add_argument("--neighbors", type=int, default=15)
    c.add_argument("--seed", type=int, default=42)
    c.add_argument("--rename", action="store_true", help="discard names.json and use fresh auto names")
    c.set_defaults(fn=cmd_cluster)
    u = sub.add_parser("update", help="embed new files and place them in the existing families")
    u.set_defaults(fn=cmd_update)
    h = sub.add_parser("app", help="rebuild app/biblioteca.json (e.g. after editing names.json)")
    h.set_defaults(fn=cmd_app)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-open", action="store_true")
    s.add_argument("--lan", action="store_true", help="also serve phones on the same Wi-Fi (key required)")
    s.set_defaults(fn=cmd_serve)
    a = ap.parse_args()
    a.fn(a)
