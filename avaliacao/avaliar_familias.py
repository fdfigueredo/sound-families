"""Quality of the sound families (Tarefa 2a).

- Silhouette (cosine, full 512-d CLAP space) of the families the app shows today.
- Re-run of the clustering pipeline exactly as `familias.py cluster` (UMAP 10-d cosine, n_neighbors 15,
  min_dist 0, HDBSCAN min_cluster_size 8, min_samples 3) on the same embeddings, then:
  silhouette in the UMAP space, DBCV (density-based validity, made for HDBSCAN) and noise share.
- Stability: the same pipeline with 10 UMAP seeds, adjusted Rand index between runs.
- Share of songs "sem família clara" (the app's `unclear` flag) and HDBSCAN noise.

Needs the CLAP embeddings: avaliacao-detalhes/clap.npy + clap_ids.json, exported from a COPY of the
Chroma store (see README). Run:
  uv run --python 3.12 --with numpy --with matplotlib --with umap-learn --with scikit-learn --with hdbscan python avaliacao/avaliar_familias.py
"""
from __future__ import annotations

import json
import sys
import warnings
from itertools import combinations

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from comum import OUT, PRIVATE, load  # noqa: E402

warnings.filterwarnings("ignore")


def pipeline(X, seed):
    import umap
    from sklearn.cluster import HDBSCAN
    Xc = umap.UMAP(n_components=10, n_neighbors=15, min_dist=0.0, metric="cosine", random_state=seed).fit_transform(X)
    return Xc, HDBSCAN(min_cluster_size=8, min_samples=3).fit_predict(Xc)


def main():
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    data = load("app/biblioteca.json")
    X = np.load(PRIVATE / "clap.npy")
    ids = json.load(open(PRIVATE / "clap_ids.json"))
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    tr = {t["id"]: t for t in data["tracks"]}
    fam = np.array([tr[i]["family"] for i in ids])
    core = np.array([tr[i]["core"] for i in ids])
    unclear = np.array([tr[i]["unclear"] for i in ids])
    n = len(ids)

    res = {"faixas": n, "familias_no_app": int(len(set(fam))),
           "sem_familia_clara_unclear": int(unclear.sum()),
           "fora_do_nucleo_core_false": int((~core).sum()),
           "silhueta_app_clap_cosseno_todas": float(silhouette_score(X, fam, metric="cosine")),
           "silhueta_app_clap_cosseno_so_nucleo": float(silhouette_score(X[core], fam[core], metric="cosine"))}

    # random baseline for the silhouette: same family sizes, shuffled labels
    rng = np.random.default_rng(0)
    res["silhueta_rotulos_embaralhados_media"] = float(np.mean(
        [silhouette_score(X, rng.permutation(fam), metric="cosine") for _ in range(50)]))

    runs = []
    for seed in range(10):
        Xc, lab = pipeline(X, seed if seed else 42)
        runs.append(lab)
        if seed == 0:
            ok = lab >= 0
            res["rerun_seed42"] = {"clusters": int(lab.max() + 1), "ruido": int((~ok).sum()),
                                   "ruido_pct": float((~ok).mean()),
                                   "silhueta_umap10_sem_ruido": float(silhouette_score(Xc[ok], lab[ok])),
                                   "silhueta_clap_sem_ruido": float(silhouette_score(X[ok], lab[ok], metric="cosine")),
                                   "ari_vs_familias_do_app": float(adjusted_rand_score(fam, lab))}
            try:
                from hdbscan.validity import validity_index
                res["rerun_seed42"]["dbcv_umap10"] = float(validity_index(Xc[ok].astype(np.float64), lab[ok]))
            except Exception as e:
                res["rerun_seed42"]["dbcv_umap10"] = f"não calculado: {e}"
            sil_samples = __import__("sklearn.metrics", fromlist=["silhouette_samples"]).silhouette_samples(
                X, fam, metric="cosine")
    aris = [adjusted_rand_score(a, b) for a, b in combinations(runs, 2)]
    res["estabilidade_10_seeds"] = {"ari_medio": float(np.mean(aris)), "ari_min": float(np.min(aris)),
                                    "clusters_por_seed": [int(r.max() + 1) for r in runs],
                                    "ruido_por_seed": [int((r < 0).sum()) for r in runs]}
    names = {f["id"]: f["name"] for f in data["families"]}
    res["silhueta_por_familia"] = {names[f]: float(sil_samples[fam == f].mean()) for f in sorted(set(fam))}
    (OUT / "familias_metricas.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), "utf-8")
    plot(res, sil_samples, fam, names)
    print(json.dumps(res, indent=1, ensure_ascii=False))


def plot(res, sil, fam, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#999999"})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150, gridspec_kw={"width_ratios": [2.2, 1]})
    order = sorted(set(fam), key=lambda f: -sil[fam == f].mean())
    y = 0
    ticks = []
    for f in order:
        v = np.sort(sil[fam == f])
        ax.barh(np.arange(y, y + len(v)), v, height=1.0, color=np.where(v >= 0, "#257de0", "#f47230"), linewidth=0)
        ticks.append((y + len(v) / 2, f"{names[f]} ({len(v)})"))
        y += len(v) + 4
    ax.axvline(0, color="#666666", linewidth=0.8)
    ax.axvline(res["silhueta_app_clap_cosseno_todas"], color="#191919", linestyle="--", linewidth=1)
    ax.text(res["silhueta_app_clap_cosseno_todas"] + 0.005, y - 2, f"média {res['silhueta_app_clap_cosseno_todas']:.2f}",
            fontsize=9, va="top")
    ax.set_yticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("silhueta por faixa (cosseno no espaço CLAP 512-d)  ·  laranja = mais perto de outra família")
    ax.set_title("Silhueta das 8 famílias do app", loc="left", fontsize=11)

    r = res["rerun_seed42"]
    labels = ["Famílias do app\n(espaço CLAP)", "Rótulos\nembaralhados", "Re-execução\n(espaço UMAP 10-d)"]
    vals = [res["silhueta_app_clap_cosseno_todas"], res["silhueta_rotulos_embaralhados_media"], r["silhueta_umap10_sem_ruido"]]
    ax2.bar(range(3), vals, color=["#257de0", "#8c8c8c", "#00b894"], width=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax2.text(i, v + 0.01 if v >= 0 else 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=10)
    ax2.axhline(0, color="#666666", linewidth=0.8)
    ax2.set_xticks(range(3), labels, fontsize=8.5)
    ax2.set_title("Silhueta média (−1 a 1)", loc="left", fontsize=11)
    ax2.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax2.set_axisbelow(True)
    dbcv = r.get("dbcv_umap10")
    st = res["estabilidade_10_seeds"]
    fig.suptitle(f"Famílias: {res['sem_familia_clara_unclear']} de {res['faixas']} faixas 'sem família clara'"
                 f" · re-execução: {r['clusters']} clusters, {r['ruido_pct']:.0%} ruído"
                 + (f", DBCV {dbcv:.2f}" if isinstance(dbcv, float) else "")
                 + f" · estabilidade entre 10 seeds: ARI médio {st['ari_medio']:.2f}",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "familias_silhueta.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
