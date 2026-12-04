"""Leave-one-out evaluation of the style model (Tarefa 1).

Ground truth = tracks the user reviewed in the Estilos tab (`_ok: true` in estilos.json).
For each reviewed track: drop ITS label (positives, negatives and the gate centres that used it),
refit the model on everyone else's labels and score the held-out track. No other information about
the held-out track's label reaches the model. MAEST embeddings and Discogs probabilities are
unsupervised features computed from audio, so they are not leakage.

Run:  uv run --python 3.12 --with numpy --with matplotlib python avaliacao/avaliar_estilos.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from comum import OUT, PRIVATE, DATA, StyleModel, load, priors  # noqa: E402

RNG = np.random.default_rng(42)
MIN_EX = 3  # styles with fewer reviewed examples are listed but not scored per class


def main():
    data = load("app/biblioteca.json")
    st = load("estilos.json")
    tax, labels = st["taxonomy"], st.get("labels", {})
    tracks = data["tracks"]
    sm = StyleModel(tracks, load("app/escuta.json"), tax, priors())
    idx = {t["id"]: i for i, t in enumerate(tracks)}

    gold = {tid: [s for s in tax if L.get(s) is True] for tid, L in labels.items()
            if L.get("_ok") and tid in idx}
    gold = {k: v for k, v in gold.items() if v}
    ids = sorted(gold, key=lambda k: idx[k])
    n = len(ids)
    freq = Counter(s for v in gold.values() for s in v)
    big = [s for s in tax if freq[s] >= MIN_EX]

    # sanity check: with all labels, this port must give the same styles as the app's own Python port
    sys.path.insert(0, str(DATA))
    try:
        from estilos_modelo import styles_of
        ref = styles_of(tracks)
        sm.fit(labels)
        diff = sum(1 for i, t in enumerate(tracks) if sm.styles(i) != ref[t["id"]])
        print(f"check vs estilos_modelo.py: {diff} of {len(tracks)} tracks differ")
    except Exception as e:  # the check is optional (needs the project folder)
        diff = None
        print("check vs estilos_modelo.py skipped:", e)

    variants = {
        "Modelo do app (prior + kNN + limiar)": "app",
        "Baseline: só prior Discogs/MAEST": "prior",
        "Baseline: classe mais frequente": "major",
        "Ablação: kNN sem prior": "knn",
        "Ablação: sem limiar por vizinhança": "nogate",
    }
    preds = {v: {} for v in variants.values()}
    for tid in ids:
        i = idx[tid]
        rest = {k: L for k, L in labels.items() if k != tid}
        sm.fit(rest)
        f_rest = Counter(s for k, v in gold.items() if k != tid for s in v)
        for name, v in variants.items():
            if v == "major":
                ranked = [s for s, _ in f_rest.most_common()] + [s for s in tax if s not in f_rest]
                preds[v][tid] = {"ranked": ranked, "set": ranked[:1], "covered": True, "top": None}
                continue
            sc = sm.scores(i, v)
            ranked = sorted(tax, key=lambda s: -sc[s])
            preds[v][tid] = {"ranked": ranked, "set": sm.suggest(sc), "covered": sc[ranked[0]] >= 0.5,
                             "top": round(sc[ranked[0]], 3)}

    def metrics(P, sample=None):
        sample = ids if sample is None else sample
        top1 = np.mean([P[t]["ranked"][0] in gold[t] for t in sample])
        top3 = np.mean([bool(set(P[t]["ranked"][:3]) & set(gold[t])) for t in sample])
        f1s = {}
        for s in big:
            tp = sum(1 for t in sample if s in P[t]["set"] and s in gold[t])
            fp = sum(1 for t in sample if s in P[t]["set"] and s not in gold[t])
            fn = sum(1 for t in sample if s not in P[t]["set"] and s in gold[t])
            f1s[s] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
        exact = np.mean([set(P[t]["set"]) == set(gold[t]) for t in sample])
        cov = np.mean([P[t]["covered"] for t in sample])
        return {"top1": top1, "top3": top3, "f1_macro": float(np.mean(list(f1s.values()))),
                "f1_por_estilo": f1s, "acerto_exato_conjunto": exact, "cobertura": cov}

    def boot(P, key, B=2000):
        vals = []
        for _ in range(B):
            sample = list(RNG.choice(ids, size=n, replace=True))
            vals.append(metrics(P, sample)[key])
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    res = {"n_avaliadas": n, "estilos_com_3_ou_mais": {s: freq[s] for s in big},
           "estilos_com_menos_de_3": {s: freq[s] for s in tax if 0 < freq[s] < MIN_EX},
           "estilos_sem_exemplo": [s for s in tax if not freq[s]],
           "faixas_multirrotulo": sum(1 for v in gold.values() if len(v) > 1),
           "checagem_vs_estilos_modelo_py": diff, "variantes": {}}
    for name, v in variants.items():
        m = metrics(preds[v])
        m["ic95_top1"] = boot(preds[v], "top1")
        m["ic95_f1_macro"] = boot(preds[v], "f1_macro")
        res["variantes"][name] = m

    # accuracy split by the threshold (does a confident suggestion deserve more trust?)
    P = preds["app"]
    cov = [t for t in ids if P[t]["covered"]]
    unc = [t for t in ids if not P[t]["covered"]]
    res["app_top1_com_confianca"] = {"n": len(cov), "top1": float(np.mean([P[t]["ranked"][0] in gold[t] for t in cov])) if cov else None}
    res["app_top1_sem_confianca"] = {"n": len(unc), "top1": float(np.mean([P[t]["ranked"][0] in gold[t] for t in unc])) if unc else None}

    # McNemar-style discordant pairs, app vs prior (top-1)
    a = [P[t]["ranked"][0] in gold[t] for t in ids]
    b = [preds["prior"][t]["ranked"][0] in gold[t] for t in ids]
    res["app_vs_prior_top1"] = {"so_app_acerta": sum(x and not y for x, y in zip(a, b)),
                                "so_prior_acerta": sum(y and not x for x, y in zip(a, b))}
    from math import comb
    k, m_ = res["app_vs_prior_top1"]["so_app_acerta"], res["app_vs_prior_top1"]["so_prior_acerta"]
    tot = k + m_
    res["app_vs_prior_top1"]["p_mcnemar_exato"] = (
        min(1.0, 2 * sum(comb(tot, x) for x in range(0, min(k, m_) + 1)) / 2 ** tot) if tot else None)

    # confusion: rows = true style (a track with two styles counts in both rows), cols = predicted top-1
    cols = big + ["outro"]
    conf = {v: np.zeros((len(big), len(cols)), int) for v in ("app", "prior")}
    for v in conf:
        for t in ids:
            p = preds[v][t]["ranked"][0]
            c = cols.index(p) if p in big else len(big)
            if p in gold[t] and p in big:  # right: counted once, on the diagonal of the style it got
                conf[v][big.index(p), c] += 1
                continue
            for s in gold[t]:  # wrong: counted in every true style's row
                if s in big:
                    conf[v][big.index(s), c] += 1
    res["confusao"] = {"linhas_verdade": big, "colunas_previsto_top1": cols,
                       "app": conf["app"].tolist(), "prior": conf["prior"].tolist()}

    # funk vs house focus
    def funk_house(v):
        Pv = preds[v]
        fh = [t for t in ids if "Funk House" in gold[t]]
        fb_only = [t for t in ids if "Funk / Bass BR" in gold[t] and "Funk House" not in gold[t]]
        return {
            "funk_house_verdadeiras": len(fh),
            "funk_house_top1_certo": sum(Pv[t]["ranked"][0] == "Funk House" for t in fh),
            "funk_house_top1_funk_bass": sum(Pv[t]["ranked"][0] == "Funk / Bass BR" for t in fh),
            "funk_house_top1_algum_house": sum(Pv[t]["ranked"][0] in ("House", "Tech House", "Deep House",
                                                                       "Afro / Latin House") for t in fh),
            "funk_house_no_conjunto_sugerido": sum("Funk House" in Pv[t]["set"] for t in fh),
            "so_funk_bass_previstas_como_funk_house_top1": sum(Pv[t]["ranked"][0] == "Funk House" for t in fb_only),
            "so_funk_bass_total": len(fb_only),
            "faixas_house_rotuladas": sum(1 for t in ids if set(gold[t]) & {"House", "Tech House", "Deep House"}),
        }
    res["funk_vs_house"] = {"app": funk_house("app"), "prior": funk_house("prior")}

    # what the full model (all labels) suggests for the rest of the library: unreviewed tracks
    sm.fit(labels)
    unrev = [i for i, t in enumerate(tracks) if not sm.reviewed(i)]
    sug = Counter(s for i in unrev for s in sm.styles(i))
    conf_unrev = sum(1 for i in unrev if max(sm.scores(i).values()) >= 0.5)
    res["biblioteca_nao_revisada"] = {"faixas": len(unrev), "com_sugestao_confiante": conf_unrev,
                                      "sugestoes_por_estilo": dict(sug.most_common())}
    # What the neighbourhood gate is for: without it, how many unreviewed tracks would the model call
    # funk? Proxy only (no ground truth there): tracks whose strongest Discogs/MAEST style is a house
    # sub-genre and still get a funk style.
    house_d = set(sm.pri["House"]) | set(sm.pri["Tech House"]) | set(sm.pri["Deep House"]) | set(sm.pri["Afro / Latin House"])
    funk = {"Funk / Bass BR", "Funk House", "Funk Minimal"}
    out = {}
    for v in ("app", "nogate"):
        sets = {i: sm.suggest(sm.scores(i, v)) for i in unrev}
        hd = [i for i in unrev if sm.ear[i] and sm.ear[i]["d"] and sm.ear[i]["d"][0][0] in house_d]
        out[v] = {"com_algum_funk": sum(1 for i in unrev if funk & set(sets[i])),
                  "maest_diz_house": len(hd),
                  "maest_diz_house_e_recebe_funk": sum(1 for i in hd if funk & set(sets[i]))}
    res["limiar_na_biblioteca_nao_revisada"] = out

    OUT.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    (OUT / "estilos_metricas.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), "utf-8")
    detail = [{"id": t, "titulo": tracks[idx[t]]["title"], "artista": tracks[idx[t]]["artist"],
               "verdade": gold[t], **{v: preds[v][t] for v in preds}} for t in ids]
    (PRIVATE / "estilos_loo_por_faixa.json").write_text(json.dumps(detail, indent=1, ensure_ascii=False), "utf-8")
    plot(res, conf, big, cols)
    print(json.dumps({k: v for k, v in res.items() if k != "confusao"}, indent=1, ensure_ascii=False, default=float))


def plot(res, conf, big, cols):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#999999"})
    names = list(res["variantes"])
    short = ["Modelo do app\n(prior + kNN + limiar)", "Só prior\nDiscogs/MAEST", "Classe mais\nfrequente",
             "kNN sem prior\n(ablação)", "Sem limiar\n(ablação)"]
    colors = ["#257de0", "#f47230", "#8c8c8c", "#b8b8b8", "#b8b8b8"]
    metrics = [("top1", "ic95_top1", "Acurácia top-1"), ("f1_macro", "ic95_f1_macro", "F1 macro (6 estilos com ≥3 ex.)")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    for ax, (k, ci, title) in zip(axes, metrics):
        vals = [res["variantes"][n][k] for n in names]
        lo = [res["variantes"][n][k] - res["variantes"][n][ci][0] for n in names]
        hi = [res["variantes"][n][ci][1] - res["variantes"][n][k] for n in names]
        x = np.arange(len(names))
        ax.bar(x, vals, width=0.6, color=colors, edgecolor="white", linewidth=2)
        ax.errorbar(x, vals, yerr=[lo, hi], fmt="none", ecolor="#444444", capsize=4, linewidth=1)
        for xi, v, h in zip(x, vals, hi):
            ax.text(xi, v + h + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=10, color="#191919")
        ax.set_xticks(x, short, fontsize=8.5)
        ax.set_ylim(0, 1.12)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=11, color="#191919")
    fig.suptitle(f"Estilos: leave-one-out em {res['n_avaliadas']} faixas revisadas (barras = IC 95% bootstrap)",
                 x=0.01, ha="left", fontsize=12, color="#191919")
    fig.tight_layout()
    fig.savefig(OUT / "estilos_vs_baselines.png", facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    for ax, (v, title) in zip(axes, [("app", "Modelo do app"), ("prior", "Só prior Discogs/MAEST")]):
        M = conf[v]
        ax.imshow(M / np.maximum(M.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
        for r in range(M.shape[0]):
            for c in range(M.shape[1]):
                frac = M[r, c] / max(M[r].sum(), 1)
                ax.text(c, r, str(M[r, c]), ha="center", va="center", fontsize=10,
                        color="white" if frac > 0.55 else "#191919")
        ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(big)), [f"{s} ({M[k].sum()})" for k, s in enumerate(big)], fontsize=8.5)
        ax.set_xlabel("previsto (top-1)")
        ax.set_title(title, loc="left", fontsize=11)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("rótulo verdadeiro")
    fig.suptitle("Matriz de confusão (top-1), estilos com ≥3 exemplos. Acerto conta 1 vez na diagonal;"
                 " erro de faixa com 2 estilos conta nas 2 linhas",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "estilos_confusao.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
