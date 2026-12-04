"""How much ordering helps: transition quality of the saved set (Tarefa 2b).

Same tracks, different orders, scored with the app's own cost (cost.js, style term on, as in the
Montador de set summary):
- saved order (the set as the user left it in the app, app_state.json, read-only)
- 100 random shuffles (mean and spread)
- sorted by BPM (the naive DJ order)
- the app's two optimizers re-run here: "Otimizar" arc mode (default) and flow mode

Run:  uv run --python 3.12 --with numpy --with matplotlib python avaliacao/avaliar_transicoes.py
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from comum import OUT, Engine, load, style_model_full  # noqa: E402


def main():
    data, st, sm = style_model_full()
    eng = Engine(data, sm)

    # this port must match the costs Python wrote into biblioteca.json (style term off, like selfTest)
    plain = Engine(data, None)
    worst = max(abs(plain.cost(s["i"], s["j"], s["rising"])[0] - s["cost"]) for s in data["selftest"])
    print(f"selftest vs Python costs: worst difference {worst:.2e}")

    state = load("app_state.json")["data"]
    idx = {t["id"]: i for i, t in enumerate(data["tracks"])}
    saved = [idx[t] for t in state["set"] if t in idx]
    missing = len(state["set"]) - len(saved)

    rng = np.random.default_rng(42)
    shuffles = [eng.summary(list(rng.permutation(saved))) for _ in range(100)]
    by_bpm = sorted(saved, key=lambda i: (data["tracks"][i]["bpm"] or 0))
    orders = {
        "Ordem salva (set atual)": eng.summary(saved),
        "Aleatória (média de 100)": {k: float(np.mean([s[k] for s in shuffles])) for k in shuffles[0]},
        "Só por BPM": eng.summary(by_bpm),
        "Otimizar: arco (padrão)": eng.summary(eng.optimize_arc(saved)),
        "Otimizar: fluxo": eng.summary(eng.optimize([saved[0]] + saved[1:])),
    }
    spread = {k: [float(np.percentile([s[k] for s in shuffles], 5)), float(np.percentile([s[k] for s in shuffles], 95))]
              for k in ("suave", "ok", "difícil", "custo_medio")}
    res = {"faixas_no_set": len(saved), "ids_nao_encontrados": missing, "selftest_pior_diferenca": worst,
           "ordens": orders, "aleatoria_p5_p95": spread,
           "limiares": {"suave": "custo <= 0.25", "ok": f"<= {data['hard']}", "difícil": f"> {data['hard']}",
                        "nota": "queda de energia >= 30 rebaixa 'suave' para 'ok' (como no app)"}}
    (OUT / "transicoes_metricas.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), "utf-8")
    plot(res)
    print(json.dumps(res, indent=1, ensure_ascii=False))


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#999999"})
    names = list(res["ordens"])
    cats = [("suave", "#00b894"), ("ok", "#f2a600"), ("difícil", "#ec4647")]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), dpi=150, gridspec_kw={"width_ratios": [2, 1]})
    y = np.arange(len(names))[::-1]
    for k, name in enumerate(names):
        o = res["ordens"][name]
        left = 0
        for cat, col in cats:
            v = o[cat]
            ax.barh(y[k], v, left=left, color=col, height=0.6, edgecolor="white", linewidth=2,
                    label=cat if k == 0 else None)
            if v >= 1.5:
                ax.text(left + v / 2, y[k], f"{v:.0f}" if v == int(v) else f"{v:.1f}", ha="center", va="center",
                        fontsize=9, color="#191919")
            left += v
    ax.set_yticks(y, names)
    ax.set_xlabel(f"transições ({res['faixas_no_set'] - 1} no set de {res['faixas_no_set']} faixas)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=9)
    ax.set_title("Transições por classe (mesmo critério do resumo do Montador)", loc="left", fontsize=11, pad=24)

    vals = [res["ordens"][n]["custo_medio"] for n in names]
    ax2.barh(y, vals, color=["#257de0", "#8c8c8c", "#8c8c8c", "#257de0", "#257de0"], height=0.6)
    lo, hi = res["aleatoria_p5_p95"]["custo_medio"]
    k = names.index("Aleatória (média de 100)")
    ax2.errorbar(vals[k], y[k], xerr=[[vals[k] - lo], [hi - vals[k]]], fmt="none", ecolor="#444444", capsize=4)
    for j, (yy, v) in enumerate(zip(y, vals)):
        ax2.text((hi if j == k else v) + 0.01, yy, f"{v:.2f}", va="center", fontsize=9)
    ax2.set_xlim(0, 0.7)
    ax2.set_yticks(y, [""] * len(names))
    ax2.set_xlabel("custo médio por transição (menor = melhor)")
    ax2.set_title("Custo médio", loc="left", fontsize=11, pad=24)
    ax2.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    ax2.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "transicoes_set.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
