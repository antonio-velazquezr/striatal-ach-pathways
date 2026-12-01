"""Arma las figuras suplementarias S1–S3 de la versión de envío (datos corregidos, AQ_7 duplicada incluida).

S1: scripts/stats_original.py (estadística) + trazos y barras con media ± SEM entre animales.
S2: funciones de la celda 16 de Fig2_A2a_Reversa (get_ach_session, get_RI_session, compute_dRI, corr_raw), las mismas
    de las Figs. 2F/3F; BH entre los 8 paneles de cada fila.
S3: scripts/stats_original.py (A2a vs D1 por sesión, Mann–Whitney entre ensayos, sin corrección) + medias por animal con ach.reversal_panels.
Salida: results/figures/figS/FigS1–S3.png/.pdf. Uso: python scripts/build_supplementary.py [s1] [s2] [s3]
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from ach import fig_reversa as fr
from ach import fig_supl as fs
from ach import icons
from ach import reversal_panels as rp
from ach.io import load_data_pkl
from ach.paths import DATA_CORRECTED_PKL, RESULTS_DIR

OUT = RESULTS_DIR / "figures" / "figS"
OUT.mkdir(parents=True, exist_ok=True)
DC = RESULTS_DIR / "data_checks"
A2A = ["8068", "8912", "8914", "8915", "8619", "8620"]
D1 = ["9475", "9482", "9024", "9025", "9027", "8641"]
ANIMALS = {"A2a": A2A, "D1": D1}
NAMES = {"Stim1": "Big", "Stim2": "Small", "Stim3": "None", "Stim4": "Puff"}


def s1(Data):
    import figS1_table as S
    # 2026-12-01: estadística del código original (scripts/stats_original.py). Trazos: regresión sobre el valor en cada
    # punto (BH, sin aislados; q = 0 en los puntos marcados); barras: Mann–Whitney A2a vs D1 entre ensayos, sin corrección.
    P = pd.read_csv(DC / "orig_S1_puntos.csv")
    B = pd.read_csv(DC / "orig_S1_barras.csv", keep_default_na=False, na_values=[""])
    d, TR = S.table(Data)
    # medias por animal
    tr, win = {}, {}
    for ev in ("CS", "US"):
        for g in ("A2a", "D1"):
            for st in fs.ACQ_ORDER:
                per, w = [], []
                for a in ANIMALS[g]:
                    m = ((d.genotype == g) & (d.animal == a) & (d.stim == st)).values
                    if m.sum():
                        per.append(np.nanmean(TR[ev][m], 0)); w.append(d.loc[m, ev].mean())
                tr[(ev, g, st)] = np.array(per); win[(ev, g, st)] = np.array(w)
    fig = plt.figure(figsize=(16, 7.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=0.62, wspace=0.32, left=0.06, right=0.98, top=0.9, bottom=0.1)
    ylim = []
    axes = []
    for k, (g, ev) in enumerate([("A2a", "CS"), ("A2a", "US"), ("D1", "CS"), ("D1", "US")]):
        ax = fig.add_subplot(gs[0, k]); axes.append(ax)
        t = S.masks(ev)[0][S.masks(ev)[2]]
        q = P[(P.genotipo == g) & (P.alineado == ev)].q.values
        fs.s1_traces(ax, t, {st: tr[(ev, g, st)] for st in fs.ACQ_ORDER}, g, None,
                     xlabel="Time from CS onset (s)" if ev == "CS" else "Time from outcome (s)",
                     vline=0 if ev == "US" else None, span=(0, 1) if ev == "CS" else None)
        ax.set_title(f"{g}-Cre · {'CS-aligned' if ev == 'CS' else 'Outcome-aligned'}", fontsize=11, color=fs.GENO_COLOR[g])
        ax._sig = t[q < 0.05]
    lo = min(a.get_ylim()[0] for a in axes); hi = max(a.get_ylim()[1] for a in axes)
    for k, ax in enumerate(axes):
        ax.set_ylim(lo, hi * 1.08)
        if len(ax._sig):
            ax.scatter(ax._sig, np.full(len(ax._sig), hi * 1.03), s=8, color="k", lw=0, zorder=5)
        if k in (0, 2):
            ax.set_ylabel("z-score")
        else:
            ax.set_yticklabels([])
        g = "A2a" if k < 2 else "D1"
        if k in (0, 2):
            icons.legend_icons(ax, [icons.ACQ[s] for s in fs.ACQ_ORDER], [fs.STIM_COLORS[g][s] for s in fs.ACQ_ORDER],
                               loc=(0.04, 0.95), dy=0.1, line_len=0.09, size=0.085)
    for k, ev in enumerate(("CS", "US")):
        ax = fig.add_subplot(gs[1, 2 * k:2 * k + 2])
        means = {(g, st): win[(ev, g, st)].mean() for g in ("A2a", "D1") for st in fs.ACQ_ORDER}
        sems = {(g, st): win[(ev, g, st)].std() / np.sqrt(len(win[(ev, g, st)])) for g in ("A2a", "D1") for st in fs.ACQ_ORDER}
        q = {st: B[(B.ventana == ev) & (B.estimulo == NAMES[st])].q.iloc[0] for st in fs.ACQ_ORDER}
        fs.s1_bars(ax, means, sems, q)
        ax.set_ylabel("Mean z-score")
        ax.set_title("CS window (0–1 s from CS onset)" if ev == "CS" else "US window (0–1 s from outcome)", fontsize=11)
        ax.set_xlabel("CS", labelpad=18)
        icons.xtick_icons(ax, [icons.ACQ[s] for s in fs.ACQ_ORDER], size=0.085, y=-0.06)
        if k == 0:
            from matplotlib.patches import Patch
            ax.legend(handles=[Patch(color=fs.GENO_COLOR["A2a"], label="A2a-Cre"), Patch(color=fs.GENO_COLOR["D1"], label="D1-Cre")],
                      frameon=False, loc="upper right")
    for L, (x, y) in {"A": (0.01, 0.97), "B": (0.01, 0.47)}.items():
        fig.text(x, y, L, fontsize=22, fontweight="bold", va="top")
    fig.savefig(OUT / "FigS1.png", dpi=300); fig.savefig(OUT / "FigS1.pdf"); plt.close(fig)
    print("S1 ok; puntos q<0.05:", P.groupby(["genotipo", "alineado"]).q.apply(lambda q: int((q < 0.05).sum())).to_dict())


def s2():
    ns = {"__name__": "__nb__"}
    plt.show = lambda *a, **k: plt.close("all")
    nb = json.load(open(ROOT / "notebooks" / "Fig2_A2a_Reversa.ipynb", encoding="utf-8"))
    cwd = os.getcwd()
    for i in (1, 2, 16):
        exec("".join(nb["cells"][i]["source"]), ns)
    os.chdir(cwd)
    rows_all, tab = {}, []
    for g in ("A2a", "D1"):
        an = ANIMALS[g]
        RI, RIs = ns["get_RI_session"](g, an)
        dRI, dRIs = ns["compute_dRI"](g, an)
        days = ns["session_nums"].astype(float)
        rows = []
        for lab, y, ye in (("Days post-reversal", days, np.zeros_like(days)), ("Reversal index\n(licks/valence)", RI, RIs),
                           ("Δ reversal index", dRI, dRIs)):
            panels = []
            for stim, _ in fr.COLS:
                for w, mask in (("CS", ns["CS_MASK"]), ("US", ns["US_MASK"])):
                    xm, xs = ns["get_ach_session"](g, an, stim, mask)
                    r, p = ns["corr_raw"](xm, y)
                    panels.append(dict(stim=stim, window=w, x=xm, xerr=xs, y=y, yerr=ye, r=r, p=p))
            for pn, q in zip(panels, multipletests([pn["p"] for pn in panels], method="fdr_bh")[1]):
                pn["q"] = q
                tab.append({"genotipo": g, "fila": lab.split("\n")[0], "tono": pn["stim"], "ventana": pn["window"],
                            "r": pn["r"], "p": pn["p"], "q": q})
            rows.append((lab, panels))
        fs.s2_grid(rows, g, OUT / f"supl2_{g}.png", xlabel=f"{g} ACh (z-score)"); plt.close("all")
    T = pd.DataFrame(tab); T.to_csv(DC / "figS2_regresiones.csv", index=False)
    print(T[T.q < 0.05].round(4).to_string(index=False))
    fs.stack([OUT / "supl2_A2a.png", OUT / "supl2_D1.png"], ["A", "B"], OUT / "FigS2.png", OUT / "FigS2.pdf")


def s3(Data):
    # 2026-12-01: estadística del código original: Mann–Whitney A2a vs D1 entre ensayos por sesión, sin corrección
    L = pd.read_csv(DC / "orig_S2.csv")
    L["sesion"] = L.sesion.astype(int)
    lab = dict(rp.ROWS)
    stats = {}
    for stim, _ in fr.COLS:
        parts = {g: rp.trials(Data, g, ANIMALS[g], stim, rp.WIN_BASE) for g in ("A2a", "D1")}
        for w in ("CS", "US"):
            mean, sem = {}, {}
            for g, (d, X) in parts.items():
                y = np.nanmean(X[:, rp.CS if w == "CS" else rp.US], 1)
                dd = d.assign(y=y).groupby(["day", "animal"]).y.mean().groupby("day")
                mean[g] = np.array([dd.mean().get(k, np.nan) for k in fr.DAYS])
                sem[g] = np.array([dd.sem().get(k, np.nan) for k in fr.DAYS])
            qq = L[(L.tono == lab[stim]) & (L.ventana == w)].set_index("sesion").q
            stats[(stim, w)] = dict(mean=mean, sem=sem, q=np.array([qq.get(k, np.nan) for k in fr.DAYS]))
    fs.s3_grid(stats, OUT / "FigS3.png"); plt.savefig(OUT / "FigS3.pdf"); plt.close("all")
    print("S3 ok; q mínimo", L.q.min())


def s_cos(Data):
    """Supl. 2 (vuelve el 2026-12-01, decisión de los autores): similitud coseno entre trazos de ensayos individuales,
    con el código original (celdas 32–33 del cuaderno de Colab): resultado −1 a 2 s, z con −1 a 0 s del resultado,
    AQ >= 6 (AQ_7 duplicada incluida, como en las figuras); todos los pares dentro de A2a, dentro de D1 y entre genotipos;
    Mann–Whitney unilateral dentro > entre. Barras: media ± SEM entre pares. Escribe results/data_checks/orig_S2_coseno.csv."""
    from scipy.stats import mannwhitneyu
    T = np.linspace(-2, 4, 90) - 2.0
    base, full = (T >= -1) & (T < 0), (T >= -1) & (T <= 2)

    def coll(g, st):
        X = []
        for a in ANIMALS[g]:
            for sk, s in Data[g][a].items():
                if "aligned_470" not in s or not sk.startswith("AQ") or int(sk.split("_")[1]) < 6:
                    continue
                tr = s["aligned_470"].get(st)
                if tr is None or not len(tr):
                    continue
                x = np.asarray(tr, float)
                mu, sd = np.nanmean(x[:, base], 1, keepdims=True), np.nanstd(x[:, base], 1, keepdims=True)
                X.append(((x - mu) / np.where(sd == 0, 1, sd))[:, full])
        X = np.vstack(X)
        return X / np.linalg.norm(X, axis=1, keepdims=True)

    rows, fig = [], plt.figure(figsize=(13, 4.2))
    axes = [fig.add_subplot(1, 4, k + 1) for k in range(4)]
    for ax, st in zip(axes, fs.ACQ_ORDER):
        A, D = coll("A2a", st), coll("D1", st)
        ia, idd = np.triu_indices(len(A), 1), np.triu_indices(len(D), 1)
        g = [(A @ A.T)[ia], (D @ D.T)[idd], (A @ D.T).ravel()]
        pa = mannwhitneyu(g[0], g[2], alternative="greater").pvalue
        pd_ = mannwhitneyu(g[1], g[2], alternative="greater").pvalue
        m = [x.mean() for x in g]
        se = [x.std() / np.sqrt(len(x)) for x in g]
        rows.append(dict(estimulo=NAMES[st], media_intraA2a=m[0], media_intraD1=m[1], media_entre=m[2],
                         n_intraA2a=len(g[0]), n_intraD1=len(g[1]), n_entre=len(g[2]), p_A2a=pa, p_D1=pd_))
        cols = [fs.GENO_COLOR["A2a"], fs.GENO_COLOR["D1"], "#8a8a8a"]
        ax.bar(range(3), m, width=0.62, color=cols, edgecolor="none", zorder=2)
        ax.errorbar(range(3), m, yerr=se, fmt="none", color="k", capsize=3, lw=0.9, zorder=3)
        ax.axhline(0, color="k", lw=0.5, alpha=0.3)
        rows[-1]["_ylim"] = (min(0, min(mm - ss for mm, ss in zip(m, se))), max(mm + ss for mm, ss in zip(m, se)))
        ax._p = (pa, pd_)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["Within\nA2a", "Within\nD1", "A2a vs\nD1"], fontsize=10)
        fs._style(ax)
        icons.draw(ax, icons.ACQ[st], (0.5, 1.13), size=0.16)
    lo = min(r["_ylim"][0] for r in rows); hi = max(r["_ylim"][1] for r in rows)
    rng = hi - lo
    for ax in axes:
        for k, (x0, p) in enumerate(((0, ax._p[0]), (1, ax._p[1]))):
            y = hi + (0.08 + 0.13 * k) * rng
            ax.plot([x0, x0, 2, 2], [y - 0.025 * rng, y, y, y - 0.025 * rng], color="k", lw=0.8)
            ax.text((x0 + 2) / 2, y + 0.005 * rng, fs.stars(p) or "n.s.", ha="center", va="bottom", fontsize=10)
        ax.set_ylim(lo - 0.05 * rng, hi + 0.36 * rng)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    axes[0].set_ylabel("Cosine similarity")
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(OUT / "FigS2_coseno.png", dpi=300); fig.savefig(OUT / "FigS2_coseno.pdf"); plt.close(fig)
    R = pd.DataFrame(rows).drop(columns="_ylim")
    R.to_csv(DC / "orig_S2_coseno.csv", index=False)
    print(R.to_string(index=False))


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    which = sys.argv[1:] or ["s1", "s2", "s3"]
    Data = load_data_pkl(DATA_CORRECTED_PKL) if {"s1", "s3", "cos"} & set(which) else None
    if "s1" in which: s1(Data)
    if "s2" in which: s2()
    if "s3" in which: s3(Data)
    if "cos" in which: s_cos(Data)
