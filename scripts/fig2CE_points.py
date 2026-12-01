"""Marcas de significancia en el tiempo para los paneles 2C (antigua 1G) y 2E (antigua 1I) de la versión de 5 figuras.

2C, diferencias entre tonos dentro de cada genotipo: Kruskal–Wallis entre ensayos en cada punto de 0 a 4 s; FDR de
   Benjamini–Hochberg entre los puntos de cada genotipo (2026-12-01; antes F con el animal como factor fijo).
2E, A2a vs D1 por estímulo y canal: el genotipo es una propiedad del animal, así que la unidad es el animal. Prueba de
   clusters en el tiempo (Maris y Oostenveld, 2007) sobre las medias por animal, 0 a 4 s: t de Student por punto, umbral
   |t| > t(0.975, 10), masa del cluster = suma de t; nula exacta con las 924 asignaciones de 6 + 6 animales a genotipo
   (máximo de la masa por permutación, corrige entre puntos).
Mismos ensayos que los paneles (AQ ≥ 6, AQ_7 duplicada incluida, trazos aligned_* tal como se grafican).
Salidas: results/data_checks/fig2C_tonos_puntos.csv, fig2E_clusters.csv; paneles results/figures/fig1/panel_G_*_v5.png,
panel_I_v5.png.
"""
import itertools
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f as fdist, t as tdist
from statsmodels.stats.multitest import multipletests

from ach import icons
from ach.io import load_data_pkl
from ach.paths import DATA_CORRECTED_PKL, FIGURES_DIR, RESULTS_DIR

AN = {"A2a": ['8068', '8912', '8914', '8915', '8619', '8620'], "D1": ['9475', '9482', '9024', '9025', '9027', '8641']}
STIMS = ["Stim1", "Stim2", "Stim3", "Stim4"]
LAB = {"Stim1": "Big", "Stim2": "Small", "Stim3": "None", "Stim4": "Puff"}
T = np.linspace(-2, 4, 90)
WIN = T >= 0
SHADES = {"A2a": {"Stim1": "#1a3a6b", "Stim2": "#3a7abf", "Stim3": "#90b8e0", "Stim4": "#d0e5f5"},
          "D1": {"Stim1": "#6b1a1a", "Stim2": "#bf3a3a", "Stim3": "#e08f90", "Stim4": "#f5d0d0"}}
C470 = {"A2a": "blue", "D1": "red"}
C410 = {"A2a": "cornflowerblue", "D1": "lightcoral"}


def collect(Data, g, ch):
    """Ensayos (n × 90) con su animal y estímulo."""
    X, rows = [], []
    for a in AN[g]:
        for sk, s in Data[g][a].items():
            if not sk.startswith("AQ") or f"aligned_{ch}" not in s or int(sk.split("_")[1]) < 6:
                continue
            for st in STIMS:
                tr = s[f"aligned_{ch}"].get(st)
                if tr is None or not len(tr):
                    continue
                X.append(np.asarray(tr, float))
                rows += [(a, st)] * len(tr)
    return np.vstack(X), pd.DataFrame(rows, columns=["animal", "stim"])



def tone_points(X, info):
    """Diferencia entre estímulos en cada punto: Kruskal–Wallis entre ensayos (2026-12-01)."""
    from scipy.stats import kruskal
    out = np.full(X.shape[1], np.nan)
    for j in np.where(WIN)[0]:
        g = [X[(info.stim == s).to_numpy(), j] for s in STIMS]
        out[j] = kruskal(*[v[~np.isnan(v)] for v in g]).pvalue
    return out


def tone_points_rank(X, info):
    """(Probada el 2026-12-01, no usada) prueba de rangos estratificada por animal."""
    from ach.strat_rank import mean_score
    out = np.full(X.shape[1], np.nan)
    for j in np.where(WIN)[0]:
        out[j] = mean_score(X[:, j], info.stim.to_numpy(), info.animal.to_numpy())[2]
    return out


def tone_points_fixed(X, info):
    """(Versión anterior) F del tono con el animal como factor fijo, en cada punto."""
    A = pd.get_dummies(info.animal, drop_first=True).to_numpy(float)
    S = pd.get_dummies(info.stim, drop_first=True).to_numpy(float)
    one = np.ones((len(info), 1))
    X0, X1 = np.hstack([one, A]), np.hstack([one, A, S])
    out = np.full(X.shape[1], np.nan)
    for j in np.where(WIN)[0]:
        y = X[:, j]
        ok = ~np.isnan(y)
        r0 = y[ok] - X0[ok] @ np.linalg.lstsq(X0[ok], y[ok], rcond=None)[0]
        r1 = y[ok] - X1[ok] @ np.linalg.lstsq(X1[ok], y[ok], rcond=None)[0]
        df1, df2 = S.shape[1], ok.sum() - X1.shape[1]
        F = ((r0 @ r0 - r1 @ r1) / df1) / ((r1 @ r1) / df2)
        out[j] = fdist.sf(F, df1, df2)
    return out


def clusters(M_a, M_b, thr):
    """Clusters de |t| > thr (Student) entre dos grupos de curvas (animales × tiempo), sólo en WIN."""
    na, nb = len(M_a), len(M_b)
    sp = np.sqrt(((na - 1) * M_a.var(0, ddof=1) + (nb - 1) * M_b.var(0, ddof=1)) / (na + nb - 2))
    t = (M_a.mean(0) - M_b.mean(0)) / (sp * np.sqrt(1 / na + 1 / nb))
    t[~WIN] = 0
    out, j = [], 0
    while j < len(t):
        if abs(t[j]) > thr:
            k = j
            while k < len(t) and abs(t[k]) > thr and np.sign(t[k]) == np.sign(t[j]):
                k += 1
            out.append((j, k, t[j:k].sum()))
            j = k
        else:
            j += 1
    return out


def genotype_clusters(Data, ch):
    thr = tdist.ppf(0.975, 10)
    rows, marks = [], {}
    for st in STIMS:
        M = {}
        for g in AN:
            X, info = collect(Data, g, ch)
            M[g] = np.vstack([np.nanmean(X[((info.animal == a) & (info.stim == st)).to_numpy()], 0) for a in AN[g]])
        allm = np.vstack([M["A2a"], M["D1"]])
        obs = clusters(M["A2a"], M["D1"], thr)
        null = []
        for idx in itertools.combinations(range(12), 6):
            ia = np.array(idx)
            ib = np.setdiff1d(np.arange(12), ia)
            cl = clusters(allm[ia], allm[ib], thr)
            null.append(max([abs(c[2]) for c in cl], default=0))
        null = np.array(null)
        marks[st] = []
        for j, k, mass in obs:
            p = (null >= abs(mass)).mean()
            rows.append(dict(canal=ch, estimulo=LAB[st], desde=T[j], hasta=T[k - 1], masa=mass, p=p))
            if p < 0.05:
                marks[st].append((j, k))
        if not obs:
            rows.append(dict(canal=ch, estimulo=LAB[st], desde=np.nan, hasta=np.nan, masa=0, p=np.nan))
    return pd.DataFrame(rows), marks


def plot_tone_panel(X, info, g, sig, fname):
    fig, ax = plt.subplots(figsize=(4, 3))
    for st in STIMS:
        Y = X[(info.stim == st).to_numpy()]
        m, se = np.nanmean(Y, 0), np.nanstd(Y, 0) / np.sqrt(len(Y))
        ax.plot(T, m, color=SHADES[g][st], lw=2)
        ax.fill_between(T, m - se, m + se, color=SHADES[g][st], alpha=0.2)
    top = ax.get_ylim()[1]
    if sig.any():
        ax.scatter(T[sig], np.full(sig.sum(), top), s=6, marker="s", color="k", lw=0, zorder=5)
    ax.set_ylim(ax.get_ylim()[0], top + 0.06 * (top - ax.get_ylim()[0]))
    ax.axvspan(0, 1, color="gray", alpha=0.1, zorder=0)
    ax.axvline(2, color="k", lw=1, ls="--", alpha=0.5)
    ax.axhline(0, color="k", lw=0.5, alpha=0.3)
    ax.set_xlabel("Time from CS onset (s)")
    ax.set_ylabel("z-score")
    icons.legend_icons(ax, [icons.ACQ[k] for k in STIMS], [SHADES[g][k] for k in STIMS],
                       loc=(0.05, 0.95), dy=0.10, line_len=0.09, size=0.085)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_genotype_panel(Data, marks, fname):
    fig, axes = plt.subplots(2, 4, figsize=(10, 5), sharey=True, sharex=True)
    for col, st in enumerate(STIMS):
        for row, ch in enumerate(("470", "410")):
            ax = axes[row, col]
            for g in AN:
                X, info = collect(Data, g, ch)
                Y = X[(info.stim == st).to_numpy()]
                m, se = np.nanmean(Y, 0), np.nanstd(Y, 0) / np.sqrt(len(Y))
                c = C470[g] if ch == "470" else C410[g]
                ax.plot(T, m, color=c, lw=2, label=f"{g} (n=6)")
                ax.fill_between(T, m - se, m + se, color=c, alpha=0.2)
            for j, k in marks[ch][st]:
                ax.plot([T[j], T[k - 1]], [1.55, 1.55], color="k", lw=3, solid_capstyle="butt")
            ax.axvspan(0, 1, color="gray", alpha=0.1, zorder=0)
            ax.axvline(2, color="k", lw=1, ls="--", alpha=0.5)
            ax.axhline(0, color="k", lw=0.5, alpha=0.3)
            if row == 0:
                icons.draw(ax, icons.ACQ[st], (0.5, 1.10), size=0.18)
            if col == 0:
                ax.set_ylabel(("GRAB Ach" if ch == "470" else "Isobestic") + "\nz-score")
                ax.legend(fontsize=7, frameon=False)
            if col == 0 and row == 1:
                ax.set_xlabel("Time from CS onset (s)")
            ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    warnings.filterwarnings("ignore")
    Data = load_data_pkl(DATA_CORRECTED_PKL)
    # 2C
    rows = []
    for g in AN:
        X, info = collect(Data, g, "470")
        p = tone_points(X, info)
        q = np.full_like(p, np.nan)
        q[WIN] = multipletests(p[WIN], method="fdr_bh")[1]
        sig = np.nan_to_num(q, nan=1) < 0.05
        rows.append(pd.DataFrame({"genotipo": g, "t": T, "p": p, "q": q}))
        print(f"2C {g}: {sig.sum()} puntos con q < 0.05" + (f" ({T[sig].min():.2f}–{T[sig].max():.2f} s)" if sig.any() else ""))
        plot_tone_panel(X, info, g, sig, FIGURES_DIR / "fig1" / f"panel_G_{g}_v5.png")
    pd.concat(rows).to_csv(RESULTS_DIR / "data_checks" / "fig2C_tonos_puntos.csv", index=False)
    # 2E
    res, marks = [], {}
    for ch in ("470", "410"):
        r, marks[ch] = genotype_clusters(Data, ch)
        res.append(r)
    R = pd.concat(res, ignore_index=True)
    R.to_csv(RESULTS_DIR / "data_checks" / "fig2E_clusters.csv", index=False)
    pd.set_option("display.width", 200)
    print(R.round(4).to_string(index=False))
    plot_genotype_panel(Data, marks, FIGURES_DIR / "fig1" / "panel_I_v5.png")


def _runs(mask):
    out, j = [], 0
    while j < len(mask):
        if mask[j]:
            k = j
            while k < len(mask) and mask[k]:
                k += 1
            out.append((j, k)); j = k
        else:
            j += 1
    return out


def main_orig():
    """Estadística del código original (scripts/stats_original.py → orig_2C.csv, orig_2E.csv): 2C Kruskal–Wallis entre
    estímulos por punto, 2E Mann–Whitney A2a vs D1 por punto; BH entre los 90 puntos y sin puntos aislados."""
    warnings.filterwarnings("ignore")
    Data = load_data_pkl(DATA_CORRECTED_PKL)
    C = pd.read_csv(RESULTS_DIR / "data_checks" / "orig_2C.csv")
    for g in AN:
        X, info = collect(Data, g, "470")
        sig = C[C.genotipo == g].sort_values("t").marca.to_numpy(bool)
        plot_tone_panel(X, info, g, sig, FIGURES_DIR / "fig1" / f"panel_G_{g}_v5.png")
    E = pd.read_csv(RESULTS_DIR / "data_checks" / "orig_2E.csv")
    marks = {ch: {st: _runs(E[(E.canal == int(ch)) & (E.estimulo == st)].sort_values("t").marca.to_numpy(bool))
                  for st in STIMS} for ch in ("470", "410")}
    plot_genotype_panel(Data, marks, FIGURES_DIR / "fig1" / "panel_I_v5.png")


if __name__ == "__main__":
    import sys
    main() if "--nuevo" in sys.argv else main_orig()
