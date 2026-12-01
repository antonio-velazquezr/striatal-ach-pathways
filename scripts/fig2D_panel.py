"""Panel 2D (antigua 1H): señal en las ventanas CS y US por estímulo y genotipo.

Barras = media ± SEM entre ensayos. Estadística de scripts/stats_original.py (results/data_checks/orig_2D_*.csv);
ver main_orig. Mismos ensayos que la libreta (AQ ≥ 6, AQ_7 duplicada incluida, línea base −2 a −1.5 s).
Salida: results/figures/fig1/panel_H_v5.png
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ach import icons
from ach.io import load_data_pkl
from ach.paths import DATA_CORRECTED_PKL, FIGURES_DIR, RESULTS_DIR

AN = {"A2a": ['8068', '8912', '8914', '8915', '8619', '8620'], "D1": ['9475', '9482', '9024', '9025', '9027', '8641']}
STIMS = ["Stim1", "Stim2", "Stim3", "Stim4"]                      # Big, Small, None, Puff en adquisición
LAB = {"Stim1": "Big", "Stim2": "Small", "Stim3": "None", "Stim4": "Puff"}
COL = {"A2a": "#2f62a8", "D1": "#a8302f"}
T = np.linspace(-2, 4, 90)
BASE, CS, US = (T >= -2) & (T < -1.5), (T >= 0) & (T < 2), (T >= 2) & (T <= 4)


def trials(Data):
    rows = []
    for g, an in AN.items():
        for a in an:
            for sk, s in Data[g][a].items():
                if not sk.startswith("AQ") or "aligned_470" not in s or int(sk.split("_")[1]) < 6:
                    continue
                for st in STIMS:
                    tr = s["aligned_470"].get(st)
                    if tr is None or not len(tr):
                        continue
                    x = np.asarray(tr, float)
                    mu = np.nanmean(x[:, BASE], 1, keepdims=True)
                    sd = np.nanstd(x[:, BASE], 1, keepdims=True)
                    sd[sd == 0] = 1
                    z = (x - mu) / sd
                    for c, u in zip(np.nanmean(z[:, CS], 1), np.nanmean(z[:, US], 1)):
                        rows.append(dict(genotype=g, animal=a, stim=st, cs=c, us=u))
    return pd.DataFrame(rows)


SHADE = {"A2a": {"Stim1": "#14325e", "Stim2": "#2f62a8", "Stim3": "#5f95d0", "Stim4": "#a3c6ea"},
         "D1": {"Stim1": "#5e1414", "Stim2": "#a8302f", "Stim3": "#d0645f", "Stim4": "#eaa6a3"}}   # colores de la libreta


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else None


def main_mw():
    """Versión no paramétrica por ensayo (2026-12-01): barras = media ± SEM entre ensayos; corchete corto negro =
    Mann–Whitney A2a vs D1 por estímulo (BH × 8); corchete largo = Mann–Whitney con los 4 estímulos juntos; corchetes de
    color = Mann–Whitney entre estímulos dentro de un genotipo (Bonferroni × 6, sólo si Kruskal–Wallis p < 0.05).
    Estadística de results/data_checks/mw_2D_*.csv (scripts/stats_trials_mw.py)."""
    warnings.filterwarnings("ignore")
    d = trials(load_data_pkl(DATA_CORRECTED_PKL))
    DC = RESULTS_DIR / "data_checks"
    G = pd.read_csv(DC / "mw_2D_genotipo.csv", keep_default_na=False, na_values=[""])
    PH = pd.read_csv(DC / "mw_2D_tonos.csv", keep_default_na=False, na_values=[""])
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.6))
    x = np.arange(len(STIMS))
    wd = 0.36
    for ax, w, title in zip(axes, ("cs", "us"), ("CS window (0–2 s)", "US window (2–4 s)")):
        win = w.upper()
        est = {}
        for g in AN:
            for st in STIMS:
                y = d[(d.genotype == g) & (d.stim == st)][w].dropna()
                est[(g, st)] = (y.mean(), y.std(ddof=1) / np.sqrt(len(y)))
        tops, bots = [], []
        for g, dx in (("A2a", -wd / 2), ("D1", wd / 2)):
            for i, st in enumerate(STIMS):
                m, se = est[(g, st)]
                ax.bar(i + dx, m, width=wd, color=SHADE[g][st], edgecolor=SHADE[g]["Stim1"], linewidth=0.6,
                       label=f"{g}-Cre" if i == 0 else None, zorder=2)
                ax.errorbar(i + dx, m, yerr=se, fmt="none", color="k", capsize=3, lw=1, zorder=3)
                tops.append(m + se); bots.append(min(m - se, 0))
        top, bot = max(tops), min(bots)
        rng = top - bot
        for i, st in enumerate(STIMS):
            q = float(G[(G.ventana == win) & (G.estimulo == LAB[st])].q.iloc[0])
            st_ = stars(q)
            if st_:
                yb = max(est[(g, st)][0] + est[(g, st)][1] for g in AN) + 0.06 * rng
                ax.plot([i - wd / 2, i + wd / 2], [yb, yb], color="k", lw=0.9)
                ax.text(i, yb + 0.005 * rng, st_, ha="center", va="bottom", fontsize=11)
        lvl = 0
        for g, dx in (("A2a", -wd / 2), ("D1", wd / 2)):
            ph = PH[(PH.ventana == win) & (PH.genotipo == g) & PH.comparacion.str.contains("-") & (PH.p_bonf < 0.05)]
            for _, r in ph.sort_values(["i", "j"]).iterrows():
                yb = top + (0.16 + 0.11 * lvl) * rng
                xi, xj = int(r.i) + dx, int(r.j) + dx
                ax.plot([xi, xi, xj, xj], [yb - 0.025 * rng, yb, yb, yb - 0.025 * rng], color=COL[g], lw=0.9)
                ax.text((xi + xj) / 2, yb - 0.005 * rng, stars(r.p_bonf), ha="center", va="bottom", fontsize=10,
                        color=COL[g])
                lvl += 1
        pg = float(G[(G.ventana == win) & (G.estimulo == "todos")].p.iloc[0])
        yg = top + (0.27 + 0.11 * lvl) * rng
        ax.plot([-wd, -wd, len(STIMS) - 1 + wd, len(STIMS) - 1 + wd], [yg - 0.04 * rng, yg, yg, yg - 0.04 * rng],
                color="k", lw=0.9)
        ax.text((len(STIMS) - 1) / 2, yg + 0.005 * rng, f"A2a vs D1 {stars(pg) or 'n.s.'}", ha="center", va="bottom",
                fontsize=10)
        ax.set_ylim(bot - 0.05 * rng, yg + 0.22 * rng)
        ax.axhline(0, color="k", lw=0.5, alpha=0.3, zorder=1)
        ax.set_xlim(-0.6, len(STIMS) - 0.4)
        ax.set_xticks(x)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("CS", labelpad=18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean z-score")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    plt.tight_layout()
    for ax in axes:
        icons.xtick_icons(ax, [icons.ACQ[k] for k in STIMS], size=0.075, y=-0.055)
    out = FIGURES_DIR / "fig1" / "panel_H_v5.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(out)


def main_orig():
    """Estadística del código original (celda 28; scripts/stats_original.py → orig_2D_*.csv): barras = media ± SEM entre
    ensayos; corchete negro = Mann–Whitney A2a vs D1 por estímulo entre ensayos (sin corrección); corchetes de color =
    Wald entre estímulos dentro de un genotipo (LMM con intercepto aleatorio por animal, Bonferroni × 6, sólo si la razón
    de verosimilitud del estímulo es significativa). Sin corchete global (no existe en el original)."""
    warnings.filterwarnings("ignore")
    d = trials(load_data_pkl(DATA_CORRECTED_PKL))
    DC = RESULTS_DIR / "data_checks"
    G = pd.read_csv(DC / "orig_2D_genotipo.csv", keep_default_na=False, na_values=[""])
    PH = pd.read_csv(DC / "orig_2D_tonos.csv", keep_default_na=False, na_values=[""])
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.6))
    x = np.arange(len(STIMS))
    wd = 0.36
    for ax, w, title in zip(axes, ("cs", "us"), ("CS window (0–2 s)", "US window (2–4 s)")):
        win = w.upper()
        est = {}
        for g in AN:
            for st in STIMS:
                y = d[(d.genotype == g) & (d.stim == st)][w].dropna()
                est[(g, st)] = (y.mean(), y.std(ddof=1) / np.sqrt(len(y)))
        tops, bots = [], []
        for g, dx in (("A2a", -wd / 2), ("D1", wd / 2)):
            for i, st in enumerate(STIMS):
                m, se = est[(g, st)]
                ax.bar(i + dx, m, width=wd, color=SHADE[g][st], edgecolor=SHADE[g]["Stim1"], linewidth=0.6,
                       label=f"{g}-Cre" if i == 0 else None, zorder=2)
                ax.errorbar(i + dx, m, yerr=se, fmt="none", color="k", capsize=3, lw=1, zorder=3)
                tops.append(m + se); bots.append(min(m - se, 0))
        top, bot = max(tops), min(bots)
        rng = top - bot
        for i, st in enumerate(STIMS):
            q = float(G[(G.ventana == win) & (G.estimulo == LAB[st])].p.iloc[0])
            st_ = stars(q)
            if st_:
                yb = max(est[(g, st)][0] + est[(g, st)][1] for g in AN) + 0.06 * rng
                ax.plot([i - wd / 2, i + wd / 2], [yb, yb], color="k", lw=0.9)
                ax.text(i, yb + 0.005 * rng, st_, ha="center", va="bottom", fontsize=11)
        lvl = 0
        for g, dx in (("A2a", -wd / 2), ("D1", wd / 2)):
            ph = PH[(PH.ventana == win) & (PH.genotipo == g) & PH.comparacion.str.contains("-") & (PH.p_bonf < 0.05)]
            for _, r in ph.sort_values(["i", "j"]).iterrows():
                yb = top + (0.16 + 0.11 * lvl) * rng
                xi, xj = int(r.i) + dx, int(r.j) + dx
                ax.plot([xi, xi, xj, xj], [yb - 0.025 * rng, yb, yb, yb - 0.025 * rng], color=COL[g], lw=0.9)
                ax.text((xi + xj) / 2, yb - 0.005 * rng, stars(r.p_bonf), ha="center", va="bottom", fontsize=10,
                        color=COL[g])
                lvl += 1
        yg = top + (0.16 + 0.11 * lvl) * rng
        ax.set_ylim(bot - 0.05 * rng, yg + 0.08 * rng)
        ax.axhline(0, color="k", lw=0.5, alpha=0.3, zorder=1)
        ax.set_xlim(-0.6, len(STIMS) - 0.4)
        ax.set_xticks(x)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("CS", labelpad=18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean z-score")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    plt.tight_layout()
    for ax in axes:
        icons.xtick_icons(ax, [icons.ACQ[k] for k in STIMS], size=0.075, y=-0.055)
    out = FIGURES_DIR / "fig1" / "panel_H_v5.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    import sys
    main_mw() if "--mw" in sys.argv else main_orig()
