"""Panel 2D (antigua 1H) rediseñado: señal en las ventanas CS y US por estímulo y genotipo.

Barras: media por genotipo estimada con LMM por ensayo (señal ~ 0 + genotipo, intercepto aleatorio por animal, un
modelo por estímulo y ventana) ± su error estándar; es el mismo modelo de la prueba A2a vs D1 por estímulo.
Corchete largo: efecto global del genotipo (LMM con los 4 estímulos); corchete corto negro: estímulo que sobrevive BH;
corchetes de color: diferencias entre tonos dentro de un genotipo (animal como factor fijo, Bonferroni × 6, sólo si la
prueba global del tono es significativa; results/data_checks/fig2D_tonos.csv).
También escribe results/data_checks/fig2D_valor.csv (efecto del valor dentro de cada genotipo). Mismos ensayos que la libreta (AQ ≥ 6, AQ_7 duplicada incluida, línea base
−2 a −1.5 s). Estadística en el panel tomada de results/data_checks/fig1_lmm_H_condup.csv (scripts/fig1_lmm.py):
efecto global del genotipo y asterisco donde la comparación por estímulo sobrevive BH.
Salida: results/figures/fig1/panel_H_v5.png (la antigua panel_H.png queda igual).
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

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


def lmm_means(d, w):
    out = {}
    for st in STIMS:
        x = d[d.stim == st].dropna(subset=[w])
        m = smf.mixedlm(f"{w} ~ 0 + genotype", x, groups=x.animal).fit(reml=True, method="powell")
        for g in AN:
            k = f"genotype[{g}]"
            out[(g, st)] = (m.fe_params[k], m.bse_fe[k])
    return out


SHADE = {"A2a": {"Stim1": "#14325e", "Stim2": "#2f62a8", "Stim3": "#5f95d0", "Stim4": "#a3c6ea"},
         "D1": {"Stim1": "#5e1414", "Stim2": "#a8302f", "Stim3": "#d0645f", "Stim4": "#eaa6a3"}}   # colores de la libreta


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else None


def valor_stats(d):
    """Efecto del valor del resultado dentro de cada genotipo: pendiente por animal (OLS por ensayo), modelo de efectos
    fijos con el animal como factor (inferencia sobre los animales registrados) y heterogeneidad de pendientes.
    La versión con pendiente aleatoria (inferencia poblacional) está en fig1_lmm_H_condup.csv."""
    from statsmodels.stats.anova import anova_lm
    d = d.assign(value=d.stim.map({"Stim1": 2, "Stim2": 1, "Stim3": 0, "Stim4": -1}))
    rows = []
    for w in ("cs", "us"):
        for g, an in AN.items():
            u = d[(d.genotype == g)].dropna(subset=[w])
            for a in an:
                r = smf.ols(f"{w} ~ value", u[u.animal == a]).fit()
                rows.append(dict(ventana=w.upper(), genotipo=g, nivel=a, pendiente=r.params["value"], p=r.pvalues["value"],
                                 n=int(r.nobs)))
            fe = smf.ols(f"{w} ~ C(animal) + value", u).fit()
            het = anova_lm(fe, smf.ols(f"{w} ~ C(animal) * value", u).fit()).iloc[1]["Pr(>F)"]
            rows.append(dict(ventana=w.upper(), genotipo=g, nivel="efectos fijos (6 animales)", pendiente=fe.params["value"],
                             p=fe.pvalues["value"], n=int(fe.nobs), p_heterogeneidad=het))
        # ¿difiere la pendiente entre genotipos? LMM con intercepto y pendiente aleatorios por animal, razón de verosimilitud
        from scipy.stats import chi2
        u = d.dropna(subset=[w])

        def fit(f):
            best = None
            for m in ("powell", "lbfgs", "nm"):
                try:
                    r = smf.mixedlm(f, u, groups=u.animal, re_formula="~value").fit(reml=False, method=m)
                    if np.isfinite(r.llf) and (best is None or r.llf > best.llf):
                        best = r
                except Exception:
                    pass
            return best
        f1, f0 = fit(f"{w} ~ genotype * value"), fit(f"{w} ~ genotype + value")
        rows.append(dict(ventana=w.upper(), genotipo="D1 − A2a", nivel="interacción genotipo × valor (pendiente aleatoria)",
                         pendiente=f1.fe_params["genotype[T.D1]:value"], p=chi2.sf(max(2 * (f1.llf - f0.llf), 0), 1),
                         n=int(f1.nobs)))
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS_DIR / "data_checks" / "fig2D_valor.csv", index=False)
    return R


def tone_posthoc(d):
    """Diferencias entre tonos dentro de cada genotipo y ventana, con el animal como factor fijo (inferencia sobre los
    animales registrados, igual que el efecto del valor en el texto): prueba global del tono (F) y, sólo si p < 0.05,
    comparaciones por pares con Bonferroni × 6. Escribe results/data_checks/fig2D_tonos.csv."""
    import itertools
    from statsmodels.stats.anova import anova_lm
    rows = []
    for w in ("cs", "us"):
        for g in AN:
            u = d[d.genotype == g].dropna(subset=[w])
            po = anova_lm(smf.ols(f"{w} ~ C(animal)", u).fit(), smf.ols(f"{w} ~ C(animal) + C(stim)", u).fit()).iloc[1]["Pr(>F)"]
            rows.append(dict(ventana=w.upper(), genotipo=g, comparacion="efecto de tono", diferencia=np.nan, p=po, p_bonf=po))
            if po >= 0.05:
                continue
            for a, b in itertools.combinations(STIMS, 2):
                u2 = u[u.stim.isin([a, b])]
                r = smf.ols(f"{w} ~ C(animal) + C(stim, Treatment('{a}'))", u2).fit()
                k = [c for c in r.params.index if "stim" in c][0]
                rows.append(dict(ventana=w.upper(), genotipo=g, comparacion=f"{LAB[a]}-{LAB[b]}", i=STIMS.index(a),
                                 j=STIMS.index(b), diferencia=r.params[k], p=r.pvalues[k], p_bonf=min(r.pvalues[k] * 6, 1)))
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS_DIR / "data_checks" / "fig2D_tonos.csv", index=False)
    return R


def main():
    warnings.filterwarnings("ignore")
    d = trials(load_data_pkl(DATA_CORRECTED_PKL))
    S = pd.read_csv(RESULTS_DIR / "data_checks" / "fig1_lmm_H_condup.csv", keep_default_na=False)
    PH = tone_posthoc(d)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.6))
    x = np.arange(len(STIMS))
    wd = 0.36
    for ax, w, title in zip(axes, ("cs", "us"), ("CS window (0–2 s)", "US window (2–4 s)")):
        win = w.upper()
        est = lmm_means(d, w)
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
        # por estímulo (LMM, BH entre 8): corchete sobre el par
        for i, st in enumerate(STIMS):
            r = S[(S.prueba == "A2a vs D1") & (S.ventana == win) & (S.estimulo == LAB[st])]
            st_ = stars(float(r.q_BH_8_por_ventana.iloc[0]))
            if st_:
                yb = max(est[(g, st)][0] + est[(g, st)][1] for g in AN) + 0.06 * rng
                ax.plot([i - wd / 2, i + wd / 2], [yb, yb], color="k", lw=0.9)
                ax.text(i, yb + 0.005 * rng, st_, ha="center", va="bottom", fontsize=11)
        # diferencias entre tonos dentro de un genotipo (efectos fijos, Bonferroni), en el color del genotipo
        lvl = 0
        for g, dx in (("A2a", -wd / 2), ("D1", wd / 2)):
            ph = PH[(PH.ventana == win) & (PH.genotipo == g) & PH.comparacion.str.contains("-") & (PH.p_bonf < 0.05)]
            for _, r in ph.sort_values(["i", "j"]).iterrows():
                yb = top + (0.16 + 0.11 * lvl) * rng
                xi, xj = r.i + dx, r.j + dx
                ax.plot([xi, xi, xj, xj], [yb - 0.025 * rng, yb, yb, yb - 0.025 * rng], color=COL[g], lw=0.9)
                ax.text((xi + xj) / 2, yb - 0.005 * rng, stars(r.p_bonf), ha="center", va="bottom", fontsize=10,
                        color=COL[g])
                lvl += 1
        # efecto global del genotipo (LMM con los 4 estímulos): corchete que abarca todas las barras
        pg = float(S[(S.prueba == "A2a vs D1 (4 estímulos)") & (S.ventana == win)].p.iloc[0])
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
    R = valor_stats(d)
    pd.set_option("display.width", 200)
    print(R[~R.nivel.str.match(r"^\d")].round(5).to_string(index=False))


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
    main() if "--lmm" in sys.argv else main_mw() if "--mw" in sys.argv else main_orig()
