"""Paneles verticales de las Figuras 2 (A2a) y 3 (D1): trazos por día de reversa (D) y ventanas CS/US por día (E).

Orden de las filas (como en el boceto de la figura): Puff → Big, None → Small, Small → None, Big → Puff.

Panel D: trazos promedio por día (z por ensayo, línea base −2 a −0.5 s; media por animal y luego entre animales).
  Marcas: LMM por punto, señal ~ día (factor) + (1 | animal) con los ensayos, sólo de 0 a 4 s; FDR de
  Benjamini–Hochberg sobre todos los puntos de los cuatro tonos, q < 0.01.
Panel E: media de la ventana CS (0–2 s) y US (2–4 s) por día, con la estadística de la libreta original
  (LMM con intercepto aleatorio por animal; efecto de sesión por razón de verosimilitud, Bonferroni × 8; post hoc de
  cada sesión contra UP_1 por Wald, Bonferroni × 5, sólo si el efecto principal es significativo).
"""
from __future__ import annotations

import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROWS = [("Stim4", "Puff → Big"), ("Stim3", "None → Small"), ("Stim2", "Small → None"), ("Stim1", "Big → Puff")]
DAYS = [1, 2, 3, 4, 6, 8]
T = np.linspace(-2, 4, 90)
TRACE_BASE = (T >= -2) & (T < -0.5)
WIN_BASE = (T >= -2) & (T < -1.5)
CS = (T >= 0) & (T <= 2)
US = (T >= 2) & (T <= 4)
PALETTE = {"A2a": {"CS": "#3b5378", "US": "#a9c9e8", "cmap": "Blues"},
           "D1": {"CS": "#78403b", "US": "#e8b0a9", "cmap": "Reds"}}


def _z(x, base):
    mu = np.nanmean(x[:, base], axis=1, keepdims=True)
    sd = np.nanstd(x[:, base], axis=1, keepdims=True)
    return np.where(sd > 0, (x - mu) / np.where(sd > 0, sd, 1), x - mu)


def trials(Data, genotype, animals, stim, base):
    rows, X = [], []
    for a in animals:
        for d in DAYS:
            s = Data[genotype].get(a, {}).get(f"UP_{d}", {})
            tr = s.get("aligned_470", {}).get(stim) if "aligned_470" in s else None
            if tr is None or not len(tr):
                continue
            z = _z(np.asarray(tr, float), base)
            X.append(z)
            rows += [{"animal": a, "day": d}] * len(z)
    return pd.DataFrame(rows), np.vstack(X)


def _lrt_day(d):
    import statsmodels.formula.api as smf
    from scipy.stats import chi2
    warnings.filterwarnings("ignore")
    for method in ("powell", "nm"):
        try:
            m1 = smf.mixedlm("y ~ C(day)", d, groups=d["animal"]).fit(reml=False, method=method)
            m0 = smf.mixedlm("y ~ 1", d, groups=d["animal"]).fit(reml=False, method=method)
            if np.isfinite(m1.llf) and np.isfinite(m0.llf):
                return chi2.sf(max(2 * (m1.llf - m0.llf), 0), d["day"].nunique() - 1)
        except Exception:
            pass
    return np.nan


def panel_d_stats(Data, genotype, animals, q=0.01, workers=None):
    """Curvas por día y puntos significativos (0–4 s). Devuelve (curves, tabla de p/q)."""
    from statsmodels.stats.multitest import multipletests
    win = np.where(T >= 0)[0]
    curves, rows = {}, []
    workers = workers or min(24, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for stim, label in ROWS:
            d, X = trials(Data, genotype, animals, stim, TRACE_BASE)
            idx = d.assign(i=np.arange(len(d))).groupby(["animal", "day"]).i.apply(np.array)
            curves[stim] = {dd: np.vstack([np.nanmean(X[i], 0) for (a, day), i in idx.items() if day == dd]) for dd in DAYS}
            p = np.array(list(pool.map(_lrt_day, [d.assign(y=X[:, t]) for t in win], chunksize=3)))
            rows.append(pd.DataFrame({"stim": stim, "tono": label, "t": T[win], "p": p}))
    R = pd.concat(rows, ignore_index=True)
    R["q"] = multipletests(R.p, method="fdr_bh")[1]
    R["sig"] = R.q < q
    return curves, R


def plot_panel_d(curves, R, genotype, fname, q=0.01):
    import matplotlib.cm as cm
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    colors = getattr(cm, PALETTE[genotype]["cmap"])(np.linspace(0.2, 0.95, len(DAYS)))
    fig, axes = plt.subplots(4, 1, figsize=(2.6, 7.6), sharex=True)
    lims = []
    for ax, (stim, label) in zip(axes, ROWS):
        for dd, c in zip(DAYS, colors):
            m = curves[stim][dd]
            mu, se = m.mean(0), m.std(0) / np.sqrt(len(m))
            ax.plot(T, mu, color=c, lw=1.4)
            ax.fill_between(T, mu - se, mu + se, color=c, alpha=.15, lw=0)
        lims.append(ax.get_ylim())
    lo, hi = min(l[0] for l in lims), max(l[1] for l in lims)
    for ax, (stim, label) in zip(axes, ROWS):
        y = hi + (hi - lo) * .04
        s = R[(R.stim == stim) & R.sig].t.to_numpy()
        ax.scatter(s, np.full(len(s), y), s=5, color="k", marker="s", lw=0)
        ax.set_ylim(lo, hi + (hi - lo) * .1)
        ax.axvspan(0, 1, color="gray", alpha=.12, zorder=0, lw=0)
        ax.axvline(2, color="k", lw=.8, ls="--", alpha=.6)
        ax.axvline(0, color="k", lw=.8, alpha=.5)
        ax.axhline(0, color="k", lw=.4, alpha=.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("Time from CS\nonset (s)", fontsize=7.5, fontweight="bold")
    fig.supylabel("Mean Fluorescence\n(Z-score)", fontsize=7.5, fontweight="bold", x=0.0)
    fig.subplots_adjust(top=.9, hspace=.25, left=.22)
    cax = fig.add_axes([.25, .94, .6, .015])
    sm = cm.ScalarMappable(cmap=ListedColormap(colors), norm=BoundaryNorm(np.arange(len(DAYS) + 1) - .5, len(DAYS)))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks(range(len(DAYS)))
    cb.set_ticklabels([str(x) for x in DAYS])
    cb.ax.tick_params(labelsize=6.5, length=0)
    cb.ax.xaxis.set_ticks_position("top")
    cb.set_label("Post-reversal session", fontsize=7, fontweight="bold")
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    return fig


def panel_e_stats(Data, genotype, animals):
    """Medias por ventana y la estadística de la libreta original (LMM, Bonferroni)."""
    import statsmodels.api as sm
    from scipy.stats import chi2, norm
    warnings.filterwarnings("ignore")
    out = {}
    for stim, label in ROWS:
        d, X = trials(Data, genotype, animals, stim, WIN_BASE)
        for w, m in (("CS", CS), ("US", US)):
            df = d.assign(auc=np.nanmean(X[:, m], 1)).dropna(subset=["auc"])
            others = [s for s in DAYS[1:] if s in set(df.day)]
            Xf = np.column_stack([np.ones(len(df))] + [(df.day.values == s).astype(float) for s in others])
            rf = sm.MixedLM(df.auc.values, Xf, groups=df.animal.values).fit(reml=False, method="powell")
            rn = sm.MixedLM(df.auc.values, np.ones((len(df), 1)), groups=df.animal.values).fit(reml=False, method="powell")
            lr = 2 * (rf.llf - rn.llf)
            p_main = chi2.sf(lr, len(others)) if lr > 0 else 1.0
            b, se = np.asarray(rf.fe_params), np.asarray(rf.bse_fe)
            ph = {s: (b[i], 2 * norm.sf(abs(b[i] / se[i]))) for i, s in enumerate(others, start=1)}
            g = df.groupby("day").auc
            out[(stim, w)] = {"label": label, "mean": g.mean().reindex(DAYS).to_numpy(),
                              "sem": (g.std(ddof=0) / np.sqrt(g.size())).reindex(DAYS).to_numpy(), "p_main": p_main, "posthoc": ph,
                              "grand": float(df.auc.mean())}
    keys = list(out)
    pb = np.minimum(np.array([out[k]["p_main"] for k in keys]) * len(keys), 1)
    rows = []
    for k, p in zip(keys, pb):
        out[k]["p_main_bonf"] = p
        out[k]["posthoc_bonf"] = {s: min(pp * len(out[k]["posthoc"]), 1) for s, (bb, pp) in out[k]["posthoc"].items()} if p < .05 else {}
        rows.append({"tono": out[k]["label"], "ventana": k[1], "p_sesion_bonf": p,
                     **{f"UP_{s} vs UP_1": v for s, v in out[k]["posthoc_bonf"].items()}})
    return out, pd.DataFrame(rows)


def _stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else None


def plot_panel_e(stats, genotype, fname):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(8, 1, figsize=(2.2, 7.6), sharex=True)
    x = np.arange(len(DAYS))
    for k, (stim, label) in enumerate(ROWS):
        for j, w in enumerate(("CS", "US")):
            ax = axes[2 * k + j]
            s = stats[(stim, w)]
            ok = ~np.isnan(s["mean"])
            sig = [(i, d, _stars(s["posthoc_bonf"].get(d, 1))) for i, d in enumerate(DAYS) if ok[i] and _stars(s["posthoc_bonf"].get(d, 1))]
            edge = ["k" if any(i == j for j, _, _ in sig) else "none" for i in x[ok]]
            ax.bar(x[ok], s["mean"][ok], width=.65, color=PALETTE[genotype][w], edgecolor=edge, lw=1.0, zorder=2)
            ax.errorbar(x[ok], s["mean"][ok], yerr=s["sem"][ok], fmt="none", color="k", capsize=2, capthick=.7, lw=.7, zorder=3)
            ax.axhline(0, color="k", lw=.4, alpha=.4)
            tops = np.maximum(s["mean"], 0) + np.nan_to_num(s["sem"])
            top = np.nanmax(tops)
            bot = np.nanmin(np.minimum(s["mean"] - np.nan_to_num(s["sem"]), 0))
            pad = .1 * (top - bot)
            # corchete tipo peine: una línea desde la sesión 1 (referencia del post hoc) con una patita hacia cada
            # sesión significativa y sus asteriscos encima
            if sig:
                last = max(i for i, _, _ in sig)
                y = np.nanmax(tops[:last + 1]) + pad
                ax.plot([0, last], [y, y], color="k", lw=.7, zorder=4)
                for i in [0] + [i for i, _, _ in sig]:
                    ax.plot([i, i], [y, y - pad * .5], color="k", lw=.7, zorder=4)
                for i, d, st in sig:
                    ax.text(i, y - pad * .1, st, ha="center", va="bottom", fontsize=6.5, fontweight="bold")
            ax.set_ylim(bot - pad * .5, top + pad * 3.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=6)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(DAYS, fontsize=6.5)
    axes[-1].set_xlabel("Post-reversal\nsession", fontsize=7.5, fontweight="bold")
    fig.supylabel("Mean Fluorescence (Z-score)", fontsize=7.5, fontweight="bold", x=0.0)
    fig.subplots_adjust(top=.9, hspace=.35, left=.25)
    fig.legend([Patch(color=PALETTE[genotype]["CS"]), Patch(color=PALETTE[genotype]["US"])],
               ["CS Window (0-2 sec)", "US Window (2-4 sec)"], loc="upper center", bbox_to_anchor=(.58, .985),
               fontsize=6.5, frameon=False, handlelength=2.2)
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    return fig


def plot_panel_f(R, genotype, fname):
    """R parcial de cada variable del GLM por tono (src/ach/tone_glm.py), 8 filas alineadas con el panel E."""
    import matplotlib.pyplot as plt
    from .tone_glm import ORDER, PRED

    preds = list(PRED)
    fig, axes = plt.subplots(8, 1, figsize=(2.3, 7.6), sharex=True, sharey=True)
    x = np.arange(len(preds))
    lim = max(np.nanmax(np.abs(R[["lo", "hi"]].to_numpy())) * 1.3, 0.1)
    for k, tono in enumerate(ORDER):
        for j, w in enumerate(("CS", "US")):
            ax = axes[2 * k + j]
            r = R[(R.tono == tono) & (R.ventana == w)].set_index("pred").loc[preds]
            sig = (r.q < .05).to_numpy()
            ax.bar(x, r.beta, width=.65, color=PALETTE[genotype][w], edgecolor=np.where(sig, "k", "none"), lw=1.0, zorder=2)
            ax.errorbar(x, r.beta, yerr=[r.beta - r.lo, r.hi - r.beta], fmt="none", color="k", capsize=2, capthick=.7, lw=.7, zorder=3)
            ax.axhline(0, color="k", lw=.5, alpha=.6)
            for i, (q, hi, lo, b) in enumerate(zip(r.q, r.hi, r.lo, r.beta)):
                st = _stars(q)
                if st:
                    ax.text(i, (hi if b >= 0 else lo) + (lim * .05 if b >= 0 else -lim * .05), st, ha="center",
                            va="bottom" if b >= 0 else "top", fontsize=7, fontweight="bold")
            ax.set_ylim(-lim, lim)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=6)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([PRED[p].replace(" (debiased)", "\n(debiased)").replace(" licks", "\nlicks").replace(" post-", "\npost-").replace(" (slope", "\n(slope")
                              for p in preds], fontsize=5.5, rotation=90)
    fig.supylabel("GLM coefficient (β, z)", fontsize=7.5, fontweight="bold", x=0.0)
    fig.subplots_adjust(top=.9, hspace=.35, left=.25)
    fig.text(.58, .955, "Per-tone GLM\n(β ± 95% CI)", ha="center", va="center", fontsize=6.5)
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    return fig


def plot_panel_g(P, genotype, fname):
    """Modelo conjunto (4 tonos, tono como efecto fijo): R parcial de RPE contra sorpresa y el resto, por ventana."""
    import matplotlib.pyplot as plt
    from .tone_glm import POOLED

    preds = [p for p in POOLED if p in set(P.pred)]
    fig, axes = plt.subplots(2, 1, figsize=(2.3, 3.0), sharex=True, sharey=True)
    x = np.arange(len(preds))
    lim = max(np.nanmax(np.abs(P[["lo", "hi"]].to_numpy())) * 1.3, 0.05)
    for ax, w in zip(axes, ("CS", "US")):
        r = P[P.ventana == w].set_index("pred").loc[preds]
        sig = (r.q < .05).to_numpy()
        ax.bar(x, r.beta, width=.65, color=PALETTE[genotype][w], edgecolor=np.where(sig, "k", "none"), lw=1.0, zorder=2)
        ax.errorbar(x, r.beta, yerr=[r.beta - r.lo, r.hi - r.beta], fmt="none", color="k", capsize=2, capthick=.7, lw=.7, zorder=3)
        ax.axhline(0, color="k", lw=.5, alpha=.6)
        for i, (q, hi, lo, b) in enumerate(zip(r.q, r.hi, r.lo, r.beta)):
            st = _stars(q)
            if st:
                ax.text(i, (hi if b >= 0 else lo) + (lim * .05 if b >= 0 else -lim * .05), st, ha="center",
                        va="bottom" if b >= 0 else "top", fontsize=7, fontweight="bold")
        ax.set_ylim(-lim, lim)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=6)
        ax.set_title(f"{w} window", fontsize=7, loc="left")
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([POOLED[p].replace(" (debiased)", "\n(debiased)").replace(" licks", "\nlicks").replace(" (|RPE|)", "\n(|RPE|)")
                              for p in preds], fontsize=5.5, rotation=90)
    fig.supylabel("GLM coefficient (β, z)", fontsize=7.5, fontweight="bold", x=0.0)
    fig.suptitle("All tones (tone as fixed effect)", fontsize=6.5, y=1.0)
    fig.subplots_adjust(hspace=.35, left=.25)
    fig.savefig(fname, dpi=300, bbox_inches="tight")
    return fig


def panel_e_stats_rank(Data, genotype, animals):
    """Como panel_e_stats, pero no paramétrica por ensayo (2026-12-01): diferencia entre sesiones con la prueba de rangos
    estratificada por animal (ach.strat_rank.mean_score, χ² con 5 gl), Bonferroni × 8; post hoc de cada sesión contra
    UP_1 con la misma prueba para dos grupos (van Elteren), Bonferroni × 5, sólo si el efecto principal es significativo."""
    from .strat_rank import mean_score
    out = {}
    for stim, label in ROWS:
        d, X = trials(Data, genotype, animals, stim, WIN_BASE)
        for w, m in (("CS", CS), ("US", US)):
            df = d.assign(auc=np.nanmean(X[:, m], 1)).dropna(subset=["auc"])
            p_main = mean_score(df.auc, df.day, df.animal)[2]
            ph = {}
            for s in DAYS[1:]:
                x = df[df.day.isin([1, s])]
                ph[s] = (x[x.day == s].auc.mean() - x[x.day == 1].auc.mean(), mean_score(x.auc, x.day, x.animal)[2])
            g = df.groupby("day").auc
            out[(stim, w)] = {"label": label, "mean": g.mean().reindex(DAYS).to_numpy(),
                              "sem": (g.std(ddof=0) / np.sqrt(g.size())).reindex(DAYS).to_numpy(), "p_main": p_main,
                              "posthoc": ph, "grand": float(df.auc.mean())}
    keys = list(out)
    pb = np.minimum(np.array([out[k]["p_main"] for k in keys]) * len(keys), 1)
    rows = []
    for k, p in zip(keys, pb):
        out[k]["p_main_bonf"] = p
        out[k]["posthoc_bonf"] = {s: min(pp * len(out[k]["posthoc"]), 1) for s, (bb, pp) in out[k]["posthoc"].items()} if p < .05 else {}
        rows.append({"tono": out[k]["label"], "ventana": k[1], "p_sesion": out[k]["p_main"], "p_sesion_bonf": p,
                     **{f"UP_{s} vs UP_1": v for s, v in out[k]["posthoc_bonf"].items()},
                     **{f"dif UP_{s}-UP_1": bb for s, (bb, pp) in out[k]["posthoc"].items()}})
    return out, pd.DataFrame(rows)


def panel_e_stats_mw(Data, genotype, animals):
    """Como panel_e_stats, con pruebas no paramétricas estándar sobre ensayos (2026-12-01): Kruskal–Wallis entre las seis
    sesiones (Bonferroni × 8) y, si es significativo, Mann–Whitney de cada sesión contra UP_1 (Bonferroni × 5)."""
    from scipy.stats import kruskal, mannwhitneyu
    out = {}
    for stim, label in ROWS:
        d, X = trials(Data, genotype, animals, stim, WIN_BASE)
        for w, m in (("CS", CS), ("US", US)):
            df = d.assign(auc=np.nanmean(X[:, m], 1)).dropna(subset=["auc"])
            p_main = kruskal(*[df[df.day == s].auc for s in DAYS if (df.day == s).any()]).pvalue
            ph = {}
            for s in DAYS[1:]:
                a, b = df[df.day == s].auc, df[df.day == 1].auc
                ph[s] = (a.mean() - b.mean(), mannwhitneyu(a, b, alternative="two-sided").pvalue)
            g = df.groupby("day").auc
            out[(stim, w)] = {"label": label, "mean": g.mean().reindex(DAYS).to_numpy(),
                              "sem": (g.std(ddof=0) / np.sqrt(g.size())).reindex(DAYS).to_numpy(), "p_main": p_main,
                              "posthoc": ph, "grand": float(df.auc.mean())}
    keys = list(out)
    pb = np.minimum(np.array([out[k]["p_main"] for k in keys]) * len(keys), 1)
    rows = []
    for k, p in zip(keys, pb):
        out[k]["p_main_bonf"] = p
        out[k]["posthoc_bonf"] = {s: min(pp * len(out[k]["posthoc"]), 1) for s, (bb, pp) in out[k]["posthoc"].items()} if p < .05 else {}
        rows.append({"tono": out[k]["label"], "ventana": k[1], "p_sesion": out[k]["p_main"], "p_sesion_bonf": p,
                     **{f"UP_{s} vs UP_1": v for s, v in out[k]["posthoc_bonf"].items()},
                     **{f"dif UP_{s}-UP_1": bb for s, (bb, pp) in out[k]["posthoc"].items()}})
    return out, pd.DataFrame(rows)
