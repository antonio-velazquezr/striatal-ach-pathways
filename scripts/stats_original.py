"""Estadística del código original (cuaderno de Colab, notebooks/_original_colab_AcetylcholinePathways.ipynb) aplicada a
Data_corregido.pkl, para la versión de 5 figuras (decisión de los autores, 2026-12-01). Unidad = ensayo, como en el original.

  * 2C (antigua 1G; celdas 21 y 24): Kruskal–Wallis entre los 4 estímulos en cada punto (−2 a 4 s), BH entre los 90 puntos,
        se quitan los puntos significativos aislados (sin vecino significativo).
  * 2D (antigua 1H; celda 28): A2a vs D1 por estímulo y ventana con Mann–Whitney entre ensayos (sin corrección); efecto
        del estímulo dentro de cada genotipo con LMM (intercepto aleatorio por animal, razón de verosimilitud) y, si
        p < 0.05, comparaciones por pares con Wald, Bonferroni × 6.
  * 2E (antigua 1I; celda 13): Mann–Whitney A2a vs D1 en cada punto, BH entre los 90 puntos, sin puntos aislados; 470 y 410.
  * 3D/4D: ach.reversal_panels.panel_e_stats (celda 42 original: LMM, razón de verosimilitud, Bonferroni × 8; Wald × 5).
  * S1 (celdas 22, 25 y 26): trazos −1 a 2 s del evento, z con −1 a 0 s; regresión lineal de la señal sobre el valor en
        cada punto, BH entre puntos, sin aislados; barras 0–1 s, Mann–Whitney A2a vs D1 entre ensayos (sin corrección).
  * 3C/4C (añadido 2026-12-01, mismo criterio que 2C): Kruskal–Wallis entre sesiones UP por punto de 0 a 4 s, BH entre esos 60 puntos, sin aislados.
  * S2 (antigua Supl. 4; celda 40): Mann–Whitney A2a vs D1 entre ensayos por contingencia, ventana y sesión (sin corrección).
Salidas: results/data_checks/orig_*.csv
"""
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, kruskal, linregress, mannwhitneyu, norm
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig2CE_points as P            # noqa: E402
import fig2D_panel as D2             # noqa: E402
import figS1_table as S1               # noqa: E402
from ach import reversal_panels as rp  # noqa: E402
from ach.io import load_data_pkl     # noqa: E402
from ach.paths import DATA_CORRECTED_PKL, RESULTS_DIR  # noqa: E402

OUT = RESULTS_DIR / "data_checks"
AN, STIMS, LAB = P.AN, P.STIMS, P.LAB
VALUE = {"Stim1": 2, "Stim2": 1, "Stim3": 0, "Stim4": -1}


def mw(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return mannwhitneyu(a[~np.isnan(a)], b[~np.isnan(b)], alternative="two-sided").pvalue


def drop_isolated(sig):
    """Como el original: un punto significativo sin vecino significativo se descarta."""
    out = sig.copy()
    for i in range(len(sig)):
        nb = sig[max(0, i - 1):i] | sig[i + 1:min(len(sig), i + 2)]
        if not nb.any():
            out[i] = False
    return out


def bh_marks(p):
    q = multipletests(p, method="fdr_bh")[1]
    return q, drop_isolated(q < 0.05)


# ---------------------------------------------------------------- 2C
def fig2c(Data):
    rows = []
    for g in AN:
        X, info = P.collect(Data, g, "470")
        p = np.array([kruskal(*[X[(info.stim == s).to_numpy(), j] for s in STIMS]).pvalue for j in range(X.shape[1])])
        q, m = bh_marks(p)
        rows.append(pd.DataFrame({"genotipo": g, "t": P.T, "p": p, "q": q, "marca": m}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- 2D
def stim_lmm(d, win):
    """Celda 28 original: LMM sin fórmulas, intercepto aleatorio por animal; LRT del estímulo y Wald por pares."""
    import statsmodels.api as sm
    d = d[["animal", "stim", win]].dropna()
    y, groups = d[win].values, d["animal"].values
    Xf = np.column_stack([np.ones(len(d))] + [(d["stim"].values == s).astype(float) for s in STIMS[1:]])
    full = sm.MixedLM(y, Xf, groups=groups).fit(reml=False, method="powell")
    null = sm.MixedLM(y, np.ones((len(d), 1)), groups=groups).fit(reml=False, method="powell")
    p_omni = chi2.sf(max(2 * (full.llf - null.llf), 0), df=3)
    k = Xf.shape[1]
    beta, cov = np.asarray(full.fe_params), np.asarray(full.cov_params())[:k, :k]

    def vec(si):
        v = np.zeros(k); v[0] = 1
        if si > 0:
            v[si] = 1
        return v
    pairs = []
    for i, j in itertools.combinations(range(4), 2):
        L = vec(i) - vec(j)
        z = L @ beta / np.sqrt(L @ cov @ L)
        p = 2 * norm.sf(abs(z))
        pairs.append(dict(i=i, j=j, comparacion=f"{LAB[STIMS[i]]}-{LAB[STIMS[j]]}", diferencia=L @ beta, p=p,
                          p_bonf=min(p * 6, 1)))
    return p_omni, pairs


def fig2d(Data):
    d = D2.trials(Data)
    G, T = [], []
    for w in ("cs", "us"):
        for st in STIMS:
            x = d[d.stim == st]
            a, b = x[x.genotype == "A2a"][w], x[x.genotype == "D1"][w]
            G.append(dict(ventana=w.upper(), estimulo=LAB[st], dif=a.mean() - b.mean(), p=mw(a, b)))
        for g in AN:
            po, pairs = stim_lmm(d[d.genotype == g], w)
            T.append(dict(ventana=w.upper(), genotipo=g, comparacion="LMM estímulo", p=po, p_bonf=po))
            if po < 0.05:
                T += [dict(ventana=w.upper(), genotipo=g, **r) for r in pairs]
    return pd.DataFrame(G), pd.DataFrame(T)


# ---------------------------------------------------------------- 2E
def fig2e(Data):
    rows = []
    for ch in ("470", "410"):
        C = {g: P.collect(Data, g, ch) for g in AN}
        for st in STIMS:
            A = C["A2a"][0][(C["A2a"][1].stim == st).to_numpy()]
            B = C["D1"][0][(C["D1"][1].stim == st).to_numpy()]
            p = np.array([mw(A[:, j], B[:, j]) for j in range(A.shape[1])])
            q, m = bh_marks(p)
            rows.append(pd.DataFrame({"canal": ch, "estimulo": st, "t": P.T, "p": p, "q": q, "marca": m}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- S1
def figS1(Data):
    d, TR = S1.table(Data)
    B = []
    for ev in ("CS", "US"):
        for st in STIMS:
            x = d[d.stim == st]
            B.append(dict(ventana=ev, estimulo=S1.NAMES[st], dif=x[x.genotype == "A2a"][ev].mean() - x[x.genotype == "D1"][ev].mean(),
                          p=mw(x[x.genotype == "A2a"][ev], x[x.genotype == "D1"][ev])))
    B = pd.DataFrame(B)
    B["q"] = B.p                      # el original no corrige; la columna q es la que lee build_supplementary
    Pt = []
    for g in AN:
        m = (d.genotype == g).to_numpy()
        val = d[m].value.to_numpy(float)
        for ev in ("CS", "US"):
            t = S1.masks(ev)[0][S1.masks(ev)[2]]
            Y = TR[ev][m]
            p = np.array([linregress(val[~np.isnan(Y[:, j])], Y[~np.isnan(Y[:, j]), j]).pvalue for j in range(Y.shape[1])])
            q, mk = bh_marks(p)
            Pt.append(pd.DataFrame({"genotipo": g, "alineado": ev, "t": t, "p": p, "q_bh": q, "marca": mk,
                                    "q": np.where(mk, 0.0, 1.0)}))
    return B, pd.concat(Pt, ignore_index=True)


# ---------------------------------------------------------------- 3C / 4C
def fig34c(Data):
    """Mismo criterio que 2C: Kruskal–Wallis entre las 6 sesiones UP en cada punto (ensayos, z con la línea base de los
    trazos), BH entre los 90 puntos de cada contingencia, sin puntos aislados."""
    rows = []
    for g in AN:
        for stim, lab in rp.ROWS:
            d, X = rp.trials(Data, g, AN[g], stim, rp.TRACE_BASE)
            days = d.day.to_numpy()
            win = rp.T >= 0                    # sólo de 0 a 4 s (decisión de los autores, 2026-12-01)
            p = np.full(len(rp.T), np.nan)
            for j in np.where(win)[0]:
                p[j] = kruskal(*[X[days == k, j][~np.isnan(X[days == k, j])] for k in rp.DAYS if (days == k).any()]).pvalue
            q, m = np.full(len(p), np.nan), np.zeros(len(p), bool)
            q[win], m[win] = bh_marks(p[win])
            rows.append(pd.DataFrame({"genotipo": g, "stim": stim, "tono": lab, "t": rp.T, "p": p, "q": q, "marca": m}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- S2
def figS2(Data):
    rows = []
    for stim, lab in rp.ROWS:
        D = {}
        for g in AN:
            dd, X = rp.trials(Data, g, AN[g], stim, rp.WIN_BASE)
            D[g] = dd.assign(CS=np.nanmean(X[:, rp.CS], 1), US=np.nanmean(X[:, rp.US], 1))
        for w in ("CS", "US"):
            for day in rp.DAYS:
                a, b = D["A2a"][D["A2a"].day == day][w], D["D1"][D["D1"].day == day][w]
                rows.append(dict(tono=lab, ventana=w, sesion=day, dif=a.mean() - b.mean(), p=mw(a, b)))
    R = pd.DataFrame(rows)
    R["q"] = R.p                      # sin corrección, como el original
    return R


def main():
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    Data = load_data_pkl(DATA_CORRECTED_PKL)

    r = fig2c(Data); r.to_csv(OUT / "orig_2C.csv", index=False)
    for g, x in r.groupby("genotipo"):
        s = x[x.marca]
        print(f"== 2C {g}: {len(s)} puntos marcados" + (f"; antes del CS: {int((s.t < 0).sum())}" if len(s) else ""))
    G, T = fig2d(Data)
    G.to_csv(OUT / "orig_2D_genotipo.csv", index=False); T.to_csv(OUT / "orig_2D_tonos.csv", index=False)
    print("== 2D genotipo\n", G.to_string(index=False)); print("== 2D estímulos\n", T.to_string(index=False))
    r = fig2e(Data); r.to_csv(OUT / "orig_2E.csv", index=False)
    print("== 2E puntos marcados\n", r.groupby(["canal", "estimulo"]).marca.sum().to_string())
    b, pt = figS1(Data)
    b.to_csv(OUT / "orig_S1_barras.csv", index=False); pt.to_csv(OUT / "orig_S1_puntos.csv", index=False)
    print("== S1 barras\n", b.to_string(index=False))
    print("== S1 puntos\n", pt.groupby(["genotipo", "alineado"]).marca.sum().to_string())
    r = figS2(Data); r.to_csv(OUT / "orig_S2.csv", index=False)
    print(f"== S2: {int((r.p < .05).sum())} de 48 con p < 0.05; A2a > D1 en {int(((r.p < .05) & (r.dif > 0)).sum())}")
    r = fig34c(Data); r.to_csv(OUT / "orig_34C.csv", index=False)
    print("== 3C/4C puntos marcados (antes del CS entre paréntesis)")
    for (g, lab), x in r.groupby(["genotipo", "tono"], sort=False):
        print(f"   {g} {lab}: {int(x.marca.sum())} ({int((x.marca & (x.t < 0)).sum())})")
    for g in AN:
        _, tab = rp.panel_e_stats(Data, g, AN[g])
        tab.to_csv(OUT / f"orig_34D_{g}.csv", index=False)


if __name__ == "__main__":
    main()
