"""GLM de la señal de ACh durante la reversa (paneles F y G de las Figuras 2 y 3).

Ensayos de UP 1, 2, 3, 4, 6 y 8, por genotipo y ventana (CS 0–2 s, US 2–4 s). Efectos aleatorios: animal y sesión
dentro del animal (Δ lamidas cambia de sesión en sesión, no de ensayo en ensayo).

Panel F, un modelo por tono:
    señal ~ RPE + Δ lamidas (debiased) + (1 | animal) + (1 | sesión)

Panel G, los cuatro tonos juntos, RPE contra sorpresa:
    señal ~ tono + RPE + sorpresa + Δ lamidas + (1 | animal) + (1 | sesión)
  Dentro de un tono el RPE nunca cambia de signo, así que RPE y sorpresa (|RPE|) son la misma variable (r = ±1) y no se
  pueden separar tono por tono. Juntando los tonos sí: en los tonos positivos RPE y sorpresa suben juntas y en los
  negativos van en sentido contrario. El tono entra como efecto fijo, así que sólo cuenta la variación dentro de cada tono.

Variables:
* RPE = r − V, con V del modelo Go/NoGo de dos tasas ajustado a las lamidas de cada animal (libreta 03). Sorpresa = |RPE|.
* Δ lamidas (debiased): lamidas anticipatorias medias del tono en la sesión menos la media de los 4 tonos en esa sesión
  (el debiasing de las curvas de aprendizaje), menos el mismo valor de la sesión anterior.
* También se calculan (no entran a los modelos): ensayos desde la reversa (n_rev), ΔRI (dri) y las lamidas
  anticipatorias y consumatorias del ensayo (lick_ant, lick_cons).
Señal y variables en z (por tono en F; dentro del genotipo en G). Se reporta la R parcial de cada variable
(r = z / sqrt(z² + gl)). FDR (Benjamini–Hochberg) sobre todos los coeficientes de cada panel y genotipo.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .latent_cause import US_OF_CS, US_VALUES
from .lc_pipeline import sequences
from .paths import RESULTS_DIR

DAYS = [1, 2, 3, 4, 6, 8]
TONE = {3: "Puff → Big", 2: "None → Small", 1: "Small → None", 0: "Big → Puff"}     # cs (identidad del tono) → contingencia en UP
ORDER = ["Puff → Big", "None → Small", "Small → None", "Big → Puff"]
PRED = {"rpe": "RPE", "dlick": "Δ licking (debiased)"}
POOLED = {"rpe": "RPE", "surprise": "Surprise (|RPE|)", "dlick": "Δ licking (debiased)"}


def build_table(regressors=None):
    reg = regressors if regressors is not None else pd.read_csv(RESULTS_DIR / "latent_cause" / "signal_regressors.csv", dtype={"animal": str})
    seqs = sequences()
    extra = []
    for (g, a), s in seqs.items():
        s = s.sort_values("t").copy()
        up = s.phase == "UP"
        s["n_rev"] = np.nan
        s.loc[up, "n_rev"] = s[up].groupby("cs").cumcount() + 1
        m = s[s.observed].groupby(["session", "cs"], sort=False).lick_ant.mean().unstack()
        order = [k for k in dict.fromkeys(s.session) if k in m.index]
        deb = m.loc[order].sub(m.loc[order].mean(axis=1), axis=0)
        dl = deb.diff().stack().rename("dlick").reset_index()
        s = s.merge(dl, on=["session", "cs"], how="left")
        ri = {}
        for sk in order:
            ph = sk.split("_")[0]
            v = US_VALUES[US_OF_CS[ph][np.arange(4)]]
            y = m.loc[sk].reindex(range(4)).to_numpy(float)
            ok = ~np.isnan(y)
            ri[sk] = np.polyfit(v[ok], y[ok], 1)[0] if ok.sum() >= 3 else np.nan
        s["dri"] = s.session.map(pd.Series(ri).diff())
        extra.append(s[["genotype", "animal", "t", "n_rev", "dlick", "dri"]])
    d = reg.merge(pd.concat(extra), on=["genotype", "animal", "t"], how="left")
    d = d[(d.phase == "UP") & d.session_num.isin(DAYS)].copy()
    d["rpe"] = d.r - d.V_gng
    d["surprise"] = d.rpe.abs()
    d["tono"] = d.cs.map(TONE)
    d["sesion"] = d.animal + "_" + d.session
    return d


def collinearity(d, preds=PRED, by_tone=True):
    rows = []
    keys = ["genotype", "tono"] if by_tone else ["genotype"]
    for k, x in d.groupby(keys):
        X = x[list(preds)].dropna()
        if not by_tone:      # en el modelo conjunto, quitar la media de cada tono (el tono es efecto fijo)
            X = X - x.loc[X.index].groupby("tono")[list(preds)].transform("mean")
        C = np.corrcoef(X.values.T)
        vif = np.diag(np.linalg.inv(C))
        rows.append({**dict(zip(keys, k if isinstance(k, tuple) else (k,))), **{f"VIF {preds[p]}": v for p, v in zip(preds, vif)}})
    out = pd.DataFrame(rows)
    if not by_tone and "rpe" in preds and "surprise" in preds:
        out["r(RPE, sorpresa) dentro de tono"] = [np.corrcoef(*(x[["rpe", "surprise"]] - x.groupby("tono")[["rpe", "surprise"]].transform("mean")).values.T)[0, 1]
                                                  for _, x in d.groupby("genotype")]
    return out


def _z(v):
    return (v - v.mean()) / v.std()


def _mixed(x, form, preds):
    import statsmodels.formula.api as smf
    res = None
    for method in ("powell", "nm", "lbfgs"):
        try:
            r = smf.mixedlm(form, x, groups=x["animal"], vc_formula={"sesion": "0 + C(sesion)"}).fit(reml=True, method=method)
            if r.converged and np.isfinite(r.llf):
                res = r
                break
        except Exception:
            pass
    rows = []
    gl = len(x) - len(res.fe_params) if res is not None else 1
    for k in preds:
        if res is None:
            rows.append({"pred": k, "beta": np.nan, "lo": np.nan, "hi": np.nan, "r": np.nan, "r_lo": np.nan, "r_hi": np.nan, "p": np.nan})
            continue
        ci = res.conf_int().loc[k]
        se = res.bse_fe[k]
        pr = lambda zz: zz / np.sqrt(zz ** 2 + gl)
        rows.append({"pred": k, "beta": res.fe_params[k], "lo": ci[0], "hi": ci[1], "r": pr(res.fe_params[k] / se),
                     "r_lo": pr(ci[0] / se), "r_hi": pr(ci[1] / se), "p": res.pvalues[k], "n_ensayos": len(x), "n_sesiones": x.sesion.nunique()})
    return rows


def _fdr(R, names):
    from statsmodels.stats.multitest import multipletests
    ok = R.p.notna()
    R["q"] = np.nan
    R.loc[ok, "q"] = multipletests(R.loc[ok, "p"], method="fdr_bh")[1]
    R["nombre"] = R.pred.map(names)
    return R


def fit(d, genotype, windows=("CS", "US"), preds=PRED):
    """Panel F: un modelo por tono y ventana."""
    warnings.filterwarnings("ignore")
    rows = []
    for tono in ORDER:
        x = d[(d.genotype == genotype) & (d.tono == tono)].dropna(subset=list(preds) + ["auc_cs_470", "auc_us_470"]).copy()
        for k in preds:
            x[k] = _z(x[k])
        for w in windows:
            x["y"] = _z(x[f"auc_{w.lower()}_470"])
            rows += [{"genotype": genotype, "tono": tono, "ventana": w, **r} for r in _mixed(x, "y ~ " + " + ".join(preds), preds)]
    return _fdr(pd.DataFrame(rows), preds)


def fit_pooled(d, genotype, windows=("CS", "US"), preds=POOLED):
    """Panel G: los cuatro tonos juntos, con el tono como efecto fijo; separa RPE de sorpresa."""
    warnings.filterwarnings("ignore")
    x = d[d.genotype == genotype].dropna(subset=list(preds) + ["auc_cs_470", "auc_us_470"]).copy()
    for k in preds:
        x[k] = _z(x[k])
    rows = []
    for w in windows:
        x["y"] = _z(x[f"auc_{w.lower()}_470"])
        rows += [{"genotype": genotype, "ventana": w, **r} for r in _mixed(x, "y ~ C(tono) + " + " + ".join(preds), preds)]
    return _fdr(pd.DataFrame(rows), preds)


def group_means(d, genotype):
    """Medias del grupo por día y tono: primero por animal y sesión, luego entre animales (como la Fig. 2F)."""
    x = d[d.genotype == genotype]
    a = x.groupby(["animal", "session_num", "tono"], as_index=False)[["auc_cs_470", "auc_us_470", "rpe", "surprise", "dlick"]].mean()
    return a.groupby(["session_num", "tono"], as_index=False).mean(numeric_only=True)


def _ols(x, form, preds):
    import statsmodels.formula.api as smf
    m = smf.ols(form, x).fit()
    rows = []
    for k in preds:
        ci = m.conf_int().loc[k]
        se, gl = m.bse[k], m.df_resid
        pr = lambda zz: zz / np.sqrt(zz ** 2 + gl)
        rows.append({"pred": k, "beta": m.params[k], "lo": ci[0], "hi": ci[1], "r": pr(m.tvalues[k]),
                     "r_lo": pr(ci[0] / se), "r_hi": pr(ci[1] / se), "p": m.pvalues[k], "n_puntos": int(m.nobs), "gl": int(gl)})
    return rows


def fit_group(d, genotype, windows=("CS", "US"), preds=PRED):
    """Panel F con medias del grupo: 6 puntos (días) por tono, regresión lineal ordinaria."""
    G = group_means(d, genotype)
    rows = []
    for tono in ORDER:
        x = G[G.tono == tono].copy()
        for k in preds:
            x[k] = _z(x[k])
        for w in windows:
            x["y"] = _z(x[f"auc_{w.lower()}_470"])
            rows += [{"genotype": genotype, "tono": tono, "ventana": w, **r} for r in _ols(x, "y ~ " + " + ".join(preds), preds)]
    return _fdr(pd.DataFrame(rows), preds)


def fit_group_pooled(d, genotype, windows=("CS", "US"), preds=POOLED):
    """Panel G con medias del grupo: 24 puntos (6 días × 4 tonos), tono como efecto fijo."""
    G = group_means(d, genotype)
    for k in preds:
        G[k] = _z(G[k])
    rows = []
    for w in windows:
        G["y"] = _z(G[f"auc_{w.lower()}_470"])
        rows += [{"genotype": genotype, "ventana": w, **r} for r in _ols(G, "y ~ C(tono) + " + " + ".join(preds), preds)]
    return _fdr(pd.DataFrame(rows), preds)


def fit_trials_ols(d, genotype, windows=("CS", "US"), preds=PRED):
    """Panel F con todos los ensayos de los animales juntos, regresión ordinaria (sin efectos de animal ni sesión).
    Usa la variación entre animales y entre días además de la de dentro de sesión; trata los ensayos como independientes,
    así que los valores p son optimistas."""
    rows = []
    for tono in ORDER:
        x = d[(d.genotype == genotype) & (d.tono == tono)].dropna(subset=list(preds) + ["auc_cs_470", "auc_us_470"]).copy()
        for k in preds:
            x[k] = _z(x[k])
        for w in windows:
            x["y"] = _z(x[f"auc_{w.lower()}_470"])
            rows += [{"genotype": genotype, "tono": tono, "ventana": w, **r} for r in _ols(x, "y ~ " + " + ".join(preds), preds)]
    return _fdr(pd.DataFrame(rows), preds)


def fit_trials_ols_pooled(d, genotype, windows=("CS", "US"), preds=POOLED):
    """Panel G con todos los ensayos juntos y el tono como efecto fijo, regresión ordinaria."""
    x = d[d.genotype == genotype].dropna(subset=list(preds) + ["auc_cs_470", "auc_us_470"]).copy()
    for k in preds:
        x[k] = _z(x[k])
    rows = []
    for w in windows:
        x["y"] = _z(x[f"auc_{w.lower()}_470"])
        rows += [{"genotype": genotype, "ventana": w, **r} for r in _ols(x, "y ~ C(tono) + " + " + ".join(preds), preds)]
    return _fdr(pd.DataFrame(rows), preds)
