"""Supl. 4 con modelos mixtos: A2a vs D1 por contingencia, ventana y sesión UP.

La celda original (FigS_Reversa_Genotipos, celda 40) usa Mann–Whitney entre ensayos. Aquí: LMM por ensayo
`y ~ genotipo + (1 | animal)`, razón de verosimilitud (ML), BH entre las 48 pruebas (4 contingencias × 2 ventanas × 6 sesiones)
y, como resumen, el efecto de genotipo con todas las sesiones juntas (`y ~ genotipo + C(día) + (1 | animal)`), BH entre 8.
Datos corregidos, AQ_7 duplicada sin cambios (no afecta a las sesiones UP). Escribe results/data_checks/figS4_lmm.csv.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests

from ach import reversal_panels as rp
from ach.io import load_data_pkl
from ach.paths import DATA_CORRECTED_PKL, RESULTS_DIR

A2A = ['8068', '8912', '8914', '8915', '8619', '8620']
D1 = ['9475', '9482', '9024', '9025', '9027', '8641']


def fit(f, d):
    for m in ("powell", "nm"):
        try:
            r = smf.mixedlm(f, d, groups=d["animal"]).fit(reml=False, method=m)
            if r.converged and np.isfinite(r.llf):
                return r
        except Exception:
            pass
    return None


def lrt(d, full, null):
    a, b = fit(full, d), fit(null, d)
    if a is None or b is None:
        return np.nan, np.nan
    return chi2.sf(max(2 * (a.llf - b.llf), 0), 1), -a.fe_params["genotype[T.D1]"]


def main():
    warnings.filterwarnings("ignore")
    Data = load_data_pkl(DATA_CORRECTED_PKL)
    rows = []
    for stim, lab in rp.ROWS:
        parts = []
        for g, an in (("A2a", A2A), ("D1", D1)):
            d, X = rp.trials(Data, g, an, stim, rp.WIN_BASE)
            parts.append(d.assign(genotype=g, CS=np.nanmean(X[:, rp.CS], 1), US=np.nanmean(X[:, rp.US], 1)))
        d = pd.concat(parts, ignore_index=True)
        for w in ("CS", "US"):
            x = d.dropna(subset=[w])
            p, dif = lrt(x, f"{w} ~ genotype + C(day)", f"{w} ~ C(day)")
            rows.append({"tono": lab, "ventana": w, "sesion": "todas", "A2a-D1": dif, "p": p})
            for day in rp.DAYS:
                xx = x[x.day == day]
                if xx.groupby("genotype").animal.nunique().min() < 2:
                    continue
                p, dif = lrt(xx, f"{w} ~ genotype", f"{w} ~ 1")
                rows.append({"tono": lab, "ventana": w, "sesion": day, "A2a-D1": dif, "p": p,
                             "n_A2a": xx[xx.genotype == "A2a"].animal.nunique(), "n_D1": xx[xx.genotype == "D1"].animal.nunique()})
    R = pd.DataFrame(rows)
    for m in (R.sesion == "todas", R.sesion != "todas"):
        R.loc[m, "q"] = multipletests(R.loc[m, "p"].fillna(1), method="fdr_bh")[1]
    R.to_csv(RESULTS_DIR / "data_checks" / "figS4_lmm.csv", index=False)
    pd.set_option("display.width", 200)
    print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
