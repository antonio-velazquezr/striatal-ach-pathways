"""Figura 1 con modelos lineales mixtos por ensayo (todos los ensayos, animal y sesión como efectos aleatorios).

Mismas sesiones que la libreta (AQ >= 6 con fotometría), sin la AQ_7 duplicada de 8912/8915.
  * Genotipo (entre animales):        y ~ genotipo + (1 | animal)
  * Estímulo / valor (dentro de animal): igual, y además una versión con pendiente aleatoria del valor por animal
  * Punto a punto (1G, 1I): el mismo modelo en cada punto temporal, FDR (Benjamini–Hochberg) entre puntos
Pruebas por razón de verosimilitud (ML). Escribe results/data_checks/fig1_lmm_*.csv.
Uso: python scripts/fig1_lmm.py [--con-duplicado]
"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests

import fig1_animal_level as f
from ach.io import load_data_pkl
from ach.paths import DATA_CORRECTED_PKL, RESULTS_DIR

OUT = RESULTS_DIR / "data_checks"
VC = {"session": "0 + C(session)"}
# --con-duplicado: deja la AQ_7 de 8912/8915 (copia de AQ_6) como en las figuras; salidas con sufijo _condup
DEDUP = "--con-duplicado" not in sys.argv
SUF = "" if DEDUP else "_condup"


def long_table(Data, animals, ch="470", rebase=True):
    rows, traces = [], []
    for g, an in animals.items():
        for a in an:
            for sk, s in Data[g][a].items():
                if f"aligned_{ch}" not in s or not sk.startswith("AQ") or int(sk.split("_")[1]) < 6 or (DEDUP and (a, sk) in f.DUPLICATE_SESSIONS):
                    continue
                for st in f.STIMS:
                    x = np.asarray(s[f"aligned_{ch}"].get(st, np.empty((0, 90))), float)
                    if not len(x):
                        continue
                    z = f.rebase(x, f.BASE) if rebase else x
                    traces.append(z)
                    rows += [{"genotype": g, "animal": a, "session": f"{a}_{sk}", "stim": st, "value": f.VALUES[st],
                              "CS": np.nanmean(t[f.CS]), "US": np.nanmean(t[f.US])} for t in z]
    return pd.DataFrame(rows), np.vstack(traces)


def _fit(formula, d, kw):
    """Ajuste ML; prueba Powell y luego Nelder–Mead hasta obtener una verosimilitud finita y convergida."""
    for method in ("powell", "nm"):
        try:
            m = smf.mixedlm(formula, d, **kw).fit(reml=False, method=method)
            if m.converged and np.isfinite(m.llf):
                return m
        except Exception:
            pass
    return None


def lrt(d, full, null, re=None):
    # Intercepto aleatorio por animal. La sesión anidada no se incluye: 8 de 12 animales tienen una sola sesión
    # y esa varianza no se puede separar de la del animal (el ajuste no converge).
    kw = dict(groups=d["animal"])
    if re:
        kw["re_formula"] = re
    m1, m0 = _fit(full, d, kw), _fit(null, d, kw)
    if m1 is None or m0 is None:
        return np.nan, m1
    df = len(m1.fe_params) - len(m0.fe_params)
    return chi2.sf(max(2 * (m1.llf - m0.llf), 0), df), m1


def _point(job):
    warnings.filterwarnings("ignore")
    d, full, null, re = job
    return lrt(d, full, null, re)[0]


def pointwise(d, Y, full, null, re=None, pool=None):
    jobs = []
    for t in range(Y.shape[1]):
        dd = d.assign(y=Y[:, t])
        jobs.append((dd, full, null, re))
    p = np.array(list(pool.map(_point, jobs, chunksize=3)))
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    q[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return p, q


def describe(q):
    sig = f.T[q < .05]
    return len(sig), (f"{sig.min():.2f}–{sig.max():.2f} s" if len(sig) else "")


def main():
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    Data = load_data_pkl(DATA_CORRECTED_PKL)
    animals = {"A2a": f.A2A, "D1": f.D1}
    d, Y = long_table(Data, animals)
    print(f"{len(d)} ensayos, {d.animal.nunique()} animales, {d.session.nunique()} sesiones")

    # ---- 1H: genotipo por estímulo y ventana, y en conjunto -------------------------------------------
    H = []
    for win in ("CS", "US"):
        for st in f.STIMS:
            x = d[d.stim == st]
            p, m = lrt(x, f"{win} ~ genotype", f"{win} ~ 1")
            H.append({"prueba": "A2a vs D1", "ventana": win, "estimulo": f.NAMES[st],
                      "diferencia (A2a−D1)": -m.fe_params.get("genotype[T.D1]", np.nan) if m else np.nan, "p": p})
        p, m = lrt(d, f"{win} ~ genotype + C(stim)", f"{win} ~ C(stim)")
        H.append({"prueba": "A2a vs D1 (4 estímulos)", "ventana": win, "estimulo": "todos",
                  "diferencia (A2a−D1)": -m.fe_params["genotype[T.D1]"], "p": p})
        p, _ = lrt(d, f"{win} ~ genotype * C(stim)", f"{win} ~ genotype + C(stim)")
        H.append({"prueba": "genotipo × estímulo", "ventana": win, "estimulo": "todos", "p": p})
        for g in ("A2a", "D1"):
            x = d[d.genotype == g]
            p1, _ = lrt(x, f"{win} ~ C(stim)", f"{win} ~ 1")
            p2, m2 = lrt(x, f"{win} ~ value", f"{win} ~ 1")
            p3, m3 = lrt(x, f"{win} ~ value", f"{win} ~ 1", re="~value")
            H.append({"prueba": f"estímulo {g} (intercepto aleatorio)", "ventana": win, "estimulo": "todos", "p": p1})
            H.append({"prueba": f"valor {g} (intercepto aleatorio)", "ventana": win, "estimulo": "todos",
                      "pendiente": m2.fe_params["value"] if m2 else np.nan, "p": p2})
            H.append({"prueba": f"valor {g} (+ pendiente aleatoria)", "ventana": win, "estimulo": "todos",
                      "pendiente": m3.fe_params["value"] if m3 else np.nan, "p": p3})
    H = pd.DataFrame(H)
    H["q_BH_8_por_ventana"] = np.nan
    m = H.prueba == "A2a vs D1"
    H.loc[m, "q_BH_8_por_ventana"] = multipletests(H.loc[m, "p"], method="fdr_bh")[1]
    H.to_csv(OUT / f"fig1_lmm_H{SUF}.csv", index=False)
    print("\n=== 1H ===\n" + H.round(4).to_string(index=False))

    # ---- 1I y 1G: punto a punto ----------------------------------------------------------------------
    rows = []
    with ProcessPoolExecutor(max_workers=int(os.environ.get("FIG1_WORKERS", "8"))) as pool:
        for ch in ("470", "410"):
            dc, Yc = long_table(Data, animals, ch, rebase=False)      # 1I usa los ensayos alineados sin re-normalizar
            for st in f.STIMS:
                k = (dc.stim == st).to_numpy()
                p, q = pointwise(dc[k].reset_index(drop=True), Yc[k], "y ~ genotype", "y ~ 1", pool=pool)
                n, span = describe(q)
                rows.append({"panel": "1I genotipo", "canal": ch, "estimulo": f.NAMES[st], "puntos_FDR": n, "intervalo": span,
                             "puntos_p<.05": int((p < .05).sum())})
        dr, Yr = long_table(Data, animals, "470", rebase=False)
        for g in ("A2a", "D1"):
            k = (dr.genotype == g).to_numpy()
            for re, lab in ((None, "intercepto aleatorio"), ("~value", "+ pendiente aleatoria")):
                p, q = pointwise(dr[k].reset_index(drop=True), Yr[k], "y ~ value", "y ~ 1", re=re, pool=pool)
                n, span = describe(q)
                rows.append({"panel": f"1G valor ({lab})", "canal": "470", "estimulo": g, "puntos_FDR": n, "intervalo": span,
                             "puntos_p<.05": int((p < .05).sum())})
    P = pd.DataFrame(rows)
    P.to_csv(OUT / f"fig1_lmm_puntos{SUF}.csv", index=False)
    print("\n=== 1G / 1I punto a punto ===\n" + P.to_string(index=False))


if __name__ == "__main__":
    main()
