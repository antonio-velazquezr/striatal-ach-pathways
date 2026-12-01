"""Figura 1 con el animal como unidad (n = 6 vs 6), para comparar con las pruebas por ensayo de la libreta.

Mismas sesiones que la libreta (AQ >= 6 con fotometría), sin la AQ_7 duplicada de 8912/8915. Cada animal pesa lo
mismo: primero se promedian sus ensayos. Variante: sin 8914 (su AQ_6 no coincide con su archivo de conducta).
Escribe results/data_checks/fig1_animal_level_*.csv.
"""
import sys
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, friedmanchisquare, linregress, mannwhitneyu, ttest_1samp
from statsmodels.stats.multitest import multipletests

from ach.io import load_data_pkl
from ach.latent_cause import DUPLICATE_SESSIONS
from ach.paths import DATA_CORRECTED_PKL, RESULTS_DIR

OUT = RESULTS_DIR / "data_checks"
# --con-duplicado: sin efecto desde 2026-12-01 (Data_corregido.pkl ya no trae la copia); antes dejaba la AQ_7 de 8912/8915, como en las figuras; salidas con sufijo _condup
DEDUP = "--con-duplicado" not in sys.argv
SUF = "" if DEDUP else "_condup"
A2A = ["8068", "8912", "8914", "8915", "8619", "8620"]
D1 = ["9475", "9482", "9024", "9025", "9027", "8641"]
STIMS = ["Stim1", "Stim2", "Stim3", "Stim4"]
NAMES = {"Stim1": "Big", "Stim2": "Small", "Stim3": "None", "Stim4": "Puff"}
VALUES = {"Stim1": 2, "Stim2": 1, "Stim3": 0, "Stim4": -1}
T = np.linspace(-2, 4, 90)
BASE = (T >= -2) & (T < -1.5)
CS = (T >= 0) & (T < 2)
US = (T >= 2) & (T <= 4)
OT = T - 2
US_BASE = (OT >= -1) & (OT < 0)
US_FULL = (OT >= -1) & (OT <= 2)


def rebase(x, m):
    mu = np.nanmean(x[:, m], axis=1, keepdims=True)
    sd = np.nanstd(x[:, m], axis=1, keepdims=True)
    return (x - mu) / np.where(sd == 0, 1, sd)


def trials(Data, g, a, stim, ch="470", dedup=None):
    dedup = DEDUP if dedup is None else dedup
    out = []
    for sk, s in Data[g][a].items():
        if f"aligned_{ch}" not in s or not sk.startswith("AQ") or int(sk.split("_")[1]) < 6:
            continue
        if dedup and (a, sk) in DUPLICATE_SESSIONS:
            continue
        x = s[f"aligned_{ch}"].get(stim)
        if x is not None and len(x):
            out.append(np.asarray(x, float))
    return np.vstack(out) if out else np.empty((0, 90))


def window_table(Data, animals, dedup=None):
    rows = []
    for g, an in animals.items():
        for a in an:
            for st in STIMS:
                z = rebase(trials(Data, g, a, st, dedup=dedup), BASE)
                for c, u in zip(np.nanmean(z[:, CS], 1), np.nanmean(z[:, US], 1)):
                    rows.append({"genotype": g, "animal": a, "stim": st, "CS": c, "US": u})
    return pd.DataFrame(rows)


def lmm_p(d, win):
    d = d[["animal", "stim", win]].dropna()
    X = np.column_stack([np.ones(len(d))] + [(d.stim.values == s).astype(float) for s in STIMS[1:]])
    f = sm.MixedLM(d[win].values, X, groups=d.animal.values).fit(reml=False, method="powell")
    n = sm.MixedLM(d[win].values, np.ones((len(d), 1)), groups=d.animal.values).fit(reml=False, method="powell")
    return chi2.sf(max(2 * (f.llf - n.llf), 0), 3)


def fig1h(Data, animals, label):
    tr = window_table(Data, animals)
    an = tr.groupby(["genotype", "animal", "stim"], as_index=False)[["CS", "US"]].mean()
    rows = []
    for win in ("CS", "US"):
        for st in STIMS:
            a = an[(an.genotype == "A2a") & (an.stim == st)][win]
            d = an[(an.genotype == "D1") & (an.stim == st)][win]
            ta = tr[(tr.genotype == "A2a") & (tr.stim == st)][win]
            td = tr[(tr.genotype == "D1") & (tr.stim == st)][win]
            rows.append({"variante": label, "prueba": "A2a vs D1", "ventana": win, "estimulo": NAMES[st],
                         "A2a": a.mean(), "D1": d.mean(), "A2a>D1 animales": f"{int((a.values[:, None] > d.values[None]).sum())}/{len(a) * len(d)}",
                         "p_animales": mannwhitneyu(a, d).pvalue, "p_ensayos": mannwhitneyu(ta, td).pvalue})
        for g in ("A2a", "D1"):
            w = an[an.genotype == g].pivot(index="animal", columns="stim", values=win)[STIMS]
            rows.append({"variante": label, "prueba": f"efecto de estímulo {g}", "ventana": win,
                         "p_animales": friedmanchisquare(*[w[s] for s in STIMS]).pvalue,
                         "p_ensayos": lmm_p(tr[tr.genotype == g], win)})
    return rows


def fig1i(Data, animals, label):
    rows = []
    for ch in ("470", "410"):
        for st in STIMS:
            m = {g: np.array([np.nanmean(trials(Data, g, a, st, ch), 0) for a in an]) for g, an in animals.items()}
            p = np.array([mannwhitneyu(m["A2a"][:, t], m["D1"][:, t]).pvalue for t in range(90)])
            q = multipletests(p, method="fdr_bh")[1]
            tr = {g: np.vstack([trials(Data, g, a, st, ch) for a in an]) for g, an in animals.items()}
            qt = multipletests([mannwhitneyu(tr["A2a"][:, t], tr["D1"][:, t]).pvalue for t in range(90)], method="fdr_bh")[1]
            rows.append({"variante": label, "canal": ch, "estimulo": NAMES[st], "puntos_sig_animales": int((q < .05).sum()),
                         "puntos_p<.05_sin_corregir_animales": int((p < .05).sum()), "puntos_sig_ensayos": int((qt < .05).sum())})
    return rows


def fig1g(Data, animals, label):
    rows = []
    for g, an in animals.items():
        slopes = np.array([[linregress(np.concatenate([np.full(len(x := trials(Data, g, a, s)), VALUES[s]) for s in STIMS]),
                                       np.concatenate([trials(Data, g, a, s)[:, t] for s in STIMS])).slope for t in range(90)] for a in an])
        p = ttest_1samp(slopes, 0).pvalue
        q = multipletests(p, method="fdr_bh")[1]
        sig = T[q < .05]
        rows.append({"variante": label, "genotipo": g, "puntos_sig_animales": len(sig),
                     "tiempos": f"{sig.min():.2f}–{sig.max():.2f} s" if len(sig) else "",
                     "en_US_2-4s": int(((sig >= 2) & (sig <= 4)).sum())})
    return rows


def cosine(Data, animals, label):
    ids = [(g, a) for g, an in animals.items() for a in an]
    rows = []
    for st in STIMS:
        X = {k: rebase(trials(Data, *k, st), US_BASE)[:, US_FULL] for k in ids}
        U = {k: x / np.linalg.norm(x, axis=1, keepdims=True) for k, x in X.items()}
        n = len(ids)
        M = np.full((n, n), np.nan)
        for i, j in combinations(range(n), 2):
            M[i, j] = M[j, i] = np.mean(U[ids[i]] @ U[ids[j]].T)
        geno = np.array([k[0] for k in ids])

        def stat(lab):
            same_a = (lab[:, None] == "A2a") & (lab[None] == "A2a")
            same_d = (lab[:, None] == "D1") & (lab[None] == "D1")
            btw = lab[:, None] != lab[None]
            off = ~np.eye(n, dtype=bool)
            return np.nanmean(M[same_a & off]), np.nanmean(M[same_d & off]), np.nanmean(M[btw])

        wa, wd, b = stat(geno)
        null = []
        for s in combinations(range(n), 6):
            lab = np.array(["D1"] * n, dtype=object)
            lab[list(s)] = "A2a"
            x = stat(lab)
            null.append((x[0] - x[2], x[1] - x[2]))
        null = np.array(null)
        rows.append({"variante": label, "estimulo": NAMES[st], "intra_A2a": wa, "intra_D1": wd, "entre": b,
                     "p_A2a>entre": np.mean(null[:, 0] >= wa - b - 1e-12), "p_D1>entre": np.mean(null[:, 1] >= wd - b - 1e-12)})
    return rows


def check_8914(Data):
    rows = []
    for g, an in (("A2a", A2A), ("D1", D1)):
        for a in an:
            z = {s: rebase(trials(Data, g, a, s), BASE) for s in STIMS}
            us = {s: np.nanmean(z[s][:, US]) for s in STIMS}
            rows.append({"genotype": g, "animal": a, **{f"US_{NAMES[s]}": us[s] for s in STIMS},
                         "Puff - media del resto": us["Stim4"] - np.mean([us[s] for s in STIMS[:3]])})
    return pd.DataFrame(rows)


def main():
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    Data = load_data_pkl(DATA_CORRECTED_PKL)
    variants = {"12 animales": {"A2a": A2A, "D1": D1}, "sin 8914": {"A2a": [a for a in A2A if a != "8914"], "D1": D1}}
    H, I, G, C = [], [], [], []
    for lab, an in variants.items():
        H += fig1h(Data, an, lab); I += fig1i(Data, an, lab); G += fig1g(Data, an, lab); C += cosine(Data, an, lab)
    for name, rows in (("H", H), ("I", I), ("G", G), ("cos", C)):
        t = pd.DataFrame(rows)
        t.to_csv(OUT / f"fig1_animal_level_{name}{SUF}.csv", index=False)
        print(f"\n=== {name} ===\n{t.round(4).to_string(index=False)}")
    c = check_8914(Data)
    c.to_csv(OUT / f"fig1_animal_level_8914{SUF}.csv", index=False)
    print("\n=== Respuesta en US por animal (z), ¿8914 se parece a los demás A2a? ===\n" + c.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
