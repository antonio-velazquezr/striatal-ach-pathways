"""Supl. 1 (señal alineada al CS y al resultado, adquisición) con modelos mixtos.

Mismos ensayos y normalización que la libreta (Fig1_Adquisicion, celdas 26, 32 y 34): AQ >= 6, AQ_7 duplicada de
8912/8915 incluida como en las figuras; z por ensayo con línea base −1 a 0 s del evento (CS o resultado).
  * Trazos: en cada punto (−1 a 2 s del evento), señal ~ valor + (1 + valor | animal) contra señal ~ 1 + (1 + valor | animal),
    razón de verosimilitud (ML), BH entre los puntos de cada trazo. Sustituye la regresión lineal por ensayo de la libreta.
  * Barras: ventana 0–1 s del CS y 0–1 s del resultado; A2a vs D1 por estímulo, señal ~ genotipo + (1 | animal),
    BH entre las 8 pruebas. Sustituye Mann–Whitney entre ensayos.
Escribe results/data_checks/figS1_lmm_puntos.csv y figS1_lmm_barras.csv.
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
from statsmodels.stats.multitest import multipletests

import fig1_lmm as L
from ach.io import load_data_pkl
from ach.paths import DATA_CORRECTED_PKL, RESULTS_DIR

A2A = ["8068", "8912", "8914", "8915", "8619", "8620"]
D1 = ["9475", "9482", "9024", "9025", "9027", "8641"]
STIMS = ["Stim1", "Stim2", "Stim3", "Stim4"]
NAMES = {"Stim1": "Big", "Stim2": "Small", "Stim3": "None", "Stim4": "Puff"}
VALUES = {"Stim1": 2, "Stim2": 1, "Stim3": 0, "Stim4": -1}
T = np.linspace(-2, 4, 90)
ALIGN = {"CS": 0.0, "US": 2.0}          # el resultado llega a los 2 s del inicio del CS


def masks(ev):
    t = T - ALIGN[ev]
    return t, (t >= -1) & (t < 0), (t >= -1) & (t <= 2), (t >= 0) & (t <= 1)


def table(Data):
    """Por ensayo: genotipo, animal, estímulo, valor, trazos (−1 a 2 s) y ventanas 0–1 s, para CS y resultado."""
    rows, tr = [], {"CS": [], "US": []}
    for g, an in (("A2a", A2A), ("D1", D1)):
        for a in an:
            for sk, s in Data[g][a].items():
                if "aligned_470" not in s or not sk.startswith("AQ") or int(sk.split("_")[1]) < 6:
                    continue
                for st in STIMS:
                    x = np.asarray(s["aligned_470"].get(st, np.empty((0, 90))), float)
                    if not len(x):
                        continue
                    win = {}
                    for ev in ("CS", "US"):
                        _, base, full, w = masks(ev)
                        mu = np.nanmean(x[:, base], 1, keepdims=True)
                        sd = np.nanstd(x[:, base], 1, keepdims=True)
                        z = (x - mu) / np.where(sd == 0, 1, sd)
                        tr[ev].append(z[:, full])
                        win[ev] = np.nanmean(z[:, w], 1)
                    rows += [{"genotype": g, "animal": a, "session": f"{a}_{sk}", "stim": st, "value": VALUES[st],
                              "CS": c, "US": u} for c, u in zip(win["CS"], win["US"])]
    return pd.DataFrame(rows), {k: np.vstack(v) for k, v in tr.items()}


def main():
    warnings.filterwarnings("ignore")
    Data = load_data_pkl(DATA_CORRECTED_PKL)
    d, TR = table(Data)
    print(f"{len(d)} ensayos, {d.animal.nunique()} animales", flush=True)

    # ---- barras: A2a vs D1 por estímulo y ventana ----
    B = []
    for ev in ("CS", "US"):
        for st in STIMS:
            x = d[d.stim == st]
            p, m = L.lrt(x, f"{ev} ~ genotype", f"{ev} ~ 1")
            B.append({"ventana": ev, "estimulo": NAMES[st], "A2a-D1": -m.fe_params["genotype[T.D1]"] if m else np.nan, "p": p})
    B = pd.DataFrame(B)
    B["q"] = multipletests(B.p.fillna(1), method="fdr_bh")[1]
    B.to_csv(RESULTS_DIR / "data_checks" / "figS1_lmm_barras.csv", index=False)
    print(B.round(4).to_string(index=False), flush=True)

    # ---- trazos: valor punto a punto, con pendiente aleatoria por animal ----
    P = []
    with ProcessPoolExecutor(int(os.environ.get("FIG1_WORKERS", 8))) as pool:
        for g in ("A2a", "D1"):
            m = (d.genotype == g).values
            for ev in ("CS", "US"):
                t = masks(ev)[0][masks(ev)[2]]
                p, q = L.pointwise(d[m].reset_index(drop=True), TR[ev][m], "y ~ value", "y ~ 1", re="~value", pool=pool)
                P += [{"genotipo": g, "alineado": ev, "t": tt, "p": pp, "q": qq} for tt, pp, qq in zip(t, p, q)]
                print(g, ev, "puntos q < 0.05:", int(np.nansum(q < 0.05)), flush=True)
    pd.DataFrame(P).to_csv(RESULTS_DIR / "data_checks" / "figS1_lmm_puntos.csv", index=False)


if __name__ == "__main__":
    main()
