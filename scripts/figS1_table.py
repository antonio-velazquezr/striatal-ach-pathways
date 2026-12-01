"""Supl. 1: tabla de ensayos (señal alineada al CS y al resultado, adquisición).

Mismos ensayos y normalización que la libreta (Fig1_Adquisicion, celdas 26, 32 y 34): AQ >= 6, AQ_7 duplicada de
8912/8915 incluida como en las figuras; z por ensayo con línea base −1 a 0 s del evento (CS o resultado).
La usan stats_original.py y build_supplementary.py.
"""


import numpy as np
import pandas as pd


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
