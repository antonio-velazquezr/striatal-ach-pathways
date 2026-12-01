"""Cómputo pesado del análisis de causas latentes, en paralelo por animal.

`run_all()` genera en results/latent_cause/:
  fit_grid.csv            R² ensayo a ensayo y R² sesión × tono (centrado) para toda la
                          rejilla, por animal
  fit_params.csv          parámetros elegidos con 3 criterios (columna `fit`):
                            trial   → máximo R² ensayo a ensayo, por animal
                            session → máximo R² sesión × tono, por animal
                            pooled  → máximo R² sesión × tono medio, común por genotipo
  trials_model_<fit>.csv  modelo final (2000 partículas × 3 semillas) por ensayo
  sensitivity_pnew.csv    P(nuevo estado) en ensayos con fotometría para la rejilla de
                          sensibilidad (parámetros comunes a todos los animales)

La libreta 02_LatentCause_CRP.ipynb lo llama con REFIT = True; también se puede correr
`python scripts/fit_latent_cause.py`.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .io import load_data_pkl
from .latent_cause import build_sequence, fit_to_licks, run_final_model, run_particle_filter
from .paths import ANALYSIS_PKL, RESULTS_DIR

A2A_ANIMALS = ["8068", "8912", "8914", "8915", "8619", "8620"]
D1_ANIMALS = ["9475", "9482", "9024", "9025", "9027", "8641"]
ANIMALS = [("A2a", a) for a in A2A_ANIMALS] + [("D1", a) for a in D1_ANIMALS]

ALPHAS = [0.01, 0.1, 0.5, 2.0, 8.0, 32.0]
BETAS = [1.0, 5.0, 20.0, 80.0, 320.0]
HALF_LIVES = [None, 640, 160, 40, 15]
GRID = [(a, b, h) for a in ALPHAS for b in BETAS for h in HALF_LIVES]
SENS_GRID = [(a, b, h) for a in [0.1, 2.0] for b in [1.0, 20.0, 320.0] for h in [None, 160, 15]]
FITS = ("trial", "session", "pooled")

N_PARTICLES_FIT = 200
N_PARTICLES_FINAL = 2000
N_PARTICLES_SENS = 300
SEEDS_FINAL = (0, 1, 2)
OUT = RESULTS_DIR / "latent_cause"

_SEQS = None


def sequences():
    """Secuencias ensayo a ensayo de los 12 animales (se construyen una vez por proceso)."""
    global _SEQS
    if _SEQS is None:
        data = load_data_pkl(ANALYSIS_PKL)
        _SEQS = {(g, a): build_sequence(data, g, a) for g, a in ANIMALS}
    return _SEQS


def _fit_grid(key):
    _, tab = fit_to_licks(sequences()[key], GRID, n_particles=N_PARTICLES_FIT)
    tab.insert(0, "animal", key[1])
    tab.insert(0, "genotype", key[0])
    return tab


def _final(job):
    key, (alpha, beta, h) = job
    return run_final_model(sequences()[key], alpha, beta, h,
                           n_particles=N_PARTICLES_FINAL, seeds=SEEDS_FINAL)


def _sens(key):
    seq = sequences()[key]
    m = seq["auc_us_470"].notna().to_numpy()
    rows = []
    for i, (a, b, h) in enumerate(SENS_GRID):
        p = run_particle_filter(seq["cs"], seq["us"], a, b, half_life=h,
                                n_particles=N_PARTICLES_SENS, seed=0)["p_new"]
        rows.append(pd.DataFrame({"combo": i, "alpha": a, "beta": b, "half_life": h,
                                  "animal": key[1], "t": seq["t"].to_numpy()[m], "p_new": p[m]}))
    return pd.concat(rows, ignore_index=True)


def choose_params(grid):
    """Parámetros por animal (trial, session) y comunes por genotipo (pooled)."""
    rows = []
    for (g, a), d in grid.groupby(["genotype", "animal"], sort=False):
        for fit in ("trial", "session"):
            r = d.loc[d[f"r2_{fit}"].idxmax()]
            rows.append({"fit": fit, "genotype": g, "animal": a, "alpha": r.alpha, "beta": r.beta,
                         "half_life": r.half_life, "r2_trial": r.r2_trial, "r2_session": r.r2_session})
    g2 = grid.assign(h=grid["half_life"].fillna(-1))
    mean_r2 = g2.groupby(["genotype", "alpha", "beta", "h"])["r2_session"].mean()
    for g in grid["genotype"].unique():
        a_, b_, h_ = mean_r2.loc[g].idxmax()
        h_ = np.nan if h_ == -1 else h_
        sel = g2[(g2.genotype == g) & (g2.alpha == a_) & (g2.beta == b_) & (g2.h == (-1 if np.isnan(h_) else h_))]
        for r in sel.itertuples():
            rows.append({"fit": "pooled", "genotype": g, "animal": r.animal, "alpha": a_, "beta": b_,
                         "half_life": h_, "r2_trial": r.r2_trial, "r2_session": r.r2_session})
    return pd.DataFrame(rows)


def run_all(out=OUT, max_workers=None):
    out.mkdir(parents=True, exist_ok=True)
    max_workers = max_workers or min(len(ANIMALS), os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        grid = pd.concat(ex.map(_fit_grid, ANIMALS), ignore_index=True)
        grid.to_csv(out / "fit_grid.csv", index=False)
        params = choose_params(grid)
        params.to_csv(out / "fit_params.csv", index=False)
        print("ajuste listo")
        for fit in FITS:
            p = params[params.fit == fit].set_index("animal")
            jobs = [((g, a), (p.loc[a, "alpha"], p.loc[a, "beta"], p.loc[a, "half_life"]))
                    for g, a in ANIMALS]
            pd.concat(ex.map(_final, jobs), ignore_index=True).to_csv(
                out / f"trials_model_{fit}.csv", index=False)
            print(f"modelo final '{fit}' listo")
        pd.concat(ex.map(_sens, ANIMALS), ignore_index=True).to_csv(
            out / "sensitivity_pnew.csv", index=False)
        print("sensibilidad lista")
