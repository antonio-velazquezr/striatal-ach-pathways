"""Limpieza del canal 410: quita por regresión la fuga de la señal de 470 nm.

Si el 470 es fuerte puede filtrarse al 410, y entonces el 410 deja de ser un control independiente:

    410_limpio = 410 − k · 470

k se estima sobre los trazos filtrados, antes del z-score por ensayo, de tres formas:
  sesion  toda la sesión (regresión simple)
  iti     sólo muestras fuera de los ensayos, sin usar la respuesta a los eventos
  otras   mediana de k (iti) en las otras sesiones UP del animal. No puede absorber un artefacto
          propio de una sesión, pero sólo es válida si los LED no cambian, y sí cambian entre sesiones.

Límite: una regresión también quita cualquier componente compartido que no sea fuga y puede restar
de más. El 410 limpio sirve como control aproximado, no como medida directa de artefacto.

El 470 no se modifica. Data.pkl no guarda los inicios de ensayo, así que se recuperan buscando cada
ensayo alineado en el trazo completo y comprobando que el z-score coincida.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve

N_SAMPLES = 90
TIME_VEC = np.linspace(-2, 4, N_SAMPLES)
ALIGN_BASE = (TIME_VEC >= -2.0) & (TIME_VEC < -0.5)      # z-score de align_signal
ANALYSIS_BASE = (TIME_VEC >= -2.0) & (TIME_VEC < -1.5)   # z-score de las figuras
WINDOWS = {"CS": (TIME_VEC >= 0) & (TIME_VEC <= 2), "US": (TIME_VEC >= 2) & (TIME_VEC <= 4)}
STIMS = ("Stim1", "Stim2", "Stim3", "Stim4")
UP_SESSIONS = tuple(f"UP_{i}" for i in (1, 2, 3, 4, 6, 8))
ANIMALS = {"A2a": ("8068", "8912", "8914", "8915", "8619", "8620"),
           "D1": ("9475", "9482", "9024", "9025", "9027", "8641")}
VARIANTS = {"470": "470", "410": "410", "sesion": "410 − k·470 (sesión)", "iti": "410 − k·470 (fuera de ensayos)",
            "otras": "410 − k·470 (otras sesiones)"}


def _z(x, mask):
    mu = np.nanmean(x[..., mask], axis=-1, keepdims=True)
    sd = np.nanstd(x[..., mask], axis=-1, keepdims=True)
    return (x - mu) / np.where(sd > 0, sd, 1)


def recover_starts(sig, trials, tol=1e-6):
    """Índice de inicio de cada ensayo alineado dentro del trazo completo."""
    n = N_SAMPLES
    c1, c2 = np.cumsum(np.r_[0, sig]), np.cumsum(np.r_[0, sig ** 2])
    m1, m2 = (c1[n:] - c1[:-n]) / n, (c2[n:] - c2[:-n]) / n
    sd = np.sqrt(np.maximum(m2 - m1 ** 2, 1e-20))
    starts = []
    for z in np.asarray(trials, float):
        r = fftconvolve(sig, (z - z.mean())[::-1], mode="valid") / (n * sd * z.std())
        s = int(np.argmax(r))
        if np.abs(_z(sig[s:s + n], ALIGN_BASE) - z).max() > tol:
            raise ValueError(f"No se encontró el ensayo en el trazo (máx. r = {r[s]:.4f})")
        starts.append(s)
    return np.array(starts, dtype=int)


def _segments(sig, starts):
    return np.stack([sig[s:s + N_SAMPLES] for s in starts])


def trial_aucs(sig, starts):
    """AUC por ensayo con los mismos dos z-scores de la libreta principal."""
    z = _z(_z(_segments(sig, starts), ALIGN_BASE), ANALYSIS_BASE)
    return {w: np.nanmean(z[:, m], axis=1) for w, m in WINDOWS.items()}


def raw_response(sig, starts, window="US"):
    """Respuesta en unidades del trazo filtrado: ventana menos línea base."""
    x = _segments(sig, starts)
    return np.nanmean(x[:, WINDOWS[window]], axis=1) - np.nanmean(x[:, ANALYSIS_BASE], axis=1)


def slope(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float((x @ y) / (x @ x))


def session_info(session):
    """Inicios por tono y coeficientes de fuga de una sesión."""
    f470, f410 = np.asarray(session["470"], float), np.asarray(session["410"], float)
    starts = {}
    for stim in STIMS:
        trials = session["aligned_470"].get(stim)
        if trials is None or len(trials) == 0:
            continue
        starts[stim] = recover_starts(f470, trials)
        check = _z(_segments(f410, starts[stim]), ALIGN_BASE)
        if np.abs(check - np.asarray(session["aligned_410"][stim], float)).max() > 1e-6:
            raise ValueError("El 410 no coincide con los inicios recuperados")
    outside = np.ones(len(f470), dtype=bool)
    for s in np.concatenate(list(starts.values())):
        outside[s:s + N_SAMPLES] = False
    return {"f470": f470, "f410": f410, "starts": starts, "k_sesion": slope(f470, f410),
            "k_iti": slope(f470[outside], f410[outside]), "r_iti": float(np.corrcoef(f470[outside], f410[outside])[0, 1]),
            "n_outside": int(outside.sum())}


def build_tables(Data):
    """Coeficientes por sesión y AUC por ensayo para el 470, el 410 y las tres limpiezas."""
    info = {}
    for g, animals in ANIMALS.items():
        for a in animals:
            for sk in UP_SESSIONS:
                s = Data[g].get(a, {}).get(sk)
                if s and "aligned_470" in s:
                    info[(g, a, sk)] = session_info(s)
    coef = pd.DataFrame([{"genotype": g, "animal": a, "session": int(sk.split("_")[1]),
                          "k_sesion": v["k_sesion"], "k_iti": v["k_iti"], "r_iti": v["r_iti"],
                          "sd_470": v["f470"].std(), "sd_410": v["f410"].std(), "n_outside": v["n_outside"]}
                         for (g, a, sk), v in info.items()])
    coef["k_otras"] = np.nan
    for (g, a), x in coef.groupby(["genotype", "animal"]):
        for i in x.index:
            coef.loc[i, "k_otras"] = x.drop(i)["k_iti"].median()

    rows = []
    for (g, a, sk), v in info.items():
        n = int(sk.split("_")[1])
        k_otras = coef.loc[(coef.animal == a) & (coef.session == n), "k_otras"].iloc[0]
        signals = {"470": v["f470"], "410": v["f410"], "sesion": v["f410"] - v["k_sesion"] * v["f470"],
                   "iti": v["f410"] - v["k_iti"] * v["f470"], "otras": v["f410"] - k_otras * v["f470"]}
        for stim, st in v["starts"].items():
            base = pd.DataFrame({"genotype": g, "animal": a, "session": n, "stim": stim, "trial": np.arange(len(st)),
                                 "raw_us_470": raw_response(v["f470"], st), "raw_us_410": raw_response(v["f410"], st),
                                 "k_iti": v["k_iti"], "k_otras": k_otras})
            for name, sig in signals.items():
                auc = trial_aucs(sig, st)
                for w in WINDOWS:
                    base[f"{w}_{name}"] = auc[w]
            rows.append(base)
    return coef, pd.concat(rows, ignore_index=True)


def plot_leak(T, coef, path):
    """Fuga en 8914, estabilidad de k y curso por día del 470, 410 y 410 limpio."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    days = [1, 2, 3, 4, 6, 8]
    c470, c410, gray = "#15803d", "#6d28d9", "#737373"
    geno = {"A2a": "#1a3a6b", "D1": "#6b1a1a"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)

    x8914 = T[T.animal == "8914"]
    for ax, (stim, tone) in zip(axes[0], (("Stim4", "Puff→Big"), ("Stim3", "None→Small"))):
        g = x8914[x8914.stim == stim].groupby("session").agg(a=("raw_us_470", "mean"), b=("raw_us_410", "mean"), k=("k_iti", "first"))
        ax.plot(g.index, g.a, "-o", color=c470, lw=2, ms=5, label="470")
        ax.plot(g.index, g.b, "-s", color=c410, lw=2, ms=5, label="410")
        ax.plot(g.index, g.k * g.a, ":^", color=gray, lw=1.8, ms=5, label="Fuga esperada (k · 470)")
        ax.axhline(0, color="#bbbbbb", lw=.7, zorder=0)
        ax.set_title(f"8914 · {tone} · señal sin z-score", fontsize=11)
        ax.set_ylabel("Respuesta en US (unidades del trazo)")
    axes[0, 0].legend(frameon=False, fontsize=9)

    ax = axes[0, 2]
    for (g, a), x in coef.groupby(["genotype", "animal"]):
        x = x.sort_values("session")
        ax.plot(x.session, x.k_iti, "-o", color=geno[g], lw=1, ms=3, alpha=.65)
    ax.set_yscale("log")
    ax.set_yticks([.1, .2, .5, 1], ["0.1", "0.2", "0.5", "1"])
    ax.set_title("Fuga estimada por sesión y animal", fontsize=11)
    ax.set_ylabel("k fuera de ensayos (410 / 470)")
    ax.legend(handles=[Line2D([], [], color=geno[g], marker="o", ms=3, label=g) for g in geno], frameon=False, fontsize=9)

    panels = (("A2a", "Stim4", "Puff→Big"), ("A2a", "Stim3", "None→Small"), ("D1", "Stim3", "None→Small"))
    for ax, (g, stim, tone) in zip(axes[1], panels):
        x = T[(T.genotype == g) & (T.stim == stim)]
        m = x.groupby(["animal", "session"])[["US_470", "US_410", "US_sesion"]].mean().groupby("session").mean().reindex(days)
        ax.plot(days, m.US_470, "-o", color=c470, lw=2, ms=5, label="470")
        ax.plot(days, m.US_410, "-s", color=c410, lw=2, ms=5, label="410")
        ax.plot(days, m.US_sesion, "--D", color=c410, lw=1.8, ms=4, mfc="white", label="410 − k · 470")
        ax.axhline(0, color="#bbbbbb", lw=.7, zorder=0)
        ax.set_title(f"{g} · {tone} · media de grupo", fontsize=11)
        ax.set_ylabel("AUC 2–4 s (z)")
    axes[1, 0].legend(frameon=False, fontsize=9)
    for ax in axes.flat:
        ax.set_xticks(days)
        ax.set_xlabel("Día post-reversa")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("¿Cuánto del 410 es fuga del 470?", fontsize=14)
    fig.savefig(f"{path}.svg", bbox_inches="tight")
    fig.savefig(f"{path}.png", bbox_inches="tight", dpi=170)
    plt.close(fig)
